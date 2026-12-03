"""Cosmos Policy on LIBERO (runs in the cosmos-policy environment; https://github.com/NVlabs/cosmos-policy).

One checkpoint, nvidia/Cosmos-Policy-LIBERO-Predict2-2B, serves the four LIBERO suites.  The worker follows the
authors' LIBERO evaluation script, cosmos_policy/experiments/robot/libero/run_libero_eval.py, which queries the policy
through cosmos_policy/experiments/robot/cosmos_utils.get_action, with the settings of the repository's LIBERO.md:
wrist and third-person image, proprioception, JPEG compression, flipped images, 5 denoising steps for the actions,
deterministic mode, no best-of-N search, no autoregressive future-state or value prediction.  The policy predicts 16
actions and the evaluation executes all 16.  The worker runs the same computation for a batch of different
observations:

  images   The protocol's agent and wrist images are the raw 256 px renders rotated by 180 degrees (raw[::-1, ::-1]).
           The official evaluation feeds np.flipud(raw) (flip_images=True), so the worker feeds
           np.flipud(x[::-1, ::-1]), which is x[:, ::-1].  The images then pass through the official
           prepare_images_for_model([wrist, primary]): JPEG at quality 95, resize to 224 px, 90%-area center crop
           (212 px) and antialiased resize back to 224 px, the test-time form of the training augmentation.
  proprio  9-D: gripper_qpos (2), eef_pos (3), eef_quat (4; x, y, z, w) as float64, scaled to [-1, 1] with proprio_min
           and proprio_max of libero_dataset_statistics.json (the official prepare_observation and rescale_proprio).
           state8 is not used.
  text     The precomputed T5 embedding of the instruction, looked up in libero_t5_embeddings.pkl by the instruction
           string (exact, else ignoring case and outer blanks).  The file holds the 40 instructions of the four
           suites.  The official evaluation computes a missing embedding with the T5-11B encoder; the worker does not
           load that encoder and rejects an instruction that is not in the file.
  actions  The action latent frame is averaged over its repeated 16 x 7 pattern and un-normalized with actions_min and
           actions_max.  The result is returned unchanged, which is what the official evaluation passes to env.step:
           the gripper command is continuous (-1 open, +1 close) and is not binarized.  The official evaluation holds
           the actions in float64; the protocol carries float32 (a difference below 1e-7).
  seeds    The official sampler draws the start noise of a call as
           np.random.RandomState(seed).standard_normal((n, 16, 9, 28, 28)) * 80, and the evaluation passes its --seed
           (195 in LIBERO.md) at every query.  Here every item gets its own draw RandomState(seed % 2**32) of shape
           (1, 16, 9, 28, 28): the noise of an official single-item get_action(seed=item seed).  The solver adds no
           further noise (its churn is zero), so the actions depend only on the observation, the instruction and the
           seed.  An item without a seed gets 195.
  extras   Per item {"value": V, "future_proprio": [9 floats]}.  V in [0, 1] is the official value prediction: the
           mean of the value latent frame, mapped by (v + 1) / 2 and clipped.  future_proprio is the predicted
           proprioception 16 steps ahead, in the order of the input, decoded like the actions and un-normalized with
           proprio_min and proprio_max (the official evaluation does not decode it).
  batching --pad N (default 8): the diffusion transformer always runs a batch of exactly N items.  A call is cut into
           chunks of N; a short chunk is padded by repeating its last item, and the padded outputs are dropped.  An
           item's actions are then bitwise independent of the size of the call, of the item's position in it and of
           its neighbours (66 of 66 checks).  They differ from the official single-item numerics at the level of
           bfloat16 rounding: on 16 observations captured from the official evaluation of libero_10, by at most
           0.005 on the arm dimensions, by up to 0.12 on the gripper dimension at an open/close transition, and by
           4.6e-4 on average.
           --pad 0: one item at a time through the official single-item numerics.  The actions then equal those of
           the official get_action bit for bit (before the cast to float32), whatever else is in the call.
           On one GPU, 8 items take 2.74 s with --pad 8 and 3.90 s with --pad 0; a single item takes 1.74 s and
           0.52 s.  Padding pays off for calls of five or more items.
           Batches of varying size are not offered: the GPU's matrix kernels depend on the batch size, and so would
           the actions.  The video tokenizer always encodes item by item (batching it gives no speed-up and only
           changes numerics and memory).

options:  --checkpoint DIR     the downloaded nvidia/Cosmos-Policy-LIBERO-Predict2-2B folder; the worker reads
                               Cosmos-Policy-LIBERO-Predict2-2B.pt, libero_dataset_statistics.json and
                               libero_t5_embeddings.pkl from it
          --hf-cache DIR       read every other file from this Hugging Face hub cache (the folder that holds the
                               models--<org>--<name> folders), offline.  Building the model, cosmos_policy resolves
                               three files of other repositories through the hub: the video tokenizer
                               nvidia/Cosmos-Predict2-2B-Video2World/tokenizer/tokenizer.pth, which is loaded, and
                               two checkpoints that LIBERO inference never loads (model-480p-16fps.pt of the same
                               repository and Cosmos-Policy-ALOHA-Predict2-2B.pt of
                               nvidia/Cosmos-Policy-ALOHA-Predict2-2B), for which placeholder files are enough.  With
                               this option the worker sets HF_HUB_CACHE=DIR, HF_HUB_OFFLINE=1 and
                               TRANSFORMERS_OFFLINE=1.  Without it the hub client keeps its own settings; by default
                               it downloads the three files, and the Cosmos-Predict2 repository is gated.
          --repo DIR           cosmos-policy checkout, if cosmos_policy is not installed in this environment
          --pad N              see batching
          --cpu-threads N      torch CPU threads for the image preprocessing (default 8)
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import types

import numpy as np

from . import base

CHUNK = 16
ACTION_DIM = 7
OFFICIAL_SEED = 195
CHECKPOINT_FILES = ("Cosmos-Policy-LIBERO-Predict2-2B.pt", "libero_dataset_statistics.json",
                    "libero_t5_embeddings.pkl")

# Values of the official PolicyEvalConfig for the LIBERO.md command (fields used by get_model / get_action).
OFFICIAL_CFG = dict(
    suite="libero",
    model_family="cosmos",
    config="cosmos_predict2_2b_480p_libero__inference_only",
    config_file="cosmos_policy/config/config.py",
    use_third_person_image=True,
    num_third_person_images=1,
    use_wrist_image=True,
    num_wrist_images=1,
    use_proprio=True,
    flip_images=True,
    use_variance_scale=False,
    use_jpeg_compression=True,
    ar_future_prediction=False,
    ar_value_prediction=False,
    ar_qvalue_prediction=False,
    num_denoising_steps_action=5,
    num_denoising_steps_future_state=1,
    num_denoising_steps_value=1,
    unnormalize_actions=True,
    normalize_proprio=True,
    trained_with_image_aug=True,
    chunk_size=CHUNK,
    num_open_loop_steps=CHUNK,
    deterministic=True,
    randomize_seed=False,
    seed=OFFICIAL_SEED,
    num_queries_best_of_n=1,
    env_img_res=256,
)


def _cu():
    from cosmos_policy.experiments.robot import cosmos_utils

    return cosmos_utils


def _inference_mode(method):
    """torch.inference_mode() as a method decorator (torch is imported when the policy is built)."""

    def wrapped(self, *args, **kwargs):
        with self.torch.inference_mode():
            return method(self, *args, **kwargs)

    return wrapped


def protocol_item_to_official_observation(item):
    """Protocol item -> the `observation` dict that run_libero_eval.prepare_observation builds from the raw obs."""
    agent = np.asarray(item["agent"], dtype=np.uint8)
    wrist = np.asarray(item["wrist"], dtype=np.uint8)
    if agent.ndim != 3 or agent.shape[2] != 3 or wrist.ndim != 3 or wrist.shape[2] != 3:
        raise ValueError("agent/wrist must be HxWx3 uint8, got %s / %s" % (agent.shape, wrist.shape))
    raw_agent = agent[::-1, ::-1]  # undo the protocol's 180-degree rotation -> raw robosuite render
    raw_wrist = wrist[::-1, ::-1]
    return {
        "primary_image": np.flipud(raw_agent),  # libero_utils.get_libero_image(obs, flip_images=True)
        "wrist_image": np.flipud(raw_wrist),  # libero_utils.get_libero_wrist_image(obs, flip_images=True)
        # run_libero_eval.prepare_observation: gripper_qpos, eef_pos, eef_quat (float64 like the robosuite obs)
        "proprio": np.concatenate(
            (
                np.asarray(item["gripper_qpos"], dtype=np.float64).reshape(2),
                np.asarray(item["eef_pos"], dtype=np.float64).reshape(3),
                np.asarray(item["eef_quat"], dtype=np.float64).reshape(4),
            )
        ),
    }


class CosmosPolicy(base.Policy):
    def __init__(self, argv):
        ap = argparse.ArgumentParser()
        ap.add_argument("--suite", default="")  # not used: one checkpoint serves the four suites
        ap.add_argument("--checkpoint", required=True)
        ap.add_argument("--hf-cache", default="")
        ap.add_argument("--repo", default="")
        ap.add_argument("--exec-steps", type=int, default=CHUNK)
        ap.add_argument("--pad", type=int, default=8)
        ap.add_argument("--cpu-threads", type=int, default=8)
        args = ap.parse_args(argv)
        # Absolute paths: cosmos_utils takes a relative path of several parts for a Hugging Face id.
        folder = os.path.abspath(args.checkpoint)
        ckpt, stats, t5 = (os.path.join(folder, name) for name in CHECKPOINT_FILES)
        for path in (ckpt, stats, t5):
            if not os.path.isfile(path):
                raise FileNotFoundError("--checkpoint: %s is missing" % path)

        # Environment that must be in place before huggingface_hub / cosmos_policy are imported.
        if args.hf_cache:
            os.environ["HF_HUB_CACHE"] = os.path.abspath(args.hf_cache)
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
        # What run_libero_eval sets for --deterministic True.  The video tokenizer reads it: with it, every encode
        # call starts by re-seeding the random number generators.
        os.environ["DETERMINISTIC"] = "True"
        if args.repo and importlib.util.find_spec("cosmos_policy") is None:
            sys.path.insert(0, os.path.abspath(args.repo))
        import torch

        self.torch = torch
        cu = _cu()
        from cosmos_policy.utils.utils import set_seed_everywhere

        if args.cpu_threads and args.cpu_threads > 0:
            torch.set_num_threads(int(args.cpu_threads))
        self.cfg = types.SimpleNamespace(**OFFICIAL_CFG)
        self.cfg.ckpt_path = ckpt
        self.cfg.dataset_stats_path = stats
        self.cfg.t5_text_embeddings_path = t5
        self.exec_steps = int(args.exec_steps)
        self.pad = max(0, int(args.pad))  # >0: fixed DiT batch of exactly `pad` items (batch-invariant)

        # Same order as run_libero_eval.eval_libero: seed, T5 cache, dataset stats, model.
        set_seed_everywhere(OFFICIAL_SEED)
        cu.init_t5_text_embeddings_cache(self.cfg.t5_text_embeddings_path)
        self.text_cache = cu.t5_text_embeddings_cache
        self.dataset_stats = cu.load_dataset_stats(self.cfg.dataset_stats_path)
        self.model, self.cosmos_config = cu.get_model(self.cfg)
        assert self.cosmos_config.dataloader_train.dataset.chunk_size == CHUNK
        # run_libero_eval re-seeds every env step in deterministic mode (set_seed_everywhere also pins cuDNN:
        # deterministic=True, benchmark=False); actions do not depend on the global RNG, only on the item seed.
        set_seed_everywhere(0)
        self.device = next(self.model.parameters()).device
        # VAE: encode item by item (same latents as an official single-item call, lower peak memory, no slow-down).
        # In pad mode rows >= self._n_unique are copies of the last real item; their latent is reused, not recomputed.
        self._orig_encode = self.model.encode
        self._n_unique = None

        def _encode_per_item(state):
            B = state.shape[0]
            if B == 1:
                return self._orig_encode(state)
            n = B if self._n_unique is None else max(1, min(B, self._n_unique))
            lat = [self._orig_encode(state[i : i + 1]) for i in range(n)]
            lat += [lat[-1]] * (B - n)
            return torch.cat(lat, dim=0)

        self.model.encode = _encode_per_item
        self._text_key_index = {k.strip().lower(): k for k in self.text_cache.keys() if isinstance(k, str)}

    # -----------------------------------------------------------------------------------------------------------
    def info(self):
        mode = "fixed batch %d" % self.pad if self.pad > 0 else "one item at a time (official single-item numerics)"
        return {
            "name": "cosmos_policy",
            "chunk": CHUNK,
            "exec_steps": self.exec_steps,
            "n_history": 0,
            "history_stride": 0,
            "stochastic": True,
            "notes": "official LIBERO evaluation settings, 5 denoising steps; start noise seeded per item; " + mode,
        }

    # -----------------------------------------------------------------------------------------------------------
    def _text_embedding(self, language):
        if language in self.text_cache:
            return self.text_cache[language]
        key = self._text_key_index.get(str(language).strip().lower())
        if key is not None:
            return self.text_cache[key]
        raise KeyError(
            "instruction %r has no precomputed T5 embedding in %s (the worker does not load the T5-11B encoder); "
            "known instructions: %d LIBERO tasks" % (language, self.cfg.t5_text_embeddings_path, len(self.text_cache))
        )

    def _sequence_for_item(self, item):
        """Raw uint8 image sequence (33, 224, 224, 3) and normalized proprio for one item, as in get_action."""
        cu = _cu()
        from cosmos_policy.utils.utils import duplicate_array

        cfg = self.cfg
        obs = protocol_item_to_official_observation(item)
        all_camera_images = cu.prepare_images_for_model([obs["wrist_image"], obs["primary_image"]], cfg)
        WRIST_IMAGE_IDX, IMAGE_IDX = 0, 1
        proprio = cu.rescale_proprio(obs["proprio"], self.dataset_stats, non_negative_only=False, scale_multiplier=1.0)
        F = cu.COSMOS_TEMPORAL_COMPRESSION_FACTOR
        primary_image = all_camera_images[IMAGE_IDX]
        blank_image = np.zeros_like(primary_image)
        seq = [np.expand_dims(np.zeros_like(blank_image), axis=0)]  # 0: blank (1 frame)
        blank_dup = duplicate_array(blank_image.copy(), total_num_copies=F)
        seq.append(blank_dup)  # 1: current proprio (injected later)
        wrist_dup = duplicate_array(all_camera_images[WRIST_IMAGE_IDX], total_num_copies=F)
        seq.append(wrist_dup)  # 2: current wrist image
        primary_dup = duplicate_array(primary_image, total_num_copies=F)
        seq.append(primary_dup)  # 3: current primary image
        seq.append(blank_dup.copy())  # 4: action chunk
        seq.append(blank_dup.copy())  # 5: future proprio
        seq.append(wrist_dup.copy())  # 6: future wrist image placeholder
        seq.append(primary_dup.copy())  # 7: future primary image placeholder
        seq.append(blank_dup.copy())  # 8: value
        return np.concatenate(seq, axis=0), proprio

    @_inference_mode
    def _infer_batch(self, items, pad_to=None):
        """Run the items in one DiT batch; with pad_to the batch is padded to exactly pad_to items by repeating the
        last item (padded outputs are dropped)."""
        torch = self.torch
        cu = _cu()
        from cosmos_policy._src.imaginaire.utils import misc

        n = len(items)
        B = max(n, int(pad_to)) if pad_to else n
        seqs, proprios, embs, seeds = [], [], [], []
        for it in items:
            s, p = self._sequence_for_item(it)
            seqs.append(s)
            proprios.append(p)
            embs.append(self._text_embedding(it["language"]))
            seeds.append(int(it.get("seed", OFFICIAL_SEED)) % (2**32))
        if B > n:
            k = B - n
            seqs += [seqs[-1]] * k
            proprios += [proprios[-1]] * k
            embs += [embs[-1]] * k
            seeds += [seeds[-1]] * k
        video = np.transpose(np.stack(seqs, axis=0), (0, 4, 1, 2, 3))  # (B, C, T, H, W)
        video = torch.from_numpy(video).to(dtype=torch.uint8).cuda()
        proprio_t = torch.from_numpy(np.stack(proprios, axis=0)).reshape(B, -1).to(dtype=torch.bfloat16).cuda()
        text = torch.cat([e.reshape(1, *e.shape[-2:]).to(dtype=torch.bfloat16) for e in embs], dim=0).cuda()

        def idx(v):
            return torch.tensor([v] * B, dtype=torch.int64).cuda()

        S = cu.COSMOS_IMAGE_SIZE
        data_batch = {
            "dataset_name": "video_data",
            "video": video,
            "t5_text_embeddings": text,
            "fps": torch.tensor([16] * B, dtype=torch.bfloat16).cuda(),
            "padding_mask": torch.zeros((B, 1, S, S), dtype=torch.bfloat16).cuda(),
            "num_conditional_frames": self.model.config.min_num_conditional_frames,
            "proprio": proprio_t,
            "current_proprio_latent_idx": idx(1),
            "current_wrist_image_latent_idx": idx(2),
            "current_wrist_image2_latent_idx": idx(-1),
            "current_image_latent_idx": idx(3),
            "current_image2_latent_idx": idx(-1),
            "action_latent_idx": idx(4),
            "future_proprio_latent_idx": idx(5),
            "future_wrist_image_latent_idx": idx(6),
            "future_wrist_image2_latent_idx": idx(-1),
            "future_image_latent_idx": idx(7),
            "future_image2_latent_idx": idx(-1),
            "value_latent_idx": idx(8),
        }
        # Per-item initial noise, exactly as generate_samples_from_batch draws it for n_sample=1.
        _, T, H, W = video.shape[1:]
        tok = self.model.tokenizer
        state_shape = (
            self.model.config.state_ch,
            tok.get_latent_num_frames(T),
            H // tok.spatial_compression_factor,
            W // tok.spatial_compression_factor,
        )
        dev = self.model.tensor_kwargs["device"]
        noise = [misc.arch_invariant_rand((1,) + state_shape, torch.float32, dev, s) for s in seeds[:n]]
        noise += [noise[-1]] * (B - n)
        x_sigma_max = torch.cat(noise, dim=0) * self.model.sde.sigma_max * 1.0
        self._n_unique = n if B > n else None
        try:
            latent = self.model.generate_samples_from_batch(
                data_batch,
                n_sample=B,
                num_steps=self.cfg.num_denoising_steps_action,
                seed=seeds[0],  # unused: x_sigma_max is given and use_variance_scale is False
                is_negative_prompt=False,
                use_variance_scale=self.cfg.use_variance_scale,
                x_sigma_max=x_sigma_max,
            )  # (B, 16, 9, 28, 28)
        finally:
            self._n_unique = None
        actions = (
            cu.extract_action_chunk_from_latent_sequence(
                latent, action_shape=(CHUNK, ACTION_DIM), action_indices=idx(4)
            )
            .to(torch.float32)
            .cpu()
            .numpy()
        )
        actions = cu.unnormalize_actions(actions, self.dataset_stats)  # float64, (B, 16, 7)
        value = cu.extract_value_from_latent_sequence(latent, idx(-1))
        value = torch.clamp((value + 1) / 2, min=0, max=1).float().cpu().numpy()
        fp_norm = (
            cu.extract_action_chunk_from_latent_sequence(latent, action_shape=(1, 9), action_indices=idx(5))
            .reshape(B, 9)
            .to(torch.float32)
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        pmin, pmax = self.dataset_stats["proprio_min"], self.dataset_stats["proprio_max"]
        future_proprio = 0.5 * (fp_norm + 1.0) * (pmax - pmin) + pmin
        extras = [
            {"value": float(value[i]), "future_proprio": [float(x) for x in future_proprio[i]]} for i in range(n)
        ]
        return actions[:n], extras

    def infer_float64(self, items):
        """Like infer() but returns the float64 actions exactly as the official evaluation holds them."""
        out, extras = [], []
        step = self.pad if self.pad > 0 else 1
        for s in range(0, len(items), step):
            a, e = self._infer_batch(items[s : s + step], pad_to=self.pad if self.pad > 0 else None)
            out.append(a)
            extras.extend(e)
        return np.concatenate(out, axis=0), extras

    def infer(self, items):
        if len(items) == 0:
            return {"actions": np.zeros((0, CHUNK, ACTION_DIM), np.float32), "extras": []}
        actions, extras = self.infer_float64(items)
        return {"actions": actions.astype(np.float32), "extras": extras}


if __name__ == "__main__":
    base.main(CosmosPolicy)
