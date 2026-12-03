"""Cosmos Policy on RoboCasa (runs in the cosmos-policy environment; https://github.com/NVlabs/cosmos-policy).

The checkpoint nvidia/Cosmos-Policy-RoboCasa-Predict2-2B serves the kitchen tasks of the suite robocasa.  The worker
follows the authors' evaluation script, cosmos_policy/experiments/robot/robocasa/run_robocasa_eval.py, which queries
the policy through cosmos_policy/experiments/robot/cosmos_utils.get_action, with the settings of the repository's
ROBOCASA.md: wrist image and two third-person images, proprioception, flipped images, JPEG compression, 5 denoising
steps for the actions, deterministic mode, no best-of-N search.  The policy predicts 32 actions and the evaluation
executes 16.  The worker runs the same computation for a batch of different observations; it differs from the LIBERO
worker (nwyt/policies/cosmos.py) in the observation and in the layout of the latent sequence:

  images   The simulator adapter (nwyt/envs/robocasa.py, images = "cosmos") sends the three 224 px pictures upright
           and passed once through JPEG at quality 95: what the evaluation's flip and its JPEG step produce.  Here
           they go through the official prepare_images_for_model([wrist, primary, secondary]) without a second JPEG
           pass: the resize to 224 px changes nothing, and the 90%-area center crop is the test-time form of the
           training augmentation.
  sequence Latent frames: 0 blank, 1 proprioception, 2 wrist, 3 primary (left), 4 secondary (right), 5 actions,
           6 future proprioception, 7 to 9 the future images, 10 value.
  proprio  9-D: gripper_qpos (2), eef_pos (3), eef_quat (4; x, y, z, w) as float64, scaled to [-1, 1] with proprio_min
           and proprio_max of robocasa_dataset_statistics.json (the official rescale_proprio).
  text     The precomputed T5 embedding of the instruction, looked up in robocasa_t5_embeddings.pkl by the exact
           string.  The file holds the instructions of the evaluation's episodes, which the 50 initial states of a
           task are.  The worker does not load the T5 encoder and rejects an instruction that is not in the file.
  actions  The action latent frame is averaged over its repeated 32 x 7 pattern and un-normalized with actions_min and
           actions_max; the gripper command stays continuous (-1 open, +1 close).  The simulator adapter holds the
           mobile base still.
  seeds    Every item gets its own start noise, the draw of an official single-item query with the item's seed
           (seed % 2**32).  The solver adds no further noise, so the actions depend only on the observation, the
           instruction and the seed.
  batching --pad N (default 8): the diffusion transformer always runs a batch of exactly N items; a short call is
           padded by repeating its last item, and the padded outputs are dropped, so an item's actions do not depend
           on the other items of the call.  --pad 0: one item at a time through the official single-item numerics.
           The video tokenizer always encodes item by item.

options:  --checkpoint DIR     the downloaded nvidia/Cosmos-Policy-RoboCasa-Predict2-2B folder; the worker reads
                               Cosmos-Policy-RoboCasa-Predict2-2B.pt, robocasa_dataset_statistics.json and
                               robocasa_t5_embeddings.pkl from it
          --hf-cache DIR       read every other file from this Hugging Face hub cache, offline (see
                               nwyt/policies/cosmos.py: the video tokenizer, and placeholders for two checkpoints
                               that inference never loads)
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
from .cosmos import OFFICIAL_SEED, _cu, _inference_mode

CHUNK = 32
EXEC_STEPS = 16
ACTION_DIM = 7
CHECKPOINT_FILES = ("Cosmos-Policy-RoboCasa-Predict2-2B.pt", "robocasa_dataset_statistics.json",
                    "robocasa_t5_embeddings.pkl")
# latent frame of each part of the sequence
FRAME = dict(proprio=1, wrist=2, image=3, image2=4, action=5, future_proprio=6, future_wrist=7, future_image=8,
             future_image2=9, value=10)

# Values of the official PolicyEvalConfig for the ROBOCASA.md command (fields used by get_model / get_action).
OFFICIAL_CFG = dict(
    suite="robocasa",
    model_family="cosmos",
    config="cosmos_predict2_2b_480p_robocasa_50_demos_per_task__inference",
    config_file="cosmos_policy/config/config.py",
    use_third_person_image=True,
    num_third_person_images=2,
    use_wrist_image=True,
    num_wrist_images=1,
    use_proprio=True,
    flip_images=True,
    use_variance_scale=False,
    use_jpeg_compression=False,  # the simulator adapter has done it once (module docstring)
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
    num_open_loop_steps=EXEC_STEPS,
    deterministic=True,
    randomize_seed=False,
    seed=OFFICIAL_SEED,
    num_queries_best_of_n=1,
    env_img_res=224,
)


class CosmosRoboCasa(base.Policy):
    def __init__(self, argv):
        ap = argparse.ArgumentParser()
        ap.add_argument("--suite", default="")
        ap.add_argument("--checkpoint", required=True)
        ap.add_argument("--hf-cache", default="")
        ap.add_argument("--repo", default="")
        ap.add_argument("--exec-steps", type=int, default=EXEC_STEPS)
        ap.add_argument("--pad", type=int, default=8)
        ap.add_argument("--cpu-threads", type=int, default=8)
        args = ap.parse_args(argv)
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
        os.environ["DETERMINISTIC"] = "True"  # what run_robocasa_eval sets for --deterministic True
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
        self.pad = max(0, int(args.pad))

        # Same order as run_robocasa_eval.eval_robocasa: seed, T5 cache, dataset stats, model.
        set_seed_everywhere(OFFICIAL_SEED)
        cu.init_t5_text_embeddings_cache(t5)
        self.text_cache = cu.t5_text_embeddings_cache
        if not self.text_cache:
            raise RuntimeError("no T5 embeddings were read from %s" % t5)
        self.dataset_stats = cu.load_dataset_stats(stats)
        self.model, self.cosmos_config = cu.get_model(self.cfg)
        assert self.cosmos_config.dataloader_train.dataset.chunk_size == CHUNK
        set_seed_everywhere(0)
        self.device = next(self.model.parameters()).device
        # The video tokenizer encodes item by item (the latents of an official single-item call).  In a padded batch
        # the rows from self._n_unique on are copies of the last real item; their latent is reused.
        self._orig_encode = self.model.encode
        self._n_unique = None

        def _encode_per_item(state):
            B = state.shape[0]
            if B == 1:
                return self._orig_encode(state)
            n = B if self._n_unique is None else max(1, min(B, self._n_unique))
            lat = [self._orig_encode(state[i: i + 1]) for i in range(n)]
            lat += [lat[-1]] * (B - n)
            return torch.cat(lat, dim=0)

        self.model.encode = _encode_per_item

    def info(self):
        mode = "fixed batch %d" % self.pad if self.pad > 0 else "one item at a time (official single-item numerics)"
        return {"name": "cosmos_policy_robocasa", "chunk": CHUNK, "exec_steps": self.exec_steps, "n_history": 0,
                "history_stride": 0, "stochastic": True, "env_options": {"images": "cosmos"},
                "notes": "official RoboCasa evaluation settings, 5 denoising steps; start noise seeded per item; "
                         + mode}

    def _text(self, language):
        if language not in self.text_cache:
            raise KeyError("instruction %r has no precomputed T5 embedding in %s (the worker does not load the T5 "
                           "encoder)" % (language, self.cfg.t5_text_embeddings_path))
        emb = self.text_cache[language]
        if not self.torch.is_tensor(emb):
            emb = self.torch.as_tensor(np.asarray(emb))
        return emb.reshape(1, *emb.shape[-2:]).to(dtype=self.torch.bfloat16)

    def _sequence_for_item(self, item):
        """Raw uint8 image sequence and normalized proprio for one item, as in get_action."""
        cu = _cu()
        from cosmos_policy.utils.utils import duplicate_array

        imgs = cu.prepare_images_for_model([np.asarray(item["wrist"], np.uint8), np.asarray(item["primary"], np.uint8),
                                            np.asarray(item["secondary"], np.uint8)], self.cfg)
        wrist, primary, secondary = imgs[0], imgs[1], imgs[2]
        proprio = cu.rescale_proprio(np.asarray(item["proprio"], np.float64), self.dataset_stats,
                                     non_negative_only=False, scale_multiplier=1.0)
        F = cu.COSMOS_TEMPORAL_COMPRESSION_FACTOR
        blank = np.zeros_like(primary)
        blank_dup = duplicate_array(blank.copy(), total_num_copies=F)
        wrist_dup = duplicate_array(wrist, total_num_copies=F)
        primary_dup = duplicate_array(primary, total_num_copies=F)
        secondary_dup = duplicate_array(secondary, total_num_copies=F)
        seq = [np.expand_dims(np.zeros_like(blank), axis=0), blank_dup, wrist_dup, primary_dup, secondary_dup,
               blank_dup.copy(), blank_dup.copy(), wrist_dup.copy(), primary_dup.copy(), secondary_dup.copy(),
               blank_dup.copy()]
        return np.concatenate(seq, axis=0), proprio

    @_inference_mode
    def _infer_batch(self, items, pad_to=None):
        """Run the items in one batch of the diffusion transformer; with pad_to the batch is padded to exactly
        pad_to items by repeating the last item (padded outputs are dropped)."""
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
            embs.append(self._text(it["language"]))
            seeds.append(int(it.get("seed", OFFICIAL_SEED)) % (2 ** 32))
        if B > n:
            k = B - n
            seqs += [seqs[-1]] * k
            proprios += [proprios[-1]] * k
            embs += [embs[-1]] * k
            seeds += [seeds[-1]] * k
        video = torch.from_numpy(np.transpose(np.stack(seqs, axis=0), (0, 4, 1, 2, 3))).to(dtype=torch.uint8).cuda()
        proprio_t = torch.from_numpy(np.stack(proprios, axis=0)).reshape(B, -1).to(dtype=torch.bfloat16).cuda()
        text = torch.cat(embs, dim=0).cuda()

        def idx(v):
            return torch.tensor([v] * B, dtype=torch.int64).cuda()

        S = cu.COSMOS_IMAGE_SIZE
        data_batch = {
            "dataset_name": "video_data", "video": video, "t5_text_embeddings": text,
            "fps": torch.tensor([16] * B, dtype=torch.bfloat16).cuda(),
            "padding_mask": torch.zeros((B, 1, S, S), dtype=torch.bfloat16).cuda(),
            "num_conditional_frames": self.model.config.min_num_conditional_frames,
            "proprio": proprio_t,
            "current_proprio_latent_idx": idx(FRAME["proprio"]),
            "current_wrist_image_latent_idx": idx(FRAME["wrist"]),
            "current_wrist_image2_latent_idx": idx(-1),
            "current_image_latent_idx": idx(FRAME["image"]),
            "current_image2_latent_idx": idx(FRAME["image2"]),
            "action_latent_idx": idx(FRAME["action"]),
            "future_proprio_latent_idx": idx(FRAME["future_proprio"]),
            "future_wrist_image_latent_idx": idx(FRAME["future_wrist"]),
            "future_wrist_image2_latent_idx": idx(-1),
            "future_image_latent_idx": idx(FRAME["future_image"]),
            "future_image2_latent_idx": idx(FRAME["future_image2"]),
            "value_latent_idx": idx(FRAME["value"]),
        }
        # Per-item start noise, exactly as generate_samples_from_batch draws it for n_sample = 1.
        _, T, H, W = video.shape[1:]
        tok = self.model.tokenizer
        state_shape = (self.model.config.state_ch, tok.get_latent_num_frames(T), H // tok.spatial_compression_factor,
                       W // tok.spatial_compression_factor)
        dev = self.model.tensor_kwargs["device"]
        noise = [misc.arch_invariant_rand((1,) + state_shape, torch.float32, dev, s) for s in seeds[:n]]
        noise += [noise[-1]] * (B - n)
        x_sigma_max = torch.cat(noise, dim=0) * self.model.sde.sigma_max * 1.0
        self._n_unique = n if B > n else None
        try:
            latent = self.model.generate_samples_from_batch(
                data_batch, n_sample=B, num_steps=self.cfg.num_denoising_steps_action,
                seed=seeds[0],  # unused: x_sigma_max is given and use_variance_scale is False
                is_negative_prompt=False, use_variance_scale=self.cfg.use_variance_scale, x_sigma_max=x_sigma_max)
        finally:
            self._n_unique = None
        actions = (cu.extract_action_chunk_from_latent_sequence(latent, action_shape=(CHUNK, ACTION_DIM),
                                                                action_indices=idx(FRAME["action"]))
                   .to(torch.float32).cpu().numpy())
        return cu.unnormalize_actions(actions, self.dataset_stats)[:n]

    def infer(self, items):
        if len(items) == 0:
            return {"actions": np.zeros((0, CHUNK, ACTION_DIM), np.float32), "extras": None}
        out = []
        step = self.pad if self.pad > 0 else 1
        for s in range(0, len(items), step):
            out.append(self._infer_batch(items[s: s + step], pad_to=self.pad if self.pad > 0 else None))
        return {"actions": np.concatenate(out, axis=0).astype(np.float32), "extras": None}


if __name__ == "__main__":
    base.main(CosmosRoboCasa)
