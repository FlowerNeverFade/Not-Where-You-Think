"""OpenVLA-OFT on LIBERO (runs in the openvla-oft environment; https://github.com/moojink/openvla-oft).

Pre- and post-processing follow the official LIBERO evaluation (experiments/robot/libero/run_libero_eval.py): the
rotated 256 px renders pass through the official JPEG/Lanczos resize, the 224 px center crop and the processor; the
8-D state is normalized with the checkpoint's statistics; actions are un-normalized (q99) and the gripper command is
binarized and inverted.  The official evaluation executes all 8 actions of a chunk.

The forward pass is the model's own predict_action, written out for a batch.  Every call runs a batch of exactly
`--pad` items (a short batch is padded by repeating its last item), so an item's actions do not depend on how many
other items are in the call.  The L1 head draws no noise: the seed is not used.

options:  --checkpoint DIR     the official checkpoint of the suite (e.g. openvla-7b-oft-finetuned-libero-10)
          --overlay DIR        load from a private view of the checkpoint built in DIR (weights linked, small files
                               copied).  The loader rewrites config and modeling files in the folder it loads, so use
                               this when the checkpoint folder is shared or read-only.
          --lora-checkpoint DIR --base-checkpoint DIR --unnorm-key KEY
                               a LoRA fine-tune of the OpenVLA base model instead of an official checkpoint
          --repo DIR           openvla-oft checkout, if it is not installed in this environment
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import base

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
# The official evaluation module imports robosuite, which would open an EGL display on every GPU of the machine.
# This process never renders: with "glx" nothing is opened.
os.environ["MUJOCO_GL"] = "glx"

WEIGHT_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth"}
SKIP_PREFIXES = ("config.json.back", "data_iterator", "training_state")
EOS_PAD_TOKEN = 29871  # the empty token that OpenVLA's prompt ends with


def overlay(source, target):
    """A private view of a checkpoint folder: weights and subfolders linked, small files copied."""
    source, target = Path(source).resolve(), Path(target)
    if (target / ".complete").is_file():
        return target
    target.mkdir(parents=True, exist_ok=True)
    for item in sorted(source.iterdir()):
        if item.name.startswith(SKIP_PREFIXES):
            continue
        dest = target / item.name
        if dest.exists() or dest.is_symlink():
            continue
        if item.is_dir() or item.suffix in WEIGHT_SUFFIXES or item.stat().st_size > 64 * 1024 * 1024:
            dest.symlink_to(item)
        else:
            shutil.copy2(str(item), str(dest))
    (target / ".complete").write_text(str(source))
    return target


class _Lock:
    """One loader at a time per checkpoint folder (the loader rewrites files in it)."""

    def __init__(self, folder):
        self.path = os.path.join(str(folder), ".load.lock")

    def __enter__(self):
        import fcntl
        try:
            self.f = open(self.path, "w")
        except OSError:  # a read-only folder cannot be rewritten by the loader either
            self.f = None
            return
        fcntl.flock(self.f, fcntl.LOCK_EX)

    def __exit__(self, *exc):
        if self.f is not None:
            self.f.close()


class OFT(base.Policy):
    def __init__(self, argv):
        ap = argparse.ArgumentParser()
        ap.add_argument("--suite", required=True)
        ap.add_argument("--checkpoint", default="")
        ap.add_argument("--overlay", default="")
        ap.add_argument("--lora-checkpoint", default="")
        ap.add_argument("--base-checkpoint", default="")
        ap.add_argument("--unnorm-key", default="")
        ap.add_argument("--repo", default="")
        ap.add_argument("--exec-steps", type=int, default=8)
        ap.add_argument("--pad", type=int, default=8)
        ap.add_argument("--threads", type=int, default=16)
        args = ap.parse_args(argv)

        if args.repo and args.repo not in sys.path:
            sys.path.insert(0, args.repo)
        from ..envs.libero import ensure_config
        ensure_config()  # the official evaluation module imports LIBERO, which asks on stdin without its config file
        import tensorflow as tf
        import torch
        # TensorFlow only runs the official JPEG/Lanczos resize, which gives the same result on the CPU
        tf.config.set_visible_devices([], "GPU")
        from experiments.robot.libero.run_libero_eval import GenerateConfig, initialize_model, process_action
        from experiments.robot.openvla_utils import normalize_proprio, prepare_images_for_vla, resize_image_for_policy
        from prismatic.vla.constants import ACTION_DIM, IGNORE_INDEX, NUM_ACTIONS_CHUNK

        self.torch, self.suite = torch, args.suite
        self.exec_steps, self.pad = int(args.exec_steps), int(args.pad)
        settings = dict(task_suite_name=args.suite, use_l1_regression=True, use_diffusion=False, use_film=False,
                        num_images_in_input=2, use_proprio=True, center_crop=True, num_open_loop_steps=8)
        if args.lora_checkpoint:
            import json
            from experiments.robot.openvla_utils import get_action_head, get_processor, get_proprio_projector, get_vla
            from peft import PeftModel
            if not (args.overlay and args.base_checkpoint and args.unnorm_key):
                raise ValueError("--lora-checkpoint needs --base-checkpoint, --unnorm-key and --overlay")
            base_dir = overlay(args.base_checkpoint, os.path.join(args.overlay, "base"))
            lora_dir = overlay(args.lora_checkpoint, os.path.join(args.overlay, Path(args.lora_checkpoint).name))
            self.cfg = GenerateConfig(pretrained_checkpoint=str(base_dir), **settings)
            with _Lock(base_dir):
                vla = get_vla(self.cfg)
                self.processor = get_processor(self.cfg)
            vla = PeftModel.from_pretrained(vla, str(lora_dir / "lora_adapter")).merge_and_unload()
            vla.eval()
            vla.norm_stats = json.loads((lora_dir / "dataset_statistics.json").read_text())
            self.cfg.unnorm_key = args.unnorm_key
            if self.cfg.unnorm_key not in vla.norm_stats:
                raise KeyError("--unnorm-key %s is not in the fine-tune's dataset statistics" % args.unnorm_key)
            self.cfg.pretrained_checkpoint = str(lora_dir)
            self.action_head = get_action_head(self.cfg, vla.llm_dim)
            self.proprio_projector = get_proprio_projector(self.cfg, vla.llm_dim, 8)
            self.vla = vla
            self.name = "openvla_oft_%s_%s" % (args.suite, Path(args.lora_checkpoint).name)
        else:
            if not args.checkpoint:
                raise ValueError("--checkpoint is required")
            folder = overlay(args.checkpoint, args.overlay) if args.overlay else Path(args.checkpoint)
            self.cfg = GenerateConfig(pretrained_checkpoint=str(folder), **settings)
            with _Lock(folder):
                self.vla, self.action_head, self.proprio_projector, _, self.processor = initialize_model(self.cfg)
            self.name = "openvla_oft_" + args.suite
        self.unnorm_key = self.cfg.unnorm_key
        self.proprio_stats = self.vla.norm_stats[self.unnorm_key]["proprio"]
        self._normalize_proprio = normalize_proprio
        self._prepare = prepare_images_for_vla
        self._resize = resize_image_for_policy
        self._process_action = process_action
        self.A, self.T, self.IGN = ACTION_DIM, NUM_ACTIONS_CHUNK, IGNORE_INDEX
        self.device = next(self.vla.parameters()).device
        self.pool = ThreadPoolExecutor(max_workers=args.threads)
        self._prompt_ids = {}

    def info(self):
        return {"name": self.name, "chunk": int(self.T), "exec_steps": self.exec_steps, "n_history": 0,
                "history_stride": 0, "stochastic": False,
                "notes": "official LIBERO preprocessing; L1 head (no noise); fixed batch %d" % self.pad}

    # ---- preprocessing (CPU, per item)
    def _official_256(self, image):
        return np.ascontiguousarray(np.asarray(self._resize(np.asarray(image, dtype=np.uint8), 256), dtype=np.uint8))

    def _pixel_values(self, agent, wrist, prompt):
        pil = self._prepare([self._official_256(agent), self._official_256(wrist)], self.cfg)
        return self.torch.cat([self.processor(prompt, im)["pixel_values"] for im in pil], dim=1)  # [1, 12, 224, 224]

    def _prompt(self, language):
        if language not in self._prompt_ids:
            from PIL import Image
            prompt = f"In: What action should the robot take to {language.lower()}?\nOut:"
            ids = self.processor(prompt, Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8)))["input_ids"]
            if not bool((ids[:, -1] == EOS_PAD_TOKEN).all()):
                ids = self.torch.cat([ids, self.torch.tensor([[EOS_PAD_TOKEN]], dtype=ids.dtype)], dim=1)
            self._prompt_ids[language] = (prompt, ids)
        return self._prompt_ids[language]

    def _preprocess(self, items, language):
        prompt, _ = self._prompt(language)
        futs = [self.pool.submit(self._pixel_values, it["agent"], it["wrist"], prompt) for it in items]
        pv = self.torch.cat([f.result() for f in futs], dim=0)
        prop = np.stack([self._normalize_proprio(np.asarray(it["state8"], dtype=np.float32).copy(),
                                                 self.proprio_stats) for it in items])
        return pv, prop

    # ---- batched forward (the steps of the model's predict_action with an L1 head)
    def _forward(self, pv, prop, language):
        torch, vla = self.torch, self.vla
        B = pv.shape[0]
        n = max(B, self.pad)
        if n > B:
            pv = torch.cat([pv, pv[-1:].expand(n - B, *pv.shape[1:])], dim=0)
            prop = np.concatenate([prop, np.repeat(prop[-1:], n - B, axis=0)], axis=0)
        _, ids = self._prompt(language)
        with torch.inference_mode():
            input_ids = ids.to(self.device).repeat(n, 1)
            attention_mask = torch.ones_like(input_ids)
            labels = torch.full_like(input_ids, self.IGN)
            n_prompt = input_ids.shape[-1] - 1
            input_ids, attention_mask = vla._prepare_input_for_action_prediction(input_ids, attention_mask)
            labels = vla._prepare_labels_for_action_prediction(labels, input_ids)
            emb = vla.get_input_embeddings()(input_ids)
            action_mask = vla._process_action_masks(labels)
            patches = vla._process_vision_features(pv.to(self.device, dtype=torch.bfloat16), None, False)
            proprio = torch.Tensor(prop).to(patches.device, dtype=patches.dtype)
            patches = vla._process_proprio_features(patches, proprio, self.proprio_projector)
            n_patches = vla.vision_backbone.get_num_patches() * vla.vision_backbone.get_num_images_in_input() + 1
            emb = emb * ~action_mask.unsqueeze(-1)
            mm_emb, mm_mask = vla._build_multimodal_attention(emb, patches, attention_mask)
            out = vla.language_model(input_ids=None, attention_mask=mm_mask, position_ids=None,
                                     past_key_values=None, inputs_embeds=mm_emb, labels=None, use_cache=None,
                                     output_attentions=False, output_hidden_states=True, return_dict=True)
            start = n_patches + n_prompt
            hidden = out.hidden_states[-1][:, start: start + self.A * self.T, :]
            normalized = self.action_head.predict_action(hidden).reshape(n, self.T, self.A).float().cpu().numpy()
        actions = vla._unnormalize_actions(normalized[:B], self.unnorm_key)
        return np.stack([np.asarray([self._process_action(np.asarray(a, dtype=np.float32).copy(), "openvla")
                                     for a in chunk], dtype=np.float32) for chunk in actions])

    def infer(self, items):
        out = []
        for s in range(0, len(items), self.pad):
            part = items[s: s + self.pad]
            language = str(part[0]["language"])
            pv, prop = self._preprocess(part, language)
            out.append(self._forward(pv, prop, language))
        return {"actions": np.concatenate(out).astype(np.float32), "extras": None}


if __name__ == "__main__":
    base.main(OFT)
