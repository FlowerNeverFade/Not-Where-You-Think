"""GR00T N1.7 on LIBERO (runs in the Isaac-GR00T environment; https://github.com/NVIDIA/Isaac-GR00T).

The observation mapping and the gripper conversion follow the official LIBERO evaluation: the rotated 256 px renders,
the 8-D state split into x, y, z, roll, pitch, yaw and gripper, and the gripper output mapped from [0, 1] to
{-1, +1} and flipped for robosuite.  The policy predicts 16 actions and the evaluation executes 8.

Every call runs a batch of exactly `--pad` items.  The flow-matching start noise is the only random draw of a query;
row i of it is drawn from a CUDA generator seeded with item i's seed, so an item's actions depend only on the item
and its seed.  (A CUDA generator's stream depends on the GPU model: the same seed gives other noise on another card.)

options:  --checkpoint DIR     the LIBERO checkpoint of the suite
          --backbone DIR       local copy of the checkpoint's vision-language backbone (nvidia/Cosmos-Reason2-2B);
                               needs --overlay
          --overlay DIR        load from a private view of the checkpoint built in DIR, whose config points at
                               --backbone (use on machines without access to the Hugging Face hub)
          --repo DIR           Isaac-GR00T checkout, if gr00t is not installed in this environment
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import base

KEYS = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")


def overlay(source, target, backbone):
    """A private view of the checkpoint: weights linked, small files copied, backbone pointed at a local copy."""
    src, dst = Path(source).resolve(), Path(target)
    if (dst / "config.json").is_file():
        return dst
    dst.mkdir(parents=True, exist_ok=True)
    for item in sorted(src.iterdir()):
        dest = dst / item.name
        if item.is_dir() or dest.exists() or dest.is_symlink():  # sub-folders (download cache, training setup)
            continue
        if item.suffix == ".safetensors" or item.stat().st_size > 64 * 1024 * 1024:
            dest.symlink_to(item)
        else:
            shutil.copy2(str(item), str(dest))
    cfg = json.loads((dst / "config.json").read_text())
    cfg["model_name"] = str(backbone)
    (dst / "config.json").write_text(json.dumps(cfg, indent=2))
    proc = json.loads((dst / "processor_config.json").read_text())
    proc["processor_kwargs"]["model_name"] = str(backbone)
    (dst / "processor_config.json").write_text(json.dumps(proc, indent=2))
    return dst


@contextmanager
def per_item_noise(seeds):
    """Make the action head's torch.randn(size=(B, H, D)) draw row i from a generator seeded with seeds[i]."""
    import torch
    orig = torch.randn
    box = {"calls": 0}

    def randn(*args, **kw):
        size = kw.get("size", args[0] if len(args) == 1 else args)
        if "generator" not in kw and len(tuple(size)) == 3 and int(size[0]) == len(seeds):
            dev, dt = kw.get("device"), kw.get("dtype")
            rows = [orig((1,) + tuple(size[1:]), generator=torch.Generator(device=dev).manual_seed(int(s)),
                         dtype=dt, device=dev) for s in seeds]
            box["calls"] += 1
            return torch.cat(rows, 0)
        return orig(*args, **kw)

    torch.randn = randn
    try:
        yield box
    finally:
        torch.randn = orig


class Groot(base.Policy):
    embodiment = "LIBERO_PANDA"  # the checkpoint's embodiment tag (a name of gr00t's EmbodimentTag)
    exec_steps_official = 8      # actions the official evaluation of this embodiment executes per query

    def __init__(self, argv):
        ap = argparse.ArgumentParser()
        ap.add_argument("--suite", required=True)
        ap.add_argument("--checkpoint", required=True)
        ap.add_argument("--backbone", default="")
        ap.add_argument("--overlay", default="")
        ap.add_argument("--repo", default="")
        ap.add_argument("--exec-steps", type=int, default=self.exec_steps_official)
        ap.add_argument("--pad", type=int, default=8)
        args = ap.parse_args(argv)
        if args.repo and args.repo not in sys.path:
            sys.path.insert(0, args.repo)
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.policy.gr00t_policy import Gr00tPolicy, Gr00tSimPolicyWrapper

        folder = args.checkpoint
        if args.backbone:
            if not args.overlay:
                raise ValueError("--backbone needs --overlay")
            folder = overlay(args.checkpoint, args.overlay, args.backbone)
        policy = Gr00tPolicy(embodiment_tag=getattr(EmbodimentTag, self.embodiment), model_path=str(folder),
                             device="cuda", strict=True)
        self.policy = Gr00tSimPolicyWrapper(policy)
        self.H = len(self.policy.get_modality_config()["action"].delta_indices)
        self.exec_steps, self.suite, self.pad = int(args.exec_steps), args.suite, int(args.pad)

    def info(self):
        return {"name": "groot_n17_" + self.suite, "chunk": self.H, "exec_steps": self.exec_steps, "n_history": 0,
                "history_stride": 0, "stochastic": True,
                "notes": "official LIBERO mapping; fixed batch %d, start noise seeded per item" % self.pad}

    @staticmethod
    def _obs(it):
        state = np.asarray(it["state8"], dtype=np.float32).reshape(-1)
        out = {"video.image": np.asarray(it["agent"], dtype=np.uint8)[None, None, ...],
               "video.wrist_image": np.asarray(it["wrist"], dtype=np.uint8)[None, None, ...],
               "annotation.human.action.task_description": [str(it["language"])]}
        for i, name in enumerate(KEYS[:6]):
            out["state." + name] = state[i: i + 1][None, None, :]
        out["state.gripper"] = state[6:8][None, None, :]
        return out

    @classmethod
    def _batch(cls, items):
        obs = [cls._obs(it) for it in items]
        out = {}
        for k in obs[0]:
            out[k] = [o[k][0] for o in obs] if k.startswith("annotation") else np.concatenate([o[k] for o in obs], 0)
        return out

    @staticmethod
    def _chunks(action, n):
        chunk = np.concatenate([np.asarray(action["action." + k], dtype=np.float32)[:n] for k in KEYS], axis=-1)
        chunk[:, :, 6] = -np.sign(2.0 * chunk[:, :, 6] - 1.0)  # [0, 1] -> {-1, +1}, flipped for robosuite
        return chunk

    def infer(self, items):
        out = []
        for s in range(0, len(items), self.pad):
            part = list(items[s: s + self.pad])
            n = len(part)
            part += [part[-1]] * (self.pad - n)
            np.random.seed(0)
            random.seed(0)
            with per_item_noise([int(it["seed"]) & 0x7FFFFFFFFFFF for it in part]) as box:
                action, _ = self.policy.get_action(self._batch(part))
            if box["calls"] != 1:
                raise RuntimeError("expected one noise draw per get_action, saw %d" % box["calls"])
            out.append(self._chunks(action, n))
        return {"actions": np.concatenate(out).astype(np.float32), "extras": None}


if __name__ == "__main__":
    base.main(Groot)
