"""GR00T N1.6 on RoboCasa and RoboCasa365 (runs in a GR00T N1.6 environment; https://github.com/NVIDIA/Isaac-GR00T).

Two checkpoints, each with the code and the calling convention of its own evaluation:

  suite robocasa      The released base model nvidia/GR00T-N1.6-3B, used without fine-tuning: this robot is one of
                      its pretraining embodiments (ROBOCASA_PANDA_OMRON).  Code: Isaac-GR00T, tag n1.6.1-release.
                      The worker calls Gr00tPolicy.get_action as the official policy server does.
  suite robocasa365   The multi-task checkpoint of the benchmark's authors
                      (Abhi03/grootn16_robocasa365_multitask_learning, checkpoint-120000) with their fork of the
                      code (Abhiram824/grootn16).  Embodiment new_embodiment, called through Gr00tSimPolicyWrapper
                      as the fork's scripts/run_eval.py does.

It differs from the LIBERO worker (nwyt/policies/groot.py, GR00T N1.7) in the observation, in the actions, which
include the mobile base, and in the grouping of a batch by prompt length.

  images   Three 256 px pictures per observation: the cameras robot0_agentview_left, robot0_agentview_right and
           robot0_eye_in_hand, upright, as the simulator adapter sends them (nwyt/envs/robocasa.py; for the suite
           robocasa with images = "groot16": drawn at 512 px and resized as the GR00T evaluation does).  The
           checkpoint's processor does the rest.
  state    float32: the end effector relative to the base (position 3, quaternion 4; x, y, z, w), the finger joints
           (2), and the base (position 3, quaternion 4), normalized by the processor with the checkpoint's
           statistics.
  language The instruction of the initial state; the processor lowercases it and strips punctuation.
  actions  A chunk of 16 steps, un-normalized by the processor: end-effector position (3) and rotation (3),
           gripper_close, base_motion (base 3, torso 1) and control_mode.  As the evaluations' environment wrapper
           does, the gripper command becomes -1 below 0.5 and +1 otherwise, and so does the base mode.  A returned
           action has 12 values in the order of the simulator's controller: arm 6, gripper, base 3, torso, base
           mode.  The evaluations execute 8 steps of a chunk.
  seeds    The only random draw of a query is the start noise of the flow-matching head; row i of it is drawn from a
           generator seeded with item i's seed, so an item's actions depend only on the item and its seed.  (The
           stream of a CUDA generator depends on the GPU model.)
  batching --pad N (default 8): the items of a call are grouped by the token length of their prompt, so that no
           padding enters a forward pass; each group is cut into batches of exactly N items, a short batch being
           filled with copies of its last item.  An item's actions then do not depend on the other items of the
           call.  --pad 0: one item per forward pass.

options:  --checkpoint DIR     the downloaded checkpoint folder (config.json, processor_config.json, weights)
          --repo DIR           checkout of the code, if gr00t is not installed in this environment
          --pad N              see batching
          --device NAME        default cuda:0
          --cpu-threads N      torch CPU threads (default 4)
"""
from __future__ import annotations

import argparse
import os
import random
import re
import sys
from pathlib import Path

import numpy as np

from . import base
from .groot import per_item_noise

IMAGE_SIZE = 256
ACTION_DIM = 12
SEED_MASK = 0x7FFFFFFFFFFFFFFF
# model key of each state field -> (key of the observation, size)
STATE = {"end_effector_position_relative": ("base_to_eef_pos", 3),
         "end_effector_rotation_relative": ("base_to_eef_quat", 4),
         "gripper_qpos": ("gripper_qpos", 2),
         "base_position": ("base_pos", 3),
         "base_rotation": ("base_quat", 4)}
ACTION = {"end_effector_position": 3, "end_effector_rotation": 3, "gripper_close": 1, "base_motion": 4,
          "control_mode": 1}
# per suite: embodiment tag, video key of the model -> picture of the observation, language key, and whether the
# policy is called through the simulation wrapper (flat observation keys) or directly (nested ones)
VARIANTS = {
    "robocasa": dict(
        tag="robocasa_panda_omron", wrapper=False, language="annotation.human.action.task_description",
        video={"res256_image_side_0": "primary", "res256_image_side_1": "secondary",
               "res256_image_wrist_0": "wrist"}, env_options={"images": "groot16"}),
    "robocasa365": dict(
        tag="new_embodiment", wrapper=True, language="annotation.human.task_description",
        video={"robot0_eye_in_hand": "wrist", "robot0_agentview_left": "primary",
               "robot0_agentview_right": "secondary"}, env_options=None),
}


class Groot16RoboCasa(base.Policy):
    def __init__(self, argv):
        ap = argparse.ArgumentParser()
        ap.add_argument("--suite", required=True, choices=sorted(VARIANTS))
        ap.add_argument("--checkpoint", required=True)
        ap.add_argument("--repo", default="")
        ap.add_argument("--device", default="cuda:0")
        ap.add_argument("--exec-steps", type=int, default=8)
        ap.add_argument("--pad", type=int, default=8)
        ap.add_argument("--cpu-threads", type=int, default=4)
        args = ap.parse_args(argv)
        # the checkpoint is local and the files of its vision-language processor come with the code
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if args.repo and args.repo not in sys.path:
            sys.path.append(args.repo)
        import torch

        torch.set_num_threads(max(1, args.cpu_threads))
        try:
            import cv2
            cv2.setNumThreads(max(1, min(args.cpu_threads, 4)))
        except Exception:
            pass
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.policy.gr00t_policy import Gr00tPolicy, Gr00tSimPolicyWrapper

        folder = Path(args.checkpoint)
        if not (folder / "config.json").is_file() or not (folder / "processor_config.json").is_file():
            raise FileNotFoundError("%s is not a GR00T checkpoint folder (config.json, processor_config.json)" % folder)
        self.suite, self.variant = args.suite, VARIANTS[args.suite]
        tag = EmbodimentTag(self.variant["tag"])
        if self.variant["wrapper"]:
            self.core = Gr00tPolicy(embodiment_tag=tag, model_path=str(folder), device=args.device)
            self.policy = Gr00tSimPolicyWrapper(self.core, strict=False)
        else:
            self.core = Gr00tPolicy(embodiment_tag=tag, model_path=str(folder), device=args.device, strict=True)
            self.policy = self.core
        self.pad = max(0, int(args.pad))
        self._check_checkpoint()
        self.exec_steps = int(args.exec_steps)
        if not 1 <= self.exec_steps <= self.H:
            raise ValueError("--exec-steps must be between 1 and %d" % self.H)
        processor = self.core.processor
        self._tokenizer = processor.processor.tokenizer
        self._formalize = bool(processor.formalize_language)
        self._lengths = {}

    def _check_checkpoint(self):
        """The observation and action layout that this worker builds, against the checkpoint's own description."""
        tag, mc = self.variant["tag"], self.core.modality_configs
        norm = self.core.processor.state_action_processor.norm_params[tag]
        want = {"video": list(self.variant["video"]), "state": list(STATE), "action": list(ACTION),
                "language": [self.variant["language"]]}
        for kind, keys in want.items():
            if list(mc[kind].modality_keys) != keys:
                raise ValueError("the checkpoint's %s keys are %s, not %s" % (kind, mc[kind].modality_keys, keys))
        for kind, sizes in (("state", {k: d for k, (_, d) in STATE.items()}), ("action", ACTION)):
            for key, size in sizes.items():
                if int(norm[kind][key]["dim"]) != size:
                    raise ValueError("%s %s has %s values, not %d" % (kind, key, norm[kind][key]["dim"], size))
        if list(mc["video"].delta_indices) != [0] or list(mc["state"].delta_indices) != [0]:
            raise ValueError("the checkpoint reads more than one frame")
        self.H = len(mc["action"].delta_indices)

    def info(self):
        mode = ("fixed batch %d, grouped by prompt length" % self.pad) if self.pad else "one item per forward pass"
        info = {"name": "groot_n16_" + self.suite, "chunk": self.H, "exec_steps": self.exec_steps,
                "action_dim": ACTION_DIM, "n_history": 0, "history_stride": 0, "stochastic": True,
                "notes": "official %s evaluation mapping; start noise seeded per item; %s" % (self.suite, mode)}
        if self.variant["env_options"]:
            info["env_options"] = dict(self.variant["env_options"])
        return info

    def _prompt_length(self, language):
        """Token length of the prompt that the processor builds for this instruction."""
        n = self._lengths.get(language)
        if n is None:
            text = language.lower() if self._formalize else language
            if self._formalize:
                text = re.sub(r"[^\w\s]", "", text)
            frames = np.zeros((len(self.variant["video"]), 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
            prompt = self.core.processor._apply_vlm_processing(frames, text)["vlm_content"]["text"]
            n = len(self._tokenizer(prompt)["input_ids"])
            self._lengths[language] = n
        return n

    @staticmethod
    def _check_item(it, i):
        for key in ("primary", "secondary", "wrist"):
            a = it[key]
            if not isinstance(a, np.ndarray) or a.dtype != np.uint8 or a.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
                raise ValueError("item %d: %s must be a uint8 [256, 256, 3] picture, got %s %s" % (
                    i, key, getattr(a, "dtype", type(a)), getattr(a, "shape", None)))
        for key, size in STATE.values():
            v = np.asarray(it[key], dtype=np.float32).reshape(-1)
            if v.shape != (size,) or not np.all(np.isfinite(v)):
                raise ValueError("item %d: %s must hold %d finite values, got %s" % (i, key, size, v))
        if not isinstance(it["language"], str) or not it["language"]:
            raise ValueError("item %d: language must be a non-empty string" % i)

    def _observation(self, items):
        video = {k: np.stack([np.ascontiguousarray(it[src], dtype=np.uint8) for it in items])[:, None]
                 for k, src in self.variant["video"].items()}
        state = {k: np.stack([np.asarray(it[src], dtype=np.float32).reshape(size) for it in items])[:, None, :]
                 for k, (src, size) in STATE.items()}
        if self.variant["wrapper"]:   # the layout of the evaluation's vector environment
            obs = {"video." + k: v for k, v in video.items()}
            obs.update({"state." + k: v for k, v in state.items()})
            obs[self.variant["language"]] = tuple(str(it["language"]) for it in items)
            return obs
        return {"video": video, "state": state,
                "language": {self.variant["language"]: [[str(it["language"])] for it in items]}}

    def _forward(self, items):
        """One forward pass on exactly these items -> float32 actions [n, chunk, 12]."""
        np.random.seed(0)
        random.seed(0)
        with per_item_noise([int(it["seed"]) & SEED_MASK for it in items]) as box:
            action, _ = self.policy.get_action(self._observation(items))
        if box["calls"] != 1:
            raise RuntimeError("expected one noise draw per forward pass, saw %d" % box["calls"])
        prefix = "action." if self.variant["wrapper"] else ""
        part = {k: np.asarray(action[prefix + k], dtype=np.float32) for k in ACTION}
        out = np.concatenate([part["end_effector_position"], part["end_effector_rotation"],
                              np.where(part["gripper_close"] < 0.5, -1.0, 1.0).astype(np.float32),
                              part["base_motion"],
                              np.where(part["control_mode"] < 0.5, -1.0, 1.0).astype(np.float32)], axis=-1)
        if out.shape != (len(items), self.H, ACTION_DIM):
            raise RuntimeError("unexpected action shape %s" % (out.shape,))
        return out

    def infer(self, items):
        items = list(items)
        for i, it in enumerate(items):
            self._check_item(it, i)
        out = np.zeros((len(items), self.H, ACTION_DIM), dtype=np.float32)
        groups = {}
        for i, it in enumerate(items):
            groups.setdefault(self._prompt_length(it["language"]), []).append(i)
        step = self.pad if self.pad else 1
        for members in groups.values():
            for s in range(0, len(members), step):
                sub = members[s: s + step]
                part = [items[i] for i in sub]
                if self.pad:
                    part = part + [part[-1]] * (self.pad - len(part))
                out[sub] = self._forward(part)[: len(sub)]
        return {"actions": out, "extras": None}


if __name__ == "__main__":
    base.main(Groot16RoboCasa)
