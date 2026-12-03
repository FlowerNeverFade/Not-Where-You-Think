"""pi0 and pi0.5 on RoboCasa365 (runs in the environment of the benchmark authors' openpi fork,
https://github.com/robocasa-benchmark/openpi).

The checkpoints are the multi-task ones of robocasa/robocasa365_checkpoints (pi0: config
pi0_robocasa_pretrain_human300, pi0.5: config pi05_pretrain_human300; training step 75000).  The worker follows the
fork's evaluation client, examples/robocasa/main.py, and builds on the LIBERO worker (nwyt/policies/openpi.py): the
policy is loaded and queried in the same way, with the flow-matching noise of an item drawn from numpy's generator
seeded with the item's seed and a batch of exactly `--pad` items in every call.  What differs:

  images   Three cameras instead of two.  Each 256 px picture of the simulator adapter (nwyt/envs/robocasa.py) is
           resized with padding to 224 px, as the client does: robot0_agentview_left -> observation/image,
           robot0_eye_in_hand -> observation/wrist_image, robot0_agentview_right -> observation/right_image.
  state    16 values, float32, in the client's order: the end effector relative to the base (position 3,
           quaternion 4), the base (position 3, quaternion 4), the finger joints (2).
  actions  The first 12 values of an action: arm 6, gripper_close, base 3, torso, control_mode.  As the benchmark's
           environment wrapper does, the gripper command becomes -1 below 0.5 and +1 otherwise, and so does the
           base mode.  The client re-plans every 5 steps.
  imports  The fork's configuration module imports robocasa for its training data.  The simulator is not installed
           in the policy's environment, so stand-in modules are registered before the import: they list no
           datasets, and inference then uses the normalization statistics inside the checkpoint, as it does with
           the real module.

options:  --config NAME        pi0_robocasa_pretrain_human300 or pi05_pretrain_human300
          --checkpoint DIR     the checkpoint step folder (params/ and assets/)
          --repo DIR           checkout of the fork, if openpi is not installed in this environment
          --pad N              batch size of every call (default 8)

The tokenizer of the language model is fetched by openpi into $OPENPI_DATA_HOME on first use.
"""
from __future__ import annotations

import enum
import sys
import types

import numpy as np

from . import base
from .openpi import OpenPI

IMAGE_SIZE = 256     # camera size of the benchmark's evaluation
RESIZE = 224         # the client's resize
ACTION_DIM = 12
GRIPPER, BASE_MODE = 6, 11
# the client's order of the state: key of the observation, size
STATE = (("base_to_eef_pos", 3), ("base_to_eef_quat", 4), ("base_pos", 3), ("base_quat", 4), ("gripper_qpos", 2))
CAMERAS = (("primary", "observation/image"), ("wrist", "observation/wrist_image"),
           ("secondary", "observation/right_image"))


def install_robocasa_stand_ins():
    """Register stand-ins for the robocasa modules that the fork imports for training only (module docstring)."""
    if getattr(sys.modules.get("robocasa"), "_stand_in", False):
        return

    class NoDatasets(dict):
        def __missing__(self, key):
            return []

    class NotAvailable:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("robocasa's dataset classes are not available in the policy worker")

    class EmbodimentTag(enum.Enum):
        NEW_EMBODIMENT = "new_embodiment"

    def get_ds_meta(*args, **kwargs):
        return dict(kwargs, path=None)

    modules = {
        "robocasa": {"_stand_in": True},
        "robocasa.macros": {"DATASET_BASE_PATH": None},
        "robocasa.utils": {},
        "robocasa.utils.dataset_registry": {"DATASET_SOUP_REGISTRY": NoDatasets(), "get_ds_meta": get_ds_meta},
        "robocasa.utils.groot_utils": {},
        "robocasa.utils.groot_utils.groot_dataset": {
            "LeRobotSingleDataset": NotAvailable, "LeRobotMixtureDataset": NotAvailable,
            "ModalityConfig": NotAvailable, "LE_ROBOT_MODALITY_FILENAME": "meta/modality.json",
            "LE_ROBOT_EPISODE_FILENAME": "meta/episodes.jsonl"},
        "robocasa.utils.groot_utils.embodiment_tags": {"EmbodimentTag": EmbodimentTag},
    }
    for name, attrs in modules.items():
        module = types.ModuleType(name)
        module.__path__ = []
        module.__dict__.update(attrs)
        sys.modules[name] = module
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(sys.modules[parent], child, module)


class OpenPIRoboCasa(OpenPI):
    def __init__(self, argv):
        install_robocasa_stand_ins()
        super().__init__(argv)
        if self.D < ACTION_DIM:
            raise ValueError("the model's actions have %d values, the benchmark needs %d" % (self.D, ACTION_DIM))
        if not 1 <= self.exec_steps <= self.H:
            raise ValueError("--exec-steps must be between 1 and %d" % self.H)

    def info(self):
        info = super().info()
        info.update({"action_dim": ACTION_DIM,
                     "notes": "official RoboCasa365 client preprocessing; flow noise seeded per item; fixed batch %d"
                              % self.pad})
        return info

    def _payload(self, it):
        """The dict that the evaluation client sends to the policy server."""
        tools = self.image_tools
        out = {}
        for src, dst in CAMERAS:
            img = it[src]
            if not isinstance(img, np.ndarray) or img.dtype != np.uint8 or img.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
                raise ValueError("%s must be a uint8 [%d, %d, 3] picture, got %s %s" % (
                    src, IMAGE_SIZE, IMAGE_SIZE, getattr(img, "dtype", type(img)), getattr(img, "shape", None)))
            out[dst] = tools.convert_to_uint8(tools.resize_with_pad(np.ascontiguousarray(img), RESIZE, RESIZE))
        parts = []
        for key, size in STATE:
            v = np.asarray(it[key]).reshape(-1)
            if v.shape != (size,) or not np.all(np.isfinite(v)):
                raise ValueError("%s must hold %d finite values, got %s" % (key, size, v))
            parts.append(v.astype(np.float32))
        out["observation/state"] = np.concatenate(parts, axis=0)
        if not isinstance(it["language"], str) or not it["language"]:
            raise ValueError("language must be a non-empty string")
        out["prompt"] = it["language"]
        return out

    def _actions(self, chunk):
        a = np.asarray(chunk, dtype=np.float64)
        if a.shape != (self.H, ACTION_DIM):
            raise RuntimeError("the policy's output transform gave actions of shape %s" % (a.shape,))
        out = a.copy()
        out[:, GRIPPER] = np.where(a[:, GRIPPER] < 0.5, -1.0, 1.0)
        out[:, BASE_MODE] = np.where(a[:, BASE_MODE] < 0.5, -1.0, 1.0)
        return out.astype(np.float32)


if __name__ == "__main__":
    base.main(OpenPIRoboCasa)
