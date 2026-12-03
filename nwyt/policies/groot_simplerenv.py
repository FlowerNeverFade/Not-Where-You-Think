"""GR00T N1.7 on the SimplerEnv WidowX tasks (runs in the Isaac-GR00T environment;
https://github.com/NVIDIA/Isaac-GR00T, checkpoint nvidia/GR00T-N1.7-SimplerEnv-Bridge).

The model is loaded as by the official server (gr00t/eval/run_gr00t_server.py with the embodiment tag
SIMPLER_ENV_WIDOWX and the simulation policy wrapper), and it receives what the official SimplerEnv wrapper
(gr00t/eval/sim/SimplerEnv/simpler_env.py) builds: the 256 px image, the state split into x, y, z, roll, pitch,
yaw, pad and gripper, and the task's instruction.  The policy predicts 8 actions and the evaluation executes 4.

The returned chunk holds the changes of position and orientation and the gripper output in [0, 1] as the model
gives it; the simulator adapter (nwyt/envs/simplerenv.py) turns it into the gripper command, as the wrapper does.

Loading, batching and seeding are those of nwyt/policies/groot.py, which this worker subclasses: a batch of exactly
`--pad` items per call, and the flow-matching start noise of an item drawn from a CUDA generator seeded with the
item's seed.  Options as there (--checkpoint, --backbone with --overlay, --repo).
"""
from __future__ import annotations

import numpy as np

from . import base
from .groot import KEYS, Groot

STATE_KEYS = ("x", "y", "z", "roll", "pitch", "yaw", "pad", "gripper")


class GrootSimplerEnv(Groot):
    embodiment = "SIMPLER_ENV_WIDOWX"
    exec_steps_official = 4

    def info(self):
        return dict(super().info(), notes="official SimplerEnv wrapper mapping; fixed batch %d, start noise seeded "
                                          "per item" % self.pad)

    @classmethod
    def _batch(cls, items):
        out = {"video.image_0": np.stack([np.asarray(it["image_0"], np.uint8) for it in items])[:, None],
               "annotation.human.action.task_description": [str(it["language"]) for it in items]}
        # float32, as the official vectorized environment delivers the state (the policy checks the type)
        state = np.stack([np.asarray(it["state"], np.float64) for it in items]).astype(np.float32)
        for i, name in enumerate(STATE_KEYS):
            out["state." + name] = state[:, None, i: i + 1]
        return out

    @staticmethod
    def _chunks(action, n):
        return np.concatenate([np.asarray(action["action." + k], dtype=np.float32)[:n] for k in KEYS], axis=-1)


if __name__ == "__main__":
    base.main(GrootSimplerEnv)
