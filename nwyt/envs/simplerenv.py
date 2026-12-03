"""SimplerEnv adapter for the WidowX tasks (the SimplerEnv fork that the GR00T evaluation uses,
https://github.com/squarefk/SimplerEnv, on SAPIEN 2; runs in the SimplerEnv environment, Python 3.10).

Initial state k is the seed k: reset(seed=k) selects one of the task's object layouts.  An episode is driven as by
the SimplerEnv wrapper of the GR00T evaluation (gr00t/eval/sim/SimplerEnv/simpler_env.py, WidowXBridgeEnv):

  build        simpler_env.make(task): images and depth as observations, 5 Hz control
  action       7 values: changes of the end-effector position and orientation, and the gripper command in [0, 1],
               which is executed as 2 * (command > 0.5) - 1.  Actions are executed as given (no clipping).
  success      the simulator's `success` flag of the last step; an episode counts as solved at the first such step
  observation  the third-person camera resized to 256 px (`image_0`), the end-effector position with roll, pitch
               and yaw in the frame of the policy's training data, a zero and the gripper opening (`state`), and
               the instruction that the simulator gives for the episode (`language`; the adapter's own `language`
               is empty)

Exact state: the simulator's own get_state does not hold the contact caches of its physics engine, so a restored
state would not continue exactly.  A snapshot is therefore the seed and the actions executed so far, and restoring
rebuilds the scene (reset with the same seed and `reconfigure`) and executes these actions again.  Restoring the
state before step t costs t simulator steps.

The simulator draws with Vulkan on a GPU and has no software renderer here: `render` must be "gpu".
"""
from __future__ import annotations

import os

import numpy as np

from ..benchmarks import simplerenv as rules
from .base import EnvAdapter

DEFAULT_ROTATION = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])  # orientation offset of the training data
IMAGE_SIZE = (256, 256)


def prepare(render, device):
    """Called by the worker before anything imports the simulator.  The simulator draws on the card that
    CUDA_VISIBLE_DEVICES names: the [sim.simplerenv] entry of configs/machine.toml needs cuda = true (the worker is
    then started with the card of --gpu), egl = false and render = "gpu"."""
    if render != "gpu" or not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("SimplerEnv draws with Vulkan on a GPU: its entry in configs/machine.toml needs "
                           "render = \"gpu\", cuda = true and egl = false")


class SimplerEnvAdapter(EnvAdapter):
    action_clip = None  # changes of the target in metres and radians
    horizon = rules.HORIZON
    n_init = rules.N_INIT
    priv_names = ["eef_x", "eef_y", "eef_z", "open", "near", rules.PLACE_GOAL]

    def __init__(self, task):
        import cv2
        import simpler_env
        from transforms3d import euler, quaternions

        if task not in rules.TASKS:
            raise ValueError("unknown SimplerEnv task %r (have: %s)" % (task, ", ".join(rules.TASKS)))
        self.cv2, self.euler, self.quaternions = cv2, euler, quaternions
        self.task = str(task)
        self.env = simpler_env.make(self.task)
        self.env._max_episode_steps = 10000    # the engine ends an episode at its own step limit
        self.k, self.actions, self.obs, self.info, self._success = None, [], None, {}, False

    # ------------------------------------------------------------------------------------------- episodes
    def reset(self, init_id, seed):
        """Rebuild the scene with seed `init_id`.  The seed of the simulator is the initial state; `seed` is not
        used."""
        if not 0 <= int(init_id) < self.n_init:
            raise IndexError("initial state %d does not exist" % int(init_id))
        self.obs, _ = self.env.reset(seed=int(init_id), options={"reconfigure": True})
        self.k, self.actions, self.info, self._success = int(init_id), [], {}, False
        self.prompt = self.env.unwrapped.get_language_instruction()

    def sample_init(self, seed):
        raise NotImplementedError("SimplerEnv tasks are run from seeds 0, 1, ... (--fresh 0)")

    def reset_to(self, init_state, seed):
        raise NotImplementedError("SimplerEnv tasks are run from seeds 0, 1, ... (--fresh 0)")

    def _execute(self, executed):
        self.obs, _, _, _, self.info = self.env.step(executed)
        self.actions.append(executed)
        self._success = bool(self.info.get("success", False))

    def step(self, action):
        raw = np.asarray(action, np.float32)
        self._execute(np.concatenate([raw[:6].astype(np.float64), [2.0 * float(raw[6] > rules.OPEN_ABOVE) - 1.0]]))

    def success(self):
        return self._success

    # ------------------------------------------------------------------------------------------ exact state
    def snapshot(self):
        """The seed and the executed actions (float32 holds them exactly: six float32 commands and -1 or 1)."""
        return {"k": self.k, "acts": np.asarray(self.actions, np.float32).reshape(-1, 7)}

    def restore(self, snap):
        self.reset(int(snap["k"]), 0)
        for executed in np.asarray(snap["acts"], np.float64).reshape(-1, 7):
            self._execute(executed)
            if self._success:
                raise RuntimeError("the replayed actions reach success before the saved step")

    # ---------------------------------------------------------------------------------- what the measures read
    def privileged(self):
        env = self.env.unwrapped
        ee = np.asarray(env.agent.ee_pose.p, np.float64)
        near = min(float(np.linalg.norm(ee - np.asarray(obj.pose.p)))
                   for obj in (env.episode_source_obj, env.episode_target_obj))
        opening = float(self.obs["agent"]["eef_pos"][7])
        goal = float(bool(self.info.get("src_on_target", False)))
        return np.asarray([ee[0], ee[1], ee[2], opening, near, goal], np.float32)

    def hand_position(self):
        return np.asarray(self.env.unwrapped.agent.ee_pose.p, np.float32)

    def nearest(self):
        """Distance from the hand to the nearer of the task's two objects."""
        return float(self.privileged()[4])

    # -------------------------------------------------------------------------------------- what the policy sees
    def frame(self, drawable=True):
        if not drawable or self._success:
            return None
        from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
        image = get_image_from_maniskill2_obs_dict(self.env, self.obs)
        pose = self.obs["agent"]["eef_pos"]
        rpy = self.euler.mat2euler(self.quaternions.quat2mat(pose[3:7]) @ DEFAULT_ROTATION.T)
        state = np.asarray([pose[0], pose[1], pose[2], rpy[0], rpy[1], rpy[2], 0.0, pose[7]], np.float64)
        return {"image_0": self.cv2.resize(image, (IMAGE_SIZE[1], IMAGE_SIZE[0])), "state": state,
                "language": self.prompt}

    def observe(self, frames):
        return [f if f is not None else {} for f in frames]

    def close(self):
        self.env.close()


def build(suite, task_id, render="gpu", device=0):
    if suite != "simplerenv":
        raise ValueError("unknown SimplerEnv suite %r" % (suite,))
    return SimplerEnvAdapter(task_id)
