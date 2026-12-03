"""VLABench adapter with exact snapshots (https://github.com/OpenMOSS/VLABench; runs in the VLABench environment,
Python 3.10, MuJoCo 3.2.2 with dm_control).

One task of the benchmark's Track 1 (in distribution).  Initial state k is the k-th stored configuration of the
task.  An episode is driven as by the benchmark's evaluator and the openpi client of its authors:

  build      load_env(task, episode_config, random_init=False, eval=False, run_mode="eval"), then env.reset().
             Every episode that starts from an initial state builds its scene anew.  numpy's, Python's and the
             environment's random number generators are seeded from the task and k, so a rebuild repeats.
  action     7 values: target position of the end effector, Euler angles, gripper (from 0.1 on: open).  The position
             is in the frame of the policies' training data, the world frame shifted by (0, -0.4, 0.78).  (The
             authors' pi0.5 client adds the position of the robot's base instead of this constant; it is the same
             vector in all 500 configurations of Track 1.)  Inverse kinematics from the current pose gives the joint
             targets of one environment step.  Actions are executed as given (no clipping).
  success    the time step that the environment returns is its last one.
  observation   cameras 2, 0 and 3 at 480 px, the end-effector position in the shifted frame with Euler angles and
             the open flag, and the instruction of the configuration (`language`; it differs between configurations,
             so the adapter's own `language` is empty).

A snapshot holds MuJoCo's integration state, the plain attributes of the task and of its entities, and the step
counter.  Restoring sets the state, runs mj_forward and sets the state once more: mj_forward overwrites the
warm-start accelerations, and the next step would otherwise start the constraint solver from other values.  A
snapshot is restored into the scene of its own initial state; a worker that holds another scene builds it first.

Images are drawn without multisampling.  With the default 4x multisampling two renders of one state differ by one
gray level in some pixels, and no rollout repeats.

If MuJoCo reports an unstable simulation, the episode ends there as a failure (`ended`), and the scene is built anew
before the worker is used again.

render = "gpu" draws on the given card through EGL (the paper's runs), "cpu" with Mesa's software rasterizer.
"""
from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import os
import random
from copy import copy

import numpy as np

from .base import EnvAdapter

TRACK = "track_1_in_distribution"
FRAME_SHIFT = np.array([0.0, -0.4, 0.78])
CAMERAS = {"image": 2, "second_image": 0, "wrist_image": 3}
RESOLUTION = 480
OFFSCREEN_SAMPLES = 0     # no multisampling: a state always gives the same image
DEFAULT_HORIZON = 200     # steps, where the benchmark's task configuration names no max_episode_length
OPEN_FROM = 0.1           # gripper command from which the fingers open (as in nwyt/benchmarks/vlabench.py)
FINGER_OPEN = 0.04        # m, joint target of an open finger
NO_OBJECT = 9.0           # distance reported when a scene has no free body
PLAIN = (bool, int, float, str, np.bool_, np.integer, np.floating, type(None))
BUILD_SEED = [0]          # seed of the environment that is being built


def prepare(render, device):
    """Called by the worker before anything imports the simulator."""
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(int(device))
    if "VLABENCH_ROOT" not in os.environ:  # the folder of the installed package, which holds configs/ and assets/
        spec = importlib.util.find_spec("VLABench")
        if spec is None or not spec.submodule_search_locations:
            raise RuntimeError("VLABench is not installed in this environment (scripts/setup_vlabench.sh)")
        os.environ["VLABENCH_ROOT"] = list(spec.submodule_search_locations)[0]


def plain_attributes(obj):
    """The attributes of a task or an entity that a step can change: scalars, strings and small numeric arrays."""
    out = {}
    for name, value in vars(obj).items():
        if isinstance(value, PLAIN):
            out[name] = value
        elif isinstance(value, np.ndarray) and value.dtype != object and value.size <= 4096:
            out[name] = value.copy()
    return out


def seed_environments(dm_env):
    """Give every environment that is built a RandomState seeded with BUILD_SEED (dm_control would draw a seed)."""
    cls = dm_env.LM4ManipDMEnv
    if getattr(cls, "_seeded_per_build", False):
        return
    original = cls.__init__

    def init(self, reset_wait_step=10, **kw):
        kw.setdefault("random_state", np.random.RandomState(BUILD_SEED[0]))
        original(self, reset_wait_step=reset_wait_step, **kw)

    cls.__init__ = init
    cls._seeded_per_build = True


class VLABenchAdapter(EnvAdapter):
    action_clip = None  # absolute targets in metres and radians

    def __init__(self, task):
        import mujoco
        import VLABench.robots  # noqa: F401  (registers the robots, as the benchmark's clients do)
        import VLABench.tasks  # noqa: F401  (registers tasks, configuration managers and conditions)
        from VLABench.envs import dm_env
        from VLABench.envs import load_env
        from VLABench.tasks.condition import ContainCondition
        from VLABench.utils.utils import euler_to_quaternion, quaternion_to_euler
        from dm_control.rl.control import PhysicsError
        from VLABench.configs import name2config
        from VLABench.utils.utils import find_key_by_value

        self.mujoco, self.load_env, self.contain_type = mujoco, load_env, ContainCondition
        self.physics_error, self.to_quaternion, self.to_euler = PhysicsError, euler_to_quaternion, quaternion_to_euler
        seed_environments(dm_env)
        self.state_spec = int(mujoco.mjtState.mjSTATE_INTEGRATION)
        self.task = str(task)
        root = os.environ["VLABENCH_ROOT"]
        with open(os.path.join(root, "configs/evaluation/tracks", TRACK + ".json")) as f:
            tracks = json.load(f)
        if self.task not in tracks:
            raise ValueError("unknown VLABench task %r (Track 1 has: %s)" % (task, ", ".join(sorted(tracks))))
        self.configs = tracks[self.task]
        with open(os.path.join(root, "configs/task_config.json")) as f:
            series = json.load(f).get(find_key_by_value(name2config, self.task), None)
        self.horizon = DEFAULT_HORIZON
        if series and series.get("evaluation", {}).get("max_episode_length"):
            self.horizon = int(series["evaluation"]["max_episode_length"])
        self.n_init = len(self.configs)
        placing = "contain" in (self.configs[0]["task"].get("conditions") or {})
        self.priv_names = ["eef_x", "eef_y", "eef_z", "open", "near"] + (["goal:contain"] if placing else [])
        self.env, self.k = None, None
        self._priv = np.zeros(len(self.priv_names), np.float32)
        self._success, self._ended, self.last_control = False, None, None

    # ------------------------------------------------------------------------------------------- episodes
    def _build(self, k):
        if self.env is not None:
            try:
                self.env.close()
            except Exception:
                pass
            self.env = None
            gc.collect()
        seed = int(hashlib.sha256(("vlab|%s|%d" % (self.task, k)).encode()).hexdigest()[:8], 16)
        np.random.seed(seed)
        random.seed(seed)
        BUILD_SEED[0] = seed
        env = self.load_env(self.task, episode_config=self.configs[k], random_init=False, eval=False, run_mode="eval")
        env.reset()
        # the render context is made at the first render and keeps the setting
        if env.physics._contexts is not None:
            raise RuntimeError("a render context exists before the multisampling setting")
        env.physics.model.vis.quality.offsamples = OFFSCREEN_SAMPLES
        self.env, self.k = env, k
        self.prompt = env.task.get_instruction()
        model = env.physics.model
        self.free_bodies = [int(model.jnt_bodyid[j]) for j in range(model.njnt) if int(model.jnt_type[j]) == 0]
        conditions = getattr(env.task, "conditions", None)
        self.contain = [c for c in (conditions.conditions if conditions is not None else [])
                        if isinstance(c, self.contain_type)]

    def _read(self):
        """Privileged state of the current simulator state."""
        env = self.env
        ee = np.asarray(env.robot.get_ee_state(env.physics), np.float64)
        xpos = np.asarray(env.physics.data.xpos)
        near = min((float(np.linalg.norm(ee[:3] - xpos[b])) for b in self.free_bodies), default=NO_OBJECT)
        out = [ee[0], ee[1], ee[2], ee[7], near]
        if "goal:contain" in self.priv_names:
            out.append(float(all(c.is_met(env.physics) for c in self.contain)) if self.contain else 0.0)
        self._priv = np.asarray(out, np.float32)

    def reset(self, init_id, seed):
        """Build the scene of configuration `init_id`.  The simulator's seed follows from the task and the
        configuration; `seed` is not used."""
        if not 0 <= int(init_id) < self.n_init:
            raise IndexError("initial state %d does not exist" % int(init_id))
        self._build(int(init_id))
        self._success, self._ended, self.last_control = False, None, None
        self._read()

    def sample_init(self, seed):
        raise NotImplementedError("VLABench tasks are run from their stored configurations (--fresh 0)")

    def reset_to(self, init_state, seed):
        raise NotImplementedError("VLABench tasks are run from their stored configurations (--fresh 0)")

    def step(self, action):
        env = self.env
        a = np.asarray(action, np.float32)
        fingers = np.ones(2) * FINGER_OPEN if a[6] >= OPEN_FROM else np.zeros(2)
        position = a[:3].astype(np.float64) + FRAME_SHIFT
        quaternion = self.to_quaternion(*[float(x) for x in a[3:6]])
        _, joints = env.robot.get_qpos_from_ee_pos(physics=env.physics, pos=position, quat=quaternion)
        self.last_control = np.concatenate([np.asarray(joints, np.float64).reshape(-1), fingers])
        try:
            time_step = env.step(self.last_control)
        except self.physics_error as error:
            # MuJoCo found non-finite or huge accelerations and reset its data: the episode cannot go on
            self.k, self._success, self._ended = None, False, str(error)[:300]
            return
        self._read()
        self._success = bool(time_step.last())

    def success(self):
        return self._success

    def ended(self):
        return self._ended

    # ------------------------------------------------------------------------------------------ exact state
    def snapshot(self):
        if self._ended:
            return None
        mj = self.mujoco
        model, data = self.env.physics.model.ptr, self.env.physics.data.ptr
        state = np.empty(mj.mj_stateSize(model, self.state_spec), np.float64)
        mj.mj_getState(model, data, state, self.state_spec)
        py = {"task": plain_attributes(self.env.task)}
        for name, entity in self.env.task.entities.items():
            py["e:" + name] = plain_attributes(entity)
        return {"k": self.k, "mj": state, "py": py, "timestep": int(self.env.timestep)}

    def restore(self, snap):
        mj = self.mujoco
        k = int(snap["k"])
        if self.env is None or self.k != k:
            self._build(k)
        model, data = self.env.physics.model.ptr, self.env.physics.data.ptr
        if snap["mj"].shape[0] != mj.mj_stateSize(model, self.state_spec):
            raise RuntimeError("snapshot of %d values, the model's state has %d" % (
                snap["mj"].shape[0], mj.mj_stateSize(model, self.state_spec)))
        mj.mj_setState(model, data, snap["mj"], self.state_spec)
        mj.mj_forward(model, data)
        mj.mj_setState(model, data, snap["mj"], self.state_spec)
        for name, value in snap["py"]["task"].items():
            setattr(self.env.task, name, copy(value))
        for name, entity in self.env.task.entities.items():
            for attr, value in snap["py"].get("e:" + name, {}).items():
                setattr(entity, attr, copy(value))
        self.env.timestep = snap["timestep"]
        self.env._reset_next_step = False
        self._success, self._ended, self.last_control = False, None, None
        self._read()

    # ---------------------------------------------------------------------------------- what the measures read
    def privileged(self):
        return self._priv

    def hand_position(self):
        return self._priv[:3]

    def nearest(self):
        """Distance from the hand to the origin of the nearest free body (the objects of the scene)."""
        return float(self._priv[4])

    # -------------------------------------------------------------------------------------- what the policy sees
    def frame(self, drawable=True):
        if not drawable or self._success or self._ended:
            return None
        env = self.env
        item = {key: env.physics.render(camera_id=camera, height=RESOLUTION, width=RESOLUTION)
                for key, camera in CAMERAS.items()}
        ee = np.asarray(env.robot.get_ee_state(env.physics))
        position, quaternion, grip = ee[:3].copy(), ee[3:7], ee[-1]
        position -= FRAME_SHIFT
        item["state"] = np.concatenate([position, self.to_euler(quaternion), np.array(grip).reshape(-1)])
        item["language"] = self.prompt
        return item

    def observe(self, frames):
        return [f if f is not None else {} for f in frames]

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None


def build(suite, task_id, render="gpu", device=0):
    if suite != "vlabench":
        raise ValueError("unknown VLABench suite %r" % (suite,))
    return VLABenchAdapter(task_id)
