"""LIBERO adapter with exact snapshots (LIBERO on robosuite 1.4.1; runs in the simulator environment).

A snapshot holds the MuJoCo integration state, the controller and gripper state, the fixture placement that LIBERO
draws at every reset, and the state of the random number generator that the simulator reads, so a restored episode
continues exactly as the saved one (paper Sec. S2.1).

render = "gpu": robosuite draws both cameras at every step on the EGL device (the default LIBERO way).
render = "cpu": the cameras are switched off and the images are drawn only when the policy reads them, by Mesa's
software rasterizer (nwyt/envs/ondemand.py).

In four places the simulator is exact here where it was not in the paper's runs.  The option as_in_paper
(`options = { as_in_paper = true }` in the [sim.libero] entry of configs/machine.toml) gives the behaviour of those
runs instead:

  reset      LIBERO appends the scene's joint samplers (a drawer that starts open, a stove that starts off) to a
             list again at every reset.  Each extra sampler draws one more random number, so in the scenes that
             have one (tasks 3, 8 and 9 of LIBERO-Long, task 4 of LIBERO-Spatial) the fixtures are placed at
             positions that depend on how many times the environment has been reset before.  Here the list is
             emptied before a reset: the placement depends on the seed alone.
  restore    The restore ends with mj_forward, which runs the constraint solver from the saved warm start and
             stores its result as the new warm start.  Here the saved warm start is put back afterwards, so that
             the next step starts the solver where the run that saved the snapshot did, and a continuation repeats
             that run bit for bit.  In the paper's runs a continuation could differ from it in the last bits.
  flame      LIBERO updates what it draws of an object's state (the flame of a burner that is on) after every step.
             Here it also does so after a restore; in the paper's runs the first picture after a restore could show
             the flame of the worker's previous episode.
  renderer   robosuite's own render context runs mj_forward once when it is created (at every reset).  With
             render = "cpu" the stand-in for that context does the same here, so that both renderers simulate the
             same states; in the paper's runs it did not, and an episode drawn in software differed from the same
             episode drawn on the GPU by about 1e-11 from its first state on in scenes whose solver had not
             converged at that moment (LIBERO-Object).
"""
from __future__ import annotations

import json
import math
import os
from contextlib import contextmanager

import numpy as np

from .base import EnvAdapter

HORIZON = {"libero_10": 520, "libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_90": 400}
CAMERA_SIZE = 256
SETTLE_STEPS = 10     # no-op steps after an initial state is set, as in the policies' official evaluations
MAX_OBJECTS = 16
DUMMY_ACTION = [0.0] * 6 + [-1.0]
SNAPSHOT_DATA = ("mocap_pos", "mocap_quat", "ctrl", "qacc_warmstart", "qfrc_applied", "xfrc_applied")


def prepare(render, device):
    """Called by the worker before anything imports the simulator."""
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(int(device))
    # robosuite requires the EGL device to be listed in CUDA_VISIBLE_DEVICES when that is set; the simulator does
    # not compute on a GPU, and the software rasterizer is not a CUDA device
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    ensure_config()
    if render == "cpu":
        from . import ondemand
        ondemand.install()


def ensure_config():
    """LIBERO reads its data folders from $LIBERO_CONFIG_PATH/config.yaml and asks on stdin when the file is missing.
    Write the default file (folders inside the installed package) so that a worker never waits for input."""
    home = os.environ.setdefault("LIBERO_CONFIG_PATH", os.path.expanduser("~/.libero"))
    path = os.path.join(home, "config.yaml")
    if os.path.exists(path):
        return
    import importlib.util
    spec = importlib.util.find_spec("libero")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("LIBERO is not installed in this environment (docs/setup.md)")
    root = os.path.join(list(spec.submodule_search_locations)[0], "libero")
    os.makedirs(home, exist_ok=True)
    with open(path, "w") as f:
        for key, sub in (("benchmark_root", ""), ("bddl_files", "bddl_files"), ("init_states", "init_files"),
                         ("datasets", "../datasets"), ("assets", "assets")):
            f.write("%s: %s\n" % (key, os.path.normpath(os.path.join(root, sub))))


def quat_to_axis_angle(quat):
    """robosuite quaternion (x, y, z, w) -> axis-angle, as in the LIBERO 8-D state."""
    value = np.asarray(quat, dtype=np.float64).copy()
    value[3] = np.clip(value[3], -1.0, 1.0)
    den = math.sqrt(max(0.0, 1.0 - value[3] * value[3]))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float64)
    return value[:3] * (2.0 * math.acos(value[3]) / den)


def _encode_rng(state):
    name, keys, position, has_gauss, cached = state
    return json.dumps({"name": name, "keys": np.asarray(keys, dtype=np.uint32).tolist(), "position": int(position),
                       "has_gauss": int(has_gauss), "cached": float(cached)}, separators=(",", ":"))


def _decode_rng(payload):
    if not payload:
        return np.random.RandomState(0).get_state()
    s = json.loads(payload)
    return (str(s["name"]), np.asarray(s["keys"], dtype=np.uint32), int(s["position"]), int(s["has_gauss"]),
            float(s["cached"]))


def object_positions(obs):
    """{object: position} from the `<object>_pos` entries of a robosuite observation."""
    out = {}
    for key, value in obs.items():
        if not key.endswith("_pos") or "_to_" in key or key.startswith("robot"):
            continue
        arr = np.asarray(value, dtype=np.float64)
        if arr.shape == (3,):
            out[key[:-4]] = arr
    return out


class LiberoAdapter(EnvAdapter):
    def __init__(self, suite, task_id, render="gpu", device=0, as_in_paper=False):
        import robosuite
        if not str(robosuite.__version__).startswith("1.4"):
            raise RuntimeError("LIBERO needs robosuite 1.4 (found %s)" % robosuite.__version__)
        from libero.libero import benchmark
        from libero.libero.envs import OffScreenRenderEnv

        suites = benchmark.get_benchmark_dict()
        if suite not in suites:
            raise ValueError("unknown LIBERO suite %r" % (suite,))
        self.suite, self.task_id, self.render = suite, int(task_id), render
        self.as_in_paper = bool(as_in_paper)
        self.horizon = HORIZON[suite]
        task_suite = suites[suite]()
        self.language = str(task_suite.get_task(self.task_id).language)
        self.initial_states = task_suite.get_task_init_states(self.task_id)
        self.n_init = len(self.initial_states)
        if render == "cpu":
            from . import ondemand
            ondemand.forward_at_creation(not self.as_in_paper)
        self.env = OffScreenRenderEnv(bddl_file_name=task_suite.get_task_bddl_file_path(self.task_id),
                                      camera_heights=CAMERA_SIZE, camera_widths=CAMERA_SIZE)
        self.base = self.env.env
        # numpy's global generator, which the simulator reads, is swapped for this env's own state around every
        # simulator call; the state is part of the snapshot
        self._rng_state = np.random.RandomState(0).get_state()
        self._rng_depth = 0
        self._drawer = None
        self._edits = None  # changes made through `command` (nwyt/envs/libero_edit.py); undone at restore and reset
        if render == "cpu":
            self._drawer = ondemand.drawer()
            for name in self.base.camera_names:
                self.base.modify_observable(name + "_image", "enabled", False)
        self._raw = None
        self.reset(0, 0)
        self._describe()

    # ------------------------------------------------------------------------------------------- episodes
    @contextmanager
    def _rng_scope(self):
        if self._rng_depth:
            self._rng_depth += 1
            try:
                yield
            finally:
                self._rng_depth -= 1
            return
        outer = np.random.get_state()
        np.random.set_state(self._rng_state)
        self._rng_depth = 1
        try:
            yield
        finally:
            self._rng_state = np.random.get_state()
            self._rng_depth = 0
            np.random.set_state(outer)

    def _observe(self):
        with self._rng_scope():
            self.env.sim.forward()
            self._raw = self.base._get_observations(force_update=True)
        return self._raw

    def _reset(self, seed):
        """A LIBERO reset that depends on the seed alone (see "reset" in the module docstring)."""
        if self._edits is not None:
            self._edits.undo()
        self._rng_state = np.random.RandomState(int(seed) & 0xFFFFFFFF).get_state()
        with self._rng_scope():
            self.env.seed(int(seed))
            if not self.as_in_paper:
                self.base.object_property_initializers.clear()
            self.env.reset()

    def _start(self, state, seed):
        self._reset(seed)
        with self._rng_scope():
            self.env.set_init_state(np.asarray(state, dtype=np.float64))
            for _ in range(SETTLE_STEPS):
                self.env.step(DUMMY_ACTION)
            self._observe()

    def reset(self, init_id, seed):
        if not 0 <= int(init_id) < self.n_init:
            raise IndexError("initial state %d does not exist" % int(init_id))
        self._start(self.initial_states[int(init_id)], seed)

    def reset_to(self, init_state, seed):
        self._start(init_state, seed)

    def sample_init(self, seed):
        self._reset(seed)
        return np.asarray(self.env.sim.get_state().flatten(), dtype=np.float64).copy()

    def step(self, action):
        value = np.asarray(action, dtype=np.float32).reshape(-1)
        if value.size != 7 or np.any(value < -1.0) or np.any(value > 1.0):
            raise ValueError("a LIBERO action has seven values in [-1, 1]")
        with self._rng_scope():
            self.env.step(value.tolist())
            self._observe()

    def success(self):
        return bool(self.env.check_success())

    # ------------------------------------------------------------------------------------------ exact state
    def _gripper_state(self):
        values = []
        for robot in self.base.robots:
            gripper = getattr(robot, "gripper", None)
            if gripper is not None:
                values.extend(np.asarray(gripper.current_action, dtype=np.float64).reshape(-1))
        return np.asarray(values, dtype=np.float64)

    def snapshot(self):
        sim = self.env.sim
        snap = {"flat_state": np.asarray(sim.get_state().flatten(), dtype=np.float64).copy()}
        for name in SNAPSHOT_DATA:
            snap[name] = np.asarray(getattr(sim.data, name), dtype=np.float64).copy()
        snap.update({
            "model_body_pos": np.asarray(sim.model.body_pos, dtype=np.float64).copy(),
            "model_body_quat": np.asarray(sim.model.body_quat, dtype=np.float64).copy(),
            "gripper_state": self._gripper_state(),
            "timestep": int(self.base.timestep), "cur_time": float(self.base.cur_time), "done": bool(self.base.done),
            "env_rng_json": _encode_rng(self._rng_state)})
        return snap

    @staticmethod
    def _set(target, value, name):
        if np.asarray(value).shape != np.asarray(target).shape:
            raise ValueError("%s: snapshot %s, environment %s" % (name, np.asarray(value).shape,
                                                               np.asarray(target).shape))
        target[:] = value

    def restore(self, snap):
        if self._edits is not None:
            self._edits.undo()
        sim = self.env.sim
        self._set(sim.model.body_pos, snap["model_body_pos"], "model_body_pos")
        self._set(sim.model.body_quat, snap["model_body_quat"], "model_body_quat")
        sim.set_state_from_flattened(np.asarray(snap["flat_state"], dtype=np.float64))
        for name in SNAPSHOT_DATA:
            self._set(getattr(sim.data, name), snap[name], name)
        offset = 0
        gripper_state = np.asarray(snap["gripper_state"], dtype=np.float64)
        for robot in self.base.robots:
            gripper = getattr(robot, "gripper", None)
            if gripper is None:
                continue
            size = np.asarray(gripper.current_action).size
            gripper.current_action = gripper_state[offset: offset + size].copy()
            offset += size
            controller = getattr(robot, "controller", None)
            if controller is not None:
                controller.new_update = True
        if offset != gripper_state.size:
            raise ValueError("gripper_state does not fit this environment")
        self.base.timestep = int(snap["timestep"])
        self.base.cur_time = float(snap["cur_time"])
        self.base.done = bool(snap["done"])
        self._rng_state = _decode_rng(snap["env_rng_json"])
        sim.forward()
        if not self.as_in_paper:
            self.env._post_process()   # "flame" in the module docstring
        self._observe()
        if not self.as_in_paper:       # "restore" in the module docstring
            self._set(sim.data.qacc_warmstart, snap["qacc_warmstart"], "qacc_warmstart")

    # ---------------------------------------------------------------------------------- what the measures read
    def _describe(self):
        """Fix the layout of the privileged state and the contact categories of every geom."""
        raw, sim = self._raw, self.env.sim
        self.objects = sorted(object_positions(raw))[:MAX_OBJECTS]
        self.joints = []
        for name in getattr(sim.model, "joint_names", ()):
            low = str(name).lower()
            if low.startswith("robot0") or "finger" in low:
                continue
            try:
                addr = sim.model.get_joint_qpos_addr(name)
            except Exception:
                continue
            if isinstance(addr, tuple):
                continue
            self.joints.append((str(name), int(addr)))
        parsed = getattr(self.base, "parsed_problem", {}) or {}
        self.predicates = [tuple(str(v) for v in item) for item in parsed.get("goal_state", ())]
        names = ["eef_x", "eef_y", "eef_z", "aa_x", "aa_y", "aa_z", "grip_l", "grip_r"]
        names += ["%s_d%s" % (o, ax) for o in self.objects for ax in "xyz"]
        names += ["joint:%s" % j for j, _ in self.joints]
        names += ["goal:%s" % " ".join(p) for p in self.predicates]
        self.priv_names = names
        # geom -> -2 robot, i = object i, -1 table / floor / world, -3 any other fixture
        m = sim.model
        bodyid, rootid = np.asarray(m.geom_bodyid), np.asarray(m.body_rootid)
        bnames = [str(m.body_id2name(b) or "") for b in range(m.nbody)]
        robot = ("robot0_", "gripper0_", "mount0_")
        cat = np.full(int(m.ngeom), -1, np.int32)
        for g in range(int(m.ngeom)):
            body, root = bnames[bodyid[g]], bnames[rootid[bodyid[g]]]
            if body.startswith(robot) or root.startswith(robot):
                cat[g] = -2
                continue
            for i, o in enumerate(self.objects):
                if root == o or root.startswith(o + "_"):
                    cat[g] = i
                    break
            else:
                cat[g] = -1 if (root in ("world", "floor") or "table" in root) else -3
        self._geom_cat = cat

    def _proprio(self):
        raw = self._raw
        eef = np.asarray(raw["robot0_eef_pos"], dtype=np.float32)
        quat = np.asarray(raw["robot0_eef_quat"], dtype=np.float32)
        grip = np.asarray(raw["robot0_gripper_qpos"], dtype=np.float32)
        state8 = np.concatenate([eef, quat_to_axis_angle(np.asarray(raw["robot0_eef_quat"])).astype(np.float32),
                                 grip]).astype(np.float32)
        return {"eef_pos": eef, "eef_quat": quat, "gripper_qpos": grip, "state8": state8}

    def hand_position(self):
        return np.asarray(self._raw["robot0_eef_pos"], dtype=np.float32)

    def privileged(self):
        raw = self._raw
        state8 = self._proprio()["state8"]
        eef = state8[:3].astype(np.float64)
        parts = [state8.astype(np.float64)]
        for o in self.objects:
            p = raw.get(o + "_pos")
            parts.append((np.asarray(p, dtype=np.float64) - eef) if p is not None else np.zeros(3))
        qpos = self.env.sim.data.qpos
        parts.append(np.asarray([float(qpos[a]) for _, a in self.joints], dtype=np.float64))
        goals = []
        for p in self.predicates:
            try:
                goals.append(1.0 if self.base._eval_predicate(list(p)) else 0.0)
            except Exception:
                goals.append(0.0)
        parts.append(np.asarray(goals, dtype=np.float64))
        return np.concatenate(parts).astype(np.float32)

    def nearest(self):
        positions = object_positions(self._raw)
        if not positions:
            return None
        eef = np.asarray(self._raw["robot0_eef_pos"], dtype=np.float64)
        return float(min(np.linalg.norm(eef - p) for p in positions.values()))

    def contact_mask(self):
        d = self.env.sim.data
        n = int(d.ncon)
        if n == 0:
            return 0
        con = d.contact
        try:
            pairs = np.asarray(con.geom)[:n].reshape(n, 2)
        except Exception:
            pairs = np.stack([np.asarray(con.geom1)[:n], np.asarray(con.geom2)[:n]], 1)
        mask = 0
        for a, b in self._geom_cat[pairs]:
            if (a == -2) == (b == -2):
                continue
            other = int(b if a == -2 else a)
            mask |= (1 << 30) if other == -1 else ((1 << 29) if other == -3 else (1 << other))
        return mask

    # -------------------------------------------------------------------------------------- what the policy sees
    @staticmethod
    def _with_images(proprio, images):
        # both renders rotated by 180 degrees, the convention of the policies' official LIBERO clients
        item = {"agent": np.ascontiguousarray(np.asarray(images["agentview_image"])[::-1, ::-1]),
                "wrist": np.ascontiguousarray(np.asarray(images["robot0_eye_in_hand_image"])[::-1, ::-1])}
        item.update(proprio)
        return item

    def frame(self, drawable=True):
        proprio = self._proprio()
        if self._drawer is None:
            return self._with_images(proprio, self._raw)
        return proprio, (self._drawer.state(self.env.sim) if drawable else None)

    def observe(self, frames):
        if self._drawer is None:
            return list(frames)
        images = self._drawer.camera_images(self.base, [scene for _, scene in frames])
        return [self._with_images(proprio, im) for (proprio, _), im in zip(frames, images)]

    def command(self, name, **args):
        from . import libero_edit
        if self._edits is None:
            self._edits = libero_edit.Edits(self)
        return self._edits.run(name, **args)

    def close(self):
        if self._drawer is not None:
            from . import ondemand
            ondemand.close()
            self._drawer = None
        self.env.close()


def build(suite, task_id, render="gpu", device=0, as_in_paper=False):
    return LiberoAdapter(suite, task_id, render=render, device=device, as_in_paper=as_in_paper)
