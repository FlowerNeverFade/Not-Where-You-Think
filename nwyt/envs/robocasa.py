"""RoboCasa and RoboCasa365 adapter with exact snapshots (runs in the simulator environment, Python 3.10 or later).

suite robocasa      the RoboCasa version of the Cosmos Policy evaluation (robosuite 1.5.1, MuJoCo 3.2.6)
suite robocasa365   RoboCasa 1.0.1 (robosuite, MuJoCo 3.3.1)

Initial states.  Every initial state is a new simulator built from a fixed seed, so any process rebuilds the same
kitchen, objects and instruction.
  robocasa     initial state k (0-49) follows the Cosmos Policy evaluation with its fixed seed 195: the simulator
               is built with seed 195 * k * 256 in test kitchen k // 10 of five (layout and style), with the
               held-out object instances, the controller configuration of that evaluation and numpy's and Python's
               generators seeded with 195 before the build and before the reset.  Ten no-op steps follow; step 0 is
               the state after them.
  robocasa365  initial state k (0-49) is the first reset of a simulator built with seed k on the pretraining split,
               as the benchmark's evaluation builds its first episode.  The reset already lets the scene settle.
The engine's simulator seed is not used.  The instruction names the object, so it belongs to the initial state:
the adapter puts it into every observation.

One step.  The simulator steps and success is read at once, as in the evaluations.  Then the derived quantities
are computed again from the final state (the solver's warm start is put back, so the dynamics stay the
simulator's own), and everything the engine and the policy read comes from that state.  robosuite samples its
observations inside the last physics substep, before that substep is integrated; a policy fed with them would see
a state that no snapshot holds.

Snapshot.  The MuJoCo integration state, the transparency of the sites that fixtures switch (flames, water), every
numeric attribute of the robot, its composite and part controllers, its grippers and its buffers of recent values,
the state of the fixtures, the step counter and time, the state of the simulator's, numpy's and Python's random
number generators, and the success flag of the step.  A restore into a worker that holds another initial state
first rebuilds the scene and checks it against the snapshot.

Actions.  7 values (arm and gripper; the mobile base is held still, as in the Cosmos Policy evaluation) or 12
values in the order of the composite controller: arm 6, gripper 1, base 3, torso 1, base mode (-1 arm, +1 base).

Observation (one dict per query): the pictures primary, secondary and wrist (cameras robot0_agentview_left,
robot0_agentview_right, robot0_eye_in_hand, upright), gripper_qpos (2), eef_pos (3, world), eef_quat (4; x, y, z,
w), proprio (the three joined), language, and
  robocasa, images = "cosmos"    224 px pictures passed once through JPEG at quality 95, as the training images
  robocasa, images = "groot16"   pictures drawn at 512 px and resized to 256 px as the GR00T evaluation does, and
                                 the sensors base_to_eef_pos, base_to_eef_quat, base_pos, base_quat
  robocasa365                    the 256 px renders and the same four sensors
A policy worker names the format it needs in info()["env_options"].

Privileged state (26 values): hand position, axis-angle and finger joints; task object, target part and
destination relative to the hand; joint:target (opening of the target door, drawer or head, knob angle, on flag);
dist:obj and dist:part (surface distance from the finger pads to the task object and to the target part, at most
0.5 m); touch:obj, touch:part, touch:fixture, touch:other (the gripper touches the task object, the target part,
the target fixture, anything else); goal:core (the success condition without its clause that the gripper has
moved away); goal:success.  nearest() is dist:obj for pick-and-place tasks and dist:part otherwise.  Contact bits:
1 gripper and task object, 2 gripper and target part, 4 gripper and target fixture, 8 gripper and another object
or the destination, 16 gripper and the rest of the kitchen, 32 arm or base and anything, 256 task object and
destination.

Pictures.  Drawing on a GPU repeats a state only to about one gray level in a few pixels, and a policy can react
to that.  With the option frames = "<folder>", an episode started by reset stores the pictures of every state it
draws, and every episode reads the stored pictures of a state that has them: a branch then sees the base run's
pictures as long as it is in a state of the base run, and its unpushed branch repeats the base run exactly.
The pictures are kept per renderer and observation format, in <folder>/<gpu or cpu>/<format>/<scene>/.  A drawing
in which the three cameras show the same picture is rejected: it means that the simulator has lost its render
context (see collect_stale_contexts), and a policy must not be fed with it.

options ([sim.*] options in configs/machine.toml):  frames = "<folder>" (see Pictures; default: off)
"""
from __future__ import annotations

import copy
import gc
import hashlib
import importlib.util
import io
import os
import pickle
import random
import sys

import numpy as np

from ..benchmarks import robocasa as rules
from .base import EnvAdapter

CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
PICTURES = ("primary", "secondary", "wrist")
BASE_STILL = np.array([0.0, 0.0, 0.0, 0.0, -1.0])   # base 3, torso, base mode: what a 7-D action is extended with
ACTION_LAYOUT = {"right": (0, 6), "right_gripper": (6, 7), "base": (7, 10), "torso": (10, 11)}
DIST_CAP = 0.5
COSMOS_SEED = 195
COSMOS_KITCHENS = ((1, 1), (2, 2), (4, 4), (6, 9), (7, 10))   # (layout, style) of the five test kitchens
SETTLE_STEPS = 10
SPLIT_365 = "pretrain"
SENSORS = ("gripper_qpos", "eef_pos", "eef_quat", "base_to_eef_pos", "base_to_eef_quat", "base_pos", "base_quat")
PRIV_NAMES = (["eef_x", "eef_y", "eef_z", "aa_x", "aa_y", "aa_z", "grip_l", "grip_r"]
              + ["obj_d%s" % a for a in "xyz"] + ["part_d%s" % a for a in "xyz"] + ["dest_d%s" % a for a in "xyz"]
              + ["joint:target", "dist:obj", "dist:part", "touch:obj", "touch:part", "touch:fixture", "touch:other",
                 "goal:core", "goal:success"])
GRIP, ARM, TOBJ, TPART, TFIX, DEST, OOBJ, ENV = range(8)   # what a geom belongs to

# Per task: obj = the task object; dest = where it goes ("obj:<name>" or "fixture:<attribute of the simulator>");
# fixture = attribute of the target fixture; part = substrings of the names of the target part's geoms and bodies
# ("{knob}" is the knob of the episode); part_joints = the part is what these joints of the fixture move;
# joint = what joint:target reports.
SPECS = {
    "robocasa": {
        "PnPCounterToCab": dict(obj="obj", dest="fixture:cab"),
        "PnPCabToCounter": dict(obj="obj", dest="fixture:counter"),
        "PnPCounterToSink": dict(obj="obj", dest="fixture:sink"),
        "PnPSinkToCounter": dict(obj="obj", dest="obj:container"),
        "CoffeeServeMug": dict(obj="obj", dest="fixture:counter"),
        "OpenDrawer": dict(fixture="drawer", part=("handle",)),
        "OpenSingleDoor": dict(fixture="door_fxtr", part=("handle",)),
        "TurnOnStove": dict(fixture="stove", part=("knob_{knob}",)),
        "TurnOnMicrowave": dict(fixture="microwave", part=("start_button",)),
        "TurnOnSinkFaucet": dict(fixture="sink", part=("handle",)),
    },
    "robocasa365": {
        "PickPlaceCounterToCabinet": dict(obj="obj", dest="fixture:cab"),
        "PickPlaceCounterToStove": dict(obj="obj", dest="obj:container"),
        "PickPlaceDrawerToCounter": dict(obj="obj", dest="fixture:counter"),
        "PickPlaceSinkToCounter": dict(obj="obj", dest="obj:container"),
        "OpenCabinet": dict(fixture="fxtr", part=("handle",), part_joints="door", joint="door"),
        "OpenDrawer": dict(fixture="drawer", part=("handle",), part_joints="door", joint="door"),
        "OpenStandMixerHead": dict(fixture="stand_mixer", part_joints="head", joint="head"),
        "CloseFridge": dict(fixture="fxtr", part_joints="fridge_door", joint="door"),
    },
}


def prepare(render, device):
    """Called by the worker before anything imports the simulator."""
    if os.environ.get("PYTHONHASHSEED") != "0":
        # the order of sets of strings must not vary between processes, or a rebuilt scene could differ
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable] + sys.orig_argv[1:])
    # render "gpu": the EGL device of the card; "cpu": the EGL device of Mesa's software rasterizer
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(int(device))
    # the simulator does not compute on a GPU; a device choice for CUDA must not restrict the drawing device
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)


def controller_config_path():
    """The controller configuration of the Cosmos Policy RoboCasa evaluation, in the installed cosmos_policy."""
    spec = importlib.util.find_spec("cosmos_policy")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("cosmos_policy is not installed in this environment (scripts/setup_robocasa.sh)")
    return os.path.join(list(spec.submodule_search_locations)[0], "experiments", "robot", "robocasa",
                        "robocasa_controller_configs.pkl")


# ------------------------------------------------------------------------------------------------- pictures
def jpeg_encode(img, quality=95):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(img)).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def jpeg_decode(data):
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def png_encode(img):
    import cv2
    ok, buf = cv2.imencode(".png", np.ascontiguousarray(img[:, :, ::-1]))
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()


def png_decode(data):
    import cv2
    return np.ascontiguousarray(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1])


def groot_resize(img):
    """The resize of the GR00T RoboCasa evaluation, written as its call is: the interpolation flag sits in the
    position of the output argument, so OpenCV uses its default, bilinear."""
    import cv2
    if img.shape[:2] != (256, 256):
        img = cv2.resize(img, (256, 256), cv2.INTER_AREA)
    return np.copy(img)


class PictureStore:
    """The pictures of the states of one scene (module docstring): one file per state under <root>/<scene>/, named
    by a hash of the state.  Only a writing store adds files; the first writer of a state wins."""

    def __init__(self, root, scene):
        self.scene, self.dir = scene, os.path.join(root, scene)
        self.mem, self.write = {}, False

    def get(self, state):
        enc = self.mem.get(state)
        if enc is None:
            try:
                with open(os.path.join(self.dir, state + ".pkl"), "rb") as f:
                    enc = pickle.load(f)
            except FileNotFoundError:
                return None
            self.mem[state] = enc
        return enc

    def put(self, state, enc):
        """Keep a new drawing (writing stores only); returns the pictures to use for this state."""
        if not self.write:
            return enc
        os.makedirs(self.dir, exist_ok=True)
        path = os.path.join(self.dir, state + ".pkl")
        tmp = "%s.%d.tmp" % (path, os.getpid())
        with open(tmp, "wb") as f:
            pickle.dump(enc, f, protocol=4)
        try:
            os.link(tmp, path)
        except FileExistsError:
            with open(path, "rb") as f:
                enc = pickle.load(f)
        finally:
            os.unlink(tmp)
        self.mem[state] = enc
        return enc


# ------------------------------------------------------------------------------- state held in Python objects
_PLAIN = (bool, int, float, str, np.bool_, np.integer, np.floating)


def _is_plain(v, depth=0):
    if v is None or isinstance(v, _PLAIN):
        return True
    if isinstance(v, np.ndarray):
        return v.dtype != object
    if depth < 2 and isinstance(v, (list, tuple)):
        return len(v) <= 256 and all(_is_plain(x, depth + 1) for x in v)
    if depth < 2 and isinstance(v, dict):
        return len(v) <= 256 and all(isinstance(k, (str, int)) and _is_plain(x, depth + 1) for k, x in v.items())
    return False


def grab(obj):
    """Every plain attribute of obj (numbers, strings, arrays, small containers of those), copied."""
    return {k: copy.deepcopy(v) for k, v in vars(obj).items() if _is_plain(v)}


def put(obj, saved):
    """Put grab(obj) back; arrays in place where possible, so that views of them stay valid."""
    for k, v in saved.items():
        cur = getattr(obj, k, None)
        if (isinstance(v, np.ndarray) and isinstance(cur, np.ndarray) and cur.shape == v.shape
                and cur.dtype == v.dtype and cur.flags.writeable):
            cur[...] = v
        else:
            setattr(obj, k, copy.deepcopy(v))


def _same(a, b):
    """Exact equality of two values that grab() keeps (NaN equals NaN)."""
    if a is b:
        return True
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)) or a.shape != b.shape or a.dtype != b.dtype:
            return False
        try:
            return bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"))
        except TypeError:
            return bool(np.array_equal(a, b))
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if type(a) is not type(b):
        return False
    if isinstance(a, float) and a != a and b != b:
        return True
    try:
        return bool(a == b)
    except Exception:
        return False


def quat_to_axis_angle(q):
    """Quaternion (x, y, z, w) -> axis-angle."""
    q = np.asarray(q, np.float64).copy()
    q[3] = np.clip(q[3], -1.0, 1.0)
    den = np.sqrt(1.0 - q[3] * q[3])
    if np.isclose(den, 0.0):
        return np.zeros(3)
    return q[:3] * 2.0 * np.arccos(q[3]) / den


# --------------------------------------------------------------------------------------------------- scenes
_SCENE = {"key": None, "roots": None}


def install_scene_hook():
    """Every simulator built from a scene description remembers a hash of it, the scene key.  The folders of the
    installed packages are taken out first, so that the key does not depend on where they are installed."""
    import robocasa
    import robosuite
    import robosuite.utils.binding_utils as bu

    if _SCENE["roots"] is not None:
        return
    _SCENE["roots"] = [(os.path.dirname(os.path.abspath(m.__file__)), "<%s>" % m.__name__)
                       for m in (robocasa, robosuite)]
    compile_xml = bu.MjSim.from_xml_string.__func__

    def from_xml_string(cls, xml):
        sim = compile_xml(cls, xml)
        text = xml
        for folder, name in _SCENE["roots"]:
            text = text.replace(folder, name)
        _SCENE["key"] = hashlib.sha256(text.encode()).hexdigest()[:16]
        return sim

    bu.MjSim.from_xml_string = classmethod(from_xml_string)


def collect_stale_contexts(env):
    """robosuite 1.5.1 builds two simulators for one initial state, one when the environment is made and one in its
    first reset.  The first is dropped without being freed; it and its render context refer to each other, so they
    stay until Python's garbage collector finds them.  If that happens while the context of the live simulator is
    current, the collector frees the GL objects of the dropped context in the live one and then releases the
    thread's context: every later picture of the episode is invalid.  So the pair is collected here, while no
    context is current, and the live context is made current again.  (The simulator of robocasa365 makes one
    context per initial state; the call is then a plain collection.)"""
    from robosuite.renderers.context import egl_context

    egl = egl_context.EGL
    egl.eglReleaseThread()
    gc.collect()
    egl.eglBindAPI(egl.EGL_OPENGL_API)
    env.sim._render_context_offscreen.gl_ctx.make_current()


class Episode:
    """One initial state of a task: the simulator, what each geom belongs to, snapshot and restore."""

    suite = ""
    size = 0   # camera size (px)

    def __init__(self, task, recipe, mj):
        self.mj, self.task, self.recipe = mj, task, dict(recipe)
        self.spec, self.kind = SPECS[self.suite][task], rules.TASKS[self.suite][task]
        _SCENE["key"] = None
        automatic = gc.isenabled()
        gc.disable()   # no automatic collection between the build and collect_stale_contexts
        try:
            self.env = self.make()
            collect_stale_contexts(self.env)
        finally:
            if automatic:
                gc.enable()
        self.key = _SCENE["key"]
        env = self.env
        for cam in CAMERAS:  # pictures are drawn on demand, from the refreshed state
            env.modify_observable(cam + "_image", "enabled", False)
        self.m, self.d = env.sim.model._model, env.sim.data._data
        self.lang = env.get_ep_meta().get("lang", "")
        self.settle()
        self.forward()
        self.spec_bits = int(mj.mjtState.mjSTATE_INTEGRATION) & ~int(mj.mjtState.mjSTATE_XFRC_APPLIED)
        self.state_size = mj.mj_stateSize(self.m, self.spec_bits)
        self.setup_geometry()
        self.after_build()
        self.init_fp = hashlib.sha256(self.mj_state().tobytes()).hexdigest()[:16]
        self.store = None   # PictureStore, attached by the adapter

    # the two suites differ in these
    def make(self):
        raise NotImplementedError

    def settle(self):
        pass

    def after_build(self):
        pass

    def fixture_state(self):
        raise NotImplementedError

    def set_fixture_state(self, saved):
        raise NotImplementedError

    def part_buffers(self, controllers):
        return {}

    def sensors(self):
        raise NotImplementedError

    def encode(self, upright):
        raise NotImplementedError

    def decode(self, data):
        return png_decode(data)

    def target_joint(self):
        raise NotImplementedError

    def goal_core(self):
        raise NotImplementedError

    # ------------------------------------------------------------------------------------------ geometry
    def subtree(self, root):
        parent = np.asarray(self.m.body_parentid)
        ok = np.zeros(self.m.nbody, bool)
        for b in range(self.m.nbody):
            x = b
            while True:
                if x == root:
                    ok[b] = True
                    break
                if x == 0:
                    break
                x = parent[x]
        return ok

    def part_joint_names(self):
        """The joints of the target fixture that move the target part: those the task's success check reads."""
        fx, what = self.fixture, self.spec["part_joints"]
        if what == "fridge_door":
            names = list(fx._fridge_door_joint_names)
        elif what == "door":
            names = list(fx.door_joint_names)
        else:
            names = [fx._joint_names[what]]
        if not names:
            raise RuntimeError("%s: no %s joints on %s" % (self.task, what, type(fx).__name__))
        return names

    def setup_geometry(self):
        env, m = self.env, self.m
        sim_m = env.sim.model
        gripper = env.robots[0].gripper["right"]
        nb, ng = m.nbody, m.ngeom
        bname = [str(sim_m.body_id2name(b) or "") for b in range(nb)]
        gname = [str(sim_m.geom_id2name(g) or "") for g in range(ng)]
        gbody = np.asarray(m.geom_bodyid)
        rootid = np.asarray(m.body_rootid)
        grip_root = sim_m.body_name2id(gripper.root_body)
        in_grip = self.subtree(grip_root)
        robot_root = rootid[grip_root]
        cat = np.full(ng, ENV, np.int32)
        for g in range(ng):
            b = gbody[g]
            if in_grip[b]:
                cat[g] = GRIP
            elif rootid[b] == robot_root:
                cat[g] = ARM
        # objects
        self.obj_name = self.spec.get("obj")
        obj_root = {name: sim_m.body_name2id(model.root_body) for name, model in env.objects.items()}
        dest = self.spec.get("dest") or ""
        dest_obj = dest.split(":", 1)[1] if dest.startswith("obj:") else None
        for name, b0 in obj_root.items():
            sub = self.subtree(b0)
            c = TOBJ if name == self.obj_name else (DEST if name == dest_obj else OOBJ)
            for g in range(ng):
                if sub[gbody[g]] and cat[g] not in (GRIP, ARM):
                    cat[g] = c
        # target fixture and its target part
        self.fixture = getattr(env, self.spec["fixture"]) if self.spec.get("fixture") else None
        self.part_geoms = []
        if self.fixture is not None:
            pre = self.fixture.naming_prefix
            keys = [p.format(knob=getattr(env, "knob", "")) for p in self.spec.get("part", ())]
            moved = None
            if self.spec.get("part_joints"):
                moved = np.zeros(nb, bool)
                for j in self.part_joint_names():
                    moved |= self.subtree(int(m.jnt_bodyid[sim_m.joint_name2id(j)]))
            for g in range(ng):
                if cat[g] in (GRIP, ARM, TOBJ, OOBJ, DEST):
                    continue
                if gname[g].startswith(pre) or bname[gbody[g]].startswith(pre):
                    tail = gname[g][len(pre):] + "|" + bname[gbody[g]][len(pre):]
                    if moved is not None:
                        is_part = bool(moved[gbody[g]]) and (not keys or any(k in tail for k in keys))
                    else:
                        is_part = bool(keys) and any(k in tail for k in keys)
                    cat[g] = TPART if is_part else TFIX
                    if is_part:
                        self.part_geoms.append(g)
        if dest.startswith("fixture:"):
            pre = getattr(env, dest.split(":", 1)[1]).naming_prefix
            for g in range(ng):
                if cat[g] in (ENV, TFIX) and (gname[g].startswith(pre) or bname[gbody[g]].startswith(pre)):
                    cat[g] = DEST
        self.cat = cat
        coll = (np.asarray(m.geom_contype) | np.asarray(m.geom_conaffinity)) != 0
        imp = getattr(gripper, "important_geoms", {}) or {}
        pads = [n for key in ("left_fingerpad", "right_fingerpad", "left_finger", "right_finger")
                for n in imp.get(key, [])]
        self.pad_geoms = [sim_m.geom_name2id(n) for n in pads if n in gname]
        if not self.pad_geoms:
            self.pad_geoms = [g for g in range(ng) if cat[g] == GRIP and coll[g]]
        self.obj_geoms = ([g for g in range(ng) if cat[g] == TOBJ and coll[g]]
                          or [g for g in range(ng) if cat[g] == TOBJ])
        self.part_coll = [g for g in self.part_geoms if coll[g]] or list(self.part_geoms)
        self.obj_body = obj_root.get(self.obj_name) if self.obj_name else None
        # the body whose position stands for the destination
        self.dest_body = None
        if dest.startswith("obj:") and dest_obj in obj_root:
            self.dest_body = obj_root[dest_obj]
        elif dest.startswith("fixture:"):
            try:
                self.dest_body = sim_m.body_name2id(getattr(env, dest.split(":", 1)[1]).root_body)
            except Exception:
                self.dest_body = None

    def check_action_layout(self):
        """The order of a 12-D action that step() assumes, as the composite controller of this simulator has it."""
        cc = self.env.robots[0].composite_controller
        got = {k: tuple(int(x) for x in v) for k, v in cc._action_split_indexes.items()}
        if got != ACTION_LAYOUT or tuple(self.env.action_spec[0].shape) != (12,):
            raise RuntimeError("the simulator's action layout is %s with %s values, not %s and the base mode" % (
                got, self.env.action_spec[0].shape, ACTION_LAYOUT))

    # --------------------------------------------------------------------------------------- exact state
    def mj_state(self):
        s = np.empty(self.state_size, np.float64)
        self.mj.mj_getState(self.m, self.d, s, self.spec_bits)
        return s

    def py_state(self):
        env = self.env
        robot = env.robots[0]
        cc = robot.composite_controller
        bufs = {}
        for name in ("recent_qpos", "recent_actions", "recent_torques"):
            b = getattr(robot, name, None)
            if b is not None:
                bufs[name] = grab(b)
        for name in ("recent_ee_forcetorques", "recent_ee_pose", "recent_ee_vel", "recent_ee_vel_buffer",
                     "recent_ee_acc"):
            for arm, b in (getattr(robot, name, None) or {}).items():
                if b is not None:
                    bufs["%s/%s" % (name, arm)] = grab(b)
        return {
            "env": {"timestep": env.timestep, "cur_time": env.cur_time, "done": env.done},
            "robot": grab(robot), "cc": grab(cc),
            "parts": {name: grab(c) for name, c in cc.part_controllers.items()},
            "part_bufs": self.part_buffers(cc.part_controllers),
            "grippers": {arm: grab(g) for arm, g in robot.gripper.items()},
            "buffers": bufs,
            "fixtures": self.fixture_state(),
            "rng": copy.deepcopy(env.rng.bit_generator.state),
            "np_random": np.random.get_state(), "random": random.getstate(),
        }

    def set_py_state(self, p):
        env = self.env
        robot = env.robots[0]
        cc = robot.composite_controller
        for k, v in p["env"].items():
            setattr(env, k, v)
        put(robot, p["robot"])
        put(cc, p["cc"])
        for name, saved in p["parts"].items():
            put(cc.part_controllers[name], saved)
        for name, bufs in p["part_bufs"].items():
            for attr, saved in bufs.items():
                put(getattr(cc.part_controllers[name], attr), saved)
        for arm, saved in p["grippers"].items():
            put(robot.gripper[arm], saved)
        for key, saved in p["buffers"].items():
            if "/" in key:
                name, arm = key.split("/", 1)
                put(getattr(robot, name)[arm], saved)
            else:
                put(getattr(robot, key), saved)
        self.set_fixture_state(p["fixtures"])
        env.rng.bit_generator.state = copy.deepcopy(p["rng"])
        np.random.set_state(p["np_random"])
        random.setstate(p["random"])

    def snapshot(self, success):
        if np.any(self.d.xfrc_applied):
            raise RuntimeError("an external force is applied: the snapshot would miss it")
        return {"scene": self.key, "recipe": dict(self.recipe), "init_fp": self.init_fp, "mj": self.mj_state(),
                "alpha": np.array(self.m.site_rgba[:, 3], np.float32), "py": self.py_state(), "success": bool(success)}

    def restore(self, snap):
        if snap["scene"] != self.key:
            raise RuntimeError("a snapshot of scene %s cannot be restored into scene %s" % (snap["scene"], self.key))
        self.set_py_state(snap["py"])
        self.m.site_rgba[:, 3] = snap["alpha"]
        self.d.xfrc_applied[:] = 0.0
        self.mj.mj_setState(self.m, self.d, np.asarray(snap["mj"], np.float64), self.spec_bits)
        self.forward()

    def forward(self):
        """Derived quantities from the current state.  mj_forward also rewrites the solver's warm start, the
        starting point of the next step; it is put back, so that the next step is the simulator's own."""
        warm = self.d.qacc_warmstart.copy()
        self.mj.mj_forward(self.m, self.d)
        self.d.qacc_warmstart[:] = warm

    # ------------------------------------------------------------------------------------- one step, readings
    def step(self, action):
        a = np.asarray(action, np.float64).reshape(-1)
        if a.size == 12:
            full = np.clip(a, -1.0, 1.0)
        else:
            full = np.concatenate([np.clip(a[:7], -1.0, 1.0), BASE_STILL])
        self.env.step(full)
        success = bool(self.env._check_success())
        self.forward()
        return success

    def proprio(self):
        out = self.sensors()
        out["proprio"] = np.concatenate([out["gripper_qpos"], out["eef_pos"], out["eef_quat"]])
        return out

    def render_state(self):
        return self.mj_state(), np.array(self.m.site_rgba[:, 3], np.float32)

    def pictures(self):
        store, enc = self.store, None
        if store is not None:
            state, alpha = self.render_state()
            name = hashlib.sha1(state.tobytes() + np.ascontiguousarray(alpha).tobytes()).hexdigest()
            enc = store.get(name)
        if enc is None:
            enc = [self.encode(np.asarray(self.env._observables[cam + "_image"]._sensor({}))[::-1])
                   for cam in CAMERAS]
            if enc[0] == enc[1] == enc[2]:
                raise RuntimeError("the three cameras gave the same picture: the simulator has lost its render "
                                   "context")
            if store is not None:
                enc = store.put(name, enc)
        return {key: self.decode(data) for key, data in zip(PICTURES, enc)}

    def item(self):
        it = self.pictures()
        it.update(self.proprio())
        it["language"] = self.lang
        return it

    def item_at(self, earlier):
        """The observation of an earlier state (render_state()); the current state is put back exactly."""
        current = self.render_state()
        try:
            self.mj.mj_setState(self.m, self.d, earlier[0], self.spec_bits)
            self.m.site_rgba[:, 3] = earlier[1]
            self.forward()
            return self.item()
        finally:
            self.mj.mj_setState(self.m, self.d, current[0], self.spec_bits)
            self.m.site_rgba[:, 3] = current[1]
            self.forward()

    def distance(self, ga, gb):
        if not ga or not gb:
            return DIST_CAP
        best = DIST_CAP
        for a in ga:
            for b in gb:
                dd = self.mj.mj_geomDistance(self.m, self.d, int(a), int(b), DIST_CAP, None)
                if dd < best:
                    best = dd
        return float(best)

    def contacts(self):
        n = int(self.d.ncon)
        if n == 0:
            return 0
        con = self.d.contact
        c1, c2 = self.cat[np.asarray(con.geom1)[:n]], self.cat[np.asarray(con.geom2)[:n]]
        mask = 0
        for a, b in zip(c1.tolist(), c2.tolist()):
            if a == GRIP or b == GRIP:
                o = b if a == GRIP else a
                if o == TOBJ:
                    mask |= 1
                elif o == TPART:
                    mask |= 2 | 4
                elif o == TFIX:
                    mask |= 4
                elif o in (OOBJ, DEST):
                    mask |= 8
                elif o == ENV:
                    mask |= 16
            elif (a == ARM) != (b == ARM) and GRIP not in (a, b):
                mask |= 32
            if {a, b} == {TOBJ, DEST}:
                mask |= 256
        return mask

    def quantities(self, success):
        """(privileged state, hand position, contact bits, distance to the target)."""
        d = self.d
        pr = self.proprio()
        eef = pr["eef_pos"]
        state8 = np.concatenate([eef, quat_to_axis_angle(pr["eef_quat"]), pr["gripper_qpos"]])
        obj_d = (np.asarray(d.xpos[self.obj_body]) - eef) if self.obj_body is not None else np.zeros(3)
        if self.part_geoms:
            gp = np.asarray(d.geom_xpos)[self.part_geoms]
            part_d = gp[np.argmin(np.linalg.norm(gp - eef, axis=1))] - eef
        else:
            part_d = np.zeros(3)
        dest_d = (np.asarray(d.xpos[self.dest_body]) - eef) if self.dest_body is not None else np.zeros(3)
        dist_obj = self.distance(self.pad_geoms, self.obj_geoms) if self.obj_body is not None else DIST_CAP
        dist_part = self.distance(self.pad_geoms, self.part_coll) if self.part_geoms else DIST_CAP
        mask = self.contacts()
        core = self.goal_core()
        priv = np.concatenate([state8, obj_d, part_d, dest_d,
                               [self.target_joint(), dist_obj, dist_part, mask & 1, (mask >> 1) & 1, (mask >> 2) & 1,
                                (mask >> 3) & 1 | (mask >> 4) & 1, float(core), float(success)]]).astype(np.float32)
        return priv, eef.astype(np.float32), int(mask), dist_obj if self.kind == "pnp" else dist_part

    def close(self):
        try:
            self.env.close()
        except Exception:
            pass


class CosmosEpisode(Episode):
    """suite robocasa (module docstring)."""

    suite = "robocasa"
    images = "cosmos"
    _controller = {}

    def __init__(self, task, recipe, mj, images="cosmos"):
        self.images, self.size = images, {"cosmos": 224, "groot16": 512}[images]
        super().__init__(task, recipe, mj)

    @staticmethod
    def recipe_for(task, k):
        return {"task": task, "k": int(k), "seed": COSMOS_SEED * int(k) * 256,
                "scene": list(COSMOS_KITCHENS[(int(k) // 10) % len(COSMOS_KITCHENS)]), "reset_seed": COSMOS_SEED}

    def make(self):
        import robosuite

        if "cfg" not in self._controller:
            with open(controller_config_path(), "rb") as f:
                self._controller["cfg"] = pickle.load(f)
        recipe = self.recipe
        np.random.seed(int(recipe["reset_seed"]))
        random.seed(int(recipe["reset_seed"]))
        env = robosuite.make(
            env_name=self.task, robots="PandaMobile", controller_configs=copy.deepcopy(self._controller["cfg"]),
            camera_names=list(CAMERAS), camera_widths=self.size, camera_heights=self.size, has_renderer=False,
            has_offscreen_renderer=True, ignore_done=True, use_object_obs=True, use_camera_obs=True,
            camera_depths=False, seed=int(recipe["seed"]), obj_instance_split="B", generative_textures=None,
            randomize_cameras=False, layout_and_style_ids=(tuple(recipe["scene"]),), translucent_robot=False)
        np.random.seed(int(recipe["reset_seed"]))  # as the evaluation's deterministic reset: seed, then reset
        random.seed(int(recipe["reset_seed"]))
        env.reset()
        return env

    def settle(self):
        for _ in range(SETTLE_STEPS):
            self.env.step(np.zeros(self.env.action_spec[0].shape))

    def fixture_state(self):
        return {name: {"_turned_on": fx._turned_on} for name, fx in self.env.fixtures.items()
                if hasattr(fx, "_turned_on")}

    def set_fixture_state(self, saved):
        for name, state in saved.items():
            self.env.fixtures[name]._turned_on = state["_turned_on"]

    def sensor(self, name):
        return np.asarray(self.env._observables["robot0_" + name]._sensor({}), np.float64)

    def sensors(self):
        return {k: self.sensor(k) for k in (SENSORS[:3] if self.images == "cosmos" else SENSORS)}

    def encode(self, upright):
        return jpeg_encode(upright) if self.images == "cosmos" else png_encode(groot_resize(upright))

    def decode(self, data):
        return jpeg_decode(data) if self.images == "cosmos" else png_decode(data)

    def target_joint(self):
        env, fx = self.env, self.fixture
        if fx is None:
            return 0.0
        try:
            if self.spec["fixture"] in ("drawer", "door_fxtr"):
                st = fx.get_door_state(env=env)
                return float(np.mean(list(st.values()))) if st else 0.0
            if self.spec["fixture"] == "stove":
                return float(fx.get_knobs_state(env=env)[env.knob])
            if self.spec["fixture"] == "sink":
                return float(fx.get_handle_state(env=env)["handle_joint"])
            if hasattr(fx, "_turned_on"):
                return float(bool(fx._turned_on))
        except Exception:
            return 0.0
        return 0.0

    def goal_core(self):
        import robocasa.utils.object_utils as OU

        far, button_far = OU.gripper_obj_far, None
        try:
            OU.gripper_obj_far = lambda *a, **k: True
            if self.fixture is not None and hasattr(self.fixture, "gripper_button_far"):
                button_far = self.fixture.gripper_button_far
                self.fixture.gripper_button_far = lambda *a, **k: True
            return bool(self.env._check_success())
        finally:
            OU.gripper_obj_far = far
            if button_far is not None:
                self.fixture.gripper_button_far = button_far


class Episode365(Episode):
    """suite robocasa365 (module docstring).  Its fixtures change their own attributes after every step (a door
    that latches, an appliance that switches on): a snapshot holds every plain attribute of every fixture that
    differs from its value right after the reset."""

    suite = "robocasa365"
    size = 256

    @staticmethod
    def recipe_for(task, k):
        return {"task": task, "k": int(k), "seed": int(k)}

    def make(self):
        from robocasa.utils.env_utils import create_env

        seed = int(self.recipe["seed"])
        np.random.seed(seed)
        random.seed(seed)
        env = create_env(env_name=self.task, robots="PandaOmron", camera_names=list(CAMERAS),
                         camera_widths=self.size, camera_heights=self.size, seed=seed, render_onscreen=False,
                         split=SPLIT_365)
        env.rng = np.random.default_rng(seed)  # as the reset of the benchmark's evaluation wrapper with this seed
        np.random.seed(seed)
        random.seed(seed)
        env.reset()
        return env

    def after_build(self):
        if "joint" in self.spec:
            self.read_joint()   # fails here if the fixture of this version does not offer the reading
        if self.fixture is not None and not self.part_geoms:
            raise RuntimeError("%s: the target part of %s was not found" % (self.task, self.fixture.name))
        self.fix0 = {name: grab(fx) for name, fx in self.env.fixtures.items()}

    def fixture_state(self):
        out = {}
        for name, fx in self.env.fixtures.items():
            base, d = self.fix0.get(name, {}), {}
            for k, v in vars(fx).items():
                if k in base:
                    if not _same(v, base[k]) and _is_plain(v):
                        d[k] = copy.deepcopy(v)
                elif _is_plain(v):
                    d[k] = copy.deepcopy(v)
            if d:
                out[name] = d
        return out

    def set_fixture_state(self, saved):
        for name, fx in self.env.fixtures.items():
            base, d = self.fix0.get(name, {}), saved.get(name, {})
            for k, v0 in base.items():
                v = d[k] if k in d else v0
                if not _same(getattr(fx, k, None), v):
                    put(fx, {k: v})
            for k, v in d.items():
                if k not in base:
                    put(fx, {k: v})

    def part_buffers(self, controllers):
        """Numeric attributes of the buffer objects that the part controllers hold."""
        return {name: {k: grab(v) for k, v in vars(c).items() if type(v).__name__.endswith("Buffer")}
                for name, c in controllers.items()}

    def sensors(self):
        obs = self.env._get_observations(force_update=True)
        return {k: np.asarray(obs["robot0_" + k], np.float64).copy() for k in SENSORS}

    def encode(self, upright):
        return png_encode(np.ascontiguousarray(np.copy(upright)))

    def read_joint(self):
        env, fx = self.env, self.fixture
        if self.spec["joint"] == "head":
            return float(fx.get_state(env)["head"])
        from robocasa.models.fixtures.cabinets import Drawer
        if isinstance(fx, Drawer):
            st = fx.get_door_state(env=env)
        else:
            st = fx.get_joint_state(env, self.part_joint_names())
        return float(np.mean(list(st.values())))

    def target_joint(self):
        if "joint" not in self.spec:
            return 0.0
        try:
            return self.read_joint()
        except Exception:
            return 0.0

    def goal_core(self):
        import robocasa.utils.object_utils as OU

        env = self.env
        far = {n: getattr(OU, n) for n in dir(OU) if n.startswith("gripper_") and n.endswith("_far")}
        buttons = []
        try:
            for n in far:
                setattr(OU, n, lambda *a, **k: True)
            for fx in env.fixtures.values():
                if hasattr(fx, "gripper_button_far"):
                    buttons.append((fx, fx.__dict__.get("gripper_button_far")))
                    fx.gripper_button_far = lambda *a, **k: True
            return bool(env._check_success())
        finally:
            for n, f in far.items():
                setattr(OU, n, f)
            for fx, f in buttons:
                if f is None:
                    del fx.gripper_button_far
                else:
                    fx.gripper_button_far = f


class RoboCasaAdapter(EnvAdapter):
    def __init__(self, suite, task, images="", frames="", render="gpu"):
        import mujoco
        import robocasa  # noqa: F401  (registers the kitchen tasks)

        if task not in SPECS[suite]:
            raise ValueError("unknown %s task %r (have: %s)" % (suite, task, ", ".join(SPECS[suite])))
        if suite == "robocasa":
            self.images = images or "cosmos"
            self.horizon = rules.horizon(suite, task)
        else:
            from robocasa.utils.dataset_registry_utils import get_task_horizon
            if images:
                raise ValueError("robocasa365 has one observation format; images = %r is not one" % (images,))
            self.images = ""
            self.horizon = int(get_task_horizon(task))
        install_scene_hook()
        self.mj, self.suite, self.task = mujoco, suite, task
        self.n_init, self.priv_names = rules.N_INIT, list(PRIV_NAMES)
        self.language = ""   # the instruction belongs to the initial state: it is in every observation
        self.frames = os.path.join(frames, render, self.images or suite) if frames else ""
        self.ep, self.store, self.success_flag, self.read = None, None, False, None

    # --------------------------------------------------------------------------------------------- episodes
    def build_episode(self, recipe):
        if self.ep is not None:
            self.ep.close()
            self.ep = None
        if self.suite == "robocasa":
            self.ep = CosmosEpisode(self.task, recipe, self.mj, self.images)
        else:
            self.ep = Episode365(self.task, recipe, self.mj)
        self.ep.check_action_layout()
        return self.ep

    def attach_store(self, write):
        if not self.frames:
            return
        if self.store is None or self.store.scene != self.ep.key:
            self.store = PictureStore(self.frames, self.ep.key)
        self.store.write = bool(write)
        self.ep.store = self.store

    def reset(self, init_id, seed):
        if not 0 <= int(init_id) < self.n_init:
            raise IndexError("initial state %d does not exist" % int(init_id))
        maker = CosmosEpisode if self.suite == "robocasa" else Episode365
        self.build_episode(maker.recipe_for(self.task, init_id))   # a reset always builds a new simulator
        self.attach_store(True)
        self.success_flag, self.read = False, None

    def sample_init(self, seed):
        raise NotImplementedError("the RoboCasa adapter gives the %d initial states of a task and draws no others "
                                  "(base --fresh and the fixing measure are not available on these suites)"
                                  % self.n_init)

    def reset_to(self, init_state, seed):
        self.sample_init(seed)

    def step(self, action):
        self.success_flag, self.read = self.ep.step(action), None

    def success(self):
        return self.success_flag

    # ------------------------------------------------------------------------------------------ exact state
    def snapshot(self):
        return self.ep.snapshot(self.success_flag)

    def restore(self, snap):
        ep = self.ep
        if ep is None or ep.recipe != snap["recipe"] or ep.key != snap["scene"]:
            ep = self.build_episode(snap["recipe"])
            if (ep.key, ep.init_fp) != (snap["scene"], snap["init_fp"]):
                raise RuntimeError(
                    "the scene rebuilt for initial state %s is %s with initial state %s, the snapshot's is %s with "
                    "%s: the snapshot comes from another version of the simulator or of its assets, or from a "
                    "machine with another linear-algebra kernel (nwyt/runtime/blas.py)" % (
                        snap["recipe"].get("k"), ep.key, ep.init_fp, snap["scene"], snap["init_fp"]))
        self.attach_store(False)
        ep.restore(snap)
        self.success_flag, self.read = bool(snap.get("success", False)), None

    # ---------------------------------------------------------------------------------- what the measures read
    def readings(self):
        if self.read is None:
            self.read = self.ep.quantities(self.success_flag)
        return self.read

    def privileged(self):
        return self.readings()[0]

    def hand_position(self):
        return self.readings()[1]

    def contact_mask(self):
        return self.readings()[2]

    def nearest(self):
        return self.readings()[3]

    # -------------------------------------------------------------------------------------- what the policy sees
    def frame(self, drawable=True):
        return self.ep.render_state() if drawable else None

    def observe(self, frames):
        current = self.ep.item()
        return [current] + [current if f is frames[0] else self.ep.item_at(f) for f in frames[1:]]

    def close(self):
        if self.ep is not None:
            self.ep.close()
            self.ep = None


def build(suite, task_id, render="gpu", device=0, images="", frames=""):
    if suite not in SPECS:
        raise ValueError("unknown RoboCasa suite %r" % (suite,))
    if suite == "robocasa365":
        # numba's optimizer fails on robosuite's compiled transforms in some builds of LLVM; without optimization
        # they compile everywhere, and they use no fast-math, so the arithmetic is the same
        os.environ["NUMBA_OPT"] = "0"
    return RoboCasaAdapter(suite, str(task_id), images=images, frames=frames, render=render)
