"""Camera images drawn on demand (render = "cpu").

robosuite draws every camera at every control step.  The measures need images only at the steps where the policy is
queried, so with on-demand drawing the camera observables are switched off and a picture is drawn from the scene
state at the moment a policy reads it (for history frames: from the state of their step).  The pictures are made with
the same calls as robosuite 1.4's MjRenderContext.render + read_pixels, in one GL context per worker, on the EGL
device given by MUJOCO_EGL_DEVICE_ID.  With Mesa's software rasterizer as that device the drawing needs no GPU and
does not interfere with a policy computing on the same card.  Every other observation is unchanged.

robosuite's own render context calls mj_forward once when it is created (at every reset), which refines the
constraint solver's warm start.  The stand-in below does the same, so that an episode has the same simulated states
under both renderers.  forward_at_creation(False) switches that off (the paper's runs with this renderer: "renderer"
in nwyt/envs/libero.py).
"""
from __future__ import annotations

import collections
import hashlib

import numpy as np

MAX_SCENES = 4   # compiled models kept (least recently used dropped first)
_DRAWER = None
_FORWARD = True  # the stand-in context runs mj_forward when it is created, as robosuite's own context does


def forward_at_creation(on):
    global _FORWARD
    _FORWARD = bool(on)


class Scene:
    """One compiled model with the objects robosuite's MjRenderContext holds (scene, camera, options, context)."""

    def __init__(self, xml, gl):
        import mujoco
        self.mj, self.gl = mujoco, gl
        gl.make_current()
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.scn = mujoco.MjvScene(self.model, maxgeom=1000)
        self.cam = mujoco.MjvCamera()
        self.cam.fixedcamid = 0
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self.vopt = mujoco.MjvOption()
        self.pert = mujoco.MjvPerturb()
        self.pert.active = 0
        self.pert.select = 0
        self.pert.skinselect = -1
        self._make_context()

    def _make_context(self):
        mujoco = self.mj
        self.con = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_150)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.con)

    def render(self, state, cams, vopt):
        mujoco = self.mj
        self.gl.make_current()
        m, d = self.model, self.data
        for name, value in state["model"].items():
            getattr(m, name)[...] = value
        for name, value in state["data"].items():
            getattr(d, name)[...] = value
        mujoco.mj_forward(m, d)  # positions, cameras and lights of this state
        for name, value in vopt.items():
            if isinstance(value, list):
                getattr(self.vopt, name)[...] = value
            else:
                setattr(self.vopt, name, value)
        out = []
        for cam_id, width, height in cams:
            viewport = mujoco.MjrRect(0, 0, width, height)
            if width > self.con.offWidth or height > self.con.offHeight:
                m.vis.global_.offwidth = max(width, m.vis.global_.offwidth)
                m.vis.global_.offheight = max(height, m.vis.global_.offheight)
                self.con.free()
                self._make_context()
            self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE if cam_id == -1 else mujoco.mjtCamera.mjCAMERA_FIXED
            self.cam.fixedcamid = cam_id
            mujoco.mjv_updateScene(m, d, self.vopt, self.pert, self.cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn)
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.con)  # the scenes share the GL context
            mujoco.mjr_render(viewport=viewport, scn=self.scn, con=self.con)
            rgb = np.empty((height, width, 3), dtype=np.uint8)
            mujoco.mjr_readPixels(rgb=rgb, depth=None, viewport=viewport, con=self.con)
            out.append(rgb)
        return out

    def free(self):
        self.gl.make_current()
        self.con.free()


def _vopt_values(vopt):
    """The fields of an MjvOption as plain values (robosuite sets the geom groups per environment)."""
    out = {}
    for name in dir(vopt):
        if name.startswith("_"):
            continue
        value = getattr(vopt, name)
        if isinstance(value, np.ndarray):
            out[name] = value.tolist()
        elif isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            out[name] = int(value)
    return out


class Drawer:
    # what a picture depends on beyond the compiled model: fixture placement (set at reset, restored from
    # snapshots), site colors (robosuite hides sites at reset, LIBERO toggles the stove flame) and the pose
    MODEL_FIELDS = ("body_pos", "body_quat", "site_rgba")
    DATA_FIELDS = ("qpos", "qvel", "act", "mocap_pos", "mocap_quat")

    def __init__(self):
        from robosuite.renderers.context.egl_context import EGLGLContext
        self.gl = EGLGLContext(max_width=640, max_height=480, device_id=-1)  # on MUJOCO_EGL_DEVICE_ID
        self.gl.make_current()
        self.xml = {}                              # model key -> MJCF text
        self.scenes = collections.OrderedDict()    # model key -> Scene

    def state(self, sim):
        """The scene state of `sim` now."""
        self.xml.setdefault(sim.xml_key, sim.xml_text)
        m, d = sim.model._model, sim.data._data
        return {"key": sim.xml_key, "model": {f: np.array(getattr(m, f)) for f in self.MODEL_FIELDS},
                "data": {f: np.array(getattr(d, f)) for f in self.DATA_FIELDS}}

    def render(self, states, cams, vopt):
        """[[rgb per camera] per state], as MjSim.render(camera_name=..., width, height) returns it."""
        out = []
        for s in states:
            key = s["key"]
            if key not in self.scenes:
                while len(self.scenes) >= MAX_SCENES:
                    self.scenes.popitem(last=False)[1].free()
                self.scenes[key] = Scene(self.xml[key], self.gl)
            self.scenes.move_to_end(key)
            out.append(self.scenes[key].render(s, cams, vopt))
        return out

    def camera_images(self, base, states):
        """{camera observable name: image} per state, exactly as robosuite's camera sensors return them."""
        from robosuite import macros
        from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING
        sim = base.sim
        conv = IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]
        names = list(base.camera_names)
        cams = [[int(sim.model.camera_name2id(n)), int(w), int(h)]
                for n, w, h in zip(names, base.camera_widths, base.camera_heights)]
        frames = self.render(states, cams, _vopt_values(sim._render_context_offscreen.vopt))
        return [{n + "_image": img[::conv] for n, img in zip(names, imgs)} for imgs in frames]


    def close(self):
        """Free the render contexts while their GL context still exists, then the GL context."""
        for scene in self.scenes.values():
            scene.free()
        self.scenes.clear()
        self.gl.free()


def drawer():
    if _DRAWER is None:
        raise RuntimeError("ondemand.install() must run before the environment is built")
    return _DRAWER


def close():
    global _DRAWER
    if _DRAWER is not None:
        _DRAWER.close()
        _DRAWER = None


def install():
    """Before the environment is built: every MjSim remembers its MJCF text, and robosuite's offscreen render context
    is replaced by a stand-in without a GL context whose direct render calls are answered by the Drawer."""
    global _DRAWER
    if _DRAWER is not None:
        return
    import mujoco
    import robosuite.environments.base as rs_base
    import robosuite.utils.binding_utils as bu

    _DRAWER = Drawer()
    compile_xml = bu.MjSim.from_xml_string.__func__

    def from_xml_string(cls, xml):
        sim = compile_xml(cls, xml)
        sim.xml_text = xml
        sim.xml_key = hashlib.sha256(xml.encode()).hexdigest()
        return sim

    bu.MjSim.from_xml_string = classmethod(from_xml_string)

    class OnDemandRenderContext:
        offscreen = True

        def __init__(self, sim, device_id=-1, max_width=640, max_height=480):
            self.sim = sim
            self.vopt = mujoco.MjvOption()
            self.cam_id = 0
            if _FORWARD:
                sim.forward()
            sim.add_render_context(self)

        def render(self, width, height, camera_id=None, segmentation=False):
            if segmentation:
                raise NotImplementedError("on-demand drawing returns rgb only")
            if camera_id is not None:
                self.cam_id = int(camera_id)

        def read_pixels(self, width, height, depth=False, segmentation=False):
            if depth or segmentation:
                raise NotImplementedError("on-demand drawing returns rgb only")
            cam = [self.cam_id, int(width), int(height)]
            return _DRAWER.render([_DRAWER.state(self.sim)], [cam], _vopt_values(self.vopt))[0][0]

    bu.MjRenderContextOffscreen = OnDemandRenderContext
    rs_base.MjRenderContextOffscreen = OnDemandRenderContext
