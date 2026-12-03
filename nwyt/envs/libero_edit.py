"""Changes to a LIBERO scene that no action can make (runs in the simulator environment; paper Secs. S5.6, S5.8).

`LiberoAdapter.command(name, **args)` reaches these operations:

    gains           {stiffness, dims=3}  stiffness of the first `dims` axes of the operational-space controller
                                         (3: the translation), with the damping that keeps its damping ratio
    gains_reset                          the controller's own stiffness and damping again
    collisions_off  {obj, check=False}   the finger geoms stop colliding with the geoms of the object `obj`; every
                                         other pair of geoms keeps its filter.  check: the model's own bits are
                                         written through the same path, which must change nothing
    collisions_on                        the model's own collision bits again; returns how deep a finger is inside
                                         the object at that moment
    move_object     {obj, move}          shift the object's free joint by `move` (m, world frame) without a physics
                                         step and observe the scene again
    describe        {obj=None}           finger and object geoms, their collision bits, the controller's gains

Gains and collision bits are not part of a snapshot: `undo()` puts both back, and the adapter calls it before every
restore and reset.  Python 3.8 syntax.
"""
from __future__ import annotations

import copy

import numpy as np

FINGER_BODY = ("gripper0_", "finger")   # a finger geom belongs to a body named gripper0_...finger...


def split_bits(contype, conaffinity, group_a, group_b):
    """(contype, conaffinity, info) under which no geom of A collides with a geom of B and every other pair of geoms
    keeps its filter.

    MuJoCo lets two geoms i, j collide if (contype_i & conaffinity_j) | (contype_j & conaffinity_i) is not zero.
    Each contype bit b that geoms of A emit moves to a free bit, which the geoms of A that accept b accept as well;
    the same for B with another free bit.  If that loses a pair with a third geom, every geom that accepts b, except
    those of B (of A), accepts the new bit too.  The result is checked over all pairs of geoms: the filter changes
    exactly on the A x B pairs that could collide."""
    ct0, ca0 = np.asarray(contype, np.int64), np.asarray(conaffinity, np.int64)
    n = len(ct0)
    in_a, in_b = np.zeros(n, bool), np.zeros(n, bool)
    in_a[list(group_a)], in_b[list(group_b)] = True, True
    if (in_a & in_b).any():
        raise RuntimeError("the two groups of geoms overlap")
    used = int(np.bitwise_or.reduce(ct0 | ca0)) if n else 0

    def allowed(c, a):
        return ((c[:, None] & a[None, :]) != 0) | ((c[None, :] & a[:, None]) != 0)

    before = allowed(ct0, ca0)
    pairs = (in_a[:, None] & in_b[None, :]) | (in_b[:, None] & in_a[None, :])
    for third in (False, True):
        free = [k for k in range(31) if not (used >> k) & 1]
        ct, ca = ct0.copy(), ca0.copy()
        moved = []
        for k in range(31):
            bit = 1 << k
            if not used & bit:
                continue
            emits, accepts = (ct0 & bit) != 0, (ca0 & bit) != 0
            for group, other in ((in_a, in_b), (in_b, in_a)):
                emitting = group & emits
                if not emitting.any():
                    continue
                if not free:
                    raise RuntimeError("no free collision bit left")
                new = 1 << free.pop(0)
                ct[emitting] = (ct[emitting] & ~bit) | new
                ca[accepts & (~other if third else group)] |= new
                moved.append((bit, new))
        after = allowed(ct, ca)
        if not after[pairs].any() and np.array_equal(after[~pairs], before[~pairs]):
            break
    else:
        raise RuntimeError("no collision bits found that remove only the pairs between the two groups")
    info = {"moved_bits": moved, "third_geoms_changed": third, "pairs_removed": int(before[pairs].sum() // 2),
            "geoms_changed": int(((ct != ct0) | (ca != ca0)).sum()), "pairs_checked": int(n * (n - 1) // 2)}
    return ct.astype(np.asarray(contype).dtype), ca.astype(np.asarray(conaffinity).dtype), info


class Edits:
    """The changes of one LiberoAdapter.  The values to return to are read when the first command arrives; nothing
    but a command changes them."""

    def __init__(self, adapter):
        self.adapter = adapter
        sim, model, _ = self._handles()
        robot = adapter.base.robots[0]
        self.kp0 = np.array(robot.controller.kp, copy=True)
        self.kd0 = np.array(robot.controller.kd, copy=True)
        self.damping_ratio = (getattr(robot, "controller_config", None) or {}).get("damping_ratio", 1)
        self.kd_formula = bool(np.array_equal(2 * np.sqrt(self.kp0) * self.damping_ratio, self.kd0))
        self.ct0 = np.array(model.geom_contype, copy=True)
        self.ca0 = np.array(model.geom_conaffinity, copy=True)
        self.body_ct0 = np.array(model.body_contype, copy=True)
        self.body_ca0 = np.array(model.body_conaffinity, copy=True)
        self.geom_body = np.asarray(model.geom_bodyid).copy()
        self.body_names = [str(sim.model.body_id2name(b) or "") for b in range(int(model.nbody))]
        live = (self.ct0 != 0) | (self.ca0 != 0)
        self.fingers = [g for g in range(int(model.ngeom)) if live[g]
                        and self.body_names[self.geom_body[g]].startswith(FINGER_BODY[0])
                        and FINGER_BODY[1] in self.body_names[self.geom_body[g]]]
        cat = adapter._geom_cat
        self.objects = {o: [g for g in range(int(model.ngeom)) if live[g] and int(cat[g]) == i]
                        for i, o in enumerate(adapter.objects)}
        self.bits = {}
        self.gains_changed = False
        self.off_object = None     # the object whose collisions with the fingers are off

    def _handles(self):
        sim = self.adapter.env.sim
        model = sim.model._model if hasattr(sim.model, "_model") else sim.model
        data = sim.data._data if hasattr(sim.data, "_data") else sim.data
        return sim, model, data

    def _controller(self):
        return self.adapter.base.robots[0].controller

    def run(self, name, **args):
        if name not in ("gains", "gains_reset", "collisions_off", "collisions_on", "move_object", "describe"):
            raise ValueError("unknown command %r" % (name,))
        return getattr(self, name)(**args)

    # ------------------------------------------------------------------------------------------------- undo
    def undo(self):
        """Gains and collision bits back to the values of the model, if a command changed them; checked."""
        if not self.gains_changed and self.off_object is None:
            return
        _, model, _ = self._handles()
        controller = self._controller()
        controller.kp, controller.kd = self.kp0.copy(), self.kd0.copy()
        model.geom_contype[:] = self.ct0
        model.geom_conaffinity[:] = self.ca0
        self.gains_changed, self.off_object = False, None
        same = (np.array_equal(np.asarray(controller.kp), self.kp0)
                and np.asarray(controller.kp).dtype == self.kp0.dtype
                and np.array_equal(np.asarray(controller.kd), self.kd0)
                and np.asarray(controller.kd).dtype == self.kd0.dtype
                and np.array_equal(np.asarray(model.geom_contype), self.ct0)
                and np.array_equal(np.asarray(model.geom_conaffinity), self.ca0)
                and np.array_equal(np.asarray(model.body_contype), self.body_ct0)
                and np.array_equal(np.asarray(model.body_conaffinity), self.body_ca0))
        if not same:
            raise RuntimeError("gains or collision bits differ from the model's own after they were put back")

    # ----------------------------------------------------------------------------------------------- controller
    def gains(self, stiffness, dims=3):
        if not self.kd_formula:
            raise RuntimeError("2 sqrt(stiffness) x damping ratio does not give the controller's own damping")
        controller = self._controller()
        kp = self.kp0.copy()
        kp[:int(dims)] = stiffness
        controller.kp = kp
        controller.kd = 2 * np.sqrt(kp) * self.damping_ratio   # robosuite's rule for the damping
        self.gains_changed = True
        return {"kp": np.asarray(controller.kp).tolist(), "kd": np.asarray(controller.kd).tolist()}

    def gains_reset(self):
        controller = self._controller()
        controller.kp, controller.kd = self.kp0.copy(), self.kd0.copy()
        self.gains_changed = False
        return {"kp": np.asarray(controller.kp).tolist(), "kd": np.asarray(controller.kd).tolist()}

    # ----------------------------------------------------------------------------------------------- collisions
    def _split(self, obj):
        if obj not in self.bits:
            if obj not in self.objects:
                raise ValueError("no object %r (have: %s)" % (obj, ", ".join(self.objects)))
            fingers, geoms = self.fingers, self.objects[obj]
            if not fingers or not geoms:
                raise RuntimeError("%d finger and %d %s collision geoms" % (len(fingers), len(geoms), obj))
            self.bits[obj] = split_bits(self.ct0, self.ca0, fingers, geoms)
        return self.bits[obj]

    def collisions_off(self, obj, check=False):
        _, model, _ = self._handles()
        ct, ca, _ = self._split(obj)
        if check:
            ct, ca = self.ct0, self.ca0
        model.geom_contype[:] = ct
        model.geom_conaffinity[:] = ca
        self.off_object = obj
        changed = (np.asarray(model.geom_contype) != self.ct0) | (np.asarray(model.geom_conaffinity) != self.ca0)
        return {"fingers": len(self.fingers), "object_geoms": len(self.objects[obj]), "check": bool(check),
                "geoms_changed": int(changed.sum())}

    def collisions_on(self):
        """The model's own bits again.  The deepest penetration of a finger into the object is measured on a copy of
        the simulation data (mj_forward there, with the model's own bits); the running data is not touched."""
        import mujoco
        _, model, data = self._handles()
        obj = self.off_object
        model.geom_contype[:] = self.ct0
        model.geom_conaffinity[:] = self.ca0
        self.off_object = None
        if obj is None:
            return {"penetration_mm": None, "penetrating": 0, "touching": 0}
        probe = copy.copy(data)
        if probe is data or not isinstance(probe, mujoco.MjData):
            raise RuntimeError("the copy of the simulation data is not a separate MjData")
        mujoco.mj_forward(model, probe)
        fingers, geoms = set(self.fingers), set(self.objects[obj])
        n = int(probe.ncon)
        depth, penetrating, touching = 0.0, 0, 0
        if n:
            geom1 = np.asarray(probe.contact.geom1)[:n]
            geom2 = np.asarray(probe.contact.geom2)[:n]
            dist = np.asarray(probe.contact.dist)[:n]
            for a, b, d in zip(geom1, geom2, dist):
                if (int(a) in fingers and int(b) in geoms) or (int(a) in geoms and int(b) in fingers):
                    touching += 1
                    if d < 0:
                        penetrating += 1
                        depth = max(depth, -float(d))
        return {"penetration_mm": 1000.0 * depth, "penetrating": penetrating, "touching": touching}

    # --------------------------------------------------------------------------------------------------- objects
    def _free_joint(self, obj):
        model = self.adapter.env.sim.model
        for name in model.joint_names:
            if not str(name).startswith(obj):
                continue
            addr = model.get_joint_qpos_addr(name)
            if isinstance(addr, tuple) and addr[1] - addr[0] == 7:
                return int(addr[0])
        raise ValueError("no free joint for %s" % obj)

    def move_object(self, obj, move):
        sim = self.adapter.env.sim
        addr = self._free_joint(obj)
        if any(float(v) != 0.0 for v in move):
            sim.data.qpos[addr: addr + 3] = sim.data.qpos[addr: addr + 3] + np.asarray(move, dtype=np.float64)
            sim.forward()
        self.adapter._observe()
        return {"position": np.asarray(sim.data.qpos[addr: addr + 3], np.float64).copy()}

    # -------------------------------------------------------------------------------------------------- describe
    def describe(self, obj=None):
        sim, model, _ = self._handles()
        controller = self._controller()

        def row(g):
            return (str(sim.model.geom_id2name(g) or "geom%d" % g), self.body_names[self.geom_body[g]],
                    int(self.ct0[g]), int(self.ca0[g]))

        out = {"fingers": [row(g) for g in self.fingers], "objects": {o: len(gs) for o, gs in self.objects.items()},
               "contact_pairs": int(model.npair), "contact_excludes": int(model.nexclude),
               "kp": self.kp0.tolist(), "kd": self.kd0.tolist(),
               "damping_ratio": np.asarray(self.damping_ratio).tolist(), "kd_formula": self.kd_formula,
               "controller": type(controller).__name__,
               "impedance_mode": getattr(controller, "impedance_mode", None)}
        if obj is not None:
            ct, ca, info = self._split(obj)
            out["collisions_off"] = dict(info, obj=obj, object_geoms=[row(g) for g in self.objects[obj]],
                                         finger_bits=sorted({(int(ct[g]), int(ca[g])) for g in self.fingers}),
                                         object_bits=sorted({(int(ct[g]), int(ca[g])) for g in self.objects[obj]}))
        return out
