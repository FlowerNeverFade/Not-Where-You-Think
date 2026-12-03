"""A toy pick-and-place world: the smallest complete EnvAdapter (numpy only, no simulator, no GPU).

It exists to show the interface and to test the pipeline end to end; it is not a benchmark and none of the paper's
numbers come from it.  A point hand moves one or two blocks to their targets on a table.  The hand follows its
commands like the arm of the paper's Sec. S5.2: each action sets the controller target to the hand position plus
5 cm times the action, and a critically damped controller (stiffness 150, 20 Hz) tracks it.  A closing gripper
holds a block only if the hand is within 1.5 cm of it sideways and 2 cm above it.  `command` changes the controller's
stiffness, moves a block, or lets the fingers pass through a block (the gripper then cannot hold it); a restore or a
reset undoes the first and the last.

suites: toy_one (one block), toy_two (two blocks in sequence; has the two free-motion and two grasp windows of the
fixing measure's 2x2 design).  Task ids pick the layout.
"""
from __future__ import annotations

import math

import numpy as np

from .base import EnvAdapter

DT, STIFFNESS, STEP = 0.05, 150.0, 0.05           # s, 1/s^2, m per action unit
GRASP_XY, GRASP_Z, PLACE_XY = 0.015, 0.02, 0.03   # m
HOVER = 0.15                                      # m, height of the hand at the start
HORIZON = {"toy_one": 120, "toy_two": 240}


def controller_step(stiffness=STIFFNESS):
    """One control step of a critically damped tracker whose target is reset every step (paper Sec. S5.4):
    d' = d + a c + b v,  v' = a2 c + b2 v,  with c the commanded shift and v the velocity times the step."""
    wT = math.sqrt(stiffness) * DT
    e = math.exp(-wT)
    return 1 - (1 + wT) * e, e, wT * wT * e, (1 - wT) * e


A, B, A2, B2 = controller_step()


class ToyAdapter(EnvAdapter):
    def __init__(self, suite, task_id):
        if suite not in HORIZON:
            raise ValueError("unknown toy suite %r" % (suite,))
        self.suite, self.task_id = suite, int(task_id)
        self.n_obj = 1 if suite == "toy_one" else 2
        self.horizon, self.n_init = HORIZON[suite], 50
        self.language = "put %s on its target" % ("the block" if self.n_obj == 1 else "both blocks")
        names = ["eef_x", "eef_y", "eef_z", "aa_x", "aa_y", "aa_z", "grip_l", "grip_r"]
        names += ["block_%d_d%s" % (i, ax) for i in range(self.n_obj) for ax in "xyz"]
        names += ["goal:on block_%d target_%d" % (i, i) for i in range(self.n_obj)]
        self.priv_names = names
        self.coef, self.untouchable = (A, B, A2, B2), -1
        self.reset(0, 0)

    # ---- episodes
    def _layout(self, rng):
        """Block and target positions: blocks on the left half, targets on the right half, at least 8 cm apart."""
        while True:
            blocks = np.column_stack([rng.uniform(-0.20, -0.02, self.n_obj), rng.uniform(-0.15, 0.15, self.n_obj)])
            targets = np.column_stack([rng.uniform(0.05, 0.20, self.n_obj), rng.uniform(-0.15, 0.15, self.n_obj)])
            pts = np.vstack([blocks, targets])
            dist = np.linalg.norm(pts[:, None] - pts[None], axis=-1) + np.eye(len(pts))
            if dist.min() > 0.08:
                return blocks, targets

    def sample_init(self, seed):
        rng = np.random.default_rng([int(seed), self.task_id, self.n_obj])
        blocks, targets = self._layout(rng)
        return np.concatenate([blocks.ravel(), targets.ravel()])

    def reset_to(self, init_state, seed):
        s = np.asarray(init_state, np.float64).reshape(2, self.n_obj, 2)
        self.blocks = np.column_stack([s[0], np.zeros(self.n_obj)])
        self.targets = s[1].copy()
        self.hand = np.array([0.0, 0.0, HOVER])
        self.vel = np.zeros(3)
        self.closed, self.held, self.t = False, -1, 0
        self.coef, self.untouchable = (A, B, A2, B2), -1

    def reset(self, init_id, seed):
        if not 0 <= int(init_id) < self.n_init:
            raise IndexError("initial state %d does not exist" % int(init_id))
        self.reset_to(self.sample_init(1000 + int(init_id)), seed)

    def step(self, action):
        a = np.asarray(action, np.float64)
        c = STEP * a[:3]
        ca, cb, ca2, cb2 = self.coef
        self.hand, self.vel = self.hand + ca * c + cb * self.vel, ca2 * c + cb2 * self.vel
        if self.hand[2] < 0.0:
            self.hand[2], self.vel[2] = 0.0, 0.0
        close = a[6] > 0
        if close and not self.closed:  # the gripper closes: it holds a block only if the hand is on it
            for i in range(self.n_obj):
                d = self.hand - self.blocks[i]
                if np.linalg.norm(d[:2]) <= GRASP_XY and 0.0 <= d[2] <= GRASP_Z and i != self.untouchable:
                    self.held = i
        if not close and self.closed and self.held >= 0:  # the gripper opens: the block drops to the table
            self.blocks[self.held] = [self.hand[0], self.hand[1], 0.0]
            self.held = -1
        self.closed = bool(close)
        if self.held >= 0:
            self.blocks[self.held] = self.hand
        self.t += 1

    def _placed(self):
        return [self.held != i and self.blocks[i, 2] == 0.0
                and np.linalg.norm(self.blocks[i, :2] - self.targets[i]) <= PLACE_XY for i in range(self.n_obj)]

    def success(self):
        return all(self._placed())

    # ---- exact state
    def snapshot(self):
        return {"hand": self.hand.copy(), "vel": self.vel.copy(), "blocks": self.blocks.copy(),
                "targets": self.targets.copy(), "closed": bool(self.closed), "held": int(self.held), "t": int(self.t)}

    def restore(self, snap):
        self.hand, self.vel = np.array(snap["hand"], np.float64), np.array(snap["vel"], np.float64)
        self.blocks, self.targets = np.array(snap["blocks"], np.float64), np.array(snap["targets"], np.float64)
        self.closed, self.held, self.t = bool(snap["closed"]), int(snap["held"]), int(snap["t"])
        self.coef, self.untouchable = (A, B, A2, B2), -1

    # ---- interventions between steps
    def command(self, name, **args):
        if name == "gains":
            self.coef = controller_step(float(args["stiffness"]))
            return {"kp": [float(args["stiffness"])] * 3}
        if name == "gains_reset":
            self.coef = (A, B, A2, B2)
            return {"kp": [STIFFNESS] * 3}
        if name == "collisions_off":
            self.untouchable = -1 if args.get("check") else int(str(args["obj"]).rsplit("_", 1)[1])
            return {"check": bool(args.get("check"))}
        if name == "collisions_on":
            self.untouchable = -1
            return {"penetration_mm": 0.0, "penetrating": 0, "touching": 0}
        if name == "move_object":
            i = int(str(args["obj"]).rsplit("_", 1)[1])
            self.blocks[i] = self.blocks[i] + np.asarray(args["move"], np.float64)
            return {"position": self.blocks[i].copy()}
        if name == "describe":
            return {"kp": [STIFFNESS] * 3, "objects": ["block_%d" % i for i in range(self.n_obj)]}
        raise ValueError("unknown command %r" % (name,))

    # ---- what the measures read
    def hand_position(self):
        return self.hand.astype(np.float32)

    def privileged(self):
        grip = [0.0, 0.0] if self.closed else [0.04, -0.04]
        rel = (self.blocks - self.hand).ravel()
        return np.concatenate([self.hand, np.zeros(3), grip, rel, np.asarray(self._placed(), np.float64)]
                              ).astype(np.float32)

    def nearest(self):
        return float(np.linalg.norm(self.blocks - self.hand, axis=1).min())

    def contact_mask(self):
        return (1 << self.held) if self.held >= 0 else 0

    # ---- what the policy sees
    def frame(self, drawable=True):
        return {"hand": self.hand.astype(np.float32), "blocks": self.blocks.astype(np.float32),
                "targets": self.targets.astype(np.float32), "closed": bool(self.closed),
                "placed": list(self._placed())}

    def observe(self, frames):
        return list(frames)


def build(suite, task_id, render="cpu", device=0):
    return ToyAdapter(suite, task_id)
