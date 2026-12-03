"""VLABench: tasks, phase rules and push of the breaking measure (paper Sec. S3.10, "VLABench").

Suite `vlabench`: the ten tasks of the benchmark's Track 1 (in distribution).  A task has 50 stored configurations;
they are its initial states.  The simulator is MuJoCo at 10 Hz, and an action is an absolute end-effector target
(position in metres, Euler angles, gripper) that an inverse-kinematics controller tracks.  pi0 and pi0.5 execute
the first five actions of a chunk.

Phase rules: those of LIBERO (nwyt/phases.py) with the time constants converted to steps at 10 Hz.  The gripper is
commanded closed by a value below 0.1, and a release counts when the task's `contain` condition, false at the
grasp, holds 8 steps later.  The benchmark ends an episode at success, often with the object still in the hand, so
release starts are rare.  `select_painting` presses a button and has no grasp.

Push: an offset of the commanded position, 4 cm per unit of size, half of it in the first step of the chunk and all
of it from the second.  The controller tracks absolute targets, so an offset that is taken away again is undone
before the policy looks; the push of the paper is therefore held to the end of the chunk:

    H2_<dir>_<size>   held: the offset stays on every action up to the next query (the push of the paper's tables)
    P2_<dir>_<size>   removed: the offset is on the first two actions only (python -m nwyt break --push-variant P)
"""
from __future__ import annotations

import numpy as np

from . import converted

SUITES = ("vlabench",)
TASKS = ("select_fruit", "select_toy", "select_mahjong", "insert_flower", "select_book", "select_drink",
         "select_chemistry_tube", "select_poker", "add_condiment", "select_painting")
CONTROL_HZ = 10

NEAR = 0.12          # m; free motion keeps every object farther from the hand than this (as on LIBERO)
ONSET_SLACK = 2      # a closure counts as a grasp onset if an object is within NEAR at some step within 2 of it
DELAY = 4            # 0.4 s: a free-motion start stays in free motion for the chunk and this many steps more
APPROACH_LEAD = 5    # 0.5 s: the approach start is the last query step at or before g - 5
PLACE_WINDOW = 8     # 0.8 s: a release counts when the placement goal holds 8 steps later
LATE = 15            # 1.5 s: free-motion starts this close to the first closure count as late
OPEN_FROM = 0.1      # gripper command from which the fingers open
PLACE_GOAL = "goal:contain"

# a simulator worker keeps the scene of one initial state loaded, and loading another one takes several seconds:
# the branches of an initial state are handed to the workers that have its scene
KEEP_WORKER_ON_INIT = True

PUSH = {"steps": 2, "directions": tuple(converted.XY), "sizes": (1.0, 0.5), "prefix": "H", "variants": ("H", "P"),
        "metres": 0.04}
# share of the offset on the first actions of the chunk, and on every action after them up to the next query
RAMP = {"H": ((0.5,), 1.0), "P": ((0.5, 1.0), 0.0)}


def closed(actions):
    """For each action whether it commands a closed gripper."""
    return np.asarray(actions, np.float32).reshape(-1, 7)[:, 6].astype(np.float64) < OPEN_FROM


def breaking_starts(rec, priv_names, exec_steps, rng_key):
    """Start step of each phase on one base run and the events; rng_key is (suite, policy, task, initial state)."""
    return converted.breaking_starts(rec, priv_names, exec_steps, rng_key, closed(rec["actions"]), NEAR, ONSET_SLACK,
                                     DELAY, APPROACH_LEAD, PLACE_WINDOW, PLACE_GOAL)


def pushed(raw_actions, steps, direction, size, variant="H"):
    """The actions of a chunk with the push added: `size` units of 4 cm along `direction`."""
    if int(steps) != PUSH["steps"]:
        raise ValueError("the VLABench push reaches its full offset at step %d" % PUSH["steps"])
    ramp, rest = RAMP[variant]
    return converted.offset_xy(raw_actions, ramp, rest, direction, size, PUSH["metres"])
