"""SimplerEnv (WidowX): tasks, phase rules and push of the breaking measure (paper Sec. S3.10, "SimplerEnv").

Suite `simplerenv`: four WidowX pick-and-place tasks.  An initial state is a seed: it selects one of the task's
object layouts, and episodes are numbered by it.  The simulator runs at 5 Hz, and an action is a change of the
end-effector target (metres and radians) with a gripper command in [0, 1].  GR00T N1.7 executes the first four
actions of a chunk, and an episode ends at success or after 300 steps (60 s): the settings of the GR00T evaluation
of these tasks.

Phase rules: those of LIBERO (nwyt/phases.py) with the time constants converted to steps at 5 Hz.  The gripper is
commanded closed by a value of at most 0.5 (what the simulator adapter executes as closed), the two objects of the
task (the one to move and the one to put it on) count for the distance to the hand, and a release counts when the
simulator reports the object on its target 4 steps later.

Push: the controller adds each action to its previous target, so an offset added in one step persists.  The push
adds 4 cm per unit of size to the first action of a chunk: P1_<dir>_<size>.
"""
from __future__ import annotations

import numpy as np

from . import converted

SUITES = ("simplerenv",)
TASKS = ("widowx_carrot_on_plate", "widowx_spoon_on_towel", "widowx_put_eggplant_in_basket", "widowx_stack_cube")
CONTROL_HZ = 5
HORIZON = 300        # steps
N_INIT = 10000       # seeds 0 .. N_INIT - 1 are accepted as initial states; the paper ran seeds 0 to 49

NEAR = 0.12          # m; free motion keeps both objects farther from the hand than this (as on LIBERO)
ONSET_SLACK = 1      # a closure counts as a grasp onset if an object is within NEAR at some step within 1 of it
DELAY = 2            # 0.4 s: a free-motion start stays in free motion for the chunk and this many steps more
APPROACH_LEAD = 3    # 0.6 s: the approach start is the last query step at or before g - 3
PLACE_WINDOW = 4     # 0.8 s: a release counts when the placement goal holds 4 steps later
LATE = 8             # 1.6 s: free-motion starts this close to the first closure count as late
OPEN_ABOVE = 0.5     # gripper command above which the fingers open
PLACE_GOAL = "goal:src_on_target"
RUN_SUITE = "simpler_widowx"   # name of this suite in the keys from which the released runs drew their starts

PUSH = {"steps": 1, "directions": tuple(converted.XY), "sizes": (1.0,), "prefix": "P", "metres": 0.04}


def closed(actions):
    """For each action whether it commands a closed gripper."""
    return np.asarray(actions, np.float32).reshape(-1, 7)[:, 6].astype(np.float64) <= OPEN_ABOVE


def breaking_starts(rec, priv_names, exec_steps, rng_key):
    """Start step of each phase on one base run and the events; rng_key is (RUN_SUITE, policy, task, initial
    state)."""
    return converted.breaking_starts(rec, priv_names, exec_steps, rng_key, closed(rec["actions"]), NEAR, ONSET_SLACK,
                                     DELAY, APPROACH_LEAD, PLACE_WINDOW, PLACE_GOAL)


def pushed(raw_actions, steps, direction, size):
    """The actions of a chunk with the push added: `size` units of 4 cm along `direction` on the first action."""
    if int(steps) != PUSH["steps"]:
        raise ValueError("the SimplerEnv push is added to %d action" % PUSH["steps"])
    return converted.offset_xy(raw_actions, (1.0,), 0.0, direction, size, PUSH["metres"])
