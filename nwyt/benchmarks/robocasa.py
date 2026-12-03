"""RoboCasa and RoboCasa365: tasks, phase rules and push of the breaking measure (paper Secs. S2.2 and S3.10).

Two suites share these rules.  They differ in the simulator code and in how an initial state is built
(nwyt/envs/robocasa.py), in the tasks, and in the step limit of a task.

    robocasa      ten kitchen tasks of the RoboCasa version that the Cosmos Policy evaluation uses
    robocasa365   eight tasks of RoboCasa365 (RoboCasa 1.0.1), scenes of the pretraining split

Every task has a kind.  It says what the hand has to reach (the target) and which event stands for the grasp:

    pnp            pick and place: the target is the task object
    grasp_fixture  a handle or a knob of a fixture is grasped and moved: the target is that part
    push, press    a part of a fixture is pushed or pressed without closing the gripper: the target is that part

The rules read the base run of one initial state, as nwyt/phases.py does:

    actions   [T, 7 or 12] executed actions; dim 6 is the gripper command (> 0 = close)
    nearest   [T] surface distance (m) from the finger pads to the target before each step
    priv      [T + 1, D] privileged state; the rules read the columns touch:obj, touch:part, touch:fixture (the
              gripper touches the task object, the target part, the target fixture) and goal:core (the success
              condition of the task without its clause that the gripper has moved away)
    queries   [(step, chunk)] steps at which the policy was queried

What differs from the LIBERO rules: distances are measured to the target only; a step is free motion only if the
gripper also touches neither the target nor its fixture; where no closure occurs near the target (push and press
tasks, and runs of a grasp_fixture task that move the part with open fingers) the first contact of the gripper
with the target takes the place of the grasp onset; a release counts when goal:core, false at the grasp before it,
holds 15 steps later.  Only pnp tasks have a release start.  Steps are control steps at 20 Hz.
"""
from __future__ import annotations

import numpy as np

from ..phases import APPROACH_LEAD, DELAY, NEAR, ONSET_SLACK, PLACE_WINDOW
from ..seeds import keyed_rng

SUITES = ("robocasa", "robocasa365")
TASKS = {
    "robocasa": {
        "PnPCounterToCab": "pnp", "PnPCabToCounter": "pnp", "PnPCounterToSink": "pnp", "PnPSinkToCounter": "pnp",
        "CoffeeServeMug": "pnp", "OpenDrawer": "grasp_fixture", "OpenSingleDoor": "grasp_fixture",
        "TurnOnStove": "grasp_fixture", "TurnOnMicrowave": "press", "TurnOnSinkFaucet": "push"},
    "robocasa365": {
        "PickPlaceCounterToCabinet": "pnp", "PickPlaceCounterToStove": "pnp", "PickPlaceDrawerToCounter": "pnp",
        "PickPlaceSinkToCounter": "pnp", "OpenCabinet": "grasp_fixture", "OpenDrawer": "grasp_fixture",
        "OpenStandMixerHead": "grasp_fixture", "CloseFridge": "push"},
}
# step limit of an episode; robocasa: as in the Cosmos Policy evaluation, robocasa365: read from the simulator
HORIZON = {"robocasa": {"CoffeeServeMug": 600, "PnPCounterToSink": 700}}
DEFAULT_HORIZON = 500
N_INIT = 50
# horizontal push on the first four executed actions of a chunk; 1.0 moves the commanded arm position by 5 cm per
# step, and the paper ran both sizes
PUSH = {"steps": 4, "directions": ("+x", "-x", "+y", "-y"), "sizes": (0.5, 1.0), "prefix": "P"}
# a simulator worker holds the scene of one initial state, and building another takes several seconds: the branches
# of an initial state are handed to the workers that hold its scene
KEEP_WORKER_ON_INIT = True


def horizon(suite, task):
    """Step limit of a robocasa task (the simulator knows those of robocasa365)."""
    return HORIZON[suite].get(task, DEFAULT_HORIZON)


def _onsets(flags):
    return [t for t in range(len(flags)) if flags[t] and (t == 0 or not flags[t - 1])]


def events(rec, priv_names, kind):
    """Onsets and free-motion steps of one base run.

    g: the first grasp onset (a closure onset with the target within NEAR at some step within ONSET_SLACK of it),
    or the first contact with the target where the kind or the run has no such closure; `onset` says which.
    r: the first release onset after g that completes a placement (pnp only)."""
    acts = np.asarray(rec["actions"], np.float32)
    T = len(acts)
    col = {name: k for k, name in enumerate(priv_names)}
    priv = np.asarray(rec["priv"], np.float32)
    dist = [float(d) for d in rec["nearest"][:T]]
    touch_target = priv[:T, col["touch:obj" if kind == "pnp" else "touch:part"]] > 0.5
    touch_any = (priv[:T, [col["touch:obj"], col["touch:part"], col["touch:fixture"]]] > 0.5).any(axis=1)
    core = priv[:T + 1, col["goal:core"]] > 0.5
    close = [bool(a > 0) for a in acts[:, 6]]
    near = [d <= NEAR for d in dist] + [False] * (ONSET_SLACK + 1)
    grasp_on = [t for t in _onsets(close) if any(near[max(0, t - ONSET_SLACK): t + ONSET_SLACK + 1])]
    contact_on = _onsets(list(touch_target))
    release_on = [t for t in range(1, T) if close[t - 1] and not close[t]]
    place_on = []
    if kind == "pnp":
        for r in release_on:
            before = [g for g in grasp_on if g < r]
            if before and not core[before[-1]] and core[min(r + PLACE_WINDOW, T)]:
                place_on.append(r)
    if kind in ("pnp", "grasp_fixture") and grasp_on:
        interact_on, onset = grasp_on, "grasp"
    elif kind != "pnp" and contact_on:
        interact_on, onset = contact_on, "contact"
    else:
        interact_on, onset = [], None
    g = interact_on[0] if interact_on else None
    r = next((x for x in place_on if g is not None and x > g), None)
    if kind in ("pnp", "grasp_fixture"):
        free = [dist[t] > NEAR and not touch_any[t] and not close[t] for t in range(T)]
    else:  # the gripper command is ignored: a pressing policy may keep the fist closed from the start
        free = [dist[t] > NEAR and not touch_any[t] for t in range(T)]
    return {"T": T, "g": g, "r": r, "onset": onset, "free": free, "close": close, "grasp_on": grasp_on,
            "contact_on": contact_on, "release_on": release_on, "place_on": place_on}


def run_name(suite, policy):
    """Name under which the paper's runs drew the free-motion start of a policy on a suite."""
    return policy + "_365" if suite == "robocasa365" else policy


def breaking_starts(rec, priv_names, exec_steps, rng_key):
    """Start step of each phase on one base run (None where the phase does not occur), and the events.

    rng_key is (suite, policy, task, initial state).  free: drawn among the query steps whose next
    exec_steps + DELAY steps are all free motion and end at or before g; approach: the last query step at or before
    g - 10; grasp: the query step nearest to g; release: the query step nearest to r (the earlier one on a tie)."""
    suite, policy, task, init = rng_key
    ev = events(rec, priv_names, TASKS[suite][task])
    T, g, r, free = ev["T"], ev["g"], ev["r"], ev["free"]
    qs = sorted(int(t) for t, _ in rec["queries"])
    seg = int(exec_steps) + DELAY
    hi = g if g is not None else T
    free_q = [s for s in qs if s + seg <= hi and all(free[s: s + seg])]
    out = {"free": int(keyed_rng(run_name(suite, policy), task, init).choice(free_q)) if free_q else None,
           "approach": None, "grasp": None, "release": None}
    if g is not None:
        app = [s for s in qs if s <= g - APPROACH_LEAD]
        out["approach"] = max(app) if app else None
        out["grasp"] = min(qs, key=lambda s: (abs(s - g), s))
    if r is not None:
        out["release"] = min(qs, key=lambda s: (abs(s - r), s))
    info = {"T": T, "g": g, "r": r, "n_free": len(free_q), "onset": ev["onset"], "success": bool(rec["success"])}
    return out, info
