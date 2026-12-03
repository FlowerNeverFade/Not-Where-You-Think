"""The LIBERO phase rules and push for a benchmark with another control rate and action space (paper Sec. S3.10).

VLABench and SimplerEnv take the starts of the breaking measure as LIBERO does (nwyt/phases.py), with the time
constants converted to steps of their control rate.  Their policies command targets in metres, so a push is an
offset of the commanded position in metres instead of a share of the action range.  A benchmark module
(nwyt/benchmarks/vlabench.py, simplerenv.py) states its constants and calls `breaking_starts` and `offset_xy`.

The rules read the unpushed base run of one initial state:

    length    T, number of executed steps
    actions   [T, 7] commanded actions; `closed` says for each whether it commands a closed gripper
    nearest   [T] distance (m) from the hand to the nearest object before each step
    priv      [T + 1, D] privileged state; the rules read the column of the placement goal (1 = true)
    queries   [(step, chunk)] steps at which the policy was queried
"""
from __future__ import annotations

import numpy as np

from ..seeds import keyed_rng

XY = {"+x": (1.0, 0.0), "-x": (-1.0, 0.0), "+y": (0.0, 1.0), "-y": (0.0, -1.0)}


def events(rec, priv_names, closed, near, onset_slack, place_window, place_goal):
    """g: the first grasp onset, a closure onset with an object within `near` at some step within `onset_slack` of
    it.  r: the first release onset after g that completes a placement: the goal `place_goal`, false at g, holds
    `place_window` steps later (or at the end of the episode)."""
    T = int(rec["length"])
    close = [bool(c) for c in closed[:T]]
    dist = [float(d) for d in rec["nearest"][:T]]
    is_near = [d <= near for d in dist] + [False] * (onset_slack + 1)
    grasp_on = [t for t in range(T) if close[t] and (t == 0 or not close[t - 1])
                and any(is_near[max(0, t - onset_slack): t + onset_slack + 1])]
    release_on = [t for t in range(1, T) if close[t - 1] and not close[t]]
    g = grasp_on[0] if grasp_on else None
    r = None
    if g is not None and place_goal in priv_names:
        k = list(priv_names).index(place_goal)
        priv = np.asarray(rec["priv"], np.float32)
        for rr in release_on:
            if rr <= g:
                continue
            if priv[g, k] < 0.5 and priv[min(rr + place_window, T), k] > 0.5:
                r = rr
                break
    return {"T": T, "g": g, "r": r, "close": close, "nearest": dist, "grasp_on": grasp_on, "release_on": release_on}


def breaking_starts(rec, priv_names, exec_steps, rng_key, closed, near, onset_slack, delay, approach_lead,
                    place_window, place_goal):
    """Start step of each phase on one base run (None where the phase does not occur), and the events.

    Every start is a query step of the base run.  free: drawn among the query steps whose next exec_steps + delay
    steps are all free motion and end at or before g (the draw depends only on `rng_key`); approach: the last query
    step at or before g - approach_lead; grasp: the query step nearest to g; release: the query step nearest to r
    (the earlier one on a tie)."""
    ev = events(rec, priv_names, closed, near, onset_slack, place_window, place_goal)
    T, g, r, close, dist = ev["T"], ev["g"], ev["r"], ev["close"], ev["nearest"]
    qs = sorted(int(t) for t, _ in rec["queries"])
    seg = int(exec_steps) + delay
    hi = g if g is not None else T
    free = [s for s in qs if s + seg <= hi and all(dist[t] > near and not close[t] for t in range(s, s + seg))]
    out = {"free": int(keyed_rng(rng_key).choice(free)) if free else None, "approach": None, "grasp": None,
           "release": None}
    if g is not None:
        app = [s for s in qs if s <= g - approach_lead]
        out["approach"] = max(app) if app else None
        out["grasp"] = min(qs, key=lambda s: (abs(s - g), s))
    if r is not None:
        out["release"] = min(qs, key=lambda s: (abs(s - r), s))
    info = {"T": T, "g": g, "r": r, "n_free": len(free), "success": bool(rec["success"])}
    return out, info


def offset_xy(raw_actions, ramp, rest, direction, size, metres):
    """`raw_actions` with a horizontal offset added to the commanded position (dims 0 and 1): action j gets
    ramp[j] * size * metres along `direction`, and the actions after the end of `ramp` get rest * size * metres."""
    out = [np.array(a, np.float32) for a in raw_actions]
    dx, dy = XY[direction]
    for j in range(len(out)):
        w = ramp[j] if j < len(ramp) else rest
        out[j][0] += np.float32(w * size * metres * dx)
        out[j][1] += np.float32(w * size * metres * dy)
    return out
