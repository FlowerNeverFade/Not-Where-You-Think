"""Phase rules (paper Secs. 3.1 and S2.2).

All rules read the unperturbed base run of one initial state, a dict with

    length    T, number of executed steps
    actions   [T, 7] executed actions; dim 6 is the gripper command (> 0 = close)
    nearest   [T] distance (m) from the hand to the nearest object before each step
    priv      [T + 1, D] privileged state before each step and after the last; `goal_idx` are the columns that hold
              the task's goal predicates (1 = true)
    queries   [(step, chunk)] steps at which the policy was queried

Steps are control steps (LIBERO: 20 Hz, so 16 steps = 0.8 s).
"""
from __future__ import annotations

import numpy as np

from .seeds import keyed_rng

NEAR = 0.12            # m; free motion keeps every object farther from the hand than this
ONSET_SLACK = 3        # a closure counts as a grasp onset if an object is within NEAR at some step within 3 of it
HOLD = 10              # a subtask is complete when its goal predicate becomes true and stays true for 10 steps
PLACE_WINDOW = 15      # a release counts when a placement goal holds 15 steps later
APPROACH_LEAD = 10     # the approach start is the last query step at or before g - 10
DELAY = 8              # steps that the delayed-feedback branches replay after the chunk
WINDOW = 16            # steps of a fixing window

BREAKING_PHASES = ("free", "approach", "grasp", "release")
CORE_WINDOWS = ("FREE1", "GRASP1", "CARRY1", "REL1", "FREE2", "GRASP2", "RANDOM")
# finer windows (Sec. 4.3): 16 steps at fixed offsets from a grasp or release onset o of object 1 or 2
#   FAR [o-32, o-16)   APP [o-16, o)   GRASP / REL [o-8, o+8)   LIFT / LEAVE [o, o+16)   TRANS / EXIT [o+16, o+32)
#   PLACE [r-16, r)    LATECARRY1 [r1-32, r1-16)
FINE_WINDOWS = ("FAR1", "APP1", "LIFT1", "TRANS1", "LATECARRY1", "PLACE1", "LEAVE1", "EXIT1",
                "FAR2", "APP2", "LIFT2", "TRANS2", "PLACE2", "REL2", "LEAVE2")
# windows centered on the first onset only (GRASP1 / REL1 / GRASP2 are centered on an onset drawn among re-tries)
FIRST_WINDOWS = ("GRASP1F", "REL1F", "GRASP2F")
WINDOWS = CORE_WINDOWS + ("ALL",) + FINE_WINDOWS + FIRST_WINDOWS


def structure(rec, goal_idx):
    """Grasp onsets, release onsets and subtask completions of one base run."""
    T = int(rec["length"])
    acts = np.asarray(rec["actions"], np.float32).reshape(-1, 7)
    close = acts[:, 6] > 0
    near = [d is not None and float(d) <= NEAR for d in (rec.get("nearest") or [])] + [False] * T
    grasp_on = [t for t in range(T) if close[t] and (t == 0 or not close[t - 1])
                and any(near[max(0, t - ONSET_SLACK): t + ONSET_SLACK + 1])]
    release_on = [t for t in range(1, T) if close[t - 1] and not close[t]]
    goals = np.asarray(rec["priv"], np.float32)[:, goal_idx] > 0.5 if goal_idx else np.zeros((T + 1, 0), bool)
    comps = []
    for j in range(goals.shape[1]):
        col = goals[:, j]
        # first rising edge that holds; a goal that is already true at step 0 is not a subtask unless it is undone
        # and redone (the stove of LIBERO-Long task 8 is on from the start)
        for t in range(1, len(col)):
            if col[t] and not col[t - 1] and col[t: t + HOLD].all():
                comps.append(t)
                break
    comps.sort()
    c1 = comps[0] if comps else None
    c2 = comps[1] if len(comps) > 1 else None
    r1 = max([r for r in release_on if r <= c1 + PLACE_WINDOW], default=None) if c1 is not None else None
    g1s = [g for g in grasp_on if r1 is None or g < r1]
    g2s = [g for g in grasp_on if r1 is not None and g > r1]
    rel1 = [r for r in release_on if g1s and g1s[0] < r and (r1 is None or r <= r1)]
    rel2 = [r for r in release_on if g2s and r > g2s[0]]
    return {"T": T, "close": close, "grasp_on": grasp_on, "release_on": release_on, "c1": c1, "c2": c2, "r1": r1,
            "g1s": g1s, "g2s": g2s, "rel1": rel1, "rel2": rel2, "n_goals": int(goals.shape[1])}


# ----------------------------------------------------------------------------------------------- breaking
def events(rec, priv_names):
    """g: the first grasp onset.  r: the first release onset after g that completes a placement, i.e. an "on" or
    "in" goal that is false at g holds PLACE_WINDOW steps later (or at the end of the episode)."""
    gi = [k for k, n in enumerate(priv_names) if n.startswith("goal:")]
    st = structure(rec, gi)
    T = st["T"]
    g = st["grasp_on"][0] if st["grasp_on"] else None
    r = None
    if g is not None:
        priv = np.asarray(rec["priv"], np.float32)
        place = [k for k in gi if priv_names[k].split(":", 1)[1].split(" ", 1)[0].lower() in ("on", "in")]
        for rr in st["release_on"]:
            if rr <= g:
                continue
            t2 = min(rr + PLACE_WINDOW, T)
            if any(priv[g, k] < 0.5 and priv[t2, k] > 0.5 for k in place):
                r = rr
                break
    return {"T": T, "g": g, "r": r, "close": st["close"], "grasp_on": st["grasp_on"], "release_on": st["release_on"]}


def breaking_starts(rec, priv_names, exec_steps, rng_key):
    """Start step of each phase on one base run (None where the phase does not occur), and the events.

    Every start is a query step of the base run, because a perturbation can start only where the policy queries a
    new chunk.  free: drawn among the query steps whose next exec_steps + DELAY steps are all free motion and end at
    or before g (the draw depends only on `rng_key`); approach: the last query step at or before g - 10; grasp: the
    query step nearest to g; release: the query step nearest to r (the earlier one on a tie).
    """
    ev = events(rec, priv_names)
    T, g, r, close = ev["T"], ev["g"], ev["r"], ev["close"]
    qs = sorted(int(t) for t, _ in rec["queries"])
    near = [float(d) if d is not None else 0.0 for d in rec["nearest"]]
    seg = int(exec_steps) + DELAY
    hi = g if g is not None else T
    free = [s for s in qs if s + seg <= hi and all(near[t] > NEAR and not close[t] for t in range(s, s + seg))]
    out = {"free": int(keyed_rng(rng_key).choice(free)) if free else None, "approach": None, "grasp": None,
           "release": None}
    if g is not None:
        app = [s for s in qs if s <= g - APPROACH_LEAD]
        out["approach"] = max(app) if app else None
        out["grasp"] = min(qs, key=lambda s: (abs(s - g), s))
    if r is not None:
        out["release"] = min(qs, key=lambda s: (abs(s - r), s))
    info = {"T": T, "g": g, "r": r, "n_free": len(free), "success": bool(rec["success"])}
    return out, info


def sweep_starts(info, lo, hi, step):
    """Starts at every step g + k, k = lo, lo + step, ..., hi (push-timing sweep, Sec. S3.10)."""
    g, T = info["g"], int(info["T"])
    return {"t%+d" % k: (g + k if g is not None and 0 <= g + k < T else None) for k in range(lo, hi + 1, step)}


# ------------------------------------------------------------------------------------------------- fixing
def _free_starts(nearest, close, lo, hi, L):
    """Window starts s in [lo, hi - L] whose L steps are all free motion; if there are none, the windows farthest
    from all objects."""
    if hi - lo < L:
        return [], "segment_too_short"
    dist = [float(d) if d is not None else 0.0 for d in nearest] + [0.0] * L
    ok = [dist[t] > NEAR and not close[t] for t in range(len(close))]
    s_all = [s for s in range(lo, hi - L + 1) if all(ok[s: s + L])]
    if s_all:
        return s_all, "free_geometric"
    best, starts = -1.0, []
    for s in range(lo, hi - L + 1):
        m = min(dist[s: s + L])
        if m > best + 1e-9:
            best, starts = m, [s]
        elif abs(m - best) <= 0.01:
            starts.append(s)
    return starts, "farthest_from_objects_%.2fm" % best


def window_starts(rec, window, goal_idx, L=WINDOW):
    """Eligible start steps of a fixing window on one base run, and the rule that gave them ([] = no such window).

    Object 1 is the object of the first completed subtask: grasp onsets before r1 (the last release onset within
    PLACE_WINDOW steps after the first completion) belong to it, those after r1 to object 2.
    """
    st = structure(rec, goal_idx)
    T, half = st["T"], L // 2
    nearest = list(rec.get("nearest") or [])
    clip = lambda xs: sorted({min(max(0, int(x)), max(0, T - 1)) for x in xs})  # noqa: E731
    if window == "ALL":
        return [0], "all"
    if window == "RANDOM":
        return clip(range(0, max(1, T - L + 1))), "uniform"
    if window == "FREE1":
        hi = st["g1s"][0] if st["g1s"] else T
        return _free_starts(nearest, st["close"], 0, hi, L)
    if window == "FREE2":
        if st["r1"] is None:
            return [], "no_subtask1"
        hi = st["g2s"][0] if st["g2s"] else T
        return _free_starts(nearest, st["close"], st["r1"] + 2, hi, L)
    if window in ("GRASP1", "GRASP2"):
        gs = st["g1s"] if window == "GRASP1" else st["g2s"]
        return (clip(g - half for g in gs), "grasp_onset") if gs else ([], "no_grasp")
    if window in ("GRASP1F", "GRASP2F"):
        gs = st["g1s"] if window == "GRASP1F" else st["g2s"]
        return (clip([gs[0] - half]), "first_grasp_onset") if gs else ([], "no_grasp")
    if window == "REL1F":
        return (clip([st["rel1"][0] - half]), "first_release_onset") if st["rel1"] else ([], "no_release")
    if window in ("REL1", "REL2"):
        rs = st["rel1"] if window == "REL1" else st["rel2"]
        return (clip(r - half for r in rs), "release_onset") if rs else ([], "no_release")
    if window == "CARRY1":
        cands = []
        for g in st["g1s"]:
            nxt = min([r for r in st["release_on"] if r > g], default=T)
            cands += [c for c in range(g + L, nxt - half + 1) if st["close"][c - half: c + half].all()]
        return (clip(c - half for c in cands), "holding") if cands else ([], "no_carry")
    if window in ("APP1", "LIFT1", "APP2", "LIFT2"):
        gs = st["g1s"] if window.endswith("1") else st["g2s"]
        off = -L if window.startswith("APP") else 0
        return (clip(g + off for g in gs), "grasp_onset") if gs else ([], "no_grasp")
    if window in ("PLACE1", "LEAVE1", "PLACE2", "LEAVE2"):
        rs = st["rel1"] if window.endswith("1") else st["rel2"]
        off = -L if window.startswith("PLACE") else 0
        return (clip(r + off for r in rs), "release_onset") if rs else ([], "no_release")
    if window in ("FAR1", "TRANS1", "FAR2", "TRANS2", "LATECARRY1", "EXIT1"):
        if window in ("LATECARRY1", "EXIT1"):
            anchors, what = st["rel1"], "release"
        else:
            anchors, what = (st["g1s"] if window.endswith("1") else st["g2s"]), "grasp"
        if not anchors:
            return [], "no_" + what
        off = -2 * L if window.startswith(("FAR", "LATECARRY")) else L
        # a window that would leave the episode is dropped, not clipped
        starts = sorted({a + off for a in anchors if 0 <= a + off and a + off + L <= T})
        return (starts, what + "_onset_%+d" % off) if starts else ([], "out_of_episode")
    raise ValueError("unknown window %r" % (window,))


def failure_stage(rec, goal_idx):
    """"success", or which subtask the base run failed in."""
    if rec["success"]:
        return "success"
    return "fail_subtask1" if structure(rec, goal_idx)["c1"] is None else "fail_subtask2"


# ----------------------------------------------------------------------------------------- resuming a base run
def resume_point(rec, s, exec_steps, n_history=0, history_stride=0):
    """What a rollout needs to continue the base run from step s: the snapshot, the rest of the chunk that the base
    run was executing at s (so that everything before the next query repeats the base run), and the snapshots of
    earlier steps for policies that read history frames."""
    snaps = rec["snaps"]
    s = min(int(s), len(snaps) - 1)
    q_t, q_chunk = max(((t, c) for t, c in rec["queries"] if t <= s), key=lambda x: x[0])
    exec_steps = int(exec_steps)
    queue0 = [np.asarray(a, np.float32) for a in q_chunk[s - q_t: exec_steps]] if s - q_t < exec_steps else []
    hist = None
    if n_history:
        hist = {}
        for j in range(1, int(n_history) + 1):
            tt = max(0, s - j * int(history_stride))
            hist[tt] = snaps[tt]
    return s, snaps[s], queue0, hist
