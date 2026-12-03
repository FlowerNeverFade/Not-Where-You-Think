"""Phase rules on a hand-made base run (paper Secs. 3.1 and S2.2)."""
import numpy as np

from nwyt import phases

NAMES = ["eef_x", "eef_y", "eef_z", "goal:on a t1", "goal:on b t2"]
GOALS = [3, 4]


def make_run(T=200, e=8, g1=60, r1=110, g2=150, r2=185, success=True):
    """Two objects in sequence: closures at g1 and g2, openings at r1 and r2; an object is near the hand from 12
    steps before each closure until the opening."""
    acts = np.zeros((T, 7), np.float32)
    acts[:, 6] = -1.0
    acts[g1:r1, 6] = 1.0
    acts[g2:r2, 6] = 1.0
    nearest = np.full(T, 0.30)
    for g, r in ((g1, r1), (g2, r2)):
        nearest[g - 12: r] = 0.05
    priv = np.zeros((T + 1, len(NAMES)), np.float32)
    priv[r1 + 1:, 3] = 1.0
    if success:
        priv[r2 + 1:, 4] = 1.0
    return {"length": T, "actions": acts, "nearest": list(nearest), "priv": priv, "success": success,
            "queries": [(t, None) for t in range(0, T, e)], "snaps": list(range(T + 1))}


def test_events():
    ev = phases.events(make_run(), NAMES)
    assert (ev["g"], ev["r"]) == (60, 110)
    assert ev["grasp_on"] == [60, 150] and ev["release_on"] == [110, 185]


def test_breaking_starts_are_query_steps():
    rec = make_run()
    starts, info = phases.breaking_starts(rec, NAMES, 8, ("oft", 0, 0))
    queries = {t for t, _ in rec["queries"]}
    assert set(starts.values()) <= queries
    assert starts["approach"] == 48          # the last query step at or before g - 10
    assert starts["grasp"] == 56             # the query step nearest to g = 60 (the earlier one on a tie)
    assert starts["release"] == 112          # the query step nearest to r = 110
    # free motion: its e + 8 steps are all free motion and end at or before g
    s = starts["free"]
    assert s + 16 <= 60 and all(rec["nearest"][t] > phases.NEAR for t in range(s, s + 16))
    assert info["n_free"] == len([q for q in sorted(queries) if q + 16 <= 48])
    # the draw depends only on the key
    assert phases.breaking_starts(rec, NAMES, 8, ("oft", 0, 0))[0]["free"] == s


def test_no_closure_means_no_approach_or_grasp():
    rec = make_run()
    rec["actions"][:, 6] = -1.0
    starts, info = phases.breaking_starts(rec, NAMES, 8, ("oft", 0, 1))
    assert info["g"] is None and starts["approach"] is None and starts["grasp"] is None
    assert starts["free"] is not None


def test_fixing_windows():
    rec = make_run()
    st = phases.structure(rec, GOALS)
    assert (st["c1"], st["r1"], st["g1s"], st["g2s"]) == (111, 110, [60], [150])
    free1, rule = phases.window_starts(rec, "FREE1", GOALS)
    assert rule == "free_geometric" and max(free1) + 16 <= 48
    free2, _ = phases.window_starts(rec, "FREE2", GOALS)
    assert min(free2) >= 112 and max(free2) + 16 <= 138
    assert phases.window_starts(rec, "GRASP1", GOALS)[0] == [52]      # centered on the onset
    assert phases.window_starts(rec, "GRASP2", GOALS)[0] == [142]
    assert phases.window_starts(rec, "REL1", GOALS)[0] == [102]
    assert phases.window_starts(rec, "FAR1", GOALS)[0] == [28]        # [g - 32, g - 16)
    assert phases.window_starts(rec, "TRANS2", GOALS)[0] == [166]     # [g + 16, g + 32)
    carry, rule = phases.window_starts(rec, "CARRY1", GOALS)
    assert rule == "holding" and min(carry) >= 60 + 16 - 8 and max(carry) + 16 <= 110 + 8
    assert phases.window_starts(rec, "ALL", GOALS) == ([0], "all")


def test_failure_stage_and_resume_point():
    rec = make_run(success=False)
    assert phases.failure_stage(rec, GOALS) == "fail_subtask2"
    rec["priv"][:, 3] = 0.0
    assert phases.failure_stage(rec, GOALS) == "fail_subtask1"
    rec = make_run()
    rec["queries"] = [(t, np.arange(8 * 7, dtype=np.float32).reshape(8, 7) + t) for t in range(0, 200, 8)]
    s, snap, queue0, hist = phases.resume_point(rec, 43, 8)
    assert (s, snap) == (43, 43) and len(queue0) == 5 and hist is None   # the rest of the chunk queried at 40
    assert np.array_equal(queue0[0], rec["queries"][5][1][3])
    # at a query step the whole chunk queried there is queued, so the continuation repeats the base run
    queue0 = phases.resume_point(rec, 48, 8)[2]
    assert len(queue0) == 8 and np.array_equal(queue0[0], rec["queries"][6][1][0])
