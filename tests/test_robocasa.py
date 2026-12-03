"""Phase rules of the RoboCasa suites and the engine's hooks for benchmarks other than LIBERO (numpy only)."""
import numpy as np

from nwyt import benchmarks, config, phases, seeds
from nwyt.benchmarks import robocasa as rules

NAMES = ["eef_x", "eef_y", "eef_z", "dist:obj", "dist:part", "touch:obj", "touch:part", "touch:fixture", "goal:core"]
COL = {n: k for k, n in enumerate(NAMES)}


def record(T, close, dist, touch_obj=(), touch_part=(), core_from=None, queries=8, success=True):
    """A base run of T steps: gripper closed on the steps of `close`, distance to the target per step, contact with
    the task object / target part on the given steps, goal:core true from step core_from on."""
    actions = np.zeros((T, 7), np.float32)
    actions[:, 6] = -1.0
    actions[list(close), 6] = 1.0
    priv = np.zeros((T + 1, len(NAMES)), np.float32)
    priv[list(touch_obj), COL["touch:obj"]] = 1.0
    priv[list(touch_part), COL["touch:part"]] = 1.0
    if core_from is not None:
        priv[core_from:, COL["goal:core"]] = 1.0
    return {"actions": actions, "priv": priv, "nearest": list(dist), "success": success, "length": T,
            "queries": [(t, None) for t in range(0, T, queries)]}


def test_rules_are_chosen_by_suite():
    assert benchmarks.rules("robocasa") is rules and benchmarks.rules("robocasa365") is rules
    assert benchmarks.rules("libero_10") is phases and benchmarks.rules("toy_two") is phases
    assert benchmarks.task("3") == 3 and benchmarks.task("OpenDrawer") == "OpenDrawer"


def test_pick_and_place_starts():
    T = 160
    dist = [0.5] * 60 + [0.10] * 100                       # the hand is near the object from step 60 on
    rec = record(T, close=range(70, 120), dist=dist, touch_obj=range(68, 120), core_from=125)
    starts, info = rules.breaking_starts(rec, NAMES, 8, ("robocasa", "cosmos", "PnPCounterToCab", 0))
    assert (info["g"], info["r"], info["onset"]) == (70, 120, "grasp")
    assert starts["approach"] == 56                        # the last query at or before g - 10
    assert starts["grasp"] == 72 and starts["release"] == 120
    assert starts["free"] in (0, 8, 16, 24, 32, 40) and info["n_free"] == 6   # 16 free steps that end by step 60
    again, _ = rules.breaking_starts(rec, NAMES, 8, ("robocasa", "cosmos", "PnPCounterToCab", 0))
    assert again == starts                                 # the draw depends on the key only


def test_release_needs_the_goal():
    rec = record(160, close=range(70, 120), dist=[0.5] * 60 + [0.10] * 100, touch_obj=range(68, 120))
    starts, info = rules.breaking_starts(rec, NAMES, 8, ("robocasa", "cosmos", "PnPCounterToCab", 0))
    assert info["r"] is None and starts["release"] is None and starts["grasp"] == 72


def test_first_contact_stands_for_the_grasp():
    T = 120
    dist = [0.5] * 50 + [0.05] * 70
    # a push task: the gripper stays open; g is the first contact with the target part
    rec = record(T, close=(), dist=dist, touch_part=range(64, 90))
    starts, info = rules.breaking_starts(rec, NAMES, 8, ("robocasa365", "pi0", "CloseFridge", 3))
    assert (info["g"], info["onset"], info["r"]) == (64, "contact", None)
    assert starts["approach"] == 48 and starts["grasp"] == 64 and starts["release"] is None
    # a handle task without a closure near the handle falls back to the contact; with one, the closure counts
    rec = record(T, close=range(0, 10), dist=dist, touch_part=range(64, 90))
    assert rules.breaking_starts(rec, NAMES, 8, ("robocasa365", "pi0", "OpenDrawer", 3))[1]["onset"] == "contact"
    rec = record(T, close=range(60, 100), dist=dist, touch_part=range(64, 90))
    info = rules.breaking_starts(rec, NAMES, 8, ("robocasa365", "pi0", "OpenDrawer", 3))[1]
    assert (info["g"], info["onset"]) == (60, "grasp")
    # a pick-and-place run without a closure near the object has no start but free motion
    rec = record(T, close=(), dist=dist, touch_obj=range(64, 90))
    starts, info = rules.breaking_starts(rec, NAMES, 8, ("robocasa365", "pi0", "PickPlaceCounterToStove", 3))
    assert info["g"] is None and starts["approach"] is None and starts["free"] is not None


def test_contact_ends_free_motion():
    T = 120
    rec = record(T, close=(), dist=[0.5] * T, touch_part=range(100, 110))
    ev = rules.events(rec, NAMES, "push")
    assert all(ev["free"][:100]) and not any(ev["free"][100:110])
    priv = rec["priv"]
    priv[20:30, COL["touch:fixture"]] = 1.0                # touching the target fixture is not free motion either
    assert not any(rules.events(rec, NAMES, "push")["free"][20:30])


def test_named_tasks_and_suite_entries():
    a, b = seeds.env_seed("fixed", "OpenDrawer", 7), seeds.env_seed("fixed", "CloseFridge", 7)
    assert a == seeds.env_seed("fixed", "OpenDrawer", 7) and a != b and a % 1000 == 7
    assert seeds.env_seed("fixed", 3, 7) == 103007 == seeds.env_seed("fixed", "3", 7)
    cfg = {"policy": {"pi0": {"worker": "a"}, "pi0@robocasa365": {"worker": "b"}}}
    assert config.policy_entry("pi0", cfg, "robocasa365")["worker"] == "b"
    assert config.policy_entry("pi0", cfg, "libero_10")["worker"] == "a"
    assert config.policy_entry("pi0", cfg)["worker"] == "a"
