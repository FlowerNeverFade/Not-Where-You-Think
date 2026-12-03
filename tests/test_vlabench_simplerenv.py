"""Phase rules and pushes of VLABench and SimplerEnv on hand-made base runs (numpy only; no simulator)."""
import numpy as np

from nwyt import benchmarks, phases
from nwyt.benchmarks import simplerenv, vlabench
from nwyt.breaking.run import start_key


def make_run(rules, T, e, g, r, opened, closed, near_from, goal_from):
    """One object: the gripper is commanded closed from g to r, the object is near the hand from `near_from` on,
    and the placement goal holds from `goal_from` on."""
    acts = np.zeros((T, 7), np.float32)
    acts[:, 6] = opened
    acts[g:r, 6] = closed
    names = ["eef_x", "eef_y", "eef_z", "open", "near", rules.PLACE_GOAL]
    priv = np.zeros((T + 1, len(names)), np.float32)
    priv[goal_from:, 5] = 1.0
    rec = {"length": T, "actions": acts, "nearest": [0.30] * near_from + [0.05] * (T - near_from), "priv": priv,
           "success": True, "queries": [(t, None) for t in range(0, T, e)]}
    return rec, names


def test_rules_of_a_suite():
    assert benchmarks.rules("vlabench") is vlabench and benchmarks.rules("simplerenv") is simplerenv
    assert benchmarks.rules("libero_10") is phases
    assert benchmarks.task("3") == 3 and benchmarks.task("select_fruit") == "select_fruit"
    # what the starts are drawn from: SimplerEnv keeps the suite name of its released runs
    assert start_key("vlabench", "pi0", "select_fruit", 2) == ("vlabench", "pi0", "select_fruit", 2)
    assert start_key("simplerenv", "groot", "widowx_stack_cube", 2)[0] == "simpler_widowx"
    assert start_key("libero_10", "oft", 0, 2) == ("oft", 0, 2) and start_key("toy_two", "toy", 0, 2)[0] == "toy_two"


def test_vlabench_starts():
    rec, names = make_run(vlabench, T=120, e=5, g=62, r=100, opened=1.0, closed=0.0, near_from=50, goal_from=104)
    starts, info = vlabench.breaking_starts(rec, names, 5, ("vlabench", "pi0", "select_fruit", 0))
    assert (info["g"], info["r"]) == (62, 100)
    assert starts["approach"] == 55    # the last query step at or before g - 5
    assert starts["grasp"] == 60       # the query step nearest to g
    assert starts["release"] == 100
    # free motion: the chunk and 4 more steps are free motion, so the start lies at or before step 41
    assert info["n_free"] == 9 and starts["free"] in range(0, 45, 5)
    assert vlabench.breaking_starts(rec, names, 5, ("vlabench", "pi0", "select_fruit", 0))[0] == starts
    # the gripper opens from a command of 0.1 on
    assert vlabench.closed(np.array([[0, 0, 0, 0, 0, 0, v] for v in (0.05, 0.1, 1.0)], np.float32)).tolist() == [
        True, False, False]


def test_vlabench_release_needs_the_goal():
    rec, names = make_run(vlabench, T=120, e=5, g=62, r=100, opened=1.0, closed=0.0, near_from=50, goal_from=121)
    starts, info = vlabench.breaking_starts(rec, names, 5, ("vlabench", "pi0", "select_fruit", 1))
    assert info["r"] is None and starts["release"] is None and starts["grasp"] == 60
    # a task without a placement goal has no release start either
    assert vlabench.breaking_starts(rec, names[:5], 5, ("vlabench", "pi0", "select_book", 1))[0]["release"] is None


def test_no_closure_near_an_object_means_no_grasp():
    rec, names = make_run(vlabench, T=100, e=5, g=40, r=60, opened=1.0, closed=0.0, near_from=100, goal_from=101)
    starts, info = vlabench.breaking_starts(rec, names, 5, ("vlabench", "pi0", "select_painting", 0))
    assert info["g"] is None and starts["approach"] is None and starts["grasp"] is None
    assert starts["free"] is not None


def test_simplerenv_starts():
    rec, names = make_run(simplerenv, T=60, e=4, g=18, r=40, opened=1.0, closed=0.5, near_from=10, goal_from=42)
    key = start_key("simplerenv", "groot", "widowx_carrot_on_plate", 3)
    starts, info = simplerenv.breaking_starts(rec, names, 4, key)
    assert (info["g"], info["r"]) == (18, 40)   # a command of exactly 0.5 closes the gripper
    assert starts["approach"] == 12             # the last query step at or before g - 3
    assert starts["grasp"] == 16                # 16 and 20 are equally near g: the earlier one
    assert starts["release"] == 40
    assert info["n_free"] == 2 and starts["free"] in (0, 4)
    assert simplerenv.breaking_starts(rec, names, 4, key)[0] == starts  # the draw depends only on the key


def test_pushes():
    chunk = [np.zeros(7, np.float32) for _ in range(5)]
    x = lambda actions: np.array([a[0] for a in actions], np.float64)  # noqa: E731
    y = lambda actions: np.array([a[1] for a in actions], np.float64)  # noqa: E731
    held = vlabench.pushed(chunk, 2, "+x", 1.0, "H")
    np.testing.assert_allclose(x(held), [0.02, 0.04, 0.04, 0.04, 0.04], atol=1e-8)
    np.testing.assert_allclose(y(held), 0.0)
    np.testing.assert_allclose(x(vlabench.pushed(chunk, 2, "+x", 1.0, "P")), [0.02, 0.04, 0, 0, 0], atol=1e-8)
    np.testing.assert_allclose(y(vlabench.pushed(chunk, 2, "-y", 0.5)), [-0.01, -0.02, -0.02, -0.02, -0.02], atol=1e-8)
    # the held offset lasts up to the next query, however many actions are queued
    np.testing.assert_allclose(x(vlabench.pushed(chunk + chunk[:4], 2, "+x", 1.0, "H"))[1:], 0.04, atol=1e-8)
    np.testing.assert_allclose(x(simplerenv.pushed(chunk[:4], 1, "-x", 1.0)), [-0.04, 0, 0, 0], atol=1e-8)
    for zero in (vlabench.pushed(chunk, 2, "+x", 0.0), simplerenv.pushed(chunk[:4], 1, "+x", 0.0)):
        assert all(np.array_equal(a, b) for a, b in zip(zero, chunk))
    assert chunk[0][0] == 0.0  # the given actions are not changed
