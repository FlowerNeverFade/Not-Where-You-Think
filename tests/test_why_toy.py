"""The experiments of nwyt/why on the toy world: every hook of the engine and every command of the adapter.

Starts worker processes (numpy only, no simulator, no GPU); takes about a minute.  The toy policy sees the hand and
the blocks instead of images, so the "held image" is the hand position (--keys hand) and the "older image" one of
those two entries.
"""
import argparse
import glob
import os

import numpy as np
import pytest

from nwyt import base_run, files
from nwyt.breaking import run as b_run
from nwyt.envs import toy
from nwyt.runtime.pool import EnvPool, PolicyClient
from nwyt.runtime.rollouts import Spec, run_rollouts
from nwyt.why import cli, common, exec_length, loop, probe, wrist_held


def args_of(add_arguments, argv):
    ap = argparse.ArgumentParser()
    add_arguments(ap)
    return ap.parse_args(argv)


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    root = tmp_path_factory.mktemp("why")
    path = str(root / "base" / "toy_toy_two_t0.pkl")
    base_run.main(args_of(base_run.add_arguments, ["--policy", "toy", "--suite", "toy_two", "--task", "0",
                                                    "--envs", "2", "--fixed", "6", "--out", path]))
    return root, path


def starts_of(cell):
    return [files.load_start(p) for p in sorted(glob.glob(os.path.join(cell, "*_i*.pkl.gz")))]


# ------------------------------------------------------------------------------------------- engine and adapter
class Passive:
    """A hook that changes nothing and counts its calls."""

    def __init__(self):
        self.states, self.queries, self.actions = 0, 0, 0

    def state(self, reply):
        self.states += 1

    def observe(self, t, item):
        self.queries += 1
        return item

    def act(self, t, action, call):
        self.actions += 1
        return action


def test_a_hook_that_changes_nothing_repeats_the_episode(base, tmp_path):
    record = files.load_base(base[1])
    rec = record["inits"][0]
    policy = PolicyClient("toy", "toy_two", 0, str(tmp_path / "policy.log"))
    pool = EnvPool(1, "toy_two", 0, 0, "hook", str(tmp_path), render="cpu")
    hook = Passive()
    plain, hooked = run_rollouts(
        [Spec("a", record["horizon"], start_t=0, snapshot=rec["snaps"][0], queue0=[], seed_key=rec["key"].__str__()),
         Spec("b", record["horizon"], start_t=0, snapshot=rec["snaps"][0], queue0=[], seed_key=rec["key"].__str__(),
              hook=hook)], pool, policy)
    pool.close()
    policy.close()
    assert np.array_equal(plain["actions"], hooked["actions"]) and plain["success"] == hooked["success"]
    assert hook.actions == hooked["length"] and hook.states == hooked["length"] + 1
    assert hook.queries == hooked["n_queries"]


def test_adapter_commands_are_undone_by_a_restore():
    env = toy.build("toy_two", 0)
    env.reset(0, 0)
    snap = env.snapshot()
    action = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
    env.step(action)
    plain = env.hand_position()
    env.restore(snap)
    env.command("gains", stiffness=600.0)
    env.step(action)
    assert env.hand_position()[0] > plain[0]          # a stiffer controller covers more of the commanded step
    env.restore(snap)
    env.step(action)
    assert np.array_equal(env.hand_position(), plain)  # the stiffness is back
    env.restore(snap)
    before = env.privileged()
    moved = env.command("move_object", obj="block_1", move=[0.02, 0.0, 0.0])["position"]
    after = env.privileged()
    names = env.priv_names
    assert np.isclose(after[names.index("block_1_dx")] - before[names.index("block_1_dx")], 0.02, atol=1e-6)
    assert np.isclose(moved[0], env.blocks[1, 0]) and np.array_equal(env.hand_position(), env.hand.astype(np.float32))
    with pytest.raises(ValueError):
        env.command("no_such_command")


def test_split_bits_removes_only_the_pairs_between_two_groups():
    from nwyt.envs import libero_edit
    contype = np.array([1, 1, 1, 0, 1], np.int32)       # geoms 0, 1: fingers; 2: object; 3: visual; 4: table
    conaffinity = np.array([1, 1, 1, 0, 1], np.int32)
    ct, ca, info = libero_edit.split_bits(contype, conaffinity, [0, 1], [2])
    allowed = ((ct[:, None] & ca[None, :]) != 0) | ((ct[None, :] & ca[:, None]) != 0)
    assert not allowed[0, 2] and not allowed[1, 2]       # no finger collides with the object
    assert allowed[0, 1] and allowed[0, 4] and allowed[2, 4] and not allowed[3].any()
    assert info["pairs_removed"] == 2


# ---------------------------------------------------------------------------------------------------- wrist held
def test_wrist_held(base):
    root, path = base
    cell = str(root / "break" / "toy_two" / "toy_t0")
    b_run.main(args_of(b_run.add_arguments, ["--base", path, "--cell", cell, "--envs", "2", "--inits", "0-5",
                                             "--zcheck", "none"]))
    wrist_held.run(args_of(wrist_held.add_arguments, ["--base", path, "--cell", cell, "--envs", "2", "--inits", "0-5",
                                                      "--keys", "hand", "--check", "all"]))
    held_queries = 0
    for start in starts_of(cell):
        m, b = start["meta"], start["branches"]
        s, e = m["s"], m["exec_steps"]
        assert {"W", "WZ", "PW4_+x_1.00", "PW4_-y_1.00"} <= set(b)
        # nothing held: the branch repeats N
        assert np.array_equal(b["WZ"]["actions"], b["N"]["actions"]) and b["WZ"]["success"] == b["N"]["success"]
        assert b["WZ"]["held"] == []
        for name in ("W", "PW4_+x_1.00"):
            other = b["N" if name == "W" else "P4_+x_1.00"]
            k = min(e, len(b[name]["actions"]), len(other["actions"]))
            assert np.array_equal(b[name]["actions"][:k], other["actions"][:k])       # the same first e actions
            assert b[name]["held"] == [q for q in b[name]["queries"] if s + e <= q < s + e + 8]
            held_queries += len(b[name]["held"])
    assert held_queries > 0
    out = str(root / "held")
    starts, queries = wrist_held.rows(str(root / "break"), out)
    assert len(starts) == len(starts_of(cell)) and all(r["wz_same_actions"] == 1 for r in starts)
    assert queries
    # with the hand position held the toy policy does not see the push: it commands less correction
    assert np.mean([q["gain"] for q in queries]) > np.mean([q["gain_held"] for q in queries]) + 0.05
    result, gains, _ = wrist_held.table(out)
    assert set(result["pooled"]) >= {"all|free|cost", "all|approach|loss_held", "all|contact-free|cost"}
    assert gains and gains[0]["gain"] > gains[0]["gain_held"]


# -------------------------------------------------------------------------------------------- loop interventions
def test_loop_interventions(base):
    root, path = base
    sweep = str(root / "sweep" / "toy_two" / "toy_t0")
    b_run.main(args_of(b_run.add_arguments, ["--base", path, "--cell", sweep, "--envs", "2", "--inits", "0-3",
                                             "--zcheck", "none", "--sweep=-24:-12:12", "--name", "sweep"]))
    cell = str(root / "loop" / "toy_two" / "toy_t0")
    loop.run(args_of(loop.add_arguments, ["--base", path, "--cell", cell, "--envs", "2", "--inits", "0-3",
                                          "--checks", "all", "--zcheck", "all", "--compare", sweep]))
    starts = starts_of(cell)
    assert len(starts) == 8
    stiffer, scaled = 0, 0
    for start in starts:
        m, b = start["meta"], start["branches"]
        assert m["phase"] in ("t-24", "t-12") and m["s"] == m["info"]["g"] + int(m["phase"][1:])
        assert len(b) == 1 + 4 + 8 + 10 + 5 + 4
        # the neutral changes repeat the unchanged branches of the start
        assert m["checks"] == {"C1_P4_+x_1.00": True, "K150_N": True, "F0_N": True, "Z": True}
        # N and the pushed branches repeat those of the sweep
        assert m["compare"]["all_same"] is True and m["compare"]["first_chunk_max_diff"] == 0.0
        k = b["K600_N"]
        assert k["stiffness_on"] == m["s"] + 4 and k["stiffness_returned"] is not None
        assert k["stiffness_returned_at"] in ("closure", "limit")
        stiffer += int(not np.array_equal(k["priv"][:12], b["N"]["priv"][:12]))
        c = b["C2_P4_+x_1.00"]
        assert c["changed_steps"] == max(0, m["scale_until"] - (m["s"] + 4))
        raw, n_raw = np.asarray(c["raw"], np.float64), np.asarray(b["N"]["raw"], np.float64)
        for j in range(4, 4 + c["changed_steps"]):
            want = np.clip(n_raw[j, :2] + 2.0 * (raw[j, :2] - n_raw[j, :2]), -1.0, 1.0)
            assert np.allclose(c["actions"][j, :2], want, atol=1e-6)        # aN + c (aP - aN), clipped
            assert np.array_equal(c["actions"][j, 2:], np.clip(raw[j, 2:], -1, 1).astype(np.float32))
        scaled += c["changed_steps"]
        f = b["F_N"]
        assert f["contact_on"] == m["s"] + 4 and f["contact_returned"] is not None and "penetration_mm" in f
    assert stiffer > 0 and scaled > 0
    table, query_table = str(root / "loop" / "loop_branches.csv.gz"), str(root / "loop" / "loop_queries.csv.gz")
    rows, queries = loop.rows(str(root / "loop"), table, query_table)
    assert len(rows) == sum(len(s["branches"]) for s in starts) and queries
    rows, queries = loop.read_rows(table), loop.read_queries(query_table)
    assert all(q["offset_cm"] >= 1.0 and q["touch"] in (0, 1) for q in queries)
    response = loop.contact_response(queries, n_boot=100)
    assert response[-1]["quantity"].startswith("commanded gain") and response[-1]["queries"] == len(queries)
    by = {(r["init"], r["start"], r["branch"]): r for r in rows}
    r = by[(0, "t-24", "C2_P4_+x_1.00")]
    assert (r["change"], r["reference"], r["direction"], r["size"]) == ("correction_x2", "N", "+x", 1.0)
    assert by[(0, "t-24", "K300_P4_-y_1.00")]["reference"] == "K300_N"
    assert by[(0, "t-24", "K150_N")]["repeats"] == 1
    assert by[(0, "t-24", "F_P4_+x_1.00")]["change"] == "no_finger_contact"
    changes = {(c["start"], c["change"]): c for c in loop.changes_table(rows, n_boot=100)}
    assert set(c for _, c in changes) == set(loop.CHANGES[:-1])
    assert 0.0 <= changes[("t-24", "unchanged")]["share_left"] <= loop.SHARE_CAP
    assert loop.contact_table(rows, n_boot=100) and "all" in loop.pooled_change(rows, n_boot=100)
    printed = loop.text(rows, queries)
    assert "Neutral changes that repeat their unchanged branch: 32 of 32" in printed
    assert sum(" with contact, " in line for line in printed.splitlines()) == len(loop.contact_table(rows, n_boot=10))
    assert "Queries shared by the unchanged push and the push without finger contact" in printed


# ---------------------------------------------------------------------------------------------- execution length
def test_execution_length(base):
    root, path = base
    short = str(root / "base" / "toy_e2.pkl")
    base_run.main(args_of(base_run.add_arguments, ["--policy", "toy", "--suite", "toy_two", "--task", "0",
                                                    "--envs", "2", "--fixed", "6", "--exec-steps", "2",
                                                    "--out", short]))
    for e, file, inits in ((8, path, "0-5"), (2, short, "0-2"), (2, short, "3-5")):   # a cell may be run in parts
        b_run.main(args_of(b_run.add_arguments, ["--base", file, "--cell", str(root / "exec" / ("e%d" % e) / "toy_t0"),
                                                 "--envs", "2", "--inits", inits, "--phases", "free,approach",
                                                 "--zcheck", "all", "--name", "break_" + inits]))
    out = str(root / "exec")
    starts, bases = exec_length.rows(out, out)
    assert {r["exec_steps"] for r in starts} == {8, 2} and len(bases) == 12
    assert all(r["z_same_actions"] == 1 for r in starts)
    # with 2 actions per query the push covers the next four actions of N, and the approach start comes later
    two = files.load_start(os.path.join(out, "e2", "toy_t0", "approach_i00.pkl.gz"))
    pushed, n = two["branches"]["P4_+x_1.00"], two["branches"]["N"]
    assert pushed["queue0_len"] == 4 and np.allclose(pushed["actions"][:4, 0], np.clip(n["raw"][:4, 0] + 1.0, -1, 1))
    cells_file = os.path.join(out, "exec_cells.json")
    r = exec_length.table(out, official=8, cells_path=cells_file)["toy"]
    assert list(r["lengths"]) == [8, 2] and r["lengths"][8]["base"][1] == 6
    assert r["lengths"][2]["lead"]["approach"]["mean"] <= r["lengths"][8]["lead"]["approach"]["mean"]
    assert exec_length.pool(r["lengths"][8]["cells"])["A-F"] is not None
    assert exec_length.pool_difference(r["lengths"][2]["cells"], r["lengths"][8]["cells"])["free"] is not None
    # the per-task statistics, written and read again, give the same table
    assert exec_length.text(exec_length.read_cells(cells_file)["toy"], "toy") == exec_length.text(r, "toy")


def test_execution_length_pools_like_the_paper():
    """Table S29, OpenVLA-OFT with 8 actions: approach minus free motion from the five tasks' estimates."""
    cells = {t: {"stats": {k: (0.0, 1.0) for k in exec_length.KEYS}, "n": 50} for t in (0, 1, 4, 6, 7)}
    for t, v in zip((0, 1, 4, 6, 7), ((0.14, 0.042254879525919845), (-0.005, 0.034742747354663824),
                                      (0.31, 0.03523997862868251), (0.265, 0.033046851211575363),
                                      (0.465, 0.03859789753017643))):
        cells[t]["stats"]["A-F"] = v
    pooled = exec_length.pool(cells)["A-F"]
    printed = "%.1f [%.1f, %.1f]" % (100 * pooled["mean"], 100 * pooled["low"], 100 * pooled["high"])
    assert printed == "23.5 [8.0, 39.0]"


# --------------------------------------------------------------------------------------------- single-query probes
def test_single_query_probes(base):
    root, path = base
    out = str(root / "probe")
    probe.run(args_of(probe.add_arguments, ["--base", path, "--out", out, "--envs", "2", "--inits", "0-2",
                                            "--state-keys", "hand", "--image-keys", "hand,blocks", "--noise-draws", "2",
                                            "--taus", "1.2,0.8,0.4", "--gain-cm", "1,2"]))
    docs = sorted(glob.glob(os.path.join(out, "toy_t0", "i*.json")))
    assert len(docs) == 3
    table = os.path.join(out, "probe_queries.csv.gz")
    rows = probe.rows(out, table)
    rows = probe.read_rows(table)
    # the unchanged query at a query step of the base run repeats the base run's chunk
    repeat = [r["repeat_max_diff"] for r in rows if r["repeat_max_diff"] is not None]
    assert repeat and max(repeat) == 0.0
    gain = [r for r in rows if r["probe"] == "gain" and r["gain"] is not None]
    moved = [r["gain"] for r in gain if r["kind"] == "object"]
    state = [r["gain"] for r in gain if r["kind"] == "state"]
    assert len(moved) == len(state) == 3 * 3 * 8
    # the toy policy steers toward the block it sees and reads the hand from its observation: both gains are positive
    assert np.mean(moved) > 0.05 and np.mean(state) > 0.05
    closure = [r for r in rows if r["probe"] == "closure"]
    assert {r["kind"] for r in closure} == {"none", "object", "state", "hand", "blocks", "noise"}
    assert all(r["base_closes"] in (0, 1) for r in closure)
    text = probe.text(rows)
    assert "object moved" in text and "hand moved in the robot state" in text
    assert probe.closure_table(rows) or not any(r["base_closes"] for r in closure)


def test_command_line_lists_the_experiments(capsys):
    assert cli.cli([]) == 2
    printed = capsys.readouterr().out
    assert all(name in printed for name in cli.EXPERIMENTS)
    assert common.followed_steps("approach", 100, 110) == 80 and common.followed_steps("free", 100, 110) == 40
    assert common.interval(0.0234, -0.0003, 0.05) == "+2.3 [0.0, +5.0]"
