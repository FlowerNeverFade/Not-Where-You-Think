"""The whole pipeline on the toy world: base runs, branches, analysis; fixing with one window.

Starts worker processes (numpy only, no simulator, no GPU); takes about a minute.
"""
import argparse
import glob
import json
import os

import numpy as np
import pytest

from nwyt import base_run, files
from nwyt.breaking import analyze as b_analyze
from nwyt.breaking import run as b_run


def args_of(add_arguments, argv):
    ap = argparse.ArgumentParser()
    add_arguments(ap)
    return ap.parse_args(argv)


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    root = tmp_path_factory.mktemp("toy")
    path = str(root / "base" / "toy_toy_two_t0.pkl")
    base_run.main(args_of(base_run.add_arguments, ["--policy", "toy", "--suite", "toy_two", "--task", "0",
                                                    "--envs", "2", "--fixed", "8", "--fresh", "8", "--out", path]))
    return root, path


def test_base_run_repeats_exactly(base):
    _, path = base
    record = files.load_base(path)
    assert len(record["inits"]) == 16 and record["exec_steps"] == 8
    assert all(c["rerun_first_action_diff_step"] is None and c["resume_max_diff"] == 0.0 for c in record["checks"])
    first = record["inits"][0]
    assert len(first["snaps"]) == first["length"] + 1 == len(first["priv"])


def test_a_second_base_run_gives_the_same_episodes(base):
    root, path = base
    again = str(root / "base_again" / "toy_toy_two_t0.pkl")
    base_run.main(args_of(base_run.add_arguments, ["--policy", "toy", "--suite", "toy_two", "--task", "0",
                                                    "--envs", "3", "--fixed", "8", "--fresh", "8", "--out", again]))
    a, b = files.load_base(path), files.load_base(again)
    for x, y in zip(a["inits"], b["inits"]):
        assert x["key"] == y["key"] and x["success"] == y["success"] and x["length"] == y["length"]
        assert np.array_equal(x["actions"], y["actions"])
        assert all(np.array_equal(sx[k], sy[k]) for sx, sy in zip(x["snaps"], y["snaps"]) for k in sx)


def test_breaking_branches_and_analysis(base):
    root, path = base
    cell = str(root / "break" / "toy_two" / "toy_t0")
    b_run.main(args_of(b_run.add_arguments, ["--base", path, "--cell", cell, "--envs", "2", "--inits", "0-7",
                                             "--zcheck", "all", "--delayed"]))
    starts = sorted(glob.glob(os.path.join(cell, "*_i*.pkl.gz")))
    assert starts
    rows = [r for p in starts for r in b_analyze.branch_rows(files.load_start(p))]
    for p in starts:
        d = files.load_start(p)["branches"]
        # the zero push repeats the unpushed branch: the push path itself changes nothing
        assert (d["Z"]["actions"] == d["N"]["actions"]).all() and d["Z"]["success"] == d["N"]["success"]
        assert {"N", "D0", "P4_+x_1.00", "P4_-y_1.00", "PD4_+x_1.00"} <= set(d)
    result = b_analyze.analyze(b_analyze.start_rows(rows), n_boot=200)
    pooled = result["pooled"]["all|1.00"]
    assert set(pooled) >= {"free|loss", "approach|loss", "grasp|loss", "A-G", "A-F"}
    assert -1.0 <= pooled["approach|loss"]["mean"] <= 1.0


def test_fixing_one_window(base):
    pytest.importorskip("torch")
    from nwyt.fixing import analyze as f_analyze
    from nwyt.fixing import train
    root, path = base
    out = str(root / "fix" / "toy_t0")
    common = ["--base", path, "--window", "ALL", "--envs", "2", "--iters", "2", "--inits", "4", "--group", "4"]
    train.main(args_of(train.add_arguments, common + ["--seed", "0", "--out", os.path.join(out, "ALL_s0")]))
    train.main(args_of(train.add_arguments, common + ["--untrained", "--out", os.path.join(out, "ALL_untrained")]))
    rows = [r for f in ("ALL_s0", "ALL_untrained") for r in f_analyze.run_rows(os.path.join(out, f))]
    assert {r["kind"] for r in rows} == {"trained", "untrained", "frozen"}
    assert {r["run"] for r in rows} == {"s0", "untrained"}
    cells, control = f_analyze.analyze(rows)
    assert ("toy", 0) in cells and "ALL/learned" in cells[("toy", 0)]
    # the same command with more iterations continues the stored run instead of starting again
    longer = list(common)
    longer[longer.index("--iters") + 1] = "3"
    train.main(args_of(train.add_arguments, longer + ["--seed", "0", "--out", os.path.join(out, "ALL_s0")]))
    with open(os.path.join(out, "ALL_s0", "metrics.jsonl")) as f:
        assert [json.loads(line)["iteration"] for line in f] == [0, 1, 2]
