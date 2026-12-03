"""Recompute the per-cell statistics in results/ from the data package, and compare.

    python -m nwyt paper recompute [--data data] [--only breaking,fixing] [--suites libero_10,...]

The tables of the paper are pooled from per-cell statistics (results/breaking/cells_<suite>.csv,
results/fixing/cells_libero_10.csv).  This command rebuilds those statistics from the rows of the data package, one
row per branch or per evaluation rollout, with the analysis code of the two measures.

Breaking: the resamples of a cell depend on the cells analysed before it, so every stored analysis is replayed with
its own order (ANALYSES below).  Estimates and standard errors then come out identical, digit for digit, for all
eight suites.
Fixing: estimates are identical.  Intervals, p-values and standard errors differ slightly from the stored ones, whose
resamples followed a run order that the released rows do not carry; the differences are reported.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import math
import os

from .. import config, data
from ..breaking import analyze as breaking

VLAS = ["oft", "pi0", "pi05", "groot"]
WAMS = ["cosmos", "rynn"]
# How each stored analysis was run: {suite: [(cells file, [run, ...])]}.  A run is one call of breaking.analyze with
#   policies    the policies whose rows it reads (default: all)
#   groups      policies bootstrapped from one generator (default: all in one group, in sorted order)
#   keep_order  cells in the listed order of the policies instead of the sorted one
#   sizes       push sizes in the order they were analysed (default: ascending)
#   push, late  letters of the pushed branches and the limit of a late free-motion start (steps); defaults "P", 30
#   labels      {push size: its label in the cells file} where that is not the size itself
ANALYSES = {
    "libero_10": [("cells_libero_10", [{"groups": [VLAS, WAMS]}])],
    "libero_spatial": [("cells_libero_spatial", [{}])],
    "libero_object": [("cells_libero_object", [{"groups": [VLAS, WAMS]}])],
    "libero_goal": [("cells_libero_goal", [{}])],
    "robocasa": [("cells_robocasa", [{}]),
                 # each policy analysed alone (the per-policy values of the paper)
                 ("cells_robocasa_per_policy", [{"policies": ["cosmos"], "sizes": [1.0, 0.5]},
                                                {"policies": ["groot16"]}])],
    "robocasa365": [("cells_robocasa365", [{"groups": [["pi0", "pi05", "groot16"]], "keep_order": True}])],
    # one control step is 0.2 s on SimplerEnv and 0.1 s on VLABench: 1.5 s are 8 and 15 steps
    "simplerenv": [("cells_simplerenv", [{"late": 8, "labels": {1.0: "4cm"}}])],
    # VLABench: the push is held until the next query (H2); 2cm is the smaller size, 4cm_removed the push that is
    # taken away after its second step (P2).  Each was analysed on its own.
    "vlabench": [("cells_vlabench", [{"push": "H", "late": 15, "sizes": [1.0], "labels": {1.0: "4cm"}},
                                     {"push": "H", "late": 15, "sizes": [0.5], "labels": {0.5: "2cm"}},
                                     {"push": "P", "late": 15, "sizes": [1.0], "labels": {1.0: "4cm_removed"}}])],
}


def read_cells(path):
    """{(policy, task, size): {statistic: (estimate, se)}} from a cells file of results/breaking."""
    cells = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cells.setdefault((r["policy"], r["task"], r["size"]), {})[r["statistic"]] = (float(r["estimate"]),
                                                                                      float(r["se"]))
    return cells


def add_delayed_means(srows, path):
    """LIBERO-Long, the two WAMs: their pushed delayed branches are released as the mean over the four directions
    per start (libero_10_wam_starts.csv.gz), which is all the delayed-feedback statistics need."""
    per = {}
    with gzip.open(path, "rt", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            per[(r["policy"], int(r["task"]), int(r["init"]), r["phase"], float(r["size"]))] = r
    for row in srows:
        w = per.get((row["policy"], row["task"], row["init"], row["phase"], row["size"]))
        if w is not None and "loss_delayed" not in row:
            row["loss_delayed"] = float(w["success_d0"]) - float(w["success_pd_mean"])
            row["delay_cost"] = row["loss_delayed"] - row["loss"]
    return srows


def replay(suite, rows, run, folder=None):
    """One stored analysis run again: {(policy, task, size label): {statistic: (estimate, se, low, high)}}."""
    if run.get("policies"):
        rows = [r for r in rows if r["policy"] in run["policies"]]
    srows = breaking.start_rows(rows, push=run.get("push", "P"), late=run.get("late", breaking.LATE))
    if suite == "libero_10":
        add_delayed_means(srows, data.require("breaking/libero_10_wam_starts.csv.gz", folder))
    result = breaking.analyze(srows, run.get("groups"), run.get("sizes"), run.get("keep_order", False))
    out = {}
    for name, st in result["cells"].items():
        policy, task, size = name.rsplit("|", 2)
        out[(policy, task, run.get("labels", {}).get(float(size), size))] = st["stats"]
    return out


def breaking_suite(suite, folder=None):
    """Recompute the cells files of one suite: [(file, statistics compared, largest difference of an estimate, of a
    standard error, stored statistics that were not recomputed)]."""
    rows = breaking.read_rows(data.require("breaking/%s_branches.csv.gz" % suite, folder))
    out = []
    for name, runs in ANALYSES[suite]:
        stored = read_cells(os.path.join(config.REPO, "results", "breaking", name + ".csv"))
        n, d_est, d_se = 0, 0.0, 0.0
        for run in runs:
            for cell, stats_ in replay(suite, rows, run, folder).items():
                ref = stored.get(cell, {})
                for key, value in stats_.items():
                    if key not in ref or not math.isfinite(value[0]):
                        continue
                    n += 1
                    d_est = max(d_est, abs(value[0] - ref[key][0]))
                    d_se = max(d_se, abs(value[1] - ref[key][1]))
        out.append((name, n, d_est, d_se, sum(len(v) for v in stored.values()) - n))
    return out


def fixing_cells(folder=None):
    """Recompute the fixing statistics; returns per part the largest differences from results/fixing."""
    from ..fixing import analyze as fixing
    rows = fixing.read_rows(data.require("fixing/libero_10_rollouts.csv.gz", folder), "main")
    stored = {}
    with open(os.path.join(config.REPO, "results", "fixing", "cells_libero_10.csv"), newline="",
              encoding="utf-8") as f:
        for r in csv.DictReader(f):
            stored[(r["policy"], int(r["task"]), r["part"], r["statistic"])] = r
    out = {}
    for part, split in (("all", None), ("heldout", "heldout"), ("train", "train")):
        cells, _ = fixing.analyze(rows, split)
        n, d = 0, {"estimate": 0.0, "low": 0.0, "high": 0.0, "p": 0.0, "se": 0.0}
        for cell, res in cells.items():
            for name, three in res.items():
                e = three.get("rescue")
                ref = stored.get((cell[0], cell[1], part, name))
                if e is None or ref is None:
                    continue
                n += 1
                for k in d:
                    d[k] = max(d[k], abs(e[k] - float(ref[k])))
        out[part] = (n, d)
    return out


def cli(argv=None):
    ap = argparse.ArgumentParser(prog="nwyt paper recompute", description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default=None, help="folder of the data package (default: $NWYT_DATA or ./data)")
    ap.add_argument("--only", default="breaking,fixing")
    ap.add_argument("--suites", default=",".join(ANALYSES))
    args = ap.parse_args(argv)
    bad = 0
    if "breaking" in args.only:
        print("breaking: per-cell statistics recomputed from the branches, against results/breaking")
        for suite in [s for s in args.suites.split(",") if s]:
            for name, n, d_est, d_se, missing in breaking_suite(suite, args.data):
                ok = d_est <= 1e-12 and d_se <= 1e-12 and missing == 0
                bad += 0 if ok else 1
                print("  %-27s %5d statistics | largest difference: estimate %.1e, standard error %.1e%s | %s" % (
                    name, n, d_est, d_se, "" if not missing else " | %d stored statistics not recomputed" % missing,
                    "identical" if ok else "DIFFERENT"))
    if "fixing" in args.only:
        print("fixing: per-cell rescue statistics recomputed from the rollouts, against results/fixing")
        for part, (n, d) in fixing_cells(args.data).items():
            ok = d["estimate"] <= 1e-12
            bad += 0 if ok else 1
            print("  %-8s %5d statistics | largest difference: estimate %.1e (%s) | interval %.3f, p %.3f, "
                  "standard error %.4f (another order of resamples)" % (
                      part, n, d["estimate"], "identical" if ok else "DIFFERENT", max(d["low"], d["high"]), d["p"],
                      d["se"]))
    return 1 if bad else 0
