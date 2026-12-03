"""Execution length: the breaking measure with fewer executed actions per query (paper Sec. S5.5, Table S29).

The runs are those of the breaking measure, from base runs made with another execution length.  A push still covers
four executed actions; with fewer than four actions per query they are the next four actions of the unpushed branch.
Starts lie on query steps of the base run, so an approach start comes later the fewer actions are executed.

    python -m nwyt base  --policy oft --suite libero_10 --task 0 --exec-steps 4 --out runs/exec/base/oft_e4_t0.pkl
    python -m nwyt break --base runs/exec/base/oft_e4_t0.pkl --cell runs/exec/e4/libero_10/oft_t0 \
           --phases free,approach --zcheck frac:0.05
    (the same for every execution length, the official one included, and every task)

    python -m nwyt why exec-length rows  runs/exec --out runs/exec
        exec_starts.csv   one row per start: success of N, mean success of its four pushed branches, whether the
                          zero push repeats N
        exec_base.csv     one row per initial state of every cell: success of the base run
    python -m nwyt why exec-length table runs/exec --official 8 [--policy oft] [--tasks 0,1,4,7] [--cells file.json]
    python -m nwyt why exec-length pool  file.json
        the same table from the per-task statistics that `table --cells` wrote

`table` prints, per execution length: the success of the unpushed base runs; the perturbation loss in free motion
and at the approach and their difference; the same for the failure counted where the unpushed branch succeeds (the
share of pushed branches that fail among the starts whose N succeeds); the mean number of steps from an approach
start to the first grasp onset g of the base run, and how long before g the push is first seen; and the differences
to the official execution length.  Per task and execution length the initial states are resampled 2,000 times; tasks
are pooled with DerSimonian-Laird.  A difference between two execution lengths is taken per task, with the two
bootstrap variances added, and pooled the same way.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import os

import numpy as np

from .. import files, stats
from ..breaking.run import HORIZONTAL, PUSH_STEPS, branch_name
from . import common

N_BOOT = 2000
SEED = 12345
PHASES = ("free", "approach")
KEYS = ("free", "approach", "A-F", "failure_free", "failure_approach", "failure_A-F")
START_COLUMNS = ("suite", "policy", "task", "init", "phase", "s", "g", "exec_steps", "size", "success_n",
                 "success_p_mean", "z_same_actions", "z_same_outcome")
BASE_COLUMNS = ("suite", "policy", "task", "init", "exec_steps", "success")


# ------------------------------------------------------------------------------------------------------ rows
def start_row(start, size=1.0):
    """The row of one start file, or None if it lacks N or one of the four pushed branches."""
    m, b = start["meta"], start["branches"]
    names = [branch_name("P", PUSH_STEPS, d, size) for d in HORIZONTAL]
    if "N" not in b or not all(n in b for n in names):
        return None
    row = {"suite": m.get("suite", ""), "policy": m["policy"], "task": int(m["task"]), "init": int(m["init"]),
           "phase": m["phase"], "s": int(m["s"]), "g": m["info"].get("g"), "exec_steps": int(m["exec_steps"]),
           "size": size, "success_n": int(bool(b["N"]["success"])),
           "success_p_mean": float(np.mean([b[n]["success"] for n in names]))}
    if "Z" in b:
        same = np.asarray(b["N"]["actions"]).shape == np.asarray(b["Z"]["actions"]).shape \
            and np.array_equal(b["N"]["actions"], b["Z"]["actions"])
        row.update(z_same_actions=int(same), z_same_outcome=int(bool(b["Z"]["success"]) == bool(b["N"]["success"])))
    return row


def rows(runs, out, size=1.0):
    """Start files below `runs` -> exec_starts.csv and exec_base.csv in the folder `out`."""
    os.makedirs(out, exist_ok=True)
    starts, base, cells = [], [], {}
    for path in sorted(glob.glob(os.path.join(runs, "**", "*_i*.pkl.gz"), recursive=True)):
        row = start_row(files.load_start(path), size)
        if row is None or row["phase"] not in PHASES:
            continue
        starts.append(row)
        cells.setdefault(os.path.dirname(path), row)
    for cell, row in sorted(cells.items()):
        table_ = {}
        for path in sorted(glob.glob(os.path.join(cell, "starts_*.json"))):   # one table per job of the cell
            with open(path) as f:
                table_.update(json.load(f))
        base += [{"suite": row["suite"], "policy": row["policy"], "task": row["task"], "init": int(k),
                  "exec_steps": row["exec_steps"], "success": int(bool(v["info"]["success"]))}
                 for k, v in sorted(table_.items(), key=lambda kv: int(kv[0]))]
    common.write_csv(os.path.join(out, "exec_starts.csv"), START_COLUMNS, starts)
    common.write_csv(os.path.join(out, "exec_base.csv"), BASE_COLUMNS, base)
    return starts, base


def read_starts(path):
    return common.read_csv(path, numbers=("size", "success_p_mean"),
                           integers=("init", "s", "g", "exec_steps", "success_n", "z_same_actions", "z_same_outcome"))


# ------------------------------------------------------------------------------------------- per-task statistics
def cell_stats(rows_, rng, n_boot=N_BOOT):
    """{key: [estimate, bootstrap standard error]} of one task and execution length; KEYS names the keys."""
    inits = sorted({r["init"] for r in rows_})
    by = collections.defaultdict(dict)
    for r in rows_:
        by[r["init"]][r["phase"]] = r

    def stats_of(sample):
        res = {}
        for ph in PHASES:
            loss = [by[i][ph]["success_n"] - by[i][ph]["success_p_mean"] for i in sample if ph in by[i]]
            res[ph] = np.mean(loss) if loss else np.nan
            fail = [1.0 - by[i][ph]["success_p_mean"] for i in sample if ph in by[i] and by[i][ph]["success_n"] > 0.5]
            res["failure_" + ph] = np.mean(fail) if fail else np.nan
        res["A-F"] = res["approach"] - res["free"]
        res["failure_A-F"] = res["failure_approach"] - res["failure_free"]
        return res

    point = stats_of(inits)
    boots = [stats_of([inits[j] for j in rng.choice(len(inits), len(inits))]) for _ in range(n_boot)]
    out = {}
    for key, v in point.items():
        bv = np.array([b[key] for b in boots], float)
        bv = bv[np.isfinite(bv)]
        out[key] = [float(v), float(np.std(bv)) if len(bv) else float("nan")]
    return {"stats": out, "n": len(inits)}


def cells_of(starts, base=(), official=None, seed=SEED, n_boot=N_BOOT):
    """The per-task statistics of one policy: {"official": e, "lengths": {e: {"cells": {task: cell}, "starts", "base"
    [successes, runs], "lead" {phase: mean, min, max, starts of g - s}, "zero_push"}}}.  The execution lengths are
    analysed from the official one down, the tasks of each in sorted order, with one generator.  official: default
    the largest length in the rows."""
    lengths = sorted({r["exec_steps"] for r in starts}, reverse=True)
    official = int(official) if official else lengths[0]
    lengths = [official] + [e for e in lengths if e != official]
    rng = np.random.default_rng(seed)
    out = {"official": official, "lengths": collections.OrderedDict()}
    for e in lengths:
        sub = [r for r in starts if r["exec_steps"] == e]
        by_task = collections.defaultdict(list)
        for r in sub:
            by_task[r["task"]].append(r)
        cells = collections.OrderedDict((t, cell_stats(by_task[t], rng, n_boot))
                                        for t in sorted(by_task, key=lambda t: str(t).zfill(4)))
        lead = {}
        for ph in PHASES:
            steps = [r["g"] - r["s"] for r in sub if r["phase"] == ph and r["g"] is not None]
            if steps:
                lead[ph] = {"mean": float(np.mean(steps)), "min": int(min(steps)), "max": int(max(steps)),
                            "starts": len(steps)}
        z = [r for r in sub if r.get("z_same_actions") is not None]
        ok = [b["success"] for b in base if b["exec_steps"] == e]
        out["lengths"][e] = {"starts": len(sub), "cells": cells, "lead": lead,
                             "base": [int(sum(ok)), len(ok)] if ok else None,
                             "zero_push": {"starts": len(z), "same_actions": sum(r["z_same_actions"] for r in z),
                                           "other_outcome": sum(1 - r["z_same_outcome"] for r in z)}}
    return out


def read_cells(path):
    """Per-task statistics from a file of `table --cells`: {policy: as `cells_of` returns it}."""
    with open(path) as f:
        doc = json.load(f)
    number = lambda k: int(k) if str(k).lstrip("-").isdigit() else k  # noqa: E731
    out = {}
    for policy, d in doc.items():
        lengths = collections.OrderedDict()
        for e in sorted(d["lengths"], key=lambda e: (int(e) != int(d["official"]), -int(e))):
            r = dict(d["lengths"][e])
            r["cells"] = collections.OrderedDict((number(t), c) for t, c in sorted(
                r["cells"].items(), key=lambda tc: str(tc[0]).zfill(4)))
            lengths[int(e)] = r
        out[policy] = {"official": int(d["official"]), "lengths": lengths}
    return out


# ----------------------------------------------------------------------------------------------------- table
def pool(cells):
    """DerSimonian-Laird over the tasks of one execution length: {key: pool}."""
    return {key: stats.pooled(cells, key, floor=0.5) for key in KEYS}


def pool_difference(cells, reference):
    """Per task the difference of the two cells' estimates, the bootstrap variances added; pooled over the tasks.
    {key: (mean, low, high, tau^2, tasks, standard error)}."""
    out = {}
    for key in KEYS:
        est = []
        for task, st in cells.items():
            if task not in reference:
                continue
            (a, sa), (b, sb) = st["stats"][key], reference[task]["stats"][key]
            sa = sa if sa > 0 else 0.5 / st["n"]
            sb = sb if sb > 0 else 0.5 / reference[task]["n"]
            est.append((a - b, math.sqrt(sa ** 2 + sb ** 2)))
        out[key] = stats.dersimonian_laird(est)
    return out


def text(result, policy):
    """The table of one policy from its per-task statistics."""
    def cell(v):
        return "-" if v is None else common.interval(*v[:3])

    official = result["official"]
    lines = ["%s; pp, DerSimonian-Laird over tasks [95%% interval]; official execution length %d" % (policy, official),
             "%-8s %-7s %-22s %-22s %-22s %s" % ("actions", "N (%)", "free", "approach", "approach - free",
                                                 "approach start")]
    for e, r in result["lengths"].items():
        pooled = pool(r["cells"])
        values = {k: None if pooled[k] is None else (pooled[k]["mean"], pooled[k]["low"], pooled[k]["high"])
                  for k in KEYS}
        n = "%.1f" % (100.0 * r["base"][0] / r["base"][1]) if r.get("base") else "-"
        lead = r["lead"].get("approach")
        seen = "-" if not lead else "%.1f steps before g; first seen %.2f s before g" % (
            lead["mean"], (lead["mean"] - max(e, PUSH_STEPS)) / common.RATE_HZ)
        lines.append("%-8s %-7s %-22s %-22s %-22s %s" % (e, n, *(cell(values[k]) for k in KEYS[:3]), seen))
        lines.append("%-8s %-7s %-22s %-22s %-22s %s" % ("", "", *(cell(values[k]) for k in KEYS[3:]),
                                                         "(failure where N succeeds)"))
        z = r["zero_push"]
        lines.append("%-8s %d starts in %d tasks; zero push: %d starts, same actions as N in %d, other outcome in "
                     "%d" % ("", r["starts"], len(r["cells"]), z["starts"], z["same_actions"], z["other_outcome"]))
    for e, r in result["lengths"].items():
        if e == official:
            continue
        d = pool_difference(r["cells"], result["lengths"][official]["cells"])
        lines.append("%d minus %d actions:  loss %s" % (e, official, "  ".join(
            "%s %s" % (k, cell(d[k])) for k in KEYS[:3])))
        lines.append("%-21s failure where N succeeds %s" % ("", "  ".join(
            "%s %s" % (k.replace("failure_", ""), cell(d[k])) for k in KEYS[3:])))
    return "\n".join(lines)


def table(folder, official=None, policy="", tasks=None, cells_path=""):
    starts = read_starts(os.path.join(folder, "exec_starts.csv"))
    base_path = os.path.join(folder, "exec_base.csv")
    base = common.read_csv(base_path, integers=("init", "exec_steps", "success")) if os.path.exists(base_path) else []
    results = collections.OrderedDict()
    for p in sorted({r["policy"] for r in starts}):
        if policy and p != policy:
            continue
        keep = lambda r, p=p: r["policy"] == p and (tasks is None or r["task"] in tasks)  # noqa: E731
        results[p] = cells_of([r for r in starts if keep(r)], [b for b in base if keep(b)], official)
        print(text(results[p], p))
        print()
    if cells_path:
        files.save_json(cells_path, results, indent=2, sort_keys=True)
    return results


def cli(argv=None):
    ap = argparse.ArgumentParser(prog="nwyt why exec-length", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("rows", help="start files -> exec_starts.csv, exec_base.csv")
    a.add_argument("runs", help="folder that holds the cells of every execution length (searched recursively)")
    a.add_argument("--out", required=True, help="output folder")
    a.add_argument("--size", type=float, default=1.0, help="push size")
    b = sub.add_parser("table", help="Table S29 and the differences to the official execution length")
    b.add_argument("folder", help="folder with exec_starts.csv (and exec_base.csv)")
    b.add_argument("--official", type=int, default=0, help="the official execution length (default: the largest)")
    b.add_argument("--policy", default="", help="only this policy")
    b.add_argument("--tasks", default="", help="only these tasks, e.g. 0,1,4,7")
    b.add_argument("--cells", default="", help="also write the per-task statistics to this .json")
    c = sub.add_parser("pool", help="the same table from per-task statistics")
    c.add_argument("cells", help="a file written by table --cells")
    c.add_argument("--policy", default="", help="only this policy")
    args = ap.parse_args(argv)
    if args.cmd == "rows":
        starts, base = rows(args.runs, args.out, args.size)
        print("%d starts, %d base runs -> %s" % (len(starts), len(base), args.out))
    elif args.cmd == "table":
        table(args.folder, args.official, args.policy, set(files.parse_ints(args.tasks)) if args.tasks else None,
              args.cells)
    else:
        for policy, result in read_cells(args.cells).items():
            if not args.policy or policy == args.policy:
                print(text(result, policy))
                print()
    return 0
