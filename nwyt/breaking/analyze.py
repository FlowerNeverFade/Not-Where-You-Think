"""Breaking: from branches to the perturbation loss per phase (paper Secs. 3.4, S2.3 and S3.1).

Two steps, each usable on its own:

    python -m nwyt break-analyze rows  runs/break/libero_10 --out branches.csv
        one row per branch of every start file below the folder (suite, policy, task, init, phase, s, g, r,
        branch, success, ...): the format of the released results
    python -m nwyt break-analyze table branches.csv [more.csv ...] [--groups "oft,pi0,pi05,groot;cosmos,rynn"]
        per cell: the loss of each phase and the contrasts between phases, with a bootstrap over initial states;
        over cells: DerSimonian-Laird pools, per policy and over all
    python -m nwyt break-analyze sweep sweep_branches.csv [--scopes "vla=oft,pi0,pi05,groot"]
        loss by the start of the push, for the branches of a push-timing sweep

Per start, the loss is the success of N minus the mean success of its pushed branches (the four horizontal
directions are averaged first).  A contrast between two phases is the difference of their mean losses within a cell,
each over the initial states where the phase occurs; both phases are resampled together.
"""
from __future__ import annotations

import argparse
import csv
import glob
import gzip
import os
from collections import defaultdict

import numpy as np

from .. import benchmarks, files, stats
from ..phases import BREAKING_PHASES as PHASES

N_BOOT = 2000
SEED = 12345
LATE = 30           # steps: free-motion starts within 1.5 s of the first closure count as late (20 Hz)
HORIZONTAL = ("+x", "-x", "+y", "-y")
CONTRASTS = {"A-G": ("approach", "grasp"), "A-F": ("approach", "free"), "A-R": ("approach", "release"),
             "G-F": ("grasp", "free"), "R-F": ("release", "free")}
QUANTITIES = ("loss", "loss_delayed", "delay_cost", "loss_resampled", "flip_resampled")
COLUMNS = ("suite", "policy", "task", "init", "phase", "s", "g", "r", "exec_steps", "branch", "feedback",
           "direction", "size", "success", "length", "timeout")


# ------------------------------------------------------------------------------------------------ branch rows
def branch_rows(start):
    """The rows of one start file."""
    m = start["meta"]
    info = m.get("info", {})
    head = {"suite": m.get("suite", ""), "policy": m["policy"], "task": benchmarks.task(m["task"]),
            "init": int(m["init"]),
            "phase": m["phase"], "s": int(m["s"]), "g": info.get("g"), "r": info.get("r"),
            "exec_steps": int(m["exec_steps"])}
    out = []
    for name, b in sorted(start["branches"].items()):
        push = b.get("push")
        row = dict(head, branch=name, feedback=b.get("feedback", "normal"),
                   direction=push[1] if push else "", size=float(push[2]) if push else "",
                   success=int(bool(b["success"])), length=int(b["length"]), timeout=int(bool(b.get("timeout", False))))
        if "diverged" in b:  # the simulator could not continue the branch: it counts as a failure
            row["diverged"] = 1
        out.append(row)
    return out


def write_rows(rows, path):
    """One row per branch.  The column `diverged` (1: the simulator could not continue the branch, else 0) is
    written only if that happened in some row."""
    columns = COLUMNS + (("diverged",) if any(r.get("diverged") for r in rows) else ())
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "wt", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, columns, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            row = {k: ("" if r.get(k) is None else r.get(k)) for k in COLUMNS}
            if len(columns) > len(COLUMNS):
                row["diverged"] = int(bool(r.get("diverged")))
            w.writerow(row)


def read_rows(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("init", "s", "exec_steps", "success", "length", "timeout"):
            r[k] = int(r[k]) if r.get(k, "") != "" else None
        if r["task"].lstrip("-").isdigit():  # LIBERO numbers its tasks; other benchmarks name them
            r["task"] = int(r["task"])
        for k in ("g", "r"):
            r[k] = int(r[k]) if r.get(k, "") != "" else None
        r["size"] = float(r["size"]) if r.get("size", "") != "" else None
    return rows


# ------------------------------------------------------------------------------------------------- start rows
def start_rows(rows, directions=HORIZONTAL, push="P", late=LATE):
    """One row per start and push size from the branch rows: N, the mean over the push directions of the pushed
    and the pushed delayed branches, D0, S, and the losses.

    push: the letters that name the pushed branches, before the number of pushed steps ("P": P4_+x_1.00; the delayed
    ones are then PD4_+x_1.00).  late: free-motion starts at most this many steps before the first closure count
    as late."""
    by = defaultdict(dict)
    for r in rows:
        by[(r["suite"], r["policy"], r["task"], r["init"], r["phase"])][r["branch"]] = r
    out = []
    for (suite, policy, task, init, phase), b in sorted(by.items()):
        if "N" not in b:
            continue
        n = b["N"]
        def is_kind(name, kind):
            return name.startswith(kind) and name[len(kind): len(kind) + 1].isdigit()
        sizes = sorted({r["size"] for r in b.values() if is_kind(r["branch"], push) and r["size"]})
        for size in sizes:
            def mean_of(kind):
                xs = [r["success"] for r in b.values() if r["size"] == size and r["direction"] in directions
                      and is_kind(r["branch"], kind)]
                return float(np.mean(xs)) if len(xs) == len(directions) else None
            p, pd = mean_of(push), mean_of(push + "D")
            if p is None:
                continue
            row = {"suite": suite, "policy": policy, "task": task, "init": init, "phase": phase, "size": size,
                   "s": n["s"], "g": n["g"], "N": float(n["success"]), "P": p, "loss": float(n["success"]) - p}
            row["late"] = bool(phase == "free" and n["g"] is not None and n["g"] - n["s"] <= late)
            if pd is not None and "D0" in b:
                row["loss_delayed"] = float(b["D0"]["success"]) - pd
                row["delay_cost"] = row["loss_delayed"] - row["loss"]
            if "S" in b:  # what new policy noise alone does
                row["loss_resampled"] = float(n["success"]) - float(b["S"]["success"])
                row["flip_resampled"] = abs(row["loss_resampled"])
            out.append(row)
    return out


# ------------------------------------------------------------------------------------------------------ cells
def cell_stats(rows, rng, n_boot=N_BOOT):
    """Statistics of one cell and push size: {key: (estimate, bootstrap se, low, high)}, units, starts per phase.

    Keys: "<phase>|<quantity>", the contrasts of CONTRASTS on the loss, "GR-F" (the contact events against free
    motion: mean of the grasp and the release loss, the grasp alone where there is no release, minus the free-motion
    loss), "free_late", "free_early", "Fl-Fe", and for the delay cost "H2" (mean of grasp and release minus free
    motion) and "H2_approach"."""
    inits = sorted({r["init"] for r in rows})
    pos = {k: j for j, k in enumerate(inits)}
    n = len(inits)
    X = {}
    for ph in PHASES:
        for q in QUANTITIES:
            X[(ph, q)] = np.full(n, np.nan)
    late, early = np.full(n, np.nan), np.full(n, np.nan)
    for r in rows:
        j = pos[r["init"]]
        for q in QUANTITIES:
            if r.get(q) is not None:
                X[(r["phase"], q)][j] = r[q]
        if r["phase"] == "free":
            (late if r["late"] else early)[j] = r["loss"]
    used = [k for k, v in X.items() if np.isfinite(v).any()]

    def mean(v):
        v = v[np.isfinite(v)]
        return float(np.mean(v)) if len(v) else np.nan

    def stats_of(idx):
        res = {"%s|%s" % k: mean(X[k][idx]) for k in used}
        for name, (a, b) in CONTRASTS.items():
            res[name] = res.get(a + "|loss", np.nan) - res.get(b + "|loss", np.nan)
        res["free_late"], res["free_early"] = mean(late[idx]), mean(early[idx])
        res["Fl-Fe"] = res["free_late"] - res["free_early"]
        events = [res.get("grasp|loss", np.nan), res.get("release|loss", np.nan)]
        res["GR-F"] = (np.nanmean(events) if np.isfinite(events).any() else np.nan) - res.get("free|loss", np.nan)
        if ("free", "delay_cost") in X and ("free", "delay_cost") in used:
            contact = [res.get("grasp|delay_cost", np.nan), res.get("release|delay_cost", np.nan)]
            res["H2"] = (np.nanmean(contact) if np.isfinite(contact).any() else np.nan) - res["free|delay_cost"]
            res["H2_approach"] = res.get("approach|delay_cost", np.nan) - res["free|delay_cost"]
        return res

    point = stats_of(np.arange(n))
    boots = [stats_of(rng.choice(n, n)) for _ in range(n_boot)]
    out = {}
    for key, v in point.items():
        bv = np.array([b[key] for b in boots], float)
        bv = bv[np.isfinite(bv)]
        if len(bv):
            out[key] = (float(v), float(np.std(bv)), float(np.percentile(bv, 2.5)), float(np.percentile(bv, 97.5)))
        else:
            out[key] = (float(v), float("nan"), float("nan"), float("nan"))
    starts = {ph: int(np.isfinite(X[(ph, "loss")]).sum()) for ph in PHASES}
    return {"stats": out, "n": n, "starts": starts}


def analyze(srows, groups=None, sizes=None, keep_order=False, n_boot=N_BOOT, seed=SEED):
    """Cells and pools of one suite.

    The resamples of a cell depend on the cells before it, so the order is part of a result:
    groups      lists of policies that are bootstrapped from one generator (default: all policies in one group);
                within a group the cells go in sorted (policy, task) order, or, with keep_order, policy by policy
                in the listed order
    sizes       push sizes in the order they are analysed (default: ascending)
    The released results of LIBERO-Long and LIBERO-Object use two groups, the four VLAs and the two WAMs.
    """
    policies = sorted({r["policy"] for r in srows})
    groups = groups or [policies]
    sizes = list(sizes) if sizes is not None else sorted({r["size"] for r in srows})
    cells = {}
    for group in groups:
        rng = np.random.default_rng(seed)
        names = sorted({(r["policy"], r["task"]) for r in srows if r["policy"] in group},
                       key=lambda c: (group.index(c[0]) if keep_order else c[0], c[1]))
        for size in sizes:
            for c in names:
                sub = [r for r in srows if (r["policy"], r["task"]) == c and r["size"] == size]
                if sub:
                    cells[(c[0], c[1], size)] = cell_stats(sub, rng, n_boot)
    out = {"n_starts": len({(r["policy"], r["task"], r["init"], r["phase"]) for r in srows}),
           "policies": policies, "sizes": sizes, "cells": {}, "pooled": {}}
    for (p, t, size), st in cells.items():
        out["cells"]["%s|%s|%.2f" % (p, t, size)] = st
    for size in sizes:
        for scope in ["all"] + policies:
            sub = {c: st for c, st in cells.items() if c[2] == size and (scope == "all" or c[0] == scope)}
            keys = sorted({k for st in sub.values() for k in st["stats"]})
            out["pooled"]["%s|%.2f" % (scope, size)] = {k: stats.pooled(sub, k, floor=0.5) for k in keys}
    return out


def pool_scope(result, policies, size, key):
    """Pool one statistic over the cells of some policies (e.g. the four VLAs)."""
    sub = {}
    for name, st in result["cells"].items():
        p, _, s = name.split("|")
        if p in policies and abs(float(s) - size) < 1e-9:
            sub[name] = st
    return stats.pooled(sub, key, floor=0.5)


def text_table(result, size=None):
    """Loss per phase and the contrasts, per policy and pooled (pp)."""
    size = result["sizes"][-1] if size is None else size
    keys = ["%s|loss" % ph for ph in PHASES] + ["A-G", "A-F"]
    lines = ["push %.2f, %d starts; pp, DerSimonian-Laird over cells [95%% interval]" % (size, result["n_starts"]),
             "%-10s %s" % ("", "".join("%-22s" % k.replace("|loss", "") for k in keys)) + "p(A-G)"]
    for scope in result["policies"] + ["all"]:
        pool = result["pooled"]["%s|%.2f" % (scope, size)]
        cols = []
        for k in keys:
            v = pool.get(k)
            cols.append("%-22s" % ("-" if v is None else "%5.1f [%5.1f, %5.1f]" % (
                100 * v["mean"], 100 * v["low"], 100 * v["high"])))
        ag = pool.get("A-G")
        lines.append("%-10s %s%s" % (scope, "".join(cols), "-" if ag is None else stats.format_p(ag["p"])))
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ push timing
def sweep_table(rows, scopes, n_boot=N_BOOT, seed=SEED):
    """Loss by the start of the push, from the branches of a sweep (python -m nwyt break --sweep lo:hi:step).

    A sweep start is named t<k>: it lies k steps after the first closure g of the base run (k < 0: before it).
    scopes: {name: policies}.  All starts of a scope are pooled; the interval comes from resampling
    (policy, task, initial state) clusters.  Returns rows {scope, k, time_s, loss, low, high, starts}."""
    by = defaultdict(dict)
    for r in rows:
        by[(r["policy"], r["task"], r["init"], r["phase"])][r["branch"]] = r
    out = []
    for scope, policies in scopes.items():
        clusters, ks = {}, set()
        for (policy, task, init, phase), b in by.items():
            pushed = [x["success"] for x in b.values() if x["branch"].startswith("P") and x["direction"] in HORIZONTAL]
            if policy not in policies or "N" not in b or len(pushed) != len(HORIZONTAL) or not phase.startswith("t"):
                continue
            k = int(phase[1:])
            ks.add(k)
            clusters.setdefault((policy, task, init), {})[k] = b["N"]["success"] - float(np.mean(pushed))
        ks = sorted(ks)
        names = sorted(clusters, key=str)
        sums = np.array([[clusters[c].get(k, 0.0) for k in ks] for c in names])
        counts = np.array([[1.0 if k in clusters[c] else 0.0 for k in ks] for c in names])
        est = stats.cluster_bootstrap(sums, counts, np.random.default_rng(seed), n_boot)
        for k, (mean, low, high, n) in zip(ks, est):
            out.append({"scope": scope, "k": k, "time_s": k / 20.0, "loss": mean, "low": low, "high": high,
                        "starts": n})
    return out


# -------------------------------------------------------------------------------------------------------- cli
def cli(argv=None):
    ap = argparse.ArgumentParser(prog="nwyt break-analyze", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("rows", help="start files -> one row per branch")
    a.add_argument("runs", help="folder that holds the cell folders (searched recursively)")
    a.add_argument("--out", required=True, help=".csv or .csv.gz")
    b = sub.add_parser("table", help="branch rows -> loss per phase, per cell and pooled")
    b.add_argument("rows", nargs="+")
    b.add_argument("--groups", default="", help='policies bootstrapped together, e.g. "oft,pi0;cosmos"')
    b.add_argument("--size", type=float, default=None, help="push size of the printed table (default: the largest)")
    b.add_argument("--push", default="", help="letters of the pushed branches to analyse (default: P; VLABench: H)")
    b.add_argument("--late", type=int, default=0, help="a free-motion start at most this many steps before the "
                   "first closure is late (default: 1.5 s in the control steps of the suite)")
    b.add_argument("--json", default="", help="also write cells and pools to this file")
    c = sub.add_parser("sweep", help="branch rows of a push-timing sweep -> loss by the start of the push")
    c.add_argument("rows", nargs="+")
    c.add_argument("--scopes", default="", help='name=policy,policy;... (default: one scope per policy)')
    c.add_argument("--out", default="", help="also write the table to this .csv")
    args = ap.parse_args(argv)
    if args.cmd == "sweep":
        rows = [r for p in args.rows for r in read_rows(p)]
        scopes = {x.split("=")[0]: x.split("=")[1].split(",") for x in args.scopes.split(";") if x}
        scopes = scopes or {p: [p] for p in sorted({r["policy"] for r in rows})}
        table = sweep_table(rows, scopes)
        for r in table:
            print("%-10s %+5.2f s  %5.1f pp [%5.1f, %5.1f]  %d starts" % (
                r["scope"], r["time_s"], 100 * r["loss"], 100 * r["low"], 100 * r["high"], r["starts"]))
        if args.out:
            with open(args.out, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, ["scope", "k", "time_s", "loss", "low", "high", "starts"],
                                   lineterminator=chr(10))
                w.writeheader()
                w.writerows({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()} for r in table)
        return 0
    if args.cmd == "rows":
        paths = sorted(glob.glob(os.path.join(args.runs, "**", "*_i*.pkl.gz"), recursive=True))
        rows = [r for p in paths for r in branch_rows(files.load_start(p))]
        write_rows(rows, args.out)
        print("%d branches of %d starts -> %s" % (len(rows), len(paths), args.out))
        return 0
    rows = [r for p in args.rows for r in read_rows(p)]
    for suite in sorted({r["suite"] for r in rows}):
        # a benchmark other than LIBERO names its pushed branches and counts its steps itself (nwyt/benchmarks)
        rules = benchmarks.rules(suite)
        srows = start_rows([r for r in rows if r["suite"] == suite],
                           push=args.push or getattr(rules, "PUSH", {}).get("prefix", "P"),
                           late=args.late or getattr(rules, "LATE", LATE))
        groups = [g.split(",") for g in args.groups.split(";") if g] or None
        result = analyze(srows, groups)
        print("# %s" % suite)
        if args.size is None or args.size in result["sizes"]:
            print(text_table(result, args.size))
        else:  # several suites in one file need not share their push sizes
            print("no branches of push size %.2f" % args.size)
        if args.json:
            path = args.json if len({r["suite"] for r in rows}) == 1 else args.json.replace(".json", "_%s.json" % suite)
            files.save_json(path, result, indent=1)
    return 0
