"""Fixing: from evaluation rollouts to the rescue per window and the contrasts between windows (paper Sec. S2.4).

    python -m nwyt fix-analyze rows  runs/fix --out rollouts.csv.gz
        one row per evaluation rollout of every run below the folder: the format of the released results
    python -m nwyt fix-analyze table rollouts.csv.gz [--split heldout] [--policies oft,pi0,pi05,cosmos,rynn]
        per cell and window: the rescue of the trained and of the untrained residual and the learned rescue;
        the positive control; the 2x2 contrasts; DerSimonian-Laird pools over the cells that pass the control.
        On the released table this analyses the run set `main` (Table 3); --set finer, anchored, ... the others

Gain of a rollout: its success minus the mean success of the frozen-policy rollouts of the same window and initial
state (under the same fresh noise).  The gains of an initial state are averaged over training seeds and noise salts.
  rescue    mean gain over the initial states whose base run failed
  learned   per initial state, trained minus untrained
Intervals: 4,000 bootstrap resamples of the initial states, drawn within each base outcome; p-values: 4,000 random
sign flips.  A cell passes the positive control if the residual trained at every step (ALL) has a positive rescue
with p < 0.05.  The 2x2 contrasts use the initial states that have all four windows FREE1, GRASP1, FREE2, GRASP2.
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import gzip
import json
import os

import numpy as np

from .. import files, stats
from ..phases import WINDOWS

B = 4000
SEED = 0
KINDS = ("trained", "untrained", "trained_sample")
ARMS4 = ("FREE1", "GRASP1", "FREE2", "GRASP2")
PAIRS = (("GRASP1", "FREE1"), ("GRASP2", "FREE2"), ("RANDOM", "FREE1"), ("CARRY1", "FREE1"), ("REL1", "FREE1"),
         ("GRASP1", "RANDOM"), ("GRASP2", "RANDOM"), ("GRASP1F", "FREE1"), ("REL1F", "FREE1"), ("GRASP2F", "FREE2"))
COLUMNS = ("suite", "policy", "task", "window", "run", "kind", "salt", "key", "split", "weight", "success",
           "base_success", "base_stage")


# ------------------------------------------------------------------------------------------------------- rows
def run_rows(folder):
    """The rows of one run folder (python -m nwyt fix)."""
    with open(os.path.join(folder, "eval_summary.json")) as f:
        summary = json.load(f)
    with open(os.path.join(folder, "eval_rows.json")) as f:
        rows = json.load(f)
    untrained = any(r["kind"] == "untrained" for r in rows)
    run = "untrained" if untrained else "s%d" % int(summary["seed"])   # as in the released results
    out = []
    for r in rows:
        out.append({"suite": summary["suite"], "policy": summary["policy"], "task": int(summary["task"]),
                    "window": summary["window"], "run": run,
                    "kind": r["kind"], "salt": r["salt"], "key": "%s:%d" % (r["key"][0], int(r["key"][1])),
                    "split": r["split"], "weight": float(r["weight"]), "success": int(bool(r["success"])),
                    "base_success": int(bool(r["base_success"])), "base_stage": r["base_stage"]})
    return out


def write_rows(rows, path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "wt", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read_rows(path, run_set=None):
    """Rows of a rollout table.  run_set keeps one run set of the released table (its column `set`), which repeats
    some windows under another renderer; rows without that column are all kept."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if not run_set or r.get("set", run_set) == run_set]
    for r in rows:
        r["task"], r["success"], r["base_success"] = int(r["task"]), int(r["success"]), int(r["base_success"])
        r["weight"] = float(r["weight"])
    return rows


# ------------------------------------------------------------------------------------------------- statistics
def gains(rows, split=None):
    """data[cell][window][kind] = {initial state: [gain per rollout]}, meta[cell][initial state] = (stage, weight).

    split: "train" or "heldout" keeps that half of the initial states (None: all)."""
    succ = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(dict)))
    frozen = collections.defaultdict(lambda: collections.defaultdict(dict))
    recorded, meta = collections.defaultdict(dict), collections.defaultdict(dict)
    for r in rows:
        if split is not None and r["split"] != split:
            continue
        cell, k = (r["policy"], r["task"]), r["key"]
        meta[cell][k] = (r["base_stage"], r["weight"])
        recorded[cell][k] = float(r["base_success"])
        if r["kind"] == "frozen":
            frozen[cell][r["window"]].setdefault(k, []).append(float(r["success"]))
        else:
            succ[cell][r["window"]][r["kind"]].setdefault(k, []).append(float(r["success"]))
    data = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(dict)))
    for cell in succ:
        for window in succ[cell]:
            for kind, per in succ[cell][window].items():
                for k, xs in per.items():
                    b = np.mean(frozen[cell][window][k]) if k in frozen[cell][window] else recorded[cell][k]
                    data[cell][window][kind][k] = [x - b for x in xs]
    return data, meta


def effect(per_init, meta, rng, subset=None, weighted=True):
    """{initial state: [gain]} -> estimate, 95% interval, sign-flip p, initial states, bootstrap standard error."""
    keys = [k for k in sorted(per_init, key=str) if subset is None or subset(meta[k][0])]
    if not keys:
        return None
    x = np.array([np.mean(per_init[k]) for k in keys])
    w = np.array([meta[k][1] if weighted else 1.0 for k in keys])
    est = float((w * x).sum() / w.sum())
    strata = [np.array([n for n, k in enumerate(keys) if (meta[k][0] == "success") == s]) for s in (True, False)]
    strata = [s for s in strata if len(s)]
    idx = np.concatenate([s[rng.integers(0, len(s), (B, len(s)))] for s in strata], axis=1)
    boot = (w[idx] * x[idx]).sum(1) / w[idx].sum(1)
    flips = (w * x * rng.choice([-1.0, 1.0], (B, len(x)))).sum(1) / w.sum()
    p = float((np.abs(flips) >= abs(est) - 1e-12).mean())
    return {"estimate": est, "low": float(np.percentile(boot, 2.5)), "high": float(np.percentile(boot, 97.5)),
            "p": p, "n": len(x), "se": float(boot.std(ddof=1))}


def three(per_init, meta, rng):
    """overall: the weighted mean gain at the task's natural failure rate (a pooled success stands for natural /
    pooled successes); rescue: the mean gain on base failures; on_successes: the mean gain on base successes."""
    return {"overall": effect(per_init, meta, rng),
            "rescue": effect(per_init, meta, rng, lambda s: s != "success", False),
            "on_successes": effect(per_init, meta, rng, lambda s: s == "success", False)}


def diff(a, b, keys=None):
    """Per-initial-state difference of two sets of gains on their common initial states."""
    keys = set(a) & set(b) if keys is None else keys
    return {k: [np.mean(a[k]) - np.mean(b[k])] for k in keys}


def two_by_two(m):
    """m[window] = {initial state: [gain]} for the four windows -> {contrast: {initial state: [value]}}."""
    common = set.intersection(*[set(v) for v in m.values()])
    g = lambda a, k: np.mean(m[a][k])  # noqa: E731
    return len(common), {
        "grasp-free": {k: [0.5 * (g("GRASP1", k) + g("GRASP2", k) - g("FREE1", k) - g("FREE2", k))] for k in common},
        "second-first": {k: [0.5 * (g("FREE2", k) + g("GRASP2", k) - g("FREE1", k) - g("GRASP1", k))]
                         for k in common},
        "interaction": {k: [(g("GRASP2", k) - g("FREE2", k)) - (g("GRASP1", k) - g("FREE1", k))] for k in common},
        "GRASP2-FREE2": diff(m["GRASP2"], m["FREE2"], common),
        "GRASP1-FREE1": diff(m["GRASP1"], m["FREE1"], common),
        "FREE2-FREE1": diff(m["FREE2"], m["FREE1"], common)}


def analyze(rows, split=None, seed=SEED):
    """Per-cell statistics.  Returns {cell: {name: {"overall" | "rescue" | "on_successes": effect}}} with names
    "<WINDOW>/<kind>", "<WINDOW>/learned", "<A>-<B>" (trained), and "2x2 <kind>/<contrast>" for the kinds trained,
    untrained and learned; and the positive control per cell."""
    data, meta = gains(rows, split)
    rng = np.random.default_rng(seed)
    out, control = {}, {}
    for cell in sorted(data):
        mc, d, res = meta[cell], data[cell], {}
        for window in [w for w in WINDOWS if w in d]:
            for kind in [k for k in KINDS if k in d[window]]:
                res["%s/%s" % (window, kind)] = three(d[window][kind], mc, rng)
        learned = {w: diff(d[w]["trained"], d[w]["untrained"]) for w in d
                   if "trained" in d[w] and "untrained" in d[w]}
        for name, per in (("trained", {a: d[a].get("trained") for a in ARMS4 if a in d}),
                          ("untrained", {a: d[a].get("untrained") for a in ARMS4 if a in d}),
                          ("learned", {a: learned.get(a) for a in ARMS4})):
            if len(per) < 4 or any(v is None for v in per.values()):
                continue
            n, contrasts = two_by_two(per)
            for k, v in contrasts.items():
                res["2x2 %s/%s" % (name, k)] = three(v, mc, rng)
        for a, b in PAIRS:
            if "trained" in d.get(a, {}) and "trained" in d.get(b, {}):
                res["%s-%s" % (a, b)] = three(diff(d[a]["trained"], d[b]["trained"]), mc, rng)
        for window in [w for w in WINDOWS if w in learned]:
            res["%s/learned" % window] = three(learned[window], mc, rng)
        out[cell] = res
        e = res.get("ALL/trained", {}).get("rescue")
        control[cell] = {"rescue": e, "pass": bool(e is not None and e["estimate"] > 0 and e["p"] < 0.05)}
    return out, control


def pool(cells, name, part="rescue", keep=None):
    """DerSimonian-Laird pool of one statistic over cells (those in `keep`, default all).  A cell where no initial
    state changed has a bootstrap standard error of zero and gets 1.5 / n."""
    sub = {}
    for cell, res in cells.items():
        e = res.get(name, {}).get(part) if (keep is None or cell in keep) else None
        if e is not None:
            sub[cell] = {"stats": {name: (e["estimate"], e["se"])}, "n": e["n"]}
    return stats.pooled(sub, name, floor=1.5)


def text_table(cells, control, policies=None):
    keep = {c for c, v in control.items() if v["pass"] and (policies is None or c[0] in policies)}
    lines = ["positive control (ALL, trained): " + ", ".join(
        "%s_t%d %s" % (c[0], c[1], "pass" if v["pass"] else ("fail" if v["rescue"] else "not run"))
        for c, v in sorted(control.items()))]
    lines.append("%d cells pass; rescue in %% of base failures, learned in pp" % len(keep))
    lines.append("%-12s %10s %10s %10s" % ("window", "trained", "untrained", "learned"))
    for w in WINDOWS:
        vals = [pool(cells, "%s/%s" % (w, k), keep=keep) for k in ("trained", "untrained", "learned")]
        if all(v is None for v in vals):
            continue
        lines.append("%-12s %s" % (w, " ".join("%10s" % ("-" if v is None else "%+.1f" % (100 * v["mean"]))
                                               for v in vals)))
    for name in ("2x2 trained/grasp-free", "2x2 untrained/grasp-free", "2x2 learned/grasp-free",
                 "2x2 learned/GRASP1-FREE1", "2x2 learned/GRASP2-FREE2", "2x2 learned/FREE2-FREE1"):
        v = pool(cells, name, keep=keep)
        if v is not None:
            lines.append("%-28s %+.1f [%+.1f, %+.1f]  p %s  (%d cells)" % (
                name, 100 * v["mean"], 100 * v["low"], 100 * v["high"], stats.format_p(v["p"]), v["cells"]))
    return "\n".join(lines)


# -------------------------------------------------------------------------------------------------------- cli
def cli(argv=None):
    ap = argparse.ArgumentParser(prog="nwyt fix-analyze", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("rows", help="run folders -> one row per evaluation rollout")
    a.add_argument("runs", help="folder that holds the run folders (searched recursively)")
    a.add_argument("--out", required=True, help=".csv or .csv.gz")
    b = sub.add_parser("table", help="rollout rows -> rescue per window, per cell and pooled")
    b.add_argument("rows", nargs="+")
    b.add_argument("--split", choices=("train", "heldout"), default=None, help="one half of the initial states")
    b.add_argument("--policies", default="", help="pool only these policies (default: all)")
    b.add_argument("--set", dest="run_set", default="main", help="run set of the released table (its column `set`; "
                   "\"\" = every row).  Rows of your own runs have no such column and are all used")
    b.add_argument("--json", default="", help="also write the per-cell statistics to this file")
    args = ap.parse_args(argv)
    if args.cmd == "rows":
        folders = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(args.runs, "**", "eval_rows.json"),
                                                               recursive=True))
        rows = [r for f in folders for r in run_rows(f)]
        write_rows(rows, args.out)
        print("%d rollouts of %d runs -> %s" % (len(rows), len(folders), args.out))
        return 0
    rows = [r for p in args.rows for r in read_rows(p, args.run_set)]
    cells, control = analyze(rows, args.split)
    print(text_table(cells, control, set(args.policies.split(",")) if args.policies else None))
    if args.json:
        files.save_json(args.json, {"cells": {"%s|%d" % c: v for c, v in cells.items()},
                                    "positive_control": {"%s|%d" % c: v for c, v in control.items()}}, indent=1)
    return 0
