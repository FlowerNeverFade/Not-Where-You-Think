"""Recompute the numbers of the closed-loop model from the released tables (paper Fig. 3, Table S25, Sec. S5.4).

    python -m nwyt model --data <data package> [--out <folder>]

reads three tables of <data package>/model (their columns: README.md of that folder)

    pushed_branches.csv.gz    one row per pushed branch of the four VLAs on LIBERO-Long (push 0.5 and 1.0)
    pushed_queries.csv.gz     one row per query of a pushed branch before the unpushed closure
    probe_queries_oft.csv     single-query probes of OpenVLA-OFT with the object moved by 1 or 2 cm

and writes, with unrounded values,

    gain.csv                  k(tau) in 0.2 s bins: gain_<policy> per VLA, gain_pooled = the mean of the four curves,
                              queries_<policy> = queries per bin
    contact.csv               p(tau) pooled over the queries of the VLAs, queries per bin
    fig3_offset.csv           Fig. 3b, Table S25 left.  Share of the offset left at the closure by the time from the
                              first re-observation to the unpushed closure: measured mean with interval and median
                              (misalignment at the closure / offset at the re-observation, capped at 3), model, model
                              without the contact term; for OpenVLA-OFT the model with k(tau) from the probes
    fig3_failure_time.csv     Fig. 3c, Table S25 right.  Failure of pushed branches whose unpushed branch succeeds,
                              same bins: measured with interval; model = L(S d) and curve_at_measured = L(measured
                              misalignment), both over the n_model branches first re-observed before the closure
    fig3_failure_policy.csv   the same for the approach starts, per VLA and pooled over their branches
    failure_group.csv         the same by start group: approach, free motion first re-observed more (free_early) or
                              at most (free_late) 1.25 s before the closure, grasp pushes that start before it
    failure_push05.csv        the same at push 0.5 with L fitted at push 1.0 (Table S25, bottom)
    fig3_residual_shift.csv   Fig. 3d.  Shift of the hand at the closure by residual size in three windows; shift_cm:
                              k(tau) averaged over the VLAs and a query every 8 steps; shift_cm_<policy>: its own
    fig3_scalars.json         controller: coefficients and shares from the closed form, the coefficients used by the
                              recursion, the steady share of four other controllers (Sec. S5.2); mean gain at push
                              1.0 1.0-1.2 s before the closure and in the last 0.2 s; contact share in the last
                              0.4 s; failure curve per VLA; Fig. 3d: residual bound, learned size and misalignment
                              of the failures (typed from Sec. S5.7, with their sources), cm per unit by window

Branches: both closures on the target object, push 1.0 unless stated; free-motion and approach starts in the time
bins.  Intervals: 95%, 2,000 resamples of (policy, task, initial state) clusters, one generator per group of tables,
used in the order of the rows.  Prints the model against the runs and returns 1 if a value of EXPECTED does not
print as in the paper.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import sys

import numpy as np

from .. import data
from . import closed_loop as cl

POLICIES = ("oft", "pi0", "pi05", "groot")
TEXT_COLUMNS = ("policy", "phase", "direction")
TIME_EDGES = (0, 5, 10, 15, 20, 25, 30, 40, 50, 60)    # steps from the first re-observation to the closure
LATE_STEPS = 25               # free-motion starts first re-observed at most 1.25 s before the closure are "late"
SHARE_CAP = 3.0               # cap of a branch's measured share left
GROUPS = ("approach", "free_early", "free_late", "grasp_pre")
N_BOOT = 2000
SEED = 0

# Fig. 3d: window, steps from its start to the closure, steps with the residual
WINDOWS = (("free", 48, 16), ("approach", 16, 16), ("grasp", 8, 8))
RESIDUAL_GRID = np.round(np.arange(31) * 0.01, 3)
RESIDUAL_BOUND = 0.3
POOLED_EXEC_STEPS = 8
# the two bands of Fig. 3d, as printed in Sec. S5.7; they are measured in the fixing runs, not in the tables read here
LEARNED_RESIDUAL = (0.014, 0.027)
LEARNED_SOURCE = ("as printed in Sec. S5.7: smallest and largest mean absolute value of the trained residual per "
                  "translation dimension (action units), over the windows of OpenVLA-OFT, pi0.5 and RynnVLA-002, late "
                  "in training")
FAILURE_MISALIGNMENT_CM = (2.7, 3.6)
FAILURE_SOURCE = ("as printed in Sec. S5.7: smallest and largest median, over OpenVLA-OFT and RynnVLA-002 on tasks 0 "
                  "and 8, of the distance of the hand at the first failed closure on the second object from its median "
                  "position, relative to the object, at the successful closures of the same policy and task")
OTHER_CONTROLLERS = ((300.0, 20.0), (1500.0, 20.0), (150.0, 10.0), (150.0, 40.0))    # stiffness, rate (Sec. S5.2)

# values printed in the paper, in percent (Sec. 5, Sec. S5.2, Table S25)
EXPECTED = {
    "controller/first_step": "12.6", "controller/steady": "26.5",
    "share_left_0.25-0.5s/model": "89.8", "share_left_0.25-0.5s/measured": "91.5",
    "approach/pooled/model": "31.4", "approach/pooled/measured": "34.6",
    "approach/oft/model": "40.1", "approach/oft/measured": "40.0",
    "approach/pi0/model": "28.5", "approach/pi0/measured": "33.0",
    "approach/pi05/model": "19.7", "approach/pi05/measured": "23.3",
    "approach/groot/model": "37.7", "approach/groot/measured": "42.5",
    "approach_push05/pooled/model": "13.9", "approach_push05/pooled/measured": "16.4",
    "approach_push05/oft/model": "14.6", "approach_push05/oft/measured": "15.9",
    "approach_push05/pi0/model": "14.9", "approach_push05/pi0/measured": "18.0",
    "approach_push05/pi05/model": "9.4", "approach_push05/pi05/measured": "9.9",
    "approach_push05/groot/model": "17.0", "approach_push05/groot/measured": "22.2",
}


# ------------------------------------------------------------------------------------------------- tables
def read_table(path):
    """The columns of a CSV table as arrays: text for policy, phase and direction, numbers (nan where empty)."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        names = next(reader)
        columns = list(zip(*reader))
    return {name: np.array(col) if name in TEXT_COLUMNS else np.array([float(x) if x else np.nan for x in col])
            for name, col in zip(names, columns)}


def write_csv(path, rows):
    def cell(x):
        if isinstance(x, float):
            return "" if np.isnan(x) else repr(float(x))
        return x

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(list(rows[0]))
        for row in rows:
            w.writerow([cell(x) for x in row.values()])


def finite_mean(values):
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else float("nan")


def cluster_interval(values, labels, rng, n_boot=N_BOOT):
    """Mean of `values` and its 95% interval from a cluster bootstrap: in every resample the clusters, taken in the
    order of their sorted labels, get multinomial weights."""
    if not len(values):
        return float("nan"), float("nan"), float("nan")
    keys, inverse = np.unique(labels, return_inverse=True)
    total = np.bincount(inverse, weights=values, minlength=len(keys))
    count = np.bincount(inverse, minlength=len(keys)).astype(float)
    weights = rng.multinomial(len(keys), np.full(len(keys), 1.0 / len(keys)), size=n_boot).astype(float)
    boots = (weights @ total) / np.maximum(weights @ count, 1e-9)
    return float(total.sum() / count.sum()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


# --------------------------------------------------------------------------------------------- parameters
def parameters(queries):
    """k(tau) per policy and p(tau) pooled over the policies, in the bins of tau (Sec. S5.4, "Parameters")."""
    use = cl.gain_queries(queries["size"], queries["offset_cm"])
    gain = queries["commanded_shift_cm"] / queries["offset_cm"]
    steps = queries["steps_to_closure"]
    k, counts = {}, {}
    for policy in POLICIES:
        z = use & (queries["policy"] == policy)
        k[policy], counts[policy] = cl.binned_mean(steps[z], gain[z])
    contact, contact_count = cl.binned_mean(steps[use], queries["contact"][use])
    return {"gain": k, "gain_queries": counts, "gain_pooled": np.mean([k[m] for m in POLICIES], axis=0),
            "contact": contact, "contact_queries": contact_count}


def probe_gain(probes):
    """k(tau) of OpenVLA-OFT from its single-query probes: the mean gain at each probed time to the closure, read at
    the bin centers (Sec. S5.4)."""
    steps = np.unique(probes["steps_to_closure"])
    mean = [probes["gain"][probes["steps_to_closure"] == s].mean() for s in steps]
    return np.interp(cl.TAU_MID, steps / cl.RATE_HZ, mean)


# ------------------------------------------------------------------------------------------- per branch
def branch_values(b, par, probe_k, coefficients=cl.COEFFICIENTS):
    """Per branch: start group, time bin, measured share left, the model's share left S in three variants, the
    failure curve of its policy at the model's offset S d[s+e] and at the measured misalignment."""
    n = len(b["policy"])
    steps_left = b["steps_to_closure"] - b["exec_steps"]
    valid = (b["same_object"] == 1) & np.isfinite(b["misalignment_cm"])
    contact = cl.curve(par["contact"])
    variants = {"model": (par["gain"], contact), "model_no_contact": (par["gain"], None),
                "model_probe_gain_oft": ({"oft": probe_k}, contact)}
    shares = {name: np.full(n, np.nan) for name in variants}
    done = {}
    for i in np.flatnonzero(valid):
        policy, left = str(b["policy"][i]), int(steps_left[i])
        for name, (gains, p) in variants.items():
            if policy not in gains:
                continue
            key = (name, policy, left)
            if key not in done:
                done[key] = cl.share_left(left, cl.curve(gains[policy]), p, int(b["exec_steps"][i]),
                                          coefficients=coefficients)
            shares[name][i] = done[key]

    group = np.array(b["phase"], dtype="U10")
    free, grasp = b["phase"] == "free", b["phase"] == "grasp"
    group[free & (steps_left <= LATE_STEPS)] = "free_late"
    group[free & (steps_left > LATE_STEPS)] = "free_early"
    group[grasp & (b["s"] < b["g"])] = "grasp_pre"
    group[grasp & (b["s"] >= b["g"])] = "grasp_post"

    failed = 1.0 - b["success"]
    fit_rows = valid & (b["size"] == 1.0) & (b["success_unpushed"] == 1) & np.isin(group, ("free_early", "free_late"))
    curves, p_model, p_curve = {}, np.full(n, np.nan), np.full(n, np.nan)
    for policy in POLICIES:
        mine = b["policy"] == policy
        rows = fit_rows & mine
        beta = cl.fit_failure_curve(b["misalignment_cm"][rows], failed[rows])
        curves[policy] = {"beta": beta, "branches": int(rows.sum())}
        z = valid & mine & np.isfinite(shares["model"])
        p_model[z] = cl.predict_failure(beta, b["offset_cm"][z], shares["model"][z])
        p_curve[z] = cl.failure_curve(beta, b["misalignment_cm"][z])
    labels = np.array(["%s|%d|%d" % key for key in zip(b["policy"], b["task"], b["init"])])
    return dict(shares, valid=valid, group=group, failed=failed, p_model=p_model, p_curve=p_curve, curves=curves,
                labels=labels, time_bin=np.searchsorted(TIME_EDGES, steps_left, side="left") - 1,
                share=np.minimum(b["misalignment_cm"] / b["offset_cm"], SHARE_CAP))


def time_columns(j):
    return {"time_low_s": TIME_EDGES[j] / cl.RATE_HZ, "time_high_s": TIME_EDGES[j + 1] / cl.RATE_HZ}


def offset_rows(b, v, rng):
    rows = []
    x = v["valid"] & (b["size"] == 1.0) & np.isin(b["phase"], ("free", "approach"))
    for j in range(len(TIME_EDGES) - 1):
        z = x & (v["time_bin"] == j)
        oft = z & (b["policy"] == "oft")
        mean, low, high = cluster_interval(v["share"][z], v["labels"][z], rng)
        rows.append(dict(time_columns(j), n=int(z.sum()), measured_mean=mean, measured_low=low, measured_high=high,
                         measured_median=float(np.median(v["share"][z])) if z.any() else float("nan"),
                         model=finite_mean(v["model"][z]),
                         model_no_contact=finite_mean(v["model_no_contact"][z]),
                         model_probe_gain_oft=finite_mean(v["model_probe_gain_oft"][oft]), n_oft=int(oft.sum()),
                         measured_mean_oft=finite_mean(v["share"][oft])))
    return rows


def unpushed_succeeds(b, v, size):
    """Pushed branches of one size with both closures on the target whose unpushed branch succeeds."""
    return v["valid"] & (b["size"] == size) & (b["success_unpushed"] == 1)


def failure_row(z, v, rng):
    measured, low, high = cluster_interval(v["failed"][z], v["labels"][z], rng)
    return {"n": int(z.sum()), "measured": measured, "measured_low": low, "measured_high": high,
            "model": finite_mean(v["p_model"][z]), "curve_at_measured": finite_mean(v["p_curve"][z]),
            "n_model": int(np.isfinite(v["p_model"][z]).sum())}


def time_rows(b, v, rng, size=1.0):
    timed = unpushed_succeeds(b, v, size) & np.isin(v["group"], ("free_early", "free_late", "approach"))
    return [dict(time_columns(j), **failure_row(timed & (v["time_bin"] == j), v, rng))
            for j in range(len(TIME_EDGES) - 1)]


def policy_rows(b, v, rng, size=1.0):
    approach = unpushed_succeeds(b, v, size) & (v["group"] == "approach")
    rows = [dict(policy=m, **failure_row(approach & (b["policy"] == m), v, rng)) for m in POLICIES]
    return rows + [dict(policy="pooled", **failure_row(approach, v, rng))]


def group_rows(b, v, rng, size=1.0, groups=GROUPS):
    base = unpushed_succeeds(b, v, size)
    return [dict(group=g, **failure_row(base & (v["group"] == g), v, rng)) for g in groups]


def push05_rows(b, v):
    """The tables at push 0.5 in one file: table = group, time or policy_approach."""
    def keyed(table, key, row, drop):
        return dict({"table": table, "key": key}, **{k: x for k, x in row.items() if k not in drop})

    rng = np.random.default_rng(SEED)
    # the intervals of Table S25 come from the draws that follow those of the start groups of both push sizes:
    # these eight tables are resampled first and not kept
    for size in (0.5, 1.0):
        group_rows(b, v, rng, size, ("free_early", "free_late", "approach", "grasp_pre"))
    rows = [keyed("group", r["group"], r, ("group",)) for r in group_rows(b, v, rng, 0.5)]
    rows += [keyed("time", "%g-%g" % (r["time_low_s"], r["time_high_s"]), r, ("time_low_s", "time_high_s"))
             for r in time_rows(b, v, rng, 0.5)]
    return rows + [keyed("policy_approach", r["policy"], r, ("policy",)) for r in policy_rows(b, v, rng, 0.5)]


# ------------------------------------------------------------------------------------------------- Fig. 3d
def residual_rows(par, exec_steps, coefficients=cl.COEFFICIENTS):
    contact, pooled = cl.curve(par["contact"]), cl.curve(par["gain_pooled"])
    rows = []
    for name, start, steps in WINDOWS:
        for units in RESIDUAL_GRID:
            row = {"window": name, "residual_units": float(units),
                   "shift_cm": cl.residual_shift(units, start, steps, pooled, contact, POOLED_EXEC_STEPS, coefficients)}
            for m in POLICIES:
                row["shift_cm_" + m] = cl.residual_shift(units, start, steps, cl.curve(par["gain"][m]), contact,
                                                         exec_steps[m], coefficients)
            rows.append(row)
    return rows


def scalars(queries, par, v, exec_steps, coefficients=cl.COEFFICIENTS):
    names = ("a", "b", "a_prime", "b_prime")
    closed = cl.controller_coefficients()
    first, steady = cl.controller_shares(closed)
    other = [{"stiffness": s, "rate_hz": hz, "steady_share": cl.controller_shares(cl.controller_coefficients(s, hz))[1]}
             for s, hz in OTHER_CONTROLLERS]
    contact, pooled = cl.curve(par["contact"]), cl.curve(par["gain_pooled"])
    windows = {}
    for name, start, steps in WINDOWS:
        slope = cl.residual_shift(1.0, start, steps, pooled, contact, POOLED_EXEC_STEPS, coefficients)
        by_policy = {m: cl.residual_shift(1.0, start, steps, cl.curve(par["gain"][m]), contact, exec_steps[m],
                                          coefficients) for m in POLICIES}
        windows[name] = {"start_steps_before_closure": start, "steps": steps, "cm_per_unit": slope,
                         "cm_per_unit_by_policy": by_policy,
                         "shift_at_learned_cm": [u * slope for u in LEARNED_RESIDUAL],
                         "units_for_failure_misalignment": [cm / slope for cm in FAILURE_MISALIGNMENT_CM]}
    use = cl.gain_queries(queries["size"], queries["offset_cm"])
    large = (queries["size"] == 1.0) & (queries["offset_cm"] >= 1.0)
    gain = queries["commanded_shift_cm"] / queries["offset_cm"]
    steps = queries["steps_to_closure"]

    def mean(values, rows):
        return float(values[rows].mean()) if rows.any() else None

    def gain_at(low, high):
        """Mean gain of the queries of push 1.0 with tau in (low, high] steps."""
        z = large & (steps > low) & (steps <= high)
        return {"tau_low_s": low / cl.RATE_HZ, "tau_high_s": high / cl.RATE_HZ, "mean": mean(gain, z),
                "mean_by_policy": {m: mean(gain, z & (queries["policy"] == m)) for m in POLICIES}}

    return {
        "controller": {"stiffness": 150.0, "rate_hz": cl.RATE_HZ, "coefficients_closed_form": dict(zip(names, closed)),
                       "first_step_share": first, "steady_share": steady, "other_controllers": other,
                       "coefficients_recursion": dict(zip(names, coefficients))},
        "exec_steps": exec_steps,
        "gain_push1": [gain_at(20, 24), gain_at(0, 4)],
        "contact_share_last": {"tau_low_s": 0.0, "tau_high_s": 8 / cl.RATE_HZ,
                               "share": mean(queries["contact"], use & (steps <= 8))},
        "failure_curve": {m: dict(zip(("b0", "b1", "b2"), c["beta"]), branches=c["branches"])
                          for m, c in v["curves"].items()},
        "residual": {"bound_units": RESIDUAL_BOUND, "learned_units": list(LEARNED_RESIDUAL),
                     "learned_source": LEARNED_SOURCE, "failure_misalignment_cm": list(FAILURE_MISALIGNMENT_CM),
                     "failure_misalignment_source": FAILURE_SOURCE, "windows": windows},
    }


# ------------------------------------------------------------------------------------------------- all files
def compute(folder, coefficients=cl.COEFFICIENTS):
    """Every output, {file name: rows or object}, from the three tables in `folder`."""
    b = read_table(os.path.join(folder, "pushed_branches.csv.gz"))
    queries = read_table(os.path.join(folder, "pushed_queries.csv.gz"))
    probes = read_table(os.path.join(folder, "probe_queries_oft.csv"))
    par = parameters(queries)
    exec_steps = {m: int(b["exec_steps"][b["policy"] == m][0]) for m in POLICIES}
    v = branch_values(b, par, probe_gain(probes), coefficients)
    bins = [{"tau_low_s": float(cl.TAU_EDGES[j]), "tau_high_s": float(cl.TAU_EDGES[j + 1])} for j in range(cl.N_BINS)]
    out = {}
    out["gain.csv"] = [dict(bins[j], **{"gain_" + m: float(par["gain"][m][j]) for m in POLICIES},
                            gain_pooled=float(par["gain_pooled"][j]),
                            **{"queries_" + m: int(par["gain_queries"][m][j]) for m in POLICIES})
                       for j in range(cl.N_BINS)]
    out["contact.csv"] = [dict(bins[j], contact_share=float(par["contact"][j]), queries=int(par["contact_queries"][j]))
                          for j in range(cl.N_BINS)]
    rng = np.random.default_rng(SEED)      # one generator for the next four tables, in this order
    out["fig3_offset.csv"] = offset_rows(b, v, rng)
    out["fig3_failure_time.csv"] = time_rows(b, v, rng)
    out["fig3_failure_policy.csv"] = policy_rows(b, v, rng)
    out["failure_group.csv"] = group_rows(b, v, rng)
    out["failure_push05.csv"] = push05_rows(b, v)
    out["fig3_residual_shift.csv"] = residual_rows(par, exec_steps, coefficients)
    out["fig3_scalars.json"] = scalars(queries, par, v, exec_steps, coefficients)
    return out


def headline(out):
    """The values of EXPECTED, as fractions."""
    controller = out["fig3_scalars.json"]["controller"]
    row = out["fig3_offset.csv"][1]
    values = {"controller/first_step": controller["first_step_share"], "controller/steady": controller["steady_share"],
              "share_left_0.25-0.5s/model": row["model"], "share_left_0.25-0.5s/measured": row["measured_mean"]}
    for r in out["fig3_failure_policy.csv"]:
        values["approach/%s/model" % r["policy"]] = r["model"]
        values["approach/%s/measured" % r["policy"]] = r["measured"]
    for r in out["failure_push05.csv"]:
        if r["table"] == "policy_approach":
            values["approach_push05/%s/model" % r["key"]] = r["model"]
            values["approach_push05/%s/measured" % r["key"]] = r["measured"]
    return values


def report(out):
    """Print the model against the runs; returns the keys of EXPECTED that do not print as in the paper."""
    values = headline(out)
    pct = {key: "%.1f" % (100 * x) for key, x in values.items()}
    row = out["fig3_offset.csv"][1]
    print("controller (stiffness 150, 20 Hz): %s%% of a commanded step in the first control step, %s%% per step in "
          "steady motion" % (pct["controller/first_step"], pct["controller/steady"]))
    print("share of the offset left at the closure, first re-observed 0.25-0.5 s before it (%d branches):" % row["n"])
    print("  model %s%% (%.6f)   measured %s%% (%.6f) [%.1f, %.1f]" % (
        pct["share_left_0.25-0.5s/model"], row["model"], pct["share_left_0.25-0.5s/measured"], row["measured_mean"],
        100 * row["measured_low"], 100 * row["measured_high"]))
    push05 = [dict(r, policy=r["key"]) for r in out["failure_push05.csv"] if r["table"] == "policy_approach"]
    for title, name, rows in (("push 1.0", "approach", out["fig3_failure_policy.csv"]),
                              ("push 0.5 with L fitted at push 1.0", "approach_push05", push05)):
        print("failure after an approach push where the unpushed branch succeeds, %s:" % title)
        for r in rows:
            print("  %-7s n %5d   model %5s%% (%.6f)   measured %5s%% (%.6f) [%.1f, %.1f]" % (
                r["policy"], r["n"], pct["%s/%s/model" % (name, r["policy"])], r["model"],
                pct["%s/%s/measured" % (name, r["policy"])], r["measured"], 100 * r["measured_low"],
                100 * r["measured_high"]))
        gaps = [abs(r["model"] - r["measured"]) for r in rows if r["policy"] != "pooled"]
        print("  largest difference for one VLA: %.1f pp" % (100 * max(gaps)))
    wrong = [key for key, text in EXPECTED.items() if pct.get(key) != text]
    for key in wrong:
        print("DIFFERS from the paper: %s prints %s, paper %s (unrounded %r)" % (
            key, pct.get(key), EXPECTED[key], values.get(key)))
    if not wrong:
        print("all %d values print as in the paper" % len(EXPECTED))
    return wrong


def write(out, folder):
    os.makedirs(folder, exist_ok=True)
    for name, content in out.items():
        path = os.path.join(folder, name)
        if name.endswith(".json"):
            with open(path, "w", newline="\n", encoding="utf-8") as f:
                json.dump(content, f, indent=2, sort_keys=True)
                f.write("\n")
        else:
            write_csv(path, content)


def cli(argv=None):
    ap = argparse.ArgumentParser(prog="python -m nwyt model", description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default=None, help="folder of the data package (default: $NWYT_DATA, else ./data)")
    ap.add_argument("--out", default="", help="also write the result files to this folder (results/model of the "
                                              "repository holds them; `paper figures` draws Fig. 3 from there)")
    args = ap.parse_args(argv)
    out = compute(os.path.dirname(data.require("model/pushed_branches.csv.gz", args.data)))
    if args.out:
        write(out, args.out)
        print("wrote %d files to %s" % (len(out), args.out))
    return 1 if report(out) else 0


if __name__ == "__main__":
    sys.exit(cli())
