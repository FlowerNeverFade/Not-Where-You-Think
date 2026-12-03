"""Wrist image held after the push (paper Secs. S5.1 and S6.2, Table S41, Fig. S4b).

From every start of the breaking measure, three more kinds of branch.  Every query in the 8 steps after the chunk
(steps s+e to s+e+7; s the start, e the actions executed per query) receives the wrist image of the start; the
third-person image and the robot state are updated as usual.

    W                no push        N's first e actions, then the held image
    PW<k>_<d>_<m>    push           N's first e actions with the push of P<k>_<d>_<m>, then the held image
    WZ               nothing held   run like W through the same path; must repeat N

All of them draw the noise of N, so W differs from N, and PW from P, only through the held image.  The branches are
added to the start files of the cell, which must hold N and the pushed branches (python -m nwyt break).  Do not run it
while `break` writes to the same cell.

    python -m nwyt why wrist-held run   --base runs/base/oft_libero_10_t0.pkl --cell runs/break/libero_10/oft_t0
    python -m nwyt why wrist-held rows  runs/break --out runs/why/wrist_held
        held_starts.csv       one row per start: success of N and W, mean success of the four P and PW
        held_queries.csv.gz   one row per query of P in the 8 steps: commanded gain of P and of PW (Sec. S5.1)
    python -m nwyt why wrist-held table runs/why/wrist_held [--tasks 0,1,4,5,6,7] [--policies oft,pi0,pi05,groot]
        the commanded gain with the live and the held image by time to the closure; Table S41: per phase the held
        image alone (N - W), the perturbation loss with the live and with the held image, and their difference,
        the cost of the held image, pooled over policy-task cells with DerSimonian-Laird

The policy must execute at least as many actions per query as the push lasts.  --keys names the entries of the
observation that are held (default: wrist).  Every added branch stores the target object of its initial state (the
object nearest to the hand at the first grasp onset of the base run), which the gains need.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import time

import numpy as np

from .. import files, stats
from ..breaking.run import HORIZONTAL, PUSH_STEPS, branch_name, pushed, start_key
from ..phases import BREAKING_PHASES, DELAY, resume_point
from ..runtime.pool import EnvPool, PolicyClient, log
from ..runtime.rollouts import Spec, run_stream
from ..seeds import BASE_SALT, init_key, keyed_rng
from . import common

N_BOOT = 2000
SEED = 0
QUANTITIES = ("held_alone", "loss_live", "loss_held", "cost")
CONTRASTS = ("contact-free", "approach-free")   # mean of grasp and release minus free motion; approach minus free
GAIN_BINS = ((0, 8), (8, 16), (16, 24), (24, 32), (32, 40))   # steps to the closure: (low, high]
POLICY_BIN = (8, 32)                                          # 0.4-1.6 s, the per-policy gains of Sec. S5.1
WINDOW_STEPS = (10, 25)   # starts first re-observed 0.5-1.25 s before the closure of the base run (Sec. S6.2)
START_COLUMNS = ("suite", "policy", "task", "init", "phase", "s", "g", "exec_steps", "size", "success_n",
                 "success_w", "success_p_mean", "success_pw_mean", "short", "wz_same_actions", "wz_same_outcome")
QUERY_COLUMNS = ("suite", "policy", "task", "init", "phase", "direction", "query_step", "steps_to_closure",
                 "offset_cm", "offset_held_cm", "gain", "gain_held")


class HeldImage:
    """Rollout hook: the queries at steps lo <= t < hi get the entries `keys` of the observation at the start of the
    branch, also in the history frames of a policy that reads them.  `held` lists the steps where that happened."""

    def __init__(self, lo, hi, keys=("wrist",)):
        self.lo, self.hi, self.keys = int(lo), int(hi), tuple(keys)
        self.first, self.held = None, []

    def state(self, reply):
        if self.first is None:
            self.first = {k: np.array(reply["item"][k], copy=True) for k in self.keys}

    def observe(self, t, item):
        if self.lo <= t < self.hi:
            item.update(self.first)
            if item.get("history"):
                item["history"] = [dict(h, **self.first) for h in item["history"]]
            self.held.append(int(t))
        return item

    def act(self, t, action, call):
        return action


# ------------------------------------------------------------------------------------------------------- run
def add_arguments(ap):
    ap.add_argument("--base", required=True, help="base-run file of the cell")
    ap.add_argument("--cell", required=True, help="cell folder of python -m nwyt break; the branches are added to it")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--sim-gpu", type=int, default=None, help="card that draws with --render gpu (default: --gpu)")
    ap.add_argument("--render", choices=("gpu", "cpu"), default="", help="default: as the base run")
    ap.add_argument("--inits", default="0-49")
    ap.add_argument("--phases", default=",".join(BREAKING_PHASES))
    ap.add_argument("--mags", default="1.0", help="push sizes of the PW branches")
    ap.add_argument("--push-steps", type=int, default=PUSH_STEPS)
    ap.add_argument("--keys", default="wrist", help="entries of the observation that are held")
    ap.add_argument("--check", default="frac:0.02", help="starts with a WZ branch: all | none | frac:<p>")
    ap.add_argument("--progress", type=int, default=300)
    ap.add_argument("--name", default="wrist_held", help="<cell>/DONE_<name>.json is written at the end")


def run(args):
    t0 = time.time()
    base = files.load_base(args.base)
    policy_name, suite, task = base["policy"], base["suite"], int(base["task_id"])
    horizon, names, ex = int(base["horizon"]), base["priv_names"], int(base["exec_steps"])
    render = args.render or base.get("render") or "cpu"
    recs = {r["key"][1]: r for r in base["inits"] if r["key"][0] == "fixed"}
    keys = tuple(k for k in args.keys.split(",") if k)
    pushes = [(args.push_steps, d, float(m)) for m in args.mags.split(",") if m.strip() for d in HORIZONTAL]
    if ex < args.push_steps:
        raise SystemExit("the policy executes %d actions per query, fewer than the %d steps of a push" % (
            ex, args.push_steps))

    def checked(init, phase):
        if args.check in ("all", "none"):
            return args.check == "all"
        p = float(args.check.split(":", 1)[1])
        return keyed_rng("wz_check", *start_key(suite, policy_name, task, init), phase).random() < p

    columns = common.object_columns(names)
    work, total = [], 0
    for k in files.parse_ints(args.inits):
        for phase in args.phases.split(","):
            path = files.start_path(args.cell, phase, k)
            if not os.path.exists(path):
                continue
            old = files.load_start(path)
            if "N" not in old["branches"] or old["branches"]["N"].get("raw") is None:
                raise RuntimeError("%s has no unpushed branch N" % path)
            need = {"W"} | {branch_name("PW", *p) for p in pushes} | ({"WZ"} if checked(k, phase) else set())
            total += 1
            missing = need - set(old["branches"])
            if missing:
                g = old["meta"]["info"].get("g")
                target = common.target_object(recs[k]["priv"], columns, g) if g is not None else None
                work.append((k, phase, int(old["meta"]["s"]), missing, old["branches"]["N"]["raw"], target))
    done_path = os.path.join(args.cell, "DONE_%s.json" % args.name)
    log("%s %s task %d: %d starts, %d need work (%d branches); %d actions per query, %s held for %d steps" % (
        suite, policy_name, task, total, len(work), sum(len(w[3]) for w in work), ex, "+".join(keys), DELAY))
    if not work:
        files.save_json(done_path, {"done": True, "starts": total, "minutes": 0.0})
        return

    tag = "held_%s_%s_t%d_%d" % (suite, policy_name, task, os.getpid())
    logs = os.path.join(args.cell, "logs")
    os.makedirs(logs, exist_ok=True)
    policy = PolicyClient(policy_name, suite, args.gpu, os.path.join(logs, tag + "_policy.log"),
                          exec_steps=int(base.get("exec_override", 0)))
    if int(policy.info["exec_steps"]) != ex:
        raise RuntimeError("the policy executes %s actions per query, the base run %s" % (
            policy.info["exec_steps"], ex))
    nh, hs = int(policy.info.get("n_history", 0)), int(policy.info.get("history_stride", 0))
    pool = EnvPool(args.envs, suite, task, args.gpu if args.sim_gpu is None else args.sim_gpu, tag, logs, render=render,
                   n_history=nh, history_stride=hs)
    if list(pool.priv_names) != list(names):
        raise RuntimeError("the privileged state differs from the base run's")
    pool.check_kernel(base)
    log("policy", json.dumps(policy.info), "| setup %.0fs" % (time.time() - t0))

    ready, open_ = collections.deque(), {}
    for k, phase, s, missing, raw_n, target in work:
        sid = "%s_i%02d" % (phase, k)
        rec = recs[k]
        normal = list(raw_n[:ex])
        hist = resume_point(rec, s, ex, nh, hs)[3]
        plan = [("W", normal, None, (s + ex, s + ex + DELAY))]
        plan += [(branch_name("PW", *p), pushed(normal, *p), p, (s + ex, s + ex + DELAY)) for p in pushes]
        plan += [("WZ", normal, None, (s + ex, s + ex))]
        specs = []
        for name, queue0, push, (lo, hi) in plan:
            if name not in missing:
                continue
            specs.append(Spec((sid, name), horizon, start_t=s, snapshot=rec["snaps"][s], queue0=queue0,
                              hist_snaps=hist, trace=True, salt=BASE_SALT, seed_key=init_key("fixed", k),
                              hook=HeldImage(lo, hi, keys),
                              tag={"sid": sid, "branch": name, "push": push,
                                   "feedback": "held" if hi > lo else "normal"}))
        open_[sid] = {"k": k, "phase": phase, "s": s, "results": {}, "left": len(specs), "target": target}
        ready.extend(specs)
    stats_ = {"saved": 0, "branches": 0, "held": 0}

    def on_done(spec, res):
        st = open_[spec.tag["sid"]]
        out = {key: res[key] for key in ("success", "length", "timeout", "actions", "priv", "contact", "queries",
                                         "queue0_len", "salt", "seconds")}
        out.update(spec.tag)
        out.update({"held": list(spec.hook.held), "held_keys": list(keys), "target": st["target"],
                    "target_columns": columns.get(st["target"])})
        st["results"][spec.tag["branch"]] = out
        st["left"] -= 1
        stats_["branches"] += 1
        stats_["held"] += len(spec.hook.held)
        if st["left"] == 0:
            path = files.start_path(args.cell, st["phase"], st["k"])
            start = files.load_start(path)   # another job may have added branches
            if int(start["meta"]["s"]) != st["s"]:
                raise RuntimeError("%s was run from step %s, this job used %s" % (path, start["meta"]["s"], st["s"]))
            start["branches"].update(st["results"])
            files.save_start(path, start)
            stats_["saved"] += 1
            del open_[spec.tag["sid"]]
            if stats_["saved"] % 10 == 0 or not open_:
                log("saved %d/%d starts (%d branches, %.1f min)" % (stats_["saved"], len(work), stats_["branches"],
                                                                    (time.time() - t0) / 60))

    tm = run_stream(pool, policy, lambda: ready.popleft() if ready else None, on_done, progress_every=args.progress)
    if open_:
        raise RuntimeError("%d starts left unfinished: %s" % (len(open_), sorted(open_)[:5]))
    summary = {"done": True, "suite": suite, "policy": policy_name, "task": task, "starts": total, "run": len(work),
               "branches": stats_["branches"], "held_queries": stats_["held"], "held_keys": list(keys),
               "env_steps": tm["steps"], "policy_s": tm["policy"], "env_s": tm["env"],
               "minutes": (time.time() - t0) / 60, "code": files.code_version(), "pushes": pushes, "render": render,
               "gpu_memory": policy.sample_memory()}
    files.save_json(done_path, summary, indent=1)
    log("SUMMARY", json.dumps(summary))
    pool.close()
    policy.close()


# ------------------------------------------------------------------------------------------------------ rows
def start_rows(start):
    """(rows of held_starts.csv, rows of held_queries.csv.gz) of one start file; ([], []) without held branches."""
    m, b = start["meta"], start["branches"]
    if "W" not in b or "N" not in b:
        return [], []
    s, e, info = int(m["s"]), int(m["exec_steps"]), m.get("info", {})
    head = {"suite": m.get("suite", ""), "policy": m["policy"], "task": int(m["task"]), "init": int(m["init"]),
            "phase": m["phase"], "s": s, "g": info.get("g"), "exec_steps": e}
    sizes = sorted({float(x["push"][2]) for name, x in b.items() if name.startswith("PW")})
    starts = []
    for size in sizes:
        p = [branch_name("P", PUSH_STEPS, d, size) for d in HORIZONTAL]
        pw = [branch_name("PW", PUSH_STEPS, d, size) for d in HORIZONTAL]
        if not all(x in b for x in p + pw):
            continue
        row = dict(head, size=size, success_n=int(bool(b["N"]["success"])), success_w=int(bool(b["W"]["success"])),
                   success_p_mean=float(np.mean([b[x]["success"] for x in p])),
                   success_pw_mean=float(np.mean([b[x]["success"] for x in pw])),
                   short=int(int(b["N"]["length"]) - s <= e + DELAY))
        if "WZ" in b:
            row["wz_same_actions"] = int(np.array_equal(b["WZ"]["actions"], b["N"]["actions"]))
            row["wz_same_outcome"] = int(bool(b["WZ"]["success"]) == bool(b["N"]["success"]))
        starts.append(row)
    queries = []
    g, columns = info.get("g"), b["W"].get("target_columns")
    if g is not None and columns and m["phase"] in ("free", "approach"):
        follow = common.followed_steps(m["phase"], s, g)
        n = common.steps_of(b["N"], columns, limit=follow)
        closure = common.closure_onset(n["grip"], n["rel"])
        if closure is not None and closure > e:
            for d in HORIZONTAL:
                live, held = b.get(branch_name("P", PUSH_STEPS, d, 1.0)), b.get(branch_name("PW", PUSH_STEPS, d, 1.0))
                if live is None or held is None:
                    continue
                queries += [dict(head, direction=d, **q) for q in held_gains(
                    common.steps_of(live, columns, limit=follow), common.steps_of(held, columns, limit=follow), n,
                    [int(q) - s for q in live["queries"] if int(q) - s < follow], e, closure)]
    return starts, queries


def held_gains(live, held, reference, queries, exec_steps, closure, min_offset_cm=0.5):
    """Commanded gain of P (live image) and of PW (held image) at the queries of P in the 8 steps after the chunk,
    before the unpushed closure.  Each gain is the mean commanded shift back toward N over the next e steps (or up
    to the closure), as a share of the branch's own offset from N at the query (Sec. S5.1)."""
    m = min(len(live["hand"]), len(held["hand"]), len(reference["hand"]))
    out = []
    for q in [q for q in queries if exec_steps <= q < min(exec_steps + DELAY, m - 1, closure)]:
        q2 = min(q + exec_steps, m - 1, closure)
        if q2 <= q:
            continue
        gains, offsets = [], []
        for branch in (live, held):
            d = (branch["hand"][q, 0:2] - reference["hand"][q, 0:2]) * 100.0
            offset = float(np.linalg.norm(d))
            offsets.append(offset)
            if offset >= min_offset_cm:
                shift = (branch["u"][q:q2, 0:2] - reference["u"][q:q2, 0:2]).mean(0)
                gains.append(-float(shift @ (d / offset)) * common.ACTION_CM / offset)
        if len(gains) == 2:
            out.append({"query_step": int(q), "steps_to_closure": int(closure - q), "offset_cm": offsets[0],
                        "offset_held_cm": offsets[1], "gain": gains[0], "gain_held": gains[1]})
    return out


def rows(runs, out):
    """Start files below `runs` -> held_starts.csv and held_queries.csv.gz in the folder `out`."""
    os.makedirs(out, exist_ok=True)
    starts, queries = [], []
    for path in sorted(glob.glob(os.path.join(runs, "**", "*_i*.pkl.gz"), recursive=True)):
        a, b = start_rows(files.load_start(path))
        starts += a
        queries += b
    common.write_csv(os.path.join(out, "held_starts.csv"), START_COLUMNS, starts)
    common.write_csv(os.path.join(out, "held_queries.csv.gz"), QUERY_COLUMNS, queries)
    return starts, queries


# ----------------------------------------------------------------------------------------------------- table
def start_quantities(r):
    """Per start: the held image alone (N - W), the perturbation loss with the live image (N - P) and with the held
    image (W - PW), and the cost of the held image, their difference."""
    q = {"held_alone": r["success_n"] - r["success_w"], "loss_live": r["success_n"] - r["success_p_mean"],
         "loss_held": r["success_w"] - r["success_pw_mean"]}
    q["cost"] = q["loss_held"] - q["loss_live"]
    return q


def cell_stats(rows_, rng, n_boot=N_BOOT):
    """{key: (estimate, bootstrap standard error)} of one policy-task cell: "<phase>|<quantity>" and
    "<contrast>|<cost or held_alone>"; the initial states are resampled."""
    inits = sorted({r["init"] for r in rows_})
    by = collections.defaultdict(dict)
    for r in rows_:
        by[r["init"]][r["phase"]] = start_quantities(r)

    def stats_of(sample):
        res = {}
        for ph in BREAKING_PHASES:
            xs = [by[i][ph] for i in sample if ph in by[i]]
            for q in QUANTITIES:
                res["%s|%s" % (ph, q)] = np.mean([x[q] for x in xs]) if xs else np.nan
        for q in ("cost", "held_alone"):
            contact = [res["grasp|" + q], res["release|" + q]]
            contact = np.nanmean(contact) if np.isfinite(contact).any() else np.nan
            res["contact-free|" + q] = contact - res["free|" + q]
            res["approach-free|" + q] = res["approach|" + q] - res["free|" + q]
        return res

    point = stats_of(inits)
    boots = [stats_of([inits[j] for j in rng.choice(len(inits), len(inits))]) for _ in range(n_boot)]
    out = {}
    for key, v in point.items():
        bv = np.array([b[key] for b in boots], float)
        bv = bv[np.isfinite(bv)]
        out[key] = (float(v), float(np.std(bv)) if len(bv) else float("nan"))
    return {"stats": out, "n": len(inits)}


def analyze(starts, size=1.0, tasks=None, n_boot=N_BOOT, seed=SEED):
    """Cells in sorted (policy, task) order from one generator, and the DerSimonian-Laird pools: over all cells and
    per policy.  Returns {"cells": ..., "pooled": {"<scope>|<key>": pool}, "n_starts": ...}."""
    sub = [r for r in starts if abs(r["size"] - size) < 1e-9 and (tasks is None or r["task"] in tasks)]
    rng = np.random.default_rng(seed)
    by = collections.defaultdict(list)
    for r in sub:
        by[(r["policy"], r["task"])].append(r)
    cells = {c: cell_stats(by[c], rng, n_boot) for c in sorted(by, key=lambda c: (c[0], str(c[1]).zfill(4)))}
    pooled = {}
    for scope in ["all"] + sorted({c[0] for c in cells}):
        part = {c: st for c, st in cells.items() if scope == "all" or c[0] == scope}
        for key in sorted({k for st in part.values() for k in st["stats"]}):
            pooled["%s|%s" % (scope, key)] = stats.pooled(part, key, floor=0.5)
    return {"cells": cells, "pooled": pooled, "n_starts": len(sub), "starts": sub}


def window_cost(starts, rng, low=WINDOW_STEPS[0], high=WINDOW_STEPS[1], n_boot=N_BOOT):
    """Cost of the held image over the free-motion starts whose first re-observation comes `low` to `high` steps
    before the first grasp onset of the base run (Sec. S6.2, "Interpretation")."""
    sel = [dict(r, cost=start_quantities(r)["cost"]) for r in starts
           if r["phase"] == "free" and r.get("g") is not None and low < r["g"] - r["s"] - r["exec_steps"] <= high]
    return common.cluster_mean(sel, "cost", rng, n_boot)


def gain_table(queries, rng, n_boot=N_BOOT, policies=None):
    """Mean commanded gain with the live and with the held image by time to the closure (over `policies`; default:
    all), and per policy 0.4-1.6 s before it.  Returns rows {scope, low_s, high_s, queries, gain, gain_held,
    difference, low, high}."""
    out = []
    pooled = [q for q in queries if policies is None or q["policy"] in policies]
    groups = [("all", lo, hi, [q for q in pooled if lo < q["steps_to_closure"] <= hi]) for lo, hi in GAIN_BINS]
    lo, hi = POLICY_BIN
    groups += [(p, lo, hi, [q for q in queries if q["policy"] == p and lo < q["steps_to_closure"] <= hi])
               for p in sorted({q["policy"] for q in queries})]
    for scope, lo, hi, sel in groups:
        if not sel:
            continue
        diff = common.cluster_mean([dict(q, difference=q["gain"] - q["gain_held"]) for q in sel], "difference", rng,
                                   n_boot)
        out.append({"scope": scope, "low_s": lo / common.RATE_HZ, "high_s": hi / common.RATE_HZ, "queries": len(sel),
                    "gain": float(np.mean([q["gain"] for q in sel])),
                    "gain_held": float(np.mean([q["gain_held"] for q in sel])),
                    "difference": diff[0], "low": diff[1], "high": diff[2]})
    return out


def text(result, gains, window):
    def cell(pool):
        return "-" if pool is None else common.interval(pool["mean"], pool["low"], pool["high"])
    lines = []
    if gains:
        lines += ["Commanded gain per step at the same queries (Sec. S5.1): live wrist image / wrist image held",
                  "%-8s %-12s %8s %8s %8s   %s" % ("", "to closure", "queries", "live", "held", "live - held")]
        for r in gains:
            lines.append("%-8s %3.1f-%3.1f s    %8d %8.3f %8.3f   %+.3f [%+.3f, %+.3f]" % (
                r["scope"], r["low_s"], r["high_s"], r["queries"], r["gain"], r["gain_held"], r["difference"],
                r["low"], r["high"]))
        lines.append("")
    pooled = result["pooled"]
    scopes = sorted({k.split("|")[0] for k in pooled}, key=lambda s: (s != "all", s))
    for scope in scopes:
        n = sum(1 for r in result["starts"] if scope == "all" or r["policy"] == scope)
        lines += ["%s: %d starts; pp, DerSimonian-Laird over cells [95%% interval]" % (scope, n),
                  "%-22s %-22s %-22s %-22s %s" % ("", "held alone (N - W)", "loss, live image", "loss, held image",
                                                 "cost of the held image")]
        for ph in BREAKING_PHASES:
            lines.append("%-22s %s" % (ph, " ".join("%-22s" % cell(pooled.get("%s|%s|%s" % (scope, ph, q)))
                                                    for q in QUANTITIES)))
        for name, label in (("contact-free", "grasp/release - free"), ("approach-free", "approach - free")):
            lines.append("%-22s %-22s %-22s %-22s %s" % (label, cell(pooled.get("%s|%s|held_alone" % (scope, name))),
                                                       "", "", cell(pooled.get("%s|%s|cost" % (scope, name)))))
        lines.append("")
    checked = [r for r in result["starts"] if r.get("wz_same_outcome") is not None]
    if checked:
        lines.append("WZ (nothing held): same outcome as N in %d of %d starts, same actions in %d" % (
            sum(r["wz_same_outcome"] for r in checked), len(checked), sum(r["wz_same_actions"] for r in checked)))
    if window is not None:
        lines.append("cost of the held image, free-motion starts first re-observed 0.5-1.25 s before the closure: "
                     "%s pp (%d starts)" % (common.interval(*window[:3]), window[3]))
    return "\n".join(lines)


def read_starts(path):
    return common.read_csv(path, numbers=("size", "success_p_mean", "success_pw_mean"),
                           integers=("init", "s", "g", "exec_steps", "success_n", "success_w", "short",
                                     "wz_same_actions", "wz_same_outcome"))


def read_queries(path):
    return common.read_csv(path, numbers=("offset_cm", "offset_held_cm", "gain", "gain_held"),
                           integers=("init", "query_step", "steps_to_closure"))


def table(folder, tasks=None, size=1.0, drop_short=False, json_path="", policies=None):
    starts = read_starts(os.path.join(folder, "held_starts.csv"))
    if drop_short:
        starts = [r for r in starts if not r.get("short")]
    if policies is not None:
        starts = [r for r in starts if r["policy"] in policies]
    qpath = os.path.join(folder, "held_queries.csv.gz")
    queries = read_queries(qpath) if os.path.exists(qpath) else []
    if tasks is not None:
        queries = [q for q in queries if q["task"] in tasks]
    result = analyze(starts, size, tasks)
    gains = gain_table(queries, np.random.default_rng(1), policies=policies)
    window = window_cost(result["starts"], np.random.default_rng(1))
    print(text(result, gains, window))
    if json_path:
        files.save_json(json_path, {"pooled": result["pooled"], "gains": gains, "window_cost": window,
                                    "n_starts": result["n_starts"]}, indent=1)
    return result, gains, window


def cli(argv=None):
    ap = argparse.ArgumentParser(prog="nwyt why wrist-held", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    add_arguments(sub.add_parser("run", help="add the branches W, PW and WZ to the start files of a cell"))
    a = sub.add_parser("rows", help="start files -> held_starts.csv, held_queries.csv.gz")
    a.add_argument("runs", help="folder that holds the cell folders (searched recursively)")
    a.add_argument("--out", required=True, help="output folder")
    b = sub.add_parser("table", help="the gains of Sec. S5.1 and Table S41")
    b.add_argument("folder", help="folder with held_starts.csv (and held_queries.csv.gz)")
    b.add_argument("--tasks", default="", help="only these tasks, e.g. 0,1,4,5,6,7")
    b.add_argument("--policies", default="", help="policies of the cost table and of the gains by time (default: all)")
    b.add_argument("--size", type=float, default=1.0)
    b.add_argument("--drop-short", action="store_true", help="leave out starts whose N ends within the held steps")
    b.add_argument("--json", default="", help="also write the pools to this file")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        run(args)
    elif args.cmd == "rows":
        starts, queries = rows(args.runs, args.out)
        print("%d starts, %d queries -> %s" % (len(starts), len(queries), args.out))
    else:
        table(args.folder, set(files.parse_ints(args.tasks)) if args.tasks else None, args.size, args.drop_short,
              args.json, set(args.policies.split(",")) if args.policies else None)
    return 0
