"""Base runs: the unperturbed episodes of one frozen policy on one task, with a snapshot before every step.

Both measures start from these records.  Breaking uses the task's official initial states (--fixed 50).  Fixing needs
failures, which are rare, so it adds initial states drawn from the same distribution: first --fresh 50 in the same
file, then (--extend) further ones, 64 at a time, until the pool holds 40 failures (--pool-failures) or 600 more
states are run (--fresh).  The second file keeps full records only for the failures and lists every initial state in
"compact", so that the natural failure rate stays known.

    python -m nwyt base --policy oft --suite libero_10 --task 0 --fresh 50 --gpu 0 \
        --out runs/base/oft_libero_10_t0.pkl
    python -m nwyt base --policy oft --suite libero_10 --task 0 --extend runs/base/oft_libero_10_t0.pkl --gpu 0 \
        --out runs/base/oft_libero_10_t0_extra.pkl
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from . import benchmarks, config, files, phases
from .phases import CORE_WINDOWS, FINE_WINDOWS, WINDOW, failure_stage, resume_point, window_starts
from .runtime.pool import EnvPool, PolicyClient, log
from .runtime.rollouts import Spec, run_rollouts
from .seeds import BASE_SALT, env_seed, init_key


def add_arguments(ap):
    ap.add_argument("--policy", required=True, help="a [policy.*] entry of configs/machine.toml")
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--task", type=benchmarks.task, required=True, help="task number, or name on benchmarks "
                                                                        "that name their tasks")
    ap.add_argument("--gpu", type=int, default=0, help="nvidia-smi index of the card to use")
    ap.add_argument("--envs", type=int, default=8, help="environment workers")
    ap.add_argument("--sim-gpu", type=int, default=None, help="card that draws with --render gpu (default: --gpu)")
    ap.add_argument("--render", choices=("gpu", "cpu"), default="",
                    help="default: `render` of the simulator's entry in configs/machine.toml, else cpu")
    ap.add_argument("--horizon", type=int, default=0, help="episode limit in steps (0 = the suite's)")
    ap.add_argument("--fixed", type=int, default=50, help="official initial states 0 .. N-1")
    ap.add_argument("--fresh", type=int, default=0, help="initial states drawn from the task's distribution")
    ap.add_argument("--fresh-offset", type=int, default=0, help="index of the first drawn initial state")
    ap.add_argument("--exec-steps", type=int, default=0, help="actions executed per query (0 = the official number)")
    ap.add_argument("--checks", type=int, default=4, help="episodes that are repeated to check exact replay")
    ap.add_argument("--extend", default="", help="failure enrichment: continue the pool of this base-run file")
    ap.add_argument("--pool-failures", type=int, default=40, help="--extend: failures the pool should hold")
    ap.add_argument("--keep", choices=("all", "failures"), default="all")
    ap.add_argument("--target-fail", type=int, default=0, help="--keep failures: stop at this many failures")
    ap.add_argument("--batch", type=int, default=64, help="--keep failures: initial states per batch")
    ap.add_argument("--out", required=True)


def main(args):
    if args.extend:
        with open(args.extend.replace(".pkl", "_summary.json")) as f:
            first = json.load(f)
        failures = sum(n for stage, n in first["stages"].items() if stage != "success")
        args.keep, args.fixed = "failures", 0
        args.fresh_offset = int(first["fresh_success"].split("/")[1])
        args.fresh = args.fresh or 600
        args.target_fail = max(0, args.pool_failures - failures)
        log("the pool has %d failures; looking for %d more among up to %d further initial states" % (
            failures, args.target_fail, args.fresh))
        if args.target_fail == 0:
            return
    args.render = args.render or config.sim_for(args.suite)[1].get("render", "cpu")
    root = os.path.dirname(os.path.abspath(args.out))
    logs = os.path.join(root, "logs")
    os.makedirs(logs, exist_ok=True)
    tag = "base_%s_%s_%s" % (args.policy, args.suite, args.task)
    t0 = time.time()
    policy = PolicyClient(args.policy, args.suite, args.gpu, os.path.join(logs, tag + "_policy.log"),
                          exec_steps=args.exec_steps)
    info = policy.info
    log("policy", json.dumps(info), "| load %.0fs" % (time.time() - t0))
    pool = EnvPool(args.envs, args.suite, args.task, args.gpu if args.sim_gpu is None else args.sim_gpu, tag, logs,
                   render=args.render,
                   n_history=info["n_history"], history_stride=info["history_stride"],
                   options=info.get("env_options"))
    names = pool.priv_names
    goal_idx = [k for k, n in enumerate(names) if n.startswith("goal:")]
    horizon = args.horizon or pool.horizon
    ex = int(info["exec_steps"])
    log("task:", pool.language or args.task, "| initial states", pool.n_init, "| privileged state", len(names),
        "| goals", [names[k] for k in goal_idx], "| horizon", horizon, "| setup %.0fs" % (time.time() - t0))
    header = {"policy": args.policy, "suite": args.suite, "task_id": args.task, "language": pool.language,
              "horizon": horizon, "policy_info": info, "exec_steps": ex, "priv_names": names, "goal_idx": goal_idx,
              "exec_override": int(args.exec_steps), "render": args.render, "blas_core": pool.blas,
              "sim_options": pool.options,
              "code": files.code_version()}

    def fixed_spec(k, key=None):
        return Spec(key or ("fixed", k), horizon, init=("fixed", k, env_seed("fixed", args.task, k)),
                    record=key is None,
                    salt=BASE_SALT, seed_key=init_key("fixed", k))

    def fresh_specs(ks):
        out = []
        for k in ks:
            seed = env_seed("fresh", args.task, k)
            state = pool.call(k % pool.n, "fresh_init", {"seed": seed})["init_state"]
            out.append(Spec(("fresh", k), horizon, init=("fresh", k, state, seed), record=True, salt=BASE_SALT,
                            seed_key=init_key("fresh", k)))
        return out

    def record(spec, r):
        T = int(r["length"]) - int(r["start_t"])
        rec = {"key": spec.key, "init": spec.init, "success": r["success"], "length": r["length"],
               "actions": r["actions"], "nearest": list(r["nearest"][:T]), "snaps": r["snaps"],
               "priv": r["priv"].astype(np.float16), "eef": r["eef"], "queries": r["queries"]}
        if "diverged" in r:  # the simulator could not continue the episode after this step
            rec["diverged"] = r["diverged"]
        return rec

    if args.keep == "failures":
        kept, compact, k, end = [], [], args.fresh_offset, args.fresh_offset + args.fresh
        t1 = time.time()
        while k < end and (not args.target_fail or len(kept) < args.target_fail):
            ks = list(range(k, min(k + args.batch, end)))
            k = ks[-1] + 1
            specs = fresh_specs(ks)
            for spec, r in zip(specs, run_rollouts(specs, pool, policy)):
                rec = record(spec, r)
                compact.append({"key": spec.key, "success": bool(r["success"]), "length": int(r["length"]),
                                "stage": failure_stage(rec, goal_idx)})
                if not r["success"]:
                    kept.append(rec)
            log("%d initial states run, %d failures kept, %.1f min" % (len(compact), len(kept),
                                                                       (time.time() - t1) / 60))
        natural = {s: sum(c["stage"] == s for c in compact) for s in ("success", "fail_subtask1", "fail_subtask2")}
        files.save_pickle(args.out, dict(header, inits=kept, compact=compact, natural=natural))
        summary = {"policy": args.policy, "task": pool.language, "exec_steps": ex,
                   "fresh_range": [args.fresh_offset, k],
                   "natural": natural, "kept_failures": len(kept), "minutes": (time.time() - t0) / 60,
                   "gpu_memory": policy.sample_memory()}
        files.save_json(args.out.replace(".pkl", "_summary.json"), summary, indent=1)
        log("SUMMARY", json.dumps(summary))
        pool.close()
        policy.close()
        return

    if args.fixed > pool.n_init:
        raise SystemExit("the task has %d official initial states" % pool.n_init)
    specs = [fixed_spec(k) for k in range(args.fixed)]
    specs += fresh_specs(range(args.fresh_offset, args.fresh_offset + args.fresh))
    t1 = time.time()
    res = run_rollouts(specs, pool, policy, progress_every=120)
    log("base runs done in %.1f min (%d policy calls, %.0f s in the policy)" % (
        (time.time() - t1) / 60, policy.calls, policy.seconds))

    # exact replay: repeat a few episodes from the start, and continue them from a snapshot inside a chunk
    picks = [r for r in res[: args.fixed] if r["length"] > 60][: args.checks]
    cspecs = []
    for r in picks:
        k = r["key"][1]
        cspecs.append(fixed_spec(k, key=("rerun", k)))
        s, snap, queue0, hist = resume_point({"snaps": r["snaps"], "queries": r["queries"]}, 40 + ex // 2, ex,
                                             info["n_history"], info["history_stride"])
        cspecs.append(Spec(("resume", k), horizon, start_t=s, snapshot=snap, queue0=queue0, hist_snaps=hist,
                           salt=BASE_SALT, seed_key=init_key("fixed", k)))
    cres = {r["key"]: r for r in run_rollouts(cspecs, pool, policy)}
    checks = []
    for r in picks:
        k = r["key"][1]
        rr, rs = cres[("rerun", k)], cres[("resume", k)]
        s = rs["start_t"]
        n = min(len(rs["actions"]), len(r["actions"]) - s)
        first_diff = next((t for t in range(min(len(rr["actions"]), len(r["actions"])))
                           if not np.array_equal(rr["actions"][t], r["actions"][t])), None)
        checks.append({"init": k, "rerun_same_outcome": bool(rr["success"] == r["success"]),
                       "rerun_first_action_diff_step": first_diff,
                       "resume_same_outcome": bool(rs["success"] == r["success"]),
                       "resume_max_diff": (float(np.abs(rs["actions"][:n] - r["actions"][s: s + n]).max())
                                           if n else 0.0)})
    log("replay checks:", checks)

    priv_all = np.concatenate([r["priv"] for r in res], axis=0)
    norm = (priv_all.mean(0).astype(np.float32), np.maximum(priv_all.std(0), 1e-3).astype(np.float32))
    out = dict(header, priv_norm=norm, checks=checks, inits=[record(spec, r) for spec, r in zip(specs, res)])
    files.save_pickle(args.out, out)

    windows = {}
    # the windows and failure stages of the fixing measure are defined by the LIBERO rules
    libero_rules = benchmarks.rules(args.suite) is phases
    for w in (CORE_WINDOWS + FINE_WINDOWS if libero_rules else ()):
        srcs = [(window_starts(rec, w, goal_idx, WINDOW)[1] if window_starts(rec, w, goal_idx, WINDOW)[0] else "none")
                for rec in out["inits"]]
        windows[w] = {s: srcs.count(s) for s in sorted(set(srcs))}
    fx = [r for r in out["inits"] if r["key"][0] == "fixed"]
    fr = [r for r in out["inits"] if r["key"][0] == "fresh"]
    stages = [failure_stage(r, goal_idx) for r in out["inits"]] if libero_rules else []
    summary = {"policy": args.policy, "task": pool.language or str(args.task), "horizon": horizon, "exec_steps": ex,
               "render": args.render,
               "fixed_success": "%d/%d" % (sum(r["success"] for r in fx), len(fx)),
               "fresh_success": "%d/%d" % (sum(r["success"] for r in fr), len(fr)),
               "stages": {s: stages.count(s) for s in sorted(set(stages))},
               "mean_length": float(np.mean([r["length"] for r in out["inits"]])),
               "windows": windows, "checks": checks, "minutes": (time.time() - t0) / 60,
               "gpu_memory": policy.sample_memory()}
    if any("diverged" in r for r in out["inits"]):
        summary["diverged"] = sum("diverged" in r for r in out["inits"])
    files.save_json(args.out.replace(".pkl", "_summary.json"), summary, indent=1)
    log("SUMMARY", json.dumps(summary))
    pool.close()
    policy.close()


def cli(argv=None):
    ap = argparse.ArgumentParser(prog="nwyt base", description=__doc__.split("\n\n")[0])
    add_arguments(ap)
    main(ap.parse_args(argv))
