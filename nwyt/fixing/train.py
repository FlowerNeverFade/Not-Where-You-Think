"""Fixing: a residual trained with RL that may act only inside one window (paper Secs. 3.3 and S2.4).

Pool of initial states: every base failure and up to --max-succ base successes (at least as many as failures), from
the base run and its failure-enrichment files (--extra).  Within each outcome the initial states are ordered by a
hash of their key and assigned alternately to a training and a held-out half.  An initial state takes part only if
its base run contains the window.

Every rollout continues the base run from the snapshot at its window start (finishing the chunk that was being
executed there), acts with policy + residual inside the window and with the frozen policy afterwards, until success
or the horizon.  Training: GRPO, reward 1 for success; the rollouts of an initial state form a group and share the
policy's noise (one salt per iteration).

Evaluation: from one window start per initial state, the residual and the frozen policy run under the same fresh
noise salts.  The salt of the base run is not used: the failures were selected on exactly that noise, so any change
of noise would look like a rescue.

    python -m nwyt fix --base runs/base/oft_libero_10_t0.pkl --extra runs/base/oft_libero_10_t0_extra.pkl \
        --window GRASP1 --seed 0 --gpu 0 --out runs/fix/oft_t0/GRASP1_s0
    python -m nwyt fix --base ... --extra ... --window GRASP1 --untrained --gpu 0 --out runs/fix/oft_t0/GRASP1_untrained

The first command trains and then evaluates the trained residual (its mean); the second evaluates the residual
before training (zero mean, initial standard deviation), which measures what noise alone rescues.  Window ALL
(every step) is the positive control.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter

import numpy as np

from .. import files
from ..phases import WINDOW, WINDOWS, failure_stage, resume_point, window_starts
from ..runtime.pool import EnvPool, PolicyClient, log
from ..runtime.rollouts import Spec, run_rollouts
from .residual import grpo_update, make_residual


def build_specs(base, inits, idxs, window, L, rng, mode, per_init, salt):
    H, ex, info = int(base["horizon"]), int(base["exec_steps"]), base["policy_info"]
    specs = []
    for idx in idxs:
        rec = inits[idx]
        for g in range(per_init):
            if window == "ALL":
                s, w = 0, (0, H)
            else:
                starts = rec["starts"][window]
                s = int(starts[int(rng.integers(len(starts)))])
                w = (s, min(H, s + L))
            s, snap, queue0, hist = resume_point(rec, s, ex, info["n_history"], info["history_stride"])
            specs.append(Spec((idx, g), H, start_t=s, snapshot=snap, queue0=queue0, hist_snaps=hist, window=w,
                              mode=mode, salt=salt, seed_key=str(tuple(rec["key"])), tag=idx))
    return specs


def build_pool(base, extras, window, L, max_succ):
    """The initial states of a cell: records, split, weights and the ones that have the window."""
    goal_idx = base["goal_idx"]
    inits = list(base["inits"])
    natural = {"success": 0, "fail_subtask1": 0, "fail_subtask2": 0}
    for rec in inits:
        rec["stage"] = failure_stage(rec, goal_idx)
        natural[rec["stage"]] += 1
    for extra in extras:
        if (extra["policy"], int(extra["task_id"]), int(extra["exec_steps"])) != (
                base["policy"], int(base["task_id"]), int(base["exec_steps"])):
            raise ValueError("an --extra file belongs to another policy, task or execution length")
        for rec in extra["inits"]:
            rec["stage"] = failure_stage(rec, goal_idx)
        inits += extra["inits"]
        for k, v in extra["natural"].items():
            natural[k] += int(v)
    keys = [tuple(rec["key"]) for rec in inits]
    if len(set(keys)) != len(keys):
        raise ValueError("the same initial state is in the base file and in an --extra file")
    order = lambda i: hashlib.sha256(repr(keys[i]).encode()).hexdigest()  # noqa: E731
    fails = sorted([i for i, r in enumerate(inits) if not r["success"]], key=order)
    succs = sorted([i for i, r in enumerate(inits) if r["success"]], key=order)[: max(max_succ, len(fails))]
    split = {}
    for group in (fails, succs):
        for n, i in enumerate(group):
            split[i] = "train" if n % 2 == 0 else "heldout"
    # a pooled success stands for natural successes / pooled successes initial states of the task's distribution
    w_succ = natural["success"] / float(max(1, len(succs)))
    weight = {i: (w_succ if inits[i]["success"] else 1.0) for i in split}
    usable = []
    for i in sorted(split, key=order):
        rec = inits[i]
        rec["starts"], rec["start_source"] = {}, {}
        rec["starts"][window], rec["start_source"][window] = window_starts(rec, window, goal_idx, L)
        if rec["starts"][window]:
            usable.append(i)
    return {"inits": inits, "keys": keys, "natural": natural, "fails": fails, "succs": succs, "split": split,
            "weight": weight, "success_weight": w_succ, "usable": usable}


def add_arguments(ap):
    ap.add_argument("--base", required=True, help="base-run file with --fixed and --fresh initial states")
    ap.add_argument("--extra", action="append", default=[], help="failure-enrichment file (base --keep failures)")
    ap.add_argument("--window", required=True, choices=WINDOWS)
    ap.add_argument("--untrained", action="store_true", help="evaluate the residual before training")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--sim-gpu", type=int, default=None, help="card that draws with --render gpu (default: --gpu)")
    ap.add_argument("--render", choices=("gpu", "cpu"), default="", help="default: as the base run")
    ap.add_argument("--iters", type=int, default=16)
    ap.add_argument("--inits", type=int, default=8, help="initial states per iteration")
    ap.add_argument("--group", type=int, default=8, help="rollouts per initial state")
    ap.add_argument("--length", type=int, default=WINDOW, help="window length in steps")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=256)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--max-succ", type=int, default=50)
    ap.add_argument("--eval-salts", type=int, default=0,
                    help="fresh noise salts per initial state (0 = 2 for a policy that draws noise, else 1)")
    ap.add_argument("--eval-sample", action="store_true", help="also evaluate draws from the trained residual")
    ap.add_argument("--eval-limit", type=int, default=0, help="evaluate only the first N initial states (tests)")
    ap.add_argument("--device", default="cpu", help="device of the residual (it is small: the CPU is enough)")
    ap.add_argument("--out", required=True, help="output folder of this run")


def main(args):
    import torch
    t_start = time.time()
    torch.set_num_threads(4)
    logs = os.path.join(args.out, "logs")
    os.makedirs(logs, exist_ok=True)
    files.save_json(os.path.join(args.out, "args.json"), vars(args), indent=1)
    base = files.load_base(args.base)
    extras = [files.load_base(p) for p in args.extra]
    H, suite, task, policy_name = int(base["horizon"]), base["suite"], int(base["task_id"]), base["policy"]
    info, L = base["policy_info"], int(args.length)
    norm = (np.asarray(base["priv_norm"][0], np.float32), np.asarray(base["priv_norm"][1], np.float32))
    render = args.render or base.get("render") or "cpu"
    pool_ = build_pool(base, extras, args.window, L, args.max_succ)
    inits, keys, split, weight, usable = (pool_["inits"], pool_["keys"], pool_["split"], pool_["weight"],
                                          pool_["usable"])
    train_idx = [i for i in usable if split[i] == "train"]
    eval_idx = list(usable)[: args.eval_limit] if args.eval_limit else list(usable)
    files.save_json(os.path.join(args.out, "pool.json"), {
        "natural": pool_["natural"], "pool_failures": len(pool_["fails"]), "pool_successes": len(pool_["succs"]),
        "success_weight": pool_["success_weight"],
        "members": [{"init": i, "key": list(keys[i]), "split": split[i], "stage": inits[i]["stage"],
                     "usable": i in usable} for i in sorted(split)]}, indent=0)
    log("%s | window %s seed %d | %s task %d (%s) | horizon %d, window %d steps, %d actions per query | natural %s | "
        "pool %d failures + %d successes (weight %.2f) | with the window: train %d, evaluation %d" % (
            policy_name, args.window, args.seed, suite, task, base["language"], H, L, base["exec_steps"],
            pool_["natural"], len(pool_["fails"]), len(pool_["succs"]), pool_["success_weight"], len(train_idx),
            len(eval_idx)))
    log("window rules:", dict(Counter(inits[i]["start_source"][args.window] for i in eval_idx)))

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = torch.device(args.device)
    gen = torch.Generator(device=dev)
    gen.manual_seed(1000 + args.seed)
    residual = make_residual(torch, len(norm[0])).to(dev)
    opt = torch.optim.Adam(residual.parameters(), lr=args.lr)
    ckpt = os.path.join(args.out, "residual.pt")
    start_it = 0
    if os.path.exists(ckpt) and not args.untrained:
        state = torch.load(ckpt, map_location=dev)
        residual.load_state_dict(state["residual"])
        opt.load_state_dict(state["opt"])
        start_it = int(state["iteration"]) + 1
        rng = np.random.default_rng([args.seed, start_it])
        log("continuing after iteration", state["iteration"])
    tag = "%s_%s_%d_%s_s%d_%d" % (policy_name, suite, task, args.window, args.seed, os.getpid())
    policy = PolicyClient(policy_name, suite, args.gpu, os.path.join(logs, "policy.log"),
                          exec_steps=int(base.get("exec_override", 0)))
    if int(policy.info["exec_steps"]) != int(base["exec_steps"]):
        raise RuntimeError("the policy executes %s actions per query, the base run %s" % (
            policy.info["exec_steps"], base["exec_steps"]))
    pool = EnvPool(args.envs, suite, task, args.gpu if args.sim_gpu is None else args.sim_gpu, tag, logs, render=render,
                   n_history=info["n_history"],
                   history_stride=info["history_stride"])
    pool.check_kernel(base)
    metrics_path = os.path.join(args.out, "metrics.jsonl")

    # ---- training
    order = []
    n_iters = 0 if (args.untrained or not train_idx) else args.iters
    for it in range(start_it, n_iters):
        t0 = time.time()
        while len(order) < args.inits:
            order += list(rng.permutation(train_idx))
        chosen, order = order[: args.inits], order[args.inits:]
        specs = build_specs(base, inits, chosen, args.window, L, rng, "sample", args.group, "train%d" % it)
        residual.eval()
        results = run_rollouts(specs, pool, policy, residual=residual, norm=norm, torch=torch, gen=gen,
                               progress_every=600)
        residual.train()
        stats = grpo_update(torch, residual, opt, results, [s.tag for s in specs], epochs=args.epochs,
                            minibatch=args.minibatch, clip=args.clip)
        succ = float(np.mean([r["success"] for r in results]))
        base_succ = float(np.mean([inits[i]["success"] for i in chosen]))
        steps = int(sum(r["length"] - r["start_t"] for r in results))
        row = {"iteration": it, "success": succ, "base_success_same_inits": base_succ, "env_steps": steps,
               "window_steps": int(sum(len(r["gated"]) for r in results)), "minutes": (time.time() - t0) / 60}
        row.update(stats)
        with open(metrics_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        log("iteration %d  success %.3f (base runs %.3f)  groups with signal %d/%d  |residual| %.4f  std %s  "
            "%.1f min  %d steps" % (it, succ, base_succ, stats.get("informative_groups", 0), stats.get("groups", 0),
                                    stats.get("mean_abs_residual", 0.0), stats.get("std"), row["minutes"], steps))
        torch.save({"residual": residual.state_dict(), "opt": opt.state_dict(), "iteration": it}, ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)

    # ---- paired evaluation: every kind from the same window start under the same fresh noise salts
    #   trained    the trained residual's mean          trained_sample   draws from the trained residual
    #   untrained  draws from the residual before training (zero mean, initial standard deviation)
    #   frozen     the frozen policy alone
    residual.eval()
    kinds = ["untrained"] if args.untrained else (["trained"] + (["trained_sample"] if args.eval_sample else []))
    n_salts = args.eval_salts or (2 if info.get("stochastic", True) else 1)
    salts = ["eval%d" % k for k in range(n_salts)]
    erng = np.random.default_rng(12345)  # the same window of an initial state in every run of a window
    windows = [(idx, build_specs(base, inits, [idx], args.window, L, erng, "mean", 1, salts[0])[0])
               for idx in eval_idx]

    def specs_for(kind):
        mode = {"trained": "mean", "trained_sample": "sample", "untrained": "sample", "frozen": "base"}[kind]
        return [Spec((kind, idx, salt), H, start_t=s1.start_t, snapshot=s1.snapshot, queue0=s1.queue0,
                     hist_snaps=s1.hist_snaps, window=s1.window, mode=mode, salt=salt, seed_key=s1.seed_key, tag=idx)
                for salt in salts for idx, s1 in windows]

    t0 = time.time()
    especs = [s for kind in kinds if kind != "untrained" for s in specs_for(kind)] + specs_for("frozen")
    eres = run_rollouts(especs, pool, policy, residual=residual, norm=norm, torch=torch, gen=gen, progress_every=600)
    if "untrained" in kinds:
        torch.manual_seed(777 + args.seed)
        fresh = make_residual(torch, len(norm[0])).to(dev).eval()
        s0 = specs_for("untrained")
        especs += s0
        eres += run_rollouts(s0, pool, policy, residual=fresh, norm=norm, torch=torch, gen=gen, progress_every=600)
    rows = []
    for spec, r in zip(especs, eres):
        i = spec.key[1]
        rec = inits[i]
        rows.append({"kind": spec.key[0], "salt": spec.key[2], "key": list(keys[i]), "split": split[i],
                     "weight": weight[i], "success": bool(r["success"]), "length": int(r["length"]),
                     "window": list(r["window"]), "window_rule": rec["start_source"][args.window],
                     "base_success": bool(rec["success"]), "base_stage": rec["stage"]})
    files.save_json(os.path.join(args.out, "eval_rows.json"), rows)
    frozen = {(tuple(x["key"]), x["salt"]): x["success"] for x in rows if x["kind"] == "frozen"}
    summary = {"policy": policy_name, "suite": suite, "task": task, "window": args.window, "seed": args.seed,
               "initial_states": len(eval_idx), "pool": len(split), "natural": pool_["natural"], "salts": salts,
               "frozen_success": float(np.mean(list(frozen.values()))) if frozen else None,
               "frozen_same_as_base_run": int(sum(v == inits[keys.index(k)]["success"]
                                                  for (k, _), v in frozen.items())),
               "render": render, "code": files.code_version()}
    for part in ("train", "heldout", "all"):
        summary[part] = {}
        for kind in kinds:
            m = [x for x in rows if x["kind"] == kind and (part == "all" or x["split"] == part)]
            if not m:
                continue
            f = [x for x in m if not frozen[(tuple(x["key"]), x["salt"])]]
            g = [x for x in m if frozen[(tuple(x["key"]), x["salt"])]]
            summary[part][kind] = {"rollouts": len(m), "frozen_failures": len(f),
                                   "rescued": int(sum(x["success"] for x in f)), "frozen_successes": len(g),
                                   "broken": int(sum(not x["success"] for x in g))}
    summary["eval_minutes"] = (time.time() - t0) / 60
    summary["minutes"] = (time.time() - t_start) / 60
    summary["gpu_memory"] = policy.sample_memory()
    files.save_json(os.path.join(args.out, "eval_summary.json"), summary, indent=1)
    log("EVAL", json.dumps(summary))
    pool.close()
    policy.close()


def cli(argv=None):
    ap = argparse.ArgumentParser(prog="nwyt fix", description=__doc__.split("\n\n")[0])
    add_arguments(ap)
    main(ap.parse_args(argv))
