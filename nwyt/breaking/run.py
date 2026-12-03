"""Breaking: paired branches from the saved states of a base run (paper Secs. 3.2 and S2.3).

A start s is a query step of the base run; e is the number of actions the policy executes per query.  Branches:

    N                no push            the policy is queried at s; its noise is the base run's
    P<k>_<d>_<m>     push               N's first e actions, with m added to one action dimension of the first k
    D0               no push, delayed   replays N's first e+8 actions; the policy is queried again at s+e+8
    PD<k>_<d>_<m>    push, delayed      N's first e+8 actions with the same push
    S                no push, new noise as N with another noise salt (stochastic policies)
    Z                zero push          N's first e actions through the push path (must repeat N)

d is the direction: +x, -x, +y, -y (horizontal), +z, -z (vertical), +rx, -rx, +ry, -ry (tilt), +rz, -rz (yaw).
Every branch except S keeps the base run's noise salt, so a pushed branch and N differ by the push only.  The
environment clips every executed action to [-1, 1].

Each start is saved as <cell>/<phase>_i<NN>.pkl.gz when all of its branches are done.  An existing start file is
reused and only its missing branches are run, so a job can be extended (more push sizes) or continued.

A benchmark other than LIBERO can bring its own phase rules, time constants and push (nwyt/benchmarks).  Its pushed
branches carry its prefix and number of pushed steps in place of P4, e.g. H2_+x_1.00 on VLABench.

    python -m nwyt break --base runs/base/oft_libero_10_t0.pkl --cell runs/break/oft_t0 --gpu 0
    python -m nwyt break --base ... --cell ... --mags 0.5,1.0 --delayed --resample      # all branches of the paper
    python -m nwyt break --base ... --cell ... --sweep -30:6:2                          # push-timing sweep
    python -m nwyt break --base ... --cell ... --pushes +z:1.0,-z:1.0,+rz:0.5,-rz:0.5   # other push types
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time

import numpy as np

from .. import benchmarks, files
from ..phases import BREAKING_PHASES, DELAY, resume_point, sweep_starts
from ..runtime.pool import EnvPool, PolicyClient, log
from ..runtime.rollouts import Spec, run_stream
from ..seeds import BASE_SALT, RESAMPLE_SALT, init_key, keyed_rng

AXIS = {"x": 0, "y": 1, "z": 2, "rx": 3, "ry": 4, "rz": 5}
HORIZONTAL = ("+x", "-x", "+y", "-y")
PUSH_STEPS = 4


def branch_name(kind, k=None, d=None, m=None):
    return kind if k is None else "%s%d_%s_%.2f" % (kind, int(k), d, float(m))


def pushed(raw, k, d, m):
    """`raw` with m, signed by the direction d, added to one action dimension of its first k actions."""
    out = [np.array(a, np.float32) for a in raw]
    sign, ax = (1.0 if d[0] == "+" else -1.0), AXIS[d[1:]]
    for j in range(min(int(k), len(out))):
        out[j][ax] += np.float32(sign * m)
    return out


def start_key(suite, policy, task, init):
    """What the free-motion start and the zero-push check are drawn from.  LIBERO-Long keeps a key without the suite
    name, so that its starts are those of the released results; for the same reason a benchmark can state the name
    under which its released runs drew them (RUN_SUITE of its rules module)."""
    if suite == "libero_10":
        return (policy, task, init)
    return (getattr(benchmarks.rules(suite), "RUN_SUITE", suite), policy, task, init)


def add_arguments(ap):
    ap.add_argument("--base", required=True, help="base-run file (python -m nwyt base)")
    ap.add_argument("--cell", required=True, help="output folder of this policy and task")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--sim-gpu", type=int, default=None, help="card that draws with --render gpu (default: --gpu)")
    ap.add_argument("--render", choices=("gpu", "cpu"), default="", help="default: as the base run")
    ap.add_argument("--inits", default="0-49", help="official initial states, e.g. 0-24 or 0,3,7")
    ap.add_argument("--phases", default=",".join(BREAKING_PHASES))
    ap.add_argument("--mags", default="1.0", help="horizontal push sizes in action units (1.0 moves the controller "
                                                  "target by 5 cm per step on LIBERO)")
    ap.add_argument("--pushes", default="", help="other pushes as dir:size,... (e.g. +z:1.0,-z:1.0)")
    ap.add_argument("--push-steps", type=int, default=0, help="pushed actions of a chunk (0 = the benchmark's "
                                                              "number; 4 on LIBERO)")
    ap.add_argument("--push-variant", default="", help="another kind of push that the benchmark defines, by its "
                                                       "branch prefix (default: the benchmark's main push)")
    ap.add_argument("--delayed", action="store_true", help="also run the delayed-feedback branches D0 and PD")
    ap.add_argument("--resample", action="store_true", help="also run S (the policy must draw noise)")
    ap.add_argument("--zcheck", default="frac:0.02", help="starts with a zero-push branch: all | none | frac:<p>")
    ap.add_argument("--sweep", default="", help="lo:hi:step: start at every step g+k instead of the four phases")
    ap.add_argument("--progress", type=int, default=300)
    ap.add_argument("--name", default="break", help="job name: <cell>/DONE_<name>.json is written at the end")


def main(args):
    t0 = time.time()
    os.makedirs(args.cell, exist_ok=True)
    base = files.load_base(args.base)
    policy_name, suite, task = base["policy"], base["suite"], benchmarks.task(base["task_id"])
    breaking_starts = benchmarks.rules(suite).breaking_starts
    horizon, names, ex = int(base["horizon"]), base["priv_names"], int(base["exec_steps"])
    render = args.render or base.get("render") or "cpu"
    recs = {r["key"][1]: r for r in base["inits"] if r["key"][0] == "fixed"}
    # what the benchmark defines itself; LIBERO (rules = nwyt.phases) defines none of it
    rules = benchmarks.rules(suite)
    push_def = getattr(rules, "PUSH", {})
    push_fn = getattr(rules, "pushed", None)  # None: the size is added to one action dimension
    delay = getattr(rules, "DELAY", DELAY)
    kind = args.push_variant or push_def.get("prefix", "P")
    if kind not in push_def.get("variants", (push_def.get("prefix", "P"),)):
        raise SystemExit("%s has no push variant %s" % (suite, kind))
    push_steps = args.push_steps or push_def.get("steps", PUSH_STEPS)
    pushes = [(push_steps, d, float(m)) for m in args.mags.split(",") if m.strip()
              for d in push_def.get("directions", HORIZONTAL)]
    if args.pushes and push_fn is not None:
        raise SystemExit("--pushes adds to one action dimension; %s defines its push itself" % suite)
    for item in [x for x in args.pushes.split(",") if x.strip()]:
        d, m = item.split(":")
        if d[0] not in "+-" or d[1:] not in AXIS:
            raise SystemExit("unknown push direction %s" % d)
        pushes.append((push_steps, d, float(m)))
    done_path = os.path.join(args.cell, "DONE_%s.json" % args.name)

    def push(raw, k, d, m):
        if push_fn is None:
            return pushed(raw, k, d, m)
        return push_fn(raw, k, d, m, kind) if "variants" in push_def else push_fn(raw, k, d, m)

    def zcheck(init, phase):
        if args.zcheck == "all":
            return True
        if args.zcheck == "none":
            return False
        p = float(args.zcheck.split(":", 1)[1])
        return keyed_rng("zcheck", *start_key(suite, policy_name, task, init), phase).random() < p

    # ---- starts: a function of the base record only
    table, todo = {}, []
    sweep = [int(x) for x in args.sweep.split(":")] if args.sweep else None
    for k in files.parse_ints(args.inits):
        if k not in recs:
            raise SystemExit("initial state %d is not in the base run" % k)
        starts, info = breaking_starts(recs[k], names, ex, start_key(suite, policy_name, task, k))
        if sweep is not None:
            starts = sweep_starts(info, *sweep)
        table[str(k)] = {"starts": starts, "info": info}
        for phase in (list(starts) if sweep is not None else args.phases.split(",")):
            s = starts[phase]
            if s is None:
                continue
            need = {"N"} | ({"Z"} if zcheck(k, phase) else set()) | {branch_name(kind, *p) for p in pushes}
            if args.delayed:
                need |= {"D0"} | {branch_name(kind + "D", *p) for p in pushes}
            if args.resample:
                need.add("S")
            todo.append((k, phase, s, need))
    files.save_json(os.path.join(args.cell, "starts_%s.json" % args.name), table, indent=0)

    # ---- what is still missing
    work, have = [], {}
    for k, phase, s, need in todo:
        path = files.start_path(args.cell, phase, k)
        old = files.load_start(path) if os.path.exists(path) else None
        if old is not None and old["meta"]["s"] != s:
            raise RuntimeError("%s was run from step %s, the start is now %s" % (path, old["meta"]["s"], s))
        missing = need - set(old["branches"]) if old is not None else need
        if missing:
            work.append((k, phase, s, missing))
            have[(k, phase)] = old
    log("%s %s task %s: %d starts, %d need work (%d branches); %d actions per query, horizon %d" % (
        suite, policy_name, task, len(todo), len(work), sum(len(m) for *_, m in work), ex, horizon))
    if not work:
        files.save_json(done_path, {"done": True, "starts": len(todo), "minutes": 0.0})
        return

    tag = "break_%s_%s_t%s_%d" % (suite, policy_name, task, os.getpid())
    logs = os.path.join(args.cell, "logs")
    os.makedirs(logs, exist_ok=True)
    policy = PolicyClient(policy_name, suite, args.gpu, os.path.join(logs, tag + "_policy.log"),
                          exec_steps=int(base.get("exec_override", 0)))
    if int(policy.info["exec_steps"]) != ex:
        raise RuntimeError("the policy executes %s actions per query, the base run %s" % (
            policy.info["exec_steps"], ex))
    nh, hs = int(policy.info.get("n_history", 0)), int(policy.info.get("history_stride", 0))
    pool = EnvPool(args.envs, suite, task, args.gpu if args.sim_gpu is None else args.sim_gpu, tag, logs, render=render,
                   n_history=nh, history_stride=hs, options=policy.info.get("env_options"))
    if list(pool.priv_names) != list(names):
        raise RuntimeError("the privileged state differs from the base run's")
    pool.check_kernel(base)
    log("policy", json.dumps(policy.info), "| setup %.0fs" % (time.time() - t0))

    def spec(sid, name, st, queue0, feedback, push, salt=BASE_SALT):
        return Spec((sid, name), horizon, start_t=st["s"], snapshot=st["snap"], queue0=queue0, hist_snaps=st["hist"],
                    trace=True, salt=salt, seed_key=st["seed_key"], group=st["k"],
                    tag={"sid": sid, "branch": name, "feedback": feedback, "push": push})

    def first_specs(sid, st):
        """Branches that need nothing but the start."""
        out = [spec(sid, "N", st, [], "normal", None)]
        if "S" in st["missing"]:
            out.append(spec(sid, "S", st, [], "normal", None, salt=RESAMPLE_SALT))
        return [x for x in out if x.tag["branch"] in st["missing"]]

    def second_specs(sid, st):
        """Branches built from N's commanded actions.  A push covers the first push_steps executed actions; when the
        policy executes fewer per query, they are N's."""
        normal = list(st["raw_n"][:max(ex, push_steps)])
        delayed = list(st["raw_n"][:ex + delay])
        out = []
        if "D0" in st["missing"]:
            out.append(spec(sid, "D0", st, delayed, "delayed", None))
        if "Z" in st["missing"]:
            zk = PUSH_STEPS if push_fn is None else push_steps
            out.append(spec(sid, "Z", st, push(normal, zk, "+x", 0.0), "normal", (zk, "+x", 0.0)))
        for k, d, m in pushes:
            name = branch_name(kind, k, d, m)
            if name in st["missing"]:
                out.append(spec(sid, name, st, push(normal, k, d, m), "normal", (k, d, m)))
            name = branch_name(kind + "D", k, d, m)
            if name in st["missing"]:
                out.append(spec(sid, name, st, push(delayed, k, d, m), "delayed", (k, d, m)))
        return out

    ready = collections.deque()
    open_ = {}
    version = files.code_version()
    for k, phase, s, missing in work:
        sid = "%s_i%02d" % (phase, k)
        rec = recs[k]
        old = have[(k, phase)]
        st = {"k": k, "phase": phase, "s": s, "missing": missing, "results": {}, "left": 0, "snap": rec["snaps"][s],
              "seed_key": init_key("fixed", k), "raw_n": None, "hist": resume_point(rec, s, ex, nh, hs)[3]}
        open_[sid] = st
        if old is not None and "N" in old["branches"]:
            st["raw_n"] = old["branches"]["N"]["raw"]
            specs = first_specs(sid, st) + second_specs(sid, st)
        else:
            specs = first_specs(sid, st)
            if not any(x.tag["branch"] == "N" for x in specs):
                raise RuntimeError("%s: N is needed before the other branches" % sid)
        st["left"] += len(specs)
        ready.extend(specs)

    stats = {"starts_saved": 0, "branches": 0}

    def on_done(sp, res):
        sid = sp.tag["sid"]
        st = open_[sid]
        name = sp.tag["branch"]
        out = {key: res[key] for key in ("success", "length", "timeout", "actions", "priv", "contact", "queries",
                                         "queue0_len", "salt", "seconds")}
        if "diverged" in res:  # the simulator could not continue the branch after this step
            out["diverged"] = res["diverged"]
        out.update(sp.tag)
        if name in ("N", "S"):
            out["raw"] = res["raw"]  # for the other branches it follows from N's and the push
        st["results"][name] = out
        st["left"] -= 1
        stats["branches"] += 1
        if name == "N":
            st["raw_n"] = res["raw"]
            more = second_specs(sid, st)
            st["left"] += len(more)
            ready.extendleft(reversed(more))
        if st["left"] == 0:
            path = files.start_path(args.cell, st["phase"], st["k"])
            old = files.load_start(path) if os.path.exists(path) else None  # another job may have added branches
            if old is not None and old["meta"]["s"] != st["s"]:
                raise RuntimeError("%s was run from step %s, this job used %s" % (path, old["meta"]["s"], st["s"]))
            branches = dict(old["branches"]) if old is not None else {}
            branches.update(st["results"])
            meta = {"policy": policy_name, "task": task, "suite": suite, "init": st["k"], "phase": st["phase"],
                    "s": st["s"], "exec_steps": ex, "delay": delay, "horizon": horizon,
                    "info": table[str(st["k"])]["info"], "render": render, "code": version,
                    "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
            files.save_start(path, {"meta": meta, "branches": branches})
            stats["starts_saved"] += 1
            del open_[sid]
            if stats["starts_saved"] % 10 == 0 or not open_:
                log("saved %d/%d starts (%d branches, %.1f min)" % (stats["starts_saved"], len(work),
                                                                    stats["branches"], (time.time() - t0) / 60))

    def next_spec(group=None):
        """The next branch.  For a worker that holds the scene of an initial state (`group`): a branch of that
        initial state among the next ones, if there is one."""
        if not ready:
            return None
        if group is not None:
            for j, sp in enumerate(ready):
                if sp.group == group:
                    del ready[j]
                    return sp
                if j > 64:
                    break
        return ready.popleft()

    tm = run_stream(pool, policy, next_spec, on_done, progress_every=args.progress,
                    affinity=bool(getattr(rules, "KEEP_WORKER_ON_INIT", False)))
    if open_:
        raise RuntimeError("%d starts left unfinished: %s" % (len(open_), sorted(open_)[:5]))
    summary = {"done": True, "suite": suite, "policy": policy_name, "task": task, "starts": len(todo),
               "run": len(work), "branches": stats["branches"], "env_steps": tm["steps"], "policy_s": tm["policy"],
               "env_s": tm["env"], "minutes": (time.time() - t0) / 60, "code": version, "pushes": pushes,
               "render": render, "gpu_memory": policy.sample_memory()}
    files.save_json(done_path, summary, indent=1)
    log("SUMMARY", json.dumps(summary))
    pool.close()
    policy.close()


def _join_negative(argv, option="--sweep"):
    """["--sweep", "-30:6:2"] -> ["--sweep=-30:6:2"]: argparse takes a value that starts with a minus sign for an
    option."""
    argv, out = list(argv), []
    while argv:
        a = argv.pop(0)
        if a == option and argv and argv[0][:1] == "-" and argv[0][1:2].isdigit():
            a = "%s=%s" % (option, argv.pop(0))
        out.append(a)
    return out


def cli(argv=None):
    ap = argparse.ArgumentParser(prog="nwyt break", description=__doc__.split("\n\n")[0])
    add_arguments(ap)
    main(ap.parse_args(_join_negative(sys.argv[1:] if argv is None else argv)))
