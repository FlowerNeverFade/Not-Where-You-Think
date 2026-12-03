"""Loop interventions: changing the gain, the controller and contact (paper Sec. S5.6, Table S28, Fig. 4a).

Starts lie 24 and 12 steps (1.2 and 0.6 s) before the first grasp onset g of the base run, as in the sweep of the
push start (python -m nwyt break --sweep): they are named t-24 and t-12.  Every start runs N and the four pushed
branches P4_<d>_1.00 of the breaking measure and, with the noise of N, the branches below.  A change begins at the
end of the push, step s+4.

    C<c>_P4_<d>_<m>   amplified correction: until the first closure of N, the horizontal translation command is
                      aN + c (aP - aN), clipped to [-1, 1]; aP is the branch's own command, aN that of N at the same
                      step.  c = 2, 4
    K<k>_N            stiffer controller: the stiffness of the translation is k instead of 150, critically damped,
    K<k>_P4_<d>_<m>   until the branch commands the closure (at the latest 84 steps after the start).  k = 300, 600
    F_N               no finger contact: the fingers do not collide with the target object, over the same steps.
    F_P4_<d>_<m>      The target is the object nearest to the hand at g of the base run

A share of the starts also runs branches with a neutral change, which must repeat an unchanged branch of the start
exactly: C1_P4_+x_1.00 (repeats P4_+x_1.00), K150_N and F0_N (the model's own collision bits written through the same
path; both repeat N) and Z, the zero push (repeats N).

    python -m nwyt why loop run   --base runs/base/oft_libero_10_t0.pkl --cell runs/why/loop/libero_10/oft_t0
    python -m nwyt why loop rows  runs/why/loop --out runs/why/loop/loop_branches.csv.gz \
           [--queries runs/why/loop/loop_queries.csv.gz]
    python -m nwyt why loop table runs/why/loop/loop_branches.csv.gz [--queries runs/why/loop/loop_queries.csv.gz] \
           [--groups "oft,pi05;rynn"]

`rows` writes one row per branch, with its unpushed reference (N, K<k>_N or F_N):
    closure, closure_reference   steps from the start to the first closure (the gripper command turns positive with
                                 the target within 12 cm), read over the 120 steps after the start
    offset_cm                    horizontal distance between the target's position relative to the hand in the branch
                                 and in its reference, at the first re-observation
    misalignment_cm              the same distance between the two closure points
and, with --queries, one row per query that the unchanged push and the push without finger contact share before
the closure of their unpushed branches: the commanded gain and the realized correction of both (Sec. S5.1), and
whether the unchanged push touches the target during the chunk.
`table` prints, per policy and start: the closure and the success of the unpushed branches; the share of the offset
left at the closure (misalignment / offset, capped at 3; offsets of at most 0.5 cm left out); the failure of pushed
branches whose reference succeeds, and its change from the unchanged push at the same starts (95% interval from
2,000 resamples of the initial states); clipped commands; the no-contact share on the branches where both conditions
close; the change under the doubled correction pooled over the policies; and, with --queries, the realized
correction as a share of the commanded one with and without finger contact.  The resamples of a policy depend on the
policies before it: --groups lists the policies that are resampled from one generator (default: all in one group).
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
from ..phases import breaking_starts, resume_point
from ..runtime.pool import EnvPool, PolicyClient, log
from ..runtime.rollouts import Spec, run_stream
from ..seeds import BASE_SALT, init_key, keyed_rng
from . import common

OFFSETS = (-24, -12)       # start steps relative to g
LATE = 84                  # the controller and the collisions return at the latest this many steps after the start
READ_STEPS = 120           # states after the start that the analysis reads
SHARE_CAP = 3.0
MIN_OFFSET_CM = 0.5
PENETRATION_MM = 2.0
N_BOOT = 2000
COLUMNS = ("suite", "policy", "task", "init", "start", "s", "g", "exec_steps", "branch", "change", "direction",
           "size", "reference", "success", "success_reference", "closure", "closure_reference", "offset_cm",
           "misalignment_cm", "changed_steps", "clipped_steps", "returned_step", "returned_at", "penetration_mm",
           "repeats")
QUERY_COLUMNS = ("suite", "policy", "task", "init", "start", "direction", "query_step", "steps_to_closure", "touch",
                 "offset_cm", "gain", "realized", "offset_no_contact_cm", "gain_no_contact", "realized_no_contact")
QUERY_MIN_OFFSET_CM = 1.0
QUERY_WINDOWS = (("all queries before the closure", 0, 10 ** 6), ("last 0.4 s", 0, 8), ("0.4-1.2 s", 8, 24))
CHANGES = ("unchanged", "correction_x2", "correction_x4", "stiffness_300", "stiffness_600", "no_finger_contact")


def change_name(kind, value=None):
    if kind == "C":
        return "correction_x%g" % value
    if kind == "K":
        return "stiffness_%g" % value
    return "no_finger_contact" if kind == "F" else "unchanged"


class Change:
    """Rollout hook of one branch.  It keeps the target's position relative to the hand as the simulator reports
    it (the start files hold it in half precision) and applies the branch's change:

    scale      (c, until, raw_n)   horizontal command aN + c (aP - aN) at the steps on <= t < until
    stiffness  k                   controller stiffness k from step `on`
    contact    (obj, check)        finger-target collisions off from step `on`
    The stiffness and the collisions return before the branch's first closing command at or after `on` (the gripper
    command turns positive), at the latest before step `late`."""

    def __init__(self, start_t, columns, on, late, scale=None, stiffness=None, contact=None):
        self.start_t, self.columns, self.on, self.late = int(start_t), columns, int(on), int(late)
        self.scale, self.stiffness, self.contact = scale, stiffness, contact
        self.rel, self.last_grip = [], None
        self.out = {"changed_steps": 0, "clipped_steps": 0}
        for kind in ("stiffness", "contact"):
            if getattr(self, kind) is not None:
                self.out.update({kind + "_on": None, kind + "_returned": None, kind + "_returned_at": None})

    def state(self, reply):
        if self.columns is not None:
            self.rel.append(np.asarray(reply["priv"], np.float32)[self.columns])

    def observe(self, t, item):
        return item

    def act(self, t, action, call):
        closing = self.last_grip is not None and self.last_grip <= 0.0 and float(action[6]) > 0.0
        for kind in ("stiffness", "contact"):
            value = getattr(self, kind)
            if value is None:
                continue
            if self.out[kind + "_on"] is None and t >= self.on:
                if kind == "stiffness":
                    call("command", {"name": "gains", "args": {"stiffness": float(value), "dims": 3}})
                else:
                    call("command", {"name": "collisions_off", "args": {"obj": value[0], "check": bool(value[1])}})
                self.out[kind + "_on"] = int(t)
            if self.out[kind + "_on"] is not None and self.out[kind + "_returned"] is None \
                    and (closing or t >= self.late):
                if kind == "stiffness":
                    call("command", {"name": "gains_reset"})
                else:
                    self.out.update(call("command", {"name": "collisions_on"}))
                self.out[kind + "_returned"] = int(t)
                self.out[kind + "_returned_at"] = "closure" if closing else "limit"
        out = action
        if self.scale is not None and self.on <= t < self.scale[1]:
            c, _, raw_n = self.scale
            own = np.asarray(action, np.float64)
            other = np.asarray(raw_n[t - self.start_t], np.float64)
            xy = own[:2] + (float(c) - 1.0) * (own[:2] - other[:2])
            out = np.array(action, np.float32)
            out[:2] = xy.astype(np.float32)
            self.out["changed_steps"] += 1
            self.out["clipped_steps"] += int(bool(np.any(np.abs(xy) > 1.0)))
        self.last_grip = float(np.clip(out[6], -1.0, 1.0))
        return out

    def result(self):
        """What the branch record gets beyond the rollout: the counters of the change."""
        out = dict(self.out)
        for kind in ("stiffness", "contact"):
            if out.get(kind + "_on") is not None and out.get(kind + "_returned") is None:
                out[kind + "_returned_at"] = "end"
        return out


# ------------------------------------------------------------------------------------------------------- run
def add_arguments(ap):
    ap.add_argument("--base", required=True, help="base-run file (python -m nwyt base)")
    ap.add_argument("--cell", required=True, help="output folder of this policy and task")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--sim-gpu", type=int, default=None, help="card that draws with --render gpu (default: --gpu)")
    ap.add_argument("--render", choices=("gpu", "cpu"), default="", help="default: as the base run")
    ap.add_argument("--inits", default="0-49")
    ap.add_argument("--offsets", default=",".join(str(o) for o in OFFSETS), help="start steps relative to g")
    ap.add_argument("--changes", default="correction,stiffness,contact", help="which groups of branches to run")
    ap.add_argument("--scales", default="2,4", help="factors of the amplified correction")
    ap.add_argument("--stiffness", default="300,600")
    ap.add_argument("--size", type=float, default=1.0, help="push size")
    ap.add_argument("--push-steps", type=int, default=PUSH_STEPS)
    ap.add_argument("--late", type=int, default=LATE)
    ap.add_argument("--checks", default="frac:0.1", help="starts with the neutral changes: all | none | frac:<p>")
    ap.add_argument("--zcheck", default="frac:0.02", help="starts with a zero-push branch: all | none | frac:<p>")
    ap.add_argument("--compare", default="", help="cell of python -m nwyt break --sweep with the same starts: N and "
                                                  "the pushed branches are compared with its start files")
    ap.add_argument("--progress", type=int, default=300)
    ap.add_argument("--name", default="loop", help="<cell>/DONE_<name>.json is written at the end")


def run(args):
    t0 = time.time()
    os.makedirs(args.cell, exist_ok=True)
    base = files.load_base(args.base)
    policy_name, suite, task = base["policy"], base["suite"], int(base["task_id"])
    horizon, names, ex = int(base["horizon"]), base["priv_names"], int(base["exec_steps"])
    render = args.render or base.get("render") or "cpu"
    recs = {r["key"][1]: r for r in base["inits"] if r["key"][0] == "fixed"}
    groups = {x for x in args.changes.split(",") if x}
    scales = [float(x) for x in args.scales.split(",") if x]
    stiff = [float(x) for x in args.stiffness.split(",") if x]
    ps, size = int(args.push_steps), float(args.size)
    columns = common.object_columns(names)
    unchanged = {d: branch_name("P", ps, d, size) for d in HORIZONTAL}

    def name_of(kind, value, d=None):
        head = "%s%g" % (kind, value) if value is not None else kind
        return head + "_N" if d is None else "%s_%s" % (head, branch_name("P", ps, d, size))

    def chosen(what, rule, init, phase):
        if rule in ("all", "none"):
            return rule == "all"
        p = float(rule.split(":", 1)[1])
        return keyed_rng(what, suite, policy_name, task, init, phase).random() < p

    def wanted(init, phase):
        need = ["N"] + [unchanged[d] for d in HORIZONTAL]
        if "correction" in groups:
            need += [name_of("C", c, d) for c in scales for d in HORIZONTAL]
        if "stiffness" in groups:
            need += [name_of("K", k) for k in stiff] + [name_of("K", k, d) for k in stiff for d in HORIZONTAL]
        if "contact" in groups:
            need += [name_of("F", None)] + [name_of("F", None, d) for d in HORIZONTAL]
        if chosen("loop_check", args.checks, init, phase):
            need += ([name_of("C", 1.0, "+x")] if "correction" in groups else []) \
                + ([name_of("K", 150.0)] if "stiffness" in groups else []) \
                + (["F0_N"] if "contact" in groups else [])
        if chosen("zcheck", args.zcheck, init, phase):
            need.append("Z")
        return need

    # ---- starts: a function of the base record only
    table, todo = {}, []
    for k in files.parse_ints(args.inits):
        if k not in recs:
            raise SystemExit("initial state %d is not in the base run" % k)
        _, info = breaking_starts(recs[k], names, ex, start_key(suite, policy_name, task, k))
        g, T = info["g"], int(info["T"])
        starts = {"t%+d" % o: (g + o if g is not None and 0 <= g + o < T else None)
                  for o in (int(x) for x in args.offsets.split(","))}
        target = common.target_object(recs[k]["priv"], columns, g) if g is not None else None
        table[str(k)] = {"starts": starts, "info": info, "target": target}
        for phase, s in starts.items():
            if s is not None:
                todo.append((k, phase, s, wanted(k, phase), target))
    files.save_json(os.path.join(args.cell, "starts_%s.json" % args.name), table, indent=0)

    work = []
    for k, phase, s, need, target in todo:
        path = files.start_path(args.cell, phase, k)
        old = files.load_start(path) if os.path.exists(path) else None
        if old is not None and old["meta"]["s"] != s:
            raise RuntimeError("%s was run from step %s, the start is now %s" % (path, old["meta"]["s"], s))
        if old is None or not set(need) <= set(old["branches"]):   # an incomplete start is run again from N
            work.append((k, phase, s, need, target))
    done_path = os.path.join(args.cell, "DONE_%s.json" % args.name)
    log("%s %s task %d: %d starts, %d to run (%d branches); %d actions per query, horizon %d, changes %s" % (
        suite, policy_name, task, len(todo), len(work), sum(len(w[3]) for w in work), ex, horizon, sorted(groups)))
    if not work:
        files.save_json(done_path, {"done": True, "starts": len(todo), "minutes": 0.0})
        return

    tag = "loop_%s_%s_t%d_%d" % (suite, policy_name, task, os.getpid())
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
    scene = {"scene": pool.call(0, "command", {"name": "describe"})}
    for obj in sorted({w[4] for w in work if w[4] is not None and "contact" in groups}):
        scene[obj] = pool.call(0, "command", {"name": "describe", "args": {"obj": obj}})
    files.save_json(os.path.join(args.cell, "scene_%s.json" % args.name), scene, indent=1, default=str)
    version = files.code_version()
    log("policy", json.dumps(policy.info), "| setup %.0fs" % (time.time() - t0))

    def spec(st, name, queue0, push, **change):
        hook = Change(st["s"], columns.get(st["target"]), st["s"] + ps, st["s"] + args.late, **change)
        return Spec((st["sid"], name), horizon, start_t=st["s"], snapshot=st["snap"], queue0=queue0,
                    hist_snaps=st["hist"], trace=True, salt=BASE_SALT, seed_key=st["seed_key"], hook=hook,
                    tag={"sid": st["sid"], "branch": name, "feedback": "normal", "push": push})

    def plan(st):
        """name -> (push direction or None, size, the change) of every branch that is built from N's actions."""
        out = collections.OrderedDict()
        scaled = lambda c: {"scale": (c, st["scale_until"], st["raw_n"])}  # noqa: E731
        for d in HORIZONTAL:
            out[unchanged[d]] = (d, size, {})
        for c in scales:
            for d in HORIZONTAL:
                out[name_of("C", c, d)] = (d, size, scaled(c))
        for k in stiff:
            out[name_of("K", k)] = (None, 0.0, {"stiffness": k})
            for d in HORIZONTAL:
                out[name_of("K", k, d)] = (d, size, {"stiffness": k})
        out[name_of("F", None)] = (None, 0.0, {"contact": (st["target"], False)})
        for d in HORIZONTAL:
            out[name_of("F", None, d)] = (d, size, {"contact": (st["target"], False)})
        out[name_of("C", 1.0, "+x")] = ("+x", size, scaled(1.0))
        out[name_of("K", 150.0)] = (None, 0.0, {"stiffness": 150.0})
        out["F0_N"] = (None, 0.0, {"contact": (st["target"], True)})
        out["Z"] = ("+x", 0.0, {})
        return out

    def after_n(st):
        n = st["results"]["N"]
        st["raw_n"] = n["raw"]
        j = common.closure_onset(n["actions"][:, 6], st["rel_n"]) if st["target"] else None
        st["closure_n"] = st["s"] + j if j is not None else None
        st["scale_until"] = st["s"] + j if j is not None else st["s"] + len(n["raw"])
        normal = [np.array(a, np.float32) for a in n["raw"][:max(ex, ps)]]
        branches = plan(st)
        out = []
        for name in st["need"]:
            if name == "N":
                continue
            d, m, change = branches[name]
            if "contact" in change and st["target"] is None:
                raise RuntimeError("no target object for %s" % st["sid"])
            steps = PUSH_STEPS if name == "Z" else ps
            queue0 = pushed(normal, steps, d, m) if d is not None else [a.copy() for a in normal]
            out.append(spec(st, name, queue0, (steps, d, m) if d is not None else None, **change))
        return out

    ready, open_ = collections.deque(), {}
    for k, phase, s, need, target in work:
        sid = "%s_i%02d" % (phase, k)
        rec = recs[k]
        st = {"sid": sid, "k": k, "phase": phase, "s": s, "need": need, "target": target, "results": {}, "left": 1,
              "snap": rec["snaps"][s], "seed_key": init_key("fixed", k), "hist": resume_point(rec, s, ex, nh, hs)[3],
              "raw_n": None, "rel_n": None, "closure_n": None, "scale_until": None}
        open_[sid] = st
        ready.append(spec(st, "N", [], None))
    counts = {"saved": 0, "branches": 0, "checks": 0, "checks_failed": 0, "compared": 0, "compared_same": 0}

    def compare(st):
        """N and the pushed branches against the start file of the same start in another cell."""
        path = files.start_path(args.compare, st["phase"], st["k"]) if args.compare else ""
        if not path or not os.path.exists(path):
            return None
        other = files.load_start(path)
        if int(other["meta"]["s"]) != st["s"]:
            raise RuntimeError("%s starts at step %s, this start at %s" % (path, other["meta"]["s"], st["s"]))
        b, ob = st["results"], other["branches"]
        same = {n: common.same_branch(b[n], ob[n]) for n in ["N"] + list(unchanged.values()) if n in b and n in ob}
        out = {"same": same, "all_same": all(same.values()) if same else None}
        if "N" in ob and ob["N"].get("raw") is not None:
            m = min(ex, len(b["N"]["raw"]), len(ob["N"]["raw"]))
            mine, theirs = np.asarray(b["N"]["raw"][:m], np.float64), np.asarray(ob["N"]["raw"][:m], np.float64)
            out["first_chunk_max_diff"] = float(np.abs(mine - theirs).max()) if m else 0.0
        return out

    def finish(st):
        b = st["results"]
        pairs = {name_of("C", 1.0, "+x"): unchanged["+x"], name_of("K", 150.0): "N", "F0_N": "N", "Z": "N"}
        checks = {a: common.same_branch(b[a], b[r]) for a, r in pairs.items() if a in b and r in b}
        versus = compare(st)
        meta = {"policy": policy_name, "task": task, "suite": suite, "init": st["k"], "phase": st["phase"],
                "s": st["s"], "exec_steps": ex, "horizon": horizon, "info": table[str(st["k"])]["info"],
                "render": render, "target": st["target"], "target_columns": columns.get(st["target"]),
                "target_bit": list(columns).index(st["target"]) if st["target"] else None,
                "closure_n": st["closure_n"], "scale_until": st["scale_until"], "changes": sorted(groups),
                "checks": checks, "compare": versus, "code": version, "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
        files.save_start(files.start_path(args.cell, st["phase"], st["k"]), {"meta": meta, "branches": b})
        counts["saved"] += 1
        counts["checks"] += len(checks)
        counts["checks_failed"] += sum(not v for v in checks.values())
        if versus is not None and versus["all_same"] is not None:
            counts["compared"] += 1
            counts["compared_same"] += int(versus["all_same"])
        for a, same in checks.items():
            if not same:
                log("WARNING: %s %s does not repeat %s" % (st["sid"], a, pairs[a]))
        del open_[st["sid"]]
        if counts["saved"] % 5 == 0 or not open_:
            log("saved %d/%d starts (%d branches, %.1f min)" % (counts["saved"], len(work), counts["branches"],
                                                                (time.time() - t0) / 60))

    def on_done(sp, res):
        st = open_[sp.tag["sid"]]
        name = sp.tag["branch"]
        out = {key: res[key] for key in ("success", "length", "timeout", "actions", "raw", "priv", "contact", "queries",
                                         "queue0_len", "salt", "seconds")}
        out.update(sp.tag)
        out.update(sp.hook.result())
        out["target"] = st["target"]
        st["results"][name] = out
        st["left"] -= 1
        counts["branches"] += 1
        if name == "N":
            st["rel_n"] = np.asarray(sp.hook.rel, np.float32)
            more = after_n(st)
            st["left"] += len(more)
            ready.extendleft(reversed(more))
        if st["left"] == 0:
            finish(st)

    tm = run_stream(pool, policy, lambda: ready.popleft() if ready else None, on_done, progress_every=args.progress)
    if open_:
        raise RuntimeError("%d starts left unfinished: %s" % (len(open_), sorted(open_)[:5]))
    summary = dict(counts, done=True, suite=suite, policy=policy_name, task=task, starts=len(todo), run=len(work),
                   env_steps=tm["steps"], policy_s=tm["policy"], env_s=tm["env"], minutes=(time.time() - t0) / 60,
                   code=version, changes=sorted(groups), render=render, gpu_memory=policy.sample_memory())
    files.save_json(done_path, summary, indent=1)
    log("SUMMARY", json.dumps(summary))
    pool.close()
    policy.close()


# ------------------------------------------------------------------------------------------------------ rows
def parse_branch(name):
    """(change, reference, direction, size) of a branch name; reference None for an unpushed branch."""
    if name in ("N", "Z", "F0_N"):
        return ("unchanged" if name == "N" else "check"), None, "", None
    head, _, rest = name.partition("_")
    if name.startswith("P"):
        kind, value, rest = "", None, name
    else:
        kind, value = head[0], (float(head[1:]) if head[1:] else None)
    reference = {"": "N", "C": "N", "K": "K%g_N" % (value or 0), "F": "F_N"}[kind]
    change = change_name(kind, value)
    if kind == "C" and value == 1.0 or kind == "K" and value == 150.0:
        change = "check"
    if rest == "N":
        return change, None, "", None
    parts = rest.split("_")
    return change, reference, parts[1], float(parts[2])


def start_rows(start):
    """One row per branch of a start file (the columns of COLUMNS)."""
    m, b = start["meta"], start["branches"]
    columns, e, s = m.get("target_columns"), int(m["exec_steps"]), int(m["s"])
    head = {"suite": m.get("suite", ""), "policy": m["policy"], "task": int(m["task"]), "init": int(m["init"]),
            "start": m["phase"], "s": s, "g": m["info"].get("g"), "exec_steps": e}
    arrays = {name: common.steps_of(br, columns, limit=READ_STEPS) for name, br in b.items()} if columns else {}
    closure = {name: common.closure_onset(a["grip"], a["rel"]) for name, a in arrays.items()}
    out = []
    for name in sorted(b):
        br = b[name]
        change, reference, direction, size = parse_branch(name)
        row = dict(head, branch=name, change=change, direction=direction, size=size, reference=reference or "",
                   success=int(bool(br["success"])), closure=closure.get(name),
                   changed_steps=br.get("changed_steps") if br.get("changed_steps") else None,
                   clipped_steps=br.get("clipped_steps") if br.get("changed_steps") else None,
                   penetration_mm=br.get("penetration_mm"))
        for kind in ("stiffness", "contact"):
            if br.get(kind + "_returned") is not None:
                row.update(returned_step=int(br[kind + "_returned"]) - s, returned_at=br[kind + "_returned_at"])
        if name in (m.get("checks") or {}):
            row["repeats"] = int(bool(m["checks"][name]))
        ref = b.get(reference) if reference else None
        if ref is not None:
            row.update(success_reference=int(bool(ref["success"])), closure_reference=closure.get(reference))
            if columns:
                x, r = arrays[name]["rel"], arrays[reference]["rel"]
                j = min(e, len(x) - 1, len(r) - 1)
                row["offset_cm"] = 100.0 * float(np.linalg.norm(x[j, 0:2] - r[j, 0:2]))
                if closure[name] is not None and closure[reference] is not None:
                    row["misalignment_cm"] = 100.0 * float(np.linalg.norm(x[closure[name], 0:2]
                                                                           - r[closure[reference], 0:2]))
        out.append(row)
    return out


def query_rows(start):
    """One row per query that the unchanged push and the push without finger contact of a start share (the columns
    of QUERY_COLUMNS): each against the unpushed branch of its own condition, from the first re-observation to that
    branch's closure, where the hands are at least 1 cm apart.  touch: the unchanged push touches the target."""
    m, b = start["meta"], start["branches"]
    columns, bit = m.get("target_columns"), m.get("target_bit")
    if not columns or bit is None or "N" not in b or "F_N" not in b:
        return []
    e, s = int(m["exec_steps"]), int(m["s"])
    head = {"suite": m.get("suite", ""), "policy": m["policy"], "task": int(m["task"]), "init": int(m["init"]),
            "start": m["phase"]}
    read = lambda name: common.steps_of(b[name], columns, bit, limit=READ_STEPS)  # noqa: E731
    queries = lambda name: [int(q) - s for q in b[name]["queries"] if int(q) - s < READ_STEPS]  # noqa: E731
    n, f = read("N"), read("F_N")
    closure_n, closure_f = common.closure_onset(n["grip"], n["rel"]), common.closure_onset(f["grip"], f["rel"])
    if closure_n is None or closure_f is None:
        return []
    out = []
    without_contact = {parse_branch(name)[2]: name for name in b if name.startswith("F_P")}
    for d in HORIZONTAL:
        off = without_contact.get(d)
        on = off[2:] if off else None     # F_P4_+x_1.00 -> P4_+x_1.00
        if on not in b:
            continue
        pushed_on = read(on)
        with_contact = {q["query_step"]: q for q in common.query_gains(
            pushed_on, n, queries(on), e, closure_n, QUERY_MIN_OFFSET_CM)}
        without = {q["query_step"]: q for q in common.query_gains(
            read(off), f, queries(off), e, closure_f, QUERY_MIN_OFFSET_CM, touch=pushed_on)}
        for q in sorted(set(with_contact) & set(without)):
            a, c = with_contact[q], without[q]
            out.append(dict(head, direction=d, query_step=q, steps_to_closure=a["steps_to_closure"],
                            touch=int(a["touch"]), offset_cm=a["offset_cm"], gain=a["gain"], realized=a["realized"],
                            offset_no_contact_cm=c["offset_cm"], gain_no_contact=c["gain"],
                            realized_no_contact=c["realized"]))
    return out


def rows(runs, out, queries=""):
    """Start files below `runs` that hold loop branches -> one row per branch in the file `out`, and one row per
    shared query of the unchanged and the no-contact pushes in the file `queries`."""
    all_rows, all_queries = [], []
    for path in sorted(glob.glob(os.path.join(runs, "**", "*_i*.pkl.gz"), recursive=True)):
        start = files.load_start(path)
        if "closure_n" in start["meta"]:
            all_rows += start_rows(start)
            if queries:
                all_queries += query_rows(start)
    common.write_csv(out, COLUMNS, all_rows)
    if queries:
        common.write_csv(queries, QUERY_COLUMNS, all_queries)
    return all_rows, all_queries


def read_rows(path):
    return common.read_csv(path, numbers=("size", "offset_cm", "misalignment_cm", "penetration_mm"),
                           integers=("init", "s", "g", "exec_steps", "success", "success_reference", "closure",
                                     "closure_reference", "changed_steps", "clipped_steps", "returned_step",
                                     "repeats"))


def read_queries(path):
    return common.read_csv(path, numbers=("offset_cm", "gain", "realized", "offset_no_contact_cm", "gain_no_contact",
                                          "realized_no_contact"),
                           integers=("init", "query_step", "steps_to_closure", "touch"))


# ----------------------------------------------------------------------------------------------------- table
def share_left(row):
    """Share of the offset left at the closure, or None (offset of at most 0.5 cm, or a branch without closure)."""
    if row.get("offset_cm") is None or row.get("misalignment_cm") is None or not row["offset_cm"] > MIN_OFFSET_CM:
        return None
    return min(row["misalignment_cm"] / row["offset_cm"], SHARE_CAP)


def failure_change(rows_, change, rng, n_boot=N_BOOT):
    """Failure of the pushed branches of `change` minus that of the unchanged push, each among the branches whose
    reference succeeds, per initial state that has both; mean and interval from resampling the initial states.
    Returns (mean, low, high, initial states) or None."""
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows_:
        if r["change"] in (change, "unchanged") and r["reference"] and r["success_reference"]:
            per[(str(r["task"]).zfill(4), r["init"])][r["change"]].append(1.0 - r["success"])
    diff = np.array([np.mean(v[change]) - np.mean(v["unchanged"]) for _, v in sorted(per.items())
                     if v[change] and v["unchanged"]])
    if not len(diff):
        return None
    boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)]
    return float(diff.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), len(diff)


def by_cell(rows_):
    """{(policy, start): rows}, policies in sorted order, starts by name (t-12 before t-24)."""
    out = collections.defaultdict(list)
    for r in rows_:
        out[(r["policy"], r["start"])].append(r)
    return collections.OrderedDict(sorted(out.items()))


def by_group(rows_, groups, seed):
    """(generator, policy, start, rows) per policy and start.  The policies of a group share one generator, used
    in the order of the cells; groups: lists of policies (default: all policies in one group)."""
    cells = by_cell(rows_)
    for group in groups or [sorted({p for p, _ in cells})]:
        rng = np.random.default_rng(seed)
        for (policy, start), sub in cells.items():
            if policy in group:
                yield rng, policy, start, sub


def changes_table(rows_, seed=0, n_boot=N_BOOT, groups=None):
    """Per policy and start and per change: branches, mean share left, failure where the reference succeeds, and
    its change from the unchanged push."""
    out = []
    for rng, policy, start, sub in by_group(rows_, groups, seed):
        for change in CHANGES[:-1]:
            x = [r for r in sub if r["change"] == change and r["reference"]]
            if not x:
                continue
            shares = [v for v in (share_left(r) for r in x) if v is not None]
            ok = [r for r in x if r["success_reference"]]
            row = {"policy": policy, "start": start, "change": change, "branches": len(x),
                   "share_left": float(np.mean(shares)) if shares else float("nan"),
                   "failure": float(np.mean([1.0 - r["success"] for r in ok])) if ok else float("nan")}
            if change != "unchanged":
                d = failure_change(sub, change, rng, n_boot)
                if d is not None:
                    row.update(difference=d[0], low=d[1], high=d[2], inits=d[3])
            out.append(row)
    return out


def contact_table(rows_, seed=0, n_boot=N_BOOT, groups=None):
    """No finger contact against the unchanged push, on the branches (same start and direction) that close in both
    conditions: mean over the initial states of the per-state mean share left, their difference with an interval,
    and the median delay of the closure against the unpushed branch of the same condition."""
    out = []
    for rng, policy, start, sub in by_group(rows_, groups, seed):
        pairs = collections.defaultdict(dict)
        for r in sub:
            if r["change"] in ("unchanged", "no_finger_contact") and r["reference"]:
                pairs[(r["task"], r["init"], r["direction"])][r["change"]] = r
        both = [p for p in pairs.values() if len(p) == 2 and all(x["closure"] is not None for x in p.values())]
        per = collections.defaultdict(lambda: collections.defaultdict(list))
        for p in both:
            for change, r in p.items():
                if share_left(r) is not None:
                    per[(str(r["task"]).zfill(4), r["init"])][change].append(share_left(r))
        keep = [v for _, v in sorted(per.items()) if v["unchanged"] and v["no_finger_contact"]]
        if not keep:
            continue
        on = np.array([np.mean(v["unchanged"]) for v in keep])
        off = np.array([np.mean(v["no_finger_contact"]) for v in keep])
        drop = on - off
        boots = [drop[rng.integers(0, len(drop), len(drop))].mean() for _ in range(n_boot)]
        delay = {c: float(np.median([p[c]["closure"] - p[c]["closure_reference"] for p in both
                                     if p[c]["closure_reference"] is not None] or [np.nan]))
                 for c in ("unchanged", "no_finger_contact")}
        out.append({"policy": policy, "start": start, "branch_pairs": len(both), "inits": len(keep),
                    "share_unchanged": float(on.mean()), "share_no_contact": float(off.mean()),
                    "drop": float(drop.mean()), "low": float(np.percentile(boots, 2.5)),
                    "high": float(np.percentile(boots, 97.5)), "delay_unchanged": delay["unchanged"],
                    "delay_no_contact": delay["no_finger_contact"]})
    return out


def ratio_of_means(rows_, top, bottom, rng, n_boot=N_BOOT):
    """mean(top) / mean(bottom) over query rows, with a 95% interval from resampling the (policy, task, initial
    state) clusters, taken in the order in which they first occur.  Returns (ratio, low, high, rows) or None."""
    if not rows_:
        return None
    index = {}
    for r in rows_:
        index.setdefault((r["policy"], r["task"], r["init"]), len(index))
    sums = np.zeros((len(index), 2))
    for r in rows_:
        sums[index[(r["policy"], r["task"], r["init"])]] += (r[top], r[bottom])
    boots = []
    for _ in range(n_boot):
        pick = sums[rng.choice(len(index), len(index))].sum(0)
        boots.append(pick[0] / pick[1])
    total = sums.sum(0)
    return float(total[0] / total[1]), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), len(rows_)


def contact_response(queries, seed=0, n_boot=N_BOOT):
    """From the query rows: the realized correction per step as a share of the commanded one, where the unchanged
    push touches the target and where it does not, with the finger contact on and off; and the commanded gain
    without finger contact as a share of that with it.  One generator, used in the order of the rows returned."""
    rng = np.random.default_rng(seed)
    out = []
    for window, lo, hi in QUERY_WINDOWS:
        sub = [q for q in queries if lo < q["steps_to_closure"] <= hi]
        for touch in (1, 0):
            sel = [q for q in sub if q["touch"] == touch]
            for contact, top, bottom in (("on", "realized", "gain"), ("off", "realized_no_contact", "gain_no_contact")):
                est = ratio_of_means(sel, top, bottom, rng, n_boot)
                if est is not None:
                    out.append({"quantity": "realized / commanded", "window": window, "touch": touch,
                                "finger_contact": contact, "ratio": est[0], "low": est[1], "high": est[2],
                                "queries": est[3]})
    est = ratio_of_means(queries, "gain_no_contact", "gain", rng, n_boot)
    if est is not None:
        out.append({"quantity": "commanded gain, contact off / on", "window": QUERY_WINDOWS[0][0], "touch": None,
                    "finger_contact": "", "ratio": est[0], "low": est[1], "high": est[2], "queries": est[3]})
    return out


def pooled_change(rows_, change="correction_x2", seed=1, n_boot=N_BOOT):
    """The failure change of one intervention at the two starts and their difference: over all (policy, task,
    initial state) clusters with an interval and a two-sided p-value from resampling them, per policy, and pooled
    over the policies with DerSimonian-Laird.  Returns {scope: {start or "difference": (mean, low, high, p, se)}}."""
    per = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    for r in rows_:
        if r["change"] in (change, "unchanged") and r["reference"] and r["success_reference"]:
            per[(r["policy"], str(r["task"]).zfill(4), r["init"])][r["start"]][r["change"]].append(1.0 - r["success"])
    starts = sorted({s for v in per.values() for s in v}, key=lambda s: int(s[1:]))   # earliest start first
    if len(starts) != 2:
        return {}
    value = np.full((len(per), 2), np.nan)
    for i, key in enumerate(sorted(per)):
        for j, s in enumerate(starts):
            v = per[key].get(s)
            if v and v[change] and v["unchanged"]:
                value[i, j] = np.mean(v[change]) - np.mean(v["unchanged"])
    known = np.isfinite(value).any(1)
    keys = [key for key, ok in zip(sorted(per), known) if ok]
    value = value[known]
    if not keys:
        return {}
    policies = np.array([k[0] for k in keys])
    rng = np.random.default_rng(seed)
    draws = [rng.integers(0, len(keys), len(keys)) for _ in range(n_boot)]

    def stat(ix, sel):
        a, b = value[ix][sel[ix], 0], value[ix][sel[ix], 1]
        both = np.isfinite(a) & np.isfinite(b)
        with np.errstate(invalid="ignore"):
            return np.array([np.nanmean(a) if np.isfinite(a).any() else np.nan,
                             np.nanmean(b) if np.isfinite(b).any() else np.nan,
                             (a[both] - b[both]).mean() if both.any() else np.nan])

    def summary(sel):
        point = stat(np.arange(len(keys)), sel)
        boots = np.array([stat(ix, sel) for ix in draws])
        out = {}
        for j, name in enumerate(starts + ["difference"]):
            col = boots[:, j][np.isfinite(boots[:, j])]
            p = min(1.0, 2.0 * min((col <= 0).mean(), (col >= 0).mean()))
            out[name] = (float(point[j]), float(np.percentile(col, 2.5)), float(np.percentile(col, 97.5)), float(p),
                         float(np.std(col)))
        return out

    scopes = sorted(set(policies))
    res = {p: summary(policies == p) for p in scopes}
    res["all"] = summary(np.ones(len(keys), bool))
    res["policies"] = {}
    for name in starts + ["difference"]:
        dl = stats.dersimonian_laird([(res[p][name][0], res[p][name][4]) for p in scopes])
        if dl is not None:
            res["policies"][name] = (dl[0], dl[1], dl[2], stats.p_value(dl[0], dl[5]), dl[5])
    return res


def text(rows_, queries=None, groups=None):
    seconds = lambda start: "%.1f s" % (-int(start[1:]) / common.RATE_HZ)  # noqa: E731
    lines = ["%d branches of %d starts" % (len(rows_), len({(r["policy"], r["task"], r["init"], r["start"])
                                                            for r in rows_})), ""]
    lines.append("Unpushed branches: first closure, steps after the start (median), and success (%)")
    for (policy, start), sub in by_cell(rows_).items():
        cells = []
        for name in sorted({r["branch"] for r in sub if not r["reference"] and r["change"] != "check"}):
            c = [r["closure"] for r in sub if r["branch"] == name and r["closure"] is not None]
            ok = [r["success"] for r in sub if r["branch"] == name]
            if c:
                cells.append("%s %g, %.0f%%" % (name, np.median(c), 100.0 * np.mean(ok)))
        lines.append("  %-6s %s  %s" % (policy, seconds(start), "   ".join(cells)))
    lines += ["", "Share of the offset left at the closure; failure where the reference succeeds (%), and its change "
              "from the unchanged push (pp, 95% interval)",
              "  %-6s %-6s %-18s %8s %7s %8s   %s" % ("policy", "start", "change", "branches", "share", "failure",
                                                    "change")]
    for r in changes_table(rows_, groups=groups):
        change = "" if "difference" not in r else "%s (%d initial states)" % (
            common.interval(r["difference"], r["low"], r["high"]), r["inits"])
        lines.append("  %-6s %-6s %-18s %8d %7.2f %8.1f   %s" % (r["policy"], seconds(r["start"]), r["change"],
                                                               r["branches"], r["share_left"], 100 * r["failure"],
                                                               change))
    scaled = [r for r in rows_ if r["change"].startswith("correction") and r.get("changed_steps")]
    if scaled:
        lines += ["", "Amplified commands outside the action range (clipped / amplified steps)"]
        counts = collections.defaultdict(lambda: [0, 0])
        for r in scaled:
            for key in ((r["change"], r["policy"], r["start"]), (r["change"], r["policy"], "all"),
                        (r["change"], "all", "all")):
                counts[key][0] += r["clipped_steps"]
                counts[key][1] += r["changed_steps"]
        for (change, policy, start), (clipped, steps) in sorted(counts.items()):
            lines.append("  %-14s %-6s %-6s %6.1f%%  (%d / %d)" % (change, policy, start if start == "all"
                                                                else seconds(start), 100.0 * clipped / steps,
                                                                clipped, steps))
    contact = contact_table(rows_, groups=groups)
    if contact:
        lines += ["", "No finger contact: share of the offset left, on the branches that close in both conditions",
                  "  %-6s %-6s %6s %10s %10s   %-26s %s" % ("policy", "start", "pairs", "unchanged", "no contact",
                                                          "drop", "closure delay (median steps)")]
        for r in contact:
            lines.append("  %-6s %-6s %6d %10.3f %10.3f   %.3f [%+.3f, %+.3f]     %g with contact, %g without" % (
                r["policy"], seconds(r["start"]), r["branch_pairs"], r["share_unchanged"], r["share_no_contact"],
                r["drop"], r["low"], r["high"], r["delay_unchanged"], r["delay_no_contact"]))
        back = [r for r in rows_ if r["change"] == "no_finger_contact" and r.get("penetration_mm") is not None]
        if back:
            deep = [r["penetration_mm"] for r in back if r["penetration_mm"] > PENETRATION_MM]
            lines.append("  when the collisions return, a finger is more than %g mm inside the target in %.1f%% of %d "
                         "branches%s" % (PENETRATION_MM, 100.0 * len(deep) / len(back), len(back),
                                         " (median depth %.1f mm)" % np.median(deep) if deep else ""))
    if queries:
        lines += ["", "Queries shared by the unchanged push and the push without finger contact (%d): ratio "
                  "[95%% interval]" % len(queries)]
        for r in contact_response(queries):
            where = "" if r["touch"] is None else ("the unchanged push touches the target" if r["touch"]
                                                   else "it does not touch")
            label = "%s, %s%s" % (r["quantity"], r["window"], ", " + where if where else "")
            lines.append("  %-88s %-12s %6.3f [%6.3f, %6.3f]  (%d queries)" % (
                label, "contact " + r["finger_contact"] if r["finger_contact"] else "", r["ratio"], r["low"],
                r["high"], r["queries"]))
    pooled = pooled_change(rows_)
    if pooled:
        lines += ["", "Doubled correction: change of the failure (pp), [95% interval], p"]
        for scope in [s for s in pooled if s not in ("all", "policies")] + ["all", "policies"]:
            label = {"all": "all clusters", "policies": "DerSimonian-Laird over policies"}.get(scope, scope)
            cells = ["%s %s p %s" % (name if name == "difference" else seconds(name), common.interval(*v[:3]),
                                     stats.format_p(v[3])) for name, v in pooled[scope].items()]
            lines.append("  %-32s %s" % (label, "   ".join(cells)))
    checks = [r for r in rows_ if r.get("repeats") is not None]
    if checks:
        lines += ["", "Neutral changes that repeat their unchanged branch: %d of %d" % (
            sum(r["repeats"] for r in checks), len(checks))]
    return "\n".join(lines)


def cli(argv=None):
    ap = argparse.ArgumentParser(prog="nwyt why loop", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    add_arguments(sub.add_parser("run", help="run the branches of one policy and task"))
    a = sub.add_parser("rows", help="start files -> one row per branch")
    a.add_argument("runs", help="folder that holds the cell folders (searched recursively)")
    a.add_argument("--out", required=True, help=".csv or .csv.gz")
    a.add_argument("--queries", default="", help="also write the query rows to this .csv or .csv.gz")
    b = sub.add_parser("table", help="branch rows -> the measured values of Table S28 and Sec. S5.6")
    b.add_argument("rows", nargs="+")
    b.add_argument("--queries", default="", help="query rows (rows --queries)")
    b.add_argument("--groups", default="", help='policies resampled from one generator, e.g. "oft,pi05;rynn"')
    b.add_argument("--json", default="", help="also write the tables to this file")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        run(args)
    elif args.cmd == "rows":
        all_rows, all_queries = rows(args.runs, args.out, args.queries)
        print("%d branches -> %s" % (len(all_rows), args.out))
        if args.queries:
            print("%d queries -> %s" % (len(all_queries), args.queries))
    else:
        all_rows = [r for p in args.rows for r in read_rows(p)]
        queries = read_queries(args.queries) if args.queries else None
        groups = [g.split(",") for g in args.groups.split(";") if g] or None
        print(text(all_rows, queries, groups))
        if args.json:
            files.save_json(args.json, {"changes": changes_table(all_rows, groups=groups),
                                        "contact": contact_table(all_rows, groups=groups),
                                        "pooled": pooled_change(all_rows),
                                        "contact_response": contact_response(queries) if queries else None}, indent=1)
    return 0
