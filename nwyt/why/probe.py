"""Single-query probes (paper Sec. S5.8, Table S32).

From the unpushed base runs single states are restored, one input of the policy is changed, the scene is drawn again
without a physics step, and the policy is queried once with the noise of the base run.  No episode is run.

    gain probe      states 0.1 to 2.5 s before the first grasp onset g of the base run (--taus).  The target object
                    is moved by 1 or 2 cm along +-x and +-y (object_<axis>_<cm>), or the hand position in the robot
                    state alone is changed by as much (state_<axis>_<cm>)
    closure probe   the last three query steps of the base run at or before g.  The object is moved sideways by 1 to
                    6 cm and up or down by 1 to 4 cm, the hand height in the robot state is changed, the wrist or the
                    third-person image is replaced by the frame of 8 steps (0.4 s) earlier (wrist_older,
                    agent_older), or the policy's noise is drawn again (noise<k>; policies that draw noise)

The target is the object nearest to the hand at g.  A policy that reads history frames gets them drawn with the
same object move; a changed robot state and an older image change the current frame only.

    python -m nwyt why probe run   --base runs/base/oft_libero_10_t0.pkl --out runs/why/probe --inits 0-24
        <out>/<policy>_t<task>/i<NN>.json   one row per query: probe, step, change, moves, contact
        <out>/<policy>_t<task>/i<NN>.npz    chunks [queries, 16, 7]: the first 16 actions of every predicted chunk
    python -m nwyt why probe rows  runs/why/probe --out runs/why/probe/probe_queries.csv.gz
    python -m nwyt why probe table runs/why/probe/probe_queries.csv.gz

`rows` compares every query with the unchanged query of its state over the actions that would be executed:
    gain          commanded shift of the controller target toward the moved object per step, per cm moved (for a
                  changed robot state: away from the changed hand position): the mean change of the translation
                  actions, projected on the move, times 5 cm per action unit, divided by the size of the move
    closes        1 if the chunk commands the closure (a positive gripper command), first_close its first step
`table` prints the gain by time to g, and for the states whose unchanged chunk closes the gripper the share that
still closes after each change and the change of the closing step, per policy and pooled over all queries.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import time

import numpy as np

from .. import files
from ..phases import events
from ..runtime.pool import EnvPool, PolicyClient, log
from ..seeds import BASE_SALT, init_key, policy_seed
from . import common

AXIS = {"x": 0, "y": 1, "z": 2}
GAIN_BINS = ((20, 32), (8, 16), (2, 6))     # steps to g, both ends included: 1-1.6 s, 0.4-0.8 s, 0.1-0.3 s
COLUMNS = ("suite", "policy", "task", "init", "probe", "step", "steps_to_closure", "change", "kind", "direction",
           "moved_cm", "noise_draw", "contact", "gain", "gain_across", "closes", "first_close", "base_closes",
           "base_first_close", "repeat_max_diff")
CLOSURE_ROWS = (("object sideways 1-2 cm", "object", "xy", 0.5, 2.5),
                ("object sideways 3-4 cm", "object", "xy", 2.5, 4.5),
                ("object sideways 6 cm", "object", "xy", 5.5, 6.5), ("object up 1-2 cm", "object", "+z", 0.5, 2.5),
                ("object up 4 cm", "object", "+z", 3.5, 4.5), ("object down 1-2 cm", "object", "-z", 0.5, 2.5),
                ("hand height in the robot state", "state", "z", 0.5, 4.5),
                ("wrist image 0.4 s older", "wrist", "", -1, 1), ("third-person image 0.4 s older", "agent", "", -1, 1),
                ("new noise draw, same state", "noise", "", -1, 1))


def floats(text):
    return [float(x) for x in str(text).split(",") if x.strip()]


def plan(probe, args):
    """The queries of one state: (name, object move [3] in m, robot-state move [3] in m, image to replace, noise
    draw).  The first is the unchanged query."""
    def move(axis, cm):
        v = [0.0, 0.0, 0.0]
        v[AXIS[axis]] = cm / 100.0
        return tuple(v)

    zero = (0.0, 0.0, 0.0)
    out = [("none", zero, zero, None, 0)]
    if probe == "gain":
        for cm in floats(args.gain_cm):
            for axis in ("x", "y"):
                for sign in (1, -1):
                    out.append(("object_%s_%+g" % (axis, sign * cm), move(axis, sign * cm), zero, None, 0))
                    out.append(("state_%s_%+g" % (axis, sign * cm), zero, move(axis, sign * cm), None, 0))
        return out
    for cm in floats(args.side_cm):
        for axis in ("x", "y"):
            for sign in (1, -1):
                out.append(("object_%s_%+g" % (axis, sign * cm), move(axis, sign * cm), zero, None, 0))
    for cm in floats(args.height_cm):
        out.append(("object_z_%+g" % cm, move("z", cm), zero, None, 0))
    for cm in floats(args.state_height_cm):
        out.append(("state_z_%+g" % cm, zero, move("z", cm), None, 0))
    for image in args.image_keys.split(","):
        out.append(("%s_older" % image, zero, zero, image, 0))
    for k in range(1, int(args.noise_draws) + 1):
        out.append(("noise%d" % k, zero, zero, None, k))
    return out


def with_state_move(item, move, keys):
    """The observation with `move` added to the hand position in the entries `keys` of the robot state."""
    out = dict(item)
    if any(float(v) != 0.0 for v in move):
        for key in keys:
            value = np.asarray(item[key], np.float32).copy()
            value[:3] += np.asarray(move, np.float32)
            out[key] = value
    return out


# ------------------------------------------------------------------------------------------------------- run
def add_arguments(ap):
    ap.add_argument("--base", required=True, help="base-run file (python -m nwyt base)")
    ap.add_argument("--out", required=True, help="output folder; a folder <policy>_t<task> is made in it")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--sim-gpu", type=int, default=None, help="card that draws with --render gpu (default: --gpu)")
    ap.add_argument("--render", choices=("gpu", "cpu"), default="", help="default: as the base run")
    ap.add_argument("--inits", default="0-24")
    ap.add_argument("--taus", default="2.5,2.0,1.6,1.2,1.0,0.8,0.6,0.4,0.3,0.2,0.1",
                    help="gain probe: seconds before g")
    ap.add_argument("--gain-cm", default="1,2", help="gain probe: size of the moves")
    ap.add_argument("--closure-queries", type=int, default=3, help="closure probe: query steps at or before g")
    ap.add_argument("--side-cm", default="1,2,3,4,6", help="closure probe: sideways moves of the object")
    ap.add_argument("--height-cm", default="-2,-1,1,2,4", help="closure probe: vertical moves of the object")
    ap.add_argument("--state-height-cm", default="-2,-1,1,2,4", help="closure probe: hand height in the robot state")
    ap.add_argument("--noise-draws", type=int, default=-1, help="-1: 7 for a policy that draws noise, else 0")
    ap.add_argument("--older", type=int, default=8, help="steps back of the older image")
    ap.add_argument("--state-keys", default="eef_pos,state8",
                    help="entries of the observation whose first three values are the hand position")
    ap.add_argument("--image-keys", default="wrist,agent", help="entries of the observation that are images")
    ap.add_argument("--keep", type=int, default=16, help="actions of every predicted chunk that are stored")
    ap.add_argument("--batch", type=int, default=64, help="observations per policy call")


def run(args):
    t0 = time.time()
    base = files.load_base(args.base)
    policy_name, suite, task = base["policy"], base["suite"], int(base["task_id"])
    names, ex = base["priv_names"], int(base["exec_steps"])
    render = args.render or base.get("render") or "cpu"
    recs = {r["key"][1]: r for r in base["inits"] if r["key"][0] == "fixed"}
    columns = common.object_columns(names)
    out_dir = os.path.join(args.out, files.cell_name(policy_name, task))
    logs = os.path.join(out_dir, "logs")
    os.makedirs(logs, exist_ok=True)
    inits = [k for k in files.parse_ints(args.inits)
             if k in recs and not os.path.exists(os.path.join(out_dir, "i%02d.json" % k))]
    log("%s %s task %d: %d initial states to probe (%d actions per query)" % (suite, policy_name, task, len(inits), ex))
    if not inits:
        return
    tag = "probe_%s_%s_t%d_%d" % (suite, policy_name, task, os.getpid())
    policy = PolicyClient(policy_name, suite, args.gpu, os.path.join(logs, tag + "_policy.log"),
                          exec_steps=int(base.get("exec_override", 0)))
    info = policy.info
    if int(info["exec_steps"]) != ex:
        raise RuntimeError("the policy executes %s actions per query, the base run %s" % (info["exec_steps"], ex))
    nh, hs = int(info.get("n_history", 0)), int(info.get("history_stride", 0))
    if args.noise_draws < 0:
        args.noise_draws = 7 if info.get("stochastic", True) else 0
    pool = EnvPool(args.envs, suite, task, args.gpu if args.sim_gpu is None else args.sim_gpu, tag, logs, render=render,
                   n_history=nh, history_stride=hs)
    if list(pool.priv_names) != list(names):
        raise RuntimeError("the privileged state differs from the base run's")
    pool.check_kernel(base)
    log("policy", json.dumps(info), "| setup %.0fs" % (time.time() - t0))
    state_keys = [k for k in args.state_keys.split(",") if k]
    options = {k: v for k, v in vars(args).items() if k not in ("base", "out", "gpu", "sim_gpu", "envs", "inits")}
    counts = {"queries": 0, "policy_s": 0.0, "env_s": 0.0}

    def restores(snaps, target, jobs):
        """Restore every (step, object move) of `jobs` on the workers and observe: {job: reply}."""
        replies, todo = {}, list(jobs)
        while todo:
            part, todo = todo[:pool.n], todo[pool.n:]
            for i, (t, move) in enumerate(part):
                hist = {max(0, t - j * hs): snaps[max(0, t - j * hs)] for j in range(1, nh + 1)} if nh else None
                pool.send(i, "restore", {"snapshot": snaps[t], "t": t, "hist_snaps": hist, "want_obs": True,
                                         "edit": ("move_object", {"obj": target, "move": list(move)})})
            for i, job in enumerate(part):
                replies[job] = pool.recv(i)
        return replies

    for k in inits:
        rec = recs[k]
        ev = events(rec, names)
        g, snaps = ev["g"], rec["snaps"]
        path = os.path.join(out_dir, "i%02d" % k)
        if g is None or g < 12:
            files.save_json(path + ".json", {"init": k, "skipped": "no closure" if g is None else "closure at %d" % g})
            continue
        target = common.target_object(rec["priv"], columns, g)
        chunk_of = {int(t): np.asarray(c, np.float32) for t, c in rec["queries"]}
        states = []
        for tau in floats(args.taus):
            t = g - int(round(common.RATE_HZ * tau))
            if max(1, nh * hs) <= t < len(snaps):
                states.append(("gain", t))
        states += [("closure", t) for t in [q for q in sorted(chunk_of) if q <= g][-args.closure_queries:]]
        plans = [plan(probe, args) for probe, _ in states]
        jobs = sorted({(t, p[1]) for (_, t), pl in zip(states, plans) for p in pl}
                      | {(t - args.older, (0.0, 0.0, 0.0)) for probe, t in states
                         if probe == "closure" and t - args.older >= 0})
        t_env = time.time()
        seen = restores(snaps, target, jobs)
        counts["env_s"] += time.time() - t_env
        items, rows_ = [], []
        for (probe, t), pl in zip(states, plans):
            for name, object_move, state_move, image, draw in pl:
                reply = seen[(t, object_move)]
                item = with_state_move(reply["item"], state_move, state_keys)
                if image is not None:
                    if t - args.older < 0:
                        continue
                    item[image] = seen[(t - args.older, (0.0, 0.0, 0.0))]["item"][image]
                item["language"] = pool.language
                item["seed"] = policy_seed(BASE_SALT if draw == 0 else "probe_seed%d" % draw, init_key("fixed", k), t)
                items.append(item)
                position = np.asarray(reply["edit"]["position"], np.float64)
                rows_.append({"probe": probe, "step": int(t), "steps_to_closure": int(g - t), "change": name,
                              "object_move": list(object_move), "state_move": list(state_move), "image": image,
                              "noise_draw": int(draw), "query_step": t in chunk_of,
                              "eef": [float(v) for v in reply["eef"]],
                              "target_minus_eef": (position - np.asarray(reply["eef"], np.float64)).tolist(),
                              "contact": int(reply.get("contact", -1))})
        t_policy = time.time()
        chunks = [np.asarray(policy.infer(items[a: a + args.batch])[0], np.float32)[:, :args.keep]
                  for a in range(0, len(items), args.batch)]
        counts["policy_s"] += time.time() - t_policy
        counts["queries"] += len(items)
        chunks = np.concatenate(chunks) if chunks else np.zeros((0, args.keep, 7), np.float32)
        for j, row in enumerate(rows_):   # the unchanged query at a query step must repeat the base run's chunk
            if row["change"] == "none" and row["query_step"]:
                ref = chunk_of[row["step"]][:args.keep]
                n = min(len(ref), chunks.shape[1])
                row["repeat_max_diff"] = float(np.abs(chunks[j, :n] - ref[:n]).max())
        np.savez_compressed(path + ".tmp.npz", chunks=chunks.astype(np.float16))
        os.replace(path + ".tmp.npz", path + ".npz")
        files.save_json(path + ".json", {"init": k, "policy": policy_name, "suite": suite, "task": task, "g": int(g),
                                         "T": int(ev["T"]), "target": target, "exec_steps": ex, "render": render,
                                         "success": bool(rec["success"]), "rows": rows_, "options": options})
        repeat = [r["repeat_max_diff"] for r in rows_ if "repeat_max_diff" in r]
        log("initial state %d: g %d, %d states, %d queries, unchanged queries differ from the base run by at most %s"
            " | %d queries in all, policy %.0fs, simulator %.0fs, %.1f min" % (
                k, g, len(states), len(items), "%.2e" % max(repeat) if repeat else "-", counts["queries"],
                counts["policy_s"], counts["env_s"], (time.time() - t0) / 60))
    summary = dict(counts, done=True, suite=suite, policy=policy_name, task=task, minutes=(time.time() - t0) / 60,
                   code=files.code_version(), gpu_memory=policy.sample_memory())
    files.save_json(os.path.join(out_dir, "DONE_%s.json" % args.inits.replace(",", "_")), summary, indent=1)
    log("SUMMARY", json.dumps(summary))
    pool.close()
    policy.close()


# ------------------------------------------------------------------------------------------------------ rows
def describe(row):
    """(kind, direction, moved_cm) of a query: kind is none, object, state, noise or the replaced image."""
    for kind, move in (("object", row["object_move"]), ("state", row["state_move"])):
        v = np.asarray(move, np.float64)
        if np.abs(v).sum() > 0:
            axis = int(np.argmax(np.abs(v)))
            return kind, ("+" if v[axis] > 0 else "-") + "xyz"[axis], float(np.linalg.norm(v) * 100.0)
    if row.get("image"):
        return row["image"], "", None
    return ("noise" if row.get("noise_draw") else "none"), "", None


def state_rows(doc, chunks):
    """One row per query of one initial state (the columns of COLUMNS)."""
    e = int(doc["exec_steps"])
    head = {"suite": doc.get("suite", ""), "policy": doc["policy"], "task": int(doc["task"]), "init": int(doc["init"])}
    groups = collections.OrderedDict()
    for j, row in enumerate(doc["rows"]):
        groups.setdefault((row["probe"], row["step"]), []).append((j, row))
    out = []
    for (probe, step), members in groups.items():
        base = [j for j, row in members if row["change"] == "none"]
        if not base:
            continue
        a0 = chunks[base[0], :e].astype(np.float64)
        base_closes = bool((a0[:, 6] > 0).any())
        base_first = int(np.argmax(a0[:, 6] > 0)) if base_closes else None
        for j, row in members:
            a = chunks[j, :e].astype(np.float64)
            change = (a - a0).mean(0)
            kind, direction, cm = describe(row)
            r = dict(head, probe=probe, step=int(step), steps_to_closure=int(row["steps_to_closure"]),
                     change=row["change"], kind=kind, direction=direction, moved_cm=cm,
                     noise_draw=int(row.get("noise_draw", 0)), contact=int(row["contact"]),
                     repeat_max_diff=row.get("repeat_max_diff"))
            if probe == "gain" and kind in ("object", "state") and direction[1] in "xy":
                v = np.asarray(row["object_move"] if kind == "object" else row["state_move"], np.float64)[:2]
                along = v / max(np.linalg.norm(v), 1e-9)
                sign = 1.0 if kind == "object" else -1.0
                r["gain"] = sign * float(change[:2] @ along) * common.ACTION_CM / cm
                r["gain_across"] = float(change[0] * along[1] - change[1] * along[0]) * common.ACTION_CM / cm
            if probe == "closure":
                closes = bool((a[:, 6] > 0).any())
                r.update(closes=int(closes), first_close=int(np.argmax(a[:, 6] > 0)) if closes else None,
                         base_closes=int(base_closes), base_first_close=base_first)
            out.append(r)
    return out


def rows(runs, out):
    """Probe outputs below `runs` -> one row per query in the file `out`."""
    all_rows = []
    for path in sorted(glob.glob(os.path.join(runs, "**", "i[0-9]*.json"), recursive=True)):
        with open(path) as f:
            doc = json.load(f)
        if "rows" in doc:
            all_rows += state_rows(doc, np.load(path[:-5] + ".npz")["chunks"].astype(np.float32))
    common.write_csv(out, COLUMNS, all_rows)
    return all_rows


def read_rows(path):
    return common.read_csv(path, numbers=("moved_cm", "gain", "gain_across", "repeat_max_diff"),
                           integers=("init", "step", "steps_to_closure", "noise_draw", "contact", "closes",
                                     "first_close", "base_closes", "base_first_close"))


# ----------------------------------------------------------------------------------------------------- table
def scopes(rows_):
    policies = sorted({r["policy"] for r in rows_})
    return [(p, [r for r in rows_ if r["policy"] == p]) for p in policies] + [("pooled", rows_)]


def gain_table(rows_, max_cm=2.0, seed=0):
    """Mean gain of the moves of at most `max_cm`, by time to g: rows {scope, kind, low_s, high_s, queries, states,
    gain, low, high}."""
    rng = np.random.default_rng(seed)
    out = []
    for kind in ("object", "state"):
        for scope, sub in scopes([r for r in rows_ if r["probe"] == "gain" and r["kind"] == kind
                                  and r.get("gain") is not None and r["moved_cm"] <= max_cm + 1e-6]):
            for lo, hi in GAIN_BINS:
                sel = [r for r in sub if lo <= r["steps_to_closure"] <= hi]
                est = common.cluster_mean(sel, "gain", rng)
                if est is not None:
                    out.append({"scope": scope, "kind": kind, "low_s": lo / common.RATE_HZ,
                                "high_s": hi / common.RATE_HZ, "queries": len(sel), "gain": est[0], "low": est[1],
                                "high": est[2],
                                "states": len({(r["policy"], r["task"], r["init"], r["step"]) for r in sel})})
    return out


def in_row(r, kind, where, lo, hi):
    if r["kind"] != kind:
        return False
    if kind not in ("object", "state"):
        return True
    axis_ok = r["direction"][1] in where if where in ("xy", "z") else r["direction"] == where
    return axis_ok and lo <= r["moved_cm"] <= hi


def closure_table(rows_, seed=0):
    """For the states whose unchanged chunk closes the gripper: the share that still closes after each change and
    the mean change of the first closing step among those; for the earlier states, the share that closes."""
    rng = np.random.default_rng(seed)
    out = []
    for scope, sub in scopes([r for r in rows_ if r["probe"] == "closure"]):
        closing = [r for r in sub if r["base_closes"] == 1]
        earlier = [r for r in sub if r["base_closes"] == 0]
        for label, kind, where, lo, hi in CLOSURE_ROWS:
            sel = [r for r in closing if in_row(r, kind, where, lo, hi)]
            if not sel:
                continue
            still = common.cluster_mean(sel, "closes", rng)
            step = common.cluster_mean([dict(r, shift=float(r["first_close"] - r["base_first_close"]))
                                        for r in sel if r["closes"] == 1], "shift", rng)
            early = common.cluster_mean([r for r in earlier if in_row(r, kind, where, lo, hi)], "closes", rng)
            out.append({"scope": scope, "change": label, "queries": len(sel),
                        "states": len({(r["policy"], r["task"], r["init"], r["step"]) for r in sel}),
                        "still_closes": still[0], "low": still[1], "high": still[2],
                        "step_change": step[0] if step else None, "earlier_closes": early[0] if early else None})
    return out


def text(rows_):
    lines = []
    repeat = collections.defaultdict(list)
    for r in rows_:
        if r.get("repeat_max_diff") is not None:
            repeat[r["policy"]].append(r["repeat_max_diff"])
    if repeat:
        lines += ["Unchanged queries at query steps of the base run: how many repeat its chunk exactly, and the "
                  "largest difference"]
        lines += ["  %-8s %d of %d, %.3g" % (p, sum(v == 0.0 for v in d), len(d), max(d))
                  for p, d in sorted(repeat.items())]
        lines.append("")
    gains = gain_table(rows_)
    if gains:
        lines += ["Gain per step (share of the change), moves of 1-2 cm [95% interval]",
                  "  %-8s %-34s %-12s %8s   %s" % ("policy", "change", "before g", "queries", "gain")]
        for r in gains:
            label = "object moved" if r["kind"] == "object" else "hand moved in the robot state"
            lines.append("  %-8s %-34s %3.1f-%3.1f s    %8d   %6.3f [%6.3f, %6.3f]" % (
                r["scope"], label, r["low_s"], r["high_s"], r["queries"], r["gain"], r["low"], r["high"]))
        lines.append("")
    closures = closure_table(rows_)
    if closures:
        lines += ["Closures that still happen (% of the states whose unchanged chunk closes the gripper)",
                  "  %-8s %-34s %7s %8s   %-24s %s" % ("policy", "change", "states", "queries", "still closes",
                                                     "closing step")]
        for r in closures:
            lines.append("  %-8s %-34s %7d %8d   %5.1f [%5.1f, %5.1f]      %s" % (
                r["scope"], r["change"], r["states"], r["queries"], 100 * r["still_closes"], 100 * r["low"],
                100 * r["high"], "-" if r["step_change"] is None else "%+.1f" % r["step_change"]))
    return "\n".join(lines)


def cli(argv=None):
    ap = argparse.ArgumentParser(prog="nwyt why probe", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    add_arguments(sub.add_parser("run", help="probe the base runs of one policy and task"))
    a = sub.add_parser("rows", help="probe outputs -> one row per query")
    a.add_argument("runs", help="folder that holds the <policy>_t<task> folders (searched recursively)")
    a.add_argument("--out", required=True, help=".csv or .csv.gz")
    b = sub.add_parser("table", help="query rows -> Table S32")
    b.add_argument("rows", nargs="+")
    b.add_argument("--json", default="", help="also write the tables to this file")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        run(args)
    elif args.cmd == "rows":
        print("%d queries -> %s" % (len(rows(args.runs, args.out)), args.out))
    else:
        all_rows = [r for p in args.rows for r in read_rows(p)]
        print(text(all_rows))
        if args.json:
            files.save_json(args.json, {"gain": gain_table(all_rows), "closure": closure_table(all_rows)}, indent=1)
    return 0
