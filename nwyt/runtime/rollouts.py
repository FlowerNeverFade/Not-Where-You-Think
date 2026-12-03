"""Rollout engine: runs episodes of a frozen policy the way its authors run it.

The policy predicts a chunk of actions and executes the first `exec_steps` of them before it sees the scene again.
The engine keeps every environment worker busy, and calls the policy once for all environments that wait for a chunk,
so queries are batched across episodes.

An episode can start from an initial state, or from a snapshot of a base run.  In the second case it first executes
`queue0`, the actions that are still queued at that step, so that everything before the next query is under the
caller's control: the rest of the base run's chunk (to repeat the base run), or that chunk with a push added
(the breaking measure).  A residual policy may add a correction inside one window (the fixing measure).
"""
from __future__ import annotations

import collections
import time

import numpy as np

from ..seeds import BASE_SALT, policy_seed
from .pool import log

PLAN_STEPS = 4  # the residual sees the action about to be executed and the next three planned ones


class Spec:
    """One episode request.

    init        ("fixed", init_id, env_seed) or ("fresh", index, init_state, env_seed); unused with a snapshot
    start_t, snapshot, queue0, hist_snaps
                continue from `snapshot`, taken before step start_t, executing queue0 before the first query;
                hist_snaps = {step: snapshot} of earlier steps for policies that read history frames
    window      (first step, end step) in which the residual acts, or None
    mode        "base" (no residual), "mean" (the residual's mean), "sample" (a draw from the residual)
    record      keep a snapshot of every state (base runs)
    trace       keep the privileged state and the contacts of every state (branches of the breaking measure)
    salt, seed_key
                the policy's noise seed at step t is policy_seed(salt, seed_key, t)
    group       what a worker keeps loaded for this episode (the scene of its initial state, say), or None
    hook        an object that intervenes in this episode, or None (nwyt/why): state(reply) gets every state reply
                of the environment worker, the first right after the restore or reset; observe(t, item) returns the
                observation the policy is queried with at step t; act(t, action, call) returns the action to execute
                at step t, and call(command, argument) reaches the episode's environment worker.  The commanded
                action is recorded as the policy gave it
    """

    def __init__(self, key, horizon, init=None, start_t=0, snapshot=None, queue0=None, hist_snaps=None, window=None,
                 mode="base", record=False, trace=False, salt=BASE_SALT, seed_key=None, tag=None, group=None,
                 hook=None):
        self.group, self.hook = group, hook
        self.key, self.init, self.horizon = key, init, int(horizon)
        self.start_t, self.snapshot, self.queue0, self.hist_snaps = int(start_t), snapshot, queue0, hist_snaps
        self.window, self.mode, self.record, self.trace = window, mode, bool(record), bool(trace)
        self.salt, self.seed_key, self.tag = salt, (seed_key if seed_key is not None else key), tag


def normalize_priv(priv, norm):
    return np.clip((np.asarray(priv, np.float32) - norm[0]) / norm[1], -10.0, 10.0).astype(np.float32)


def run_stream(pool, policy, next_spec, on_done, residual=None, norm=None, torch=None, gen=None, progress_every=0,
               affinity=False):
    """Run the specs that next_spec() hands out (None = nothing ready now) until none is left and no environment is
    busy.  on_done(spec, result) is called for each finished episode and may make further specs ready.
    With affinity, next_spec is called with the group of the last episode of the worker that is free (None if it
    ran none), so that the caller can hand out an episode for which that worker has its scene loaded.

    result: success, length (step at which the episode ended), timeout, actions (commanded; the environment clips
    them to [-1, 1] unless the benchmark sets another range), start_t, window, n_queries, seconds, key, tag;
    diverged (that step), only if the simulator could not continue the episode: it then counts as a failure;
    with record: snaps, priv, eef, nearest (one per state) and queries [(step, chunk)];
    with trace:  raw (commanded), actions (executed, i.e. clipped), priv, contact and queries [step];
    with a sampling residual: gated, the residual's inputs, draw and log-probability at each step of the window.
    """
    ex = int(policy.info["exec_steps"])
    adim = int(policy.info.get("action_dim", 7))
    language = pool.language
    active, free = {}, collections.deque(range(pool.n))
    tm = {"policy": 0.0, "res": 0.0, "env": 0.0, "steps": 0, "episodes": 0, "t0": time.time(), "last": time.time()}
    clip = getattr(pool, "action_clip", (-1.0, 1.0))  # None: the benchmark executes actions as given
    last_group = {}  # worker -> group of its last episode

    def take(i, rep):
        st = active[i]
        spec = st["spec"]
        if spec.record:
            st["snaps"].append(rep.pop("snapshot", None))
            st["eef"].append(np.asarray(rep["eef"], np.float32))
            st["nearest"].append(rep.get("nearest"))
        if spec.record or spec.trace:
            st["priv"].append(np.asarray(rep["priv"], np.float32))
        if spec.trace:
            st["contact"].append(int(rep.get("contact", -1)))
        st["obs"] = rep
        if spec.hook is not None:
            spec.hook.state(rep)

    def fill():
        started = []
        while free:
            spec = next_spec(last_group.get(free[0])) if affinity else next_spec()
            if spec is None:
                break
            i = free.popleft()
            last_group[i] = spec.group
            if spec.snapshot is not None:
                pool.send(i, "restore", {"snapshot": spec.snapshot, "t": spec.start_t, "hist_snaps": spec.hist_snaps,
                                         "want_obs": True})
            elif spec.init[0] == "fixed":
                pool.send(i, "reset", {"init_id": spec.init[1], "seed": spec.init[2], "record": spec.record})
            else:
                pool.send(i, "reset", {"init_state": spec.init[2], "seed": spec.init[3], "record": spec.record})
            active[i] = {"spec": spec, "t": spec.start_t, "obs": None, "gated": [], "cmd": [], "exe": [], "nq": 0,
                         "t0": time.time(), "snaps": [], "priv": [], "eef": [], "nearest": [], "contact": [],
                         "queries": [],
                         "queue": collections.deque(np.asarray(a, np.float32) for a in (spec.queue0 or []))}
            started.append(i)
        for i in started:
            take(i, pool.recv(i))

    def finalize(i):
        st = active.pop(i)
        free.append(i)
        spec = st["spec"]
        ok = bool(st["obs"]["success"])
        res = {"success": ok, "length": int(st["t"]), "timeout": (not ok) and st["t"] >= spec.horizon,
               "actions": np.asarray(st["cmd"], np.float32).reshape(-1, adim), "key": spec.key, "tag": spec.tag,
               "window": spec.window, "start_t": spec.start_t, "n_queries": st["nq"], "gated": st["gated"],
               "queue0_len": len(spec.queue0 or []), "salt": spec.salt, "seconds": time.time() - st["t0"]}
        if spec.record:
            res.update({"snaps": st["snaps"], "priv": np.stack(st["priv"]).astype(np.float32),
                        "eef": np.stack(st["eef"]).astype(np.float32), "nearest": st["nearest"],
                        "queries": st["queries"]})
        if spec.trace:
            res.update({"raw": res["actions"], "actions": np.asarray(st["exe"], np.float32).reshape(-1, adim),
                        "priv": np.stack(st["priv"]).astype(np.float16),
                        "contact": np.asarray(st["contact"], np.int32), "queries": [t for t, _ in st["queries"]]})
        if st["obs"].get("ended"):  # the simulator could not continue: a failure, not a timeout
            res.update({"timeout": False, "diverged": int(st["t"])})
        tm["episodes"] += 1
        on_done(spec, res)

    fill()
    while active:
        done = [i for i, st in active.items() if st["obs"]["success"] or st["t"] >= st["spec"].horizon
                or st["obs"].get("ended")]
        if done:
            for i in done:
                finalize(i)
            fill()
            continue
        stepping = sorted(i for i, st in active.items() if st["queue"])
        if not stepping:  # every live environment waits for a chunk: one batched policy call
            need = sorted(active)
            items = []
            for i in need:
                st = active[i]
                it = dict(st["obs"]["item"])
                if st["spec"].hook is not None:
                    it = st["spec"].hook.observe(st["t"], it)
                if language:  # empty: the instruction belongs to the initial state and is in the observation
                    it["language"] = language
                it["seed"] = policy_seed(st["spec"].salt, st["spec"].seed_key, st["t"])
                items.append(it)
            t_a = time.time()
            chunks, _ = policy.infer(items)
            tm["policy"] += time.time() - t_a
            for i, chunk in zip(need, chunks):
                st = active[i]
                st["queue"].extend(np.asarray(chunk[:ex], np.float32))
                st["nq"] += 1
                st["queries"].append((int(st["t"]), np.asarray(chunk, np.float32) if st["spec"].record else None))
            continue
        t_b = time.time()
        acts = np.stack([active[i]["queue"][0] for i in stepping]).astype(np.float32)
        rows = []
        for k, i in enumerate(stepping):
            st = active[i]
            w = st["spec"].window
            if residual is not None and st["spec"].mode != "base" and w is not None and w[0] <= st["t"] < w[1]:
                rows.append((k, i, (st["t"] - w[0]) / float(max(1, w[1] - w[0]))))
        if rows:
            dev = next(residual.parameters()).device
            privs = np.stack([normalize_priv(active[i]["obs"]["priv"], norm) for _, i, _ in rows])
            plans = []
            for _, i, _ in rows:
                q = list(active[i]["queue"])[:PLAN_STEPS]
                plans.append(np.stack(q + [q[-1]] * (PLAN_STEPS - len(q))).reshape(-1))
            plans = np.stack(plans).astype(np.float32)
            with torch.no_grad():
                mean, log_std = residual(torch.from_numpy(privs).to(dev), torch.from_numpy(plans).to(dev),
                                         torch.tensor([r[2] for r in rows], dtype=torch.float32, device=dev))
                std = log_std.exp()
                noise = torch.randn(mean.shape, generator=gen, device=dev)
                is_sample = torch.tensor([active[r[1]]["spec"].mode == "sample" for r in rows], device=dev)
                sample = torch.where(is_sample.unsqueeze(1), mean + std * noise, mean)
                logp = torch.distributions.Normal(mean, std).log_prob(sample).sum(-1)
            sample_np, logp_np = sample.cpu().numpy(), logp.cpu().numpy()
            for n_, (k, i, ph) in enumerate(rows):
                # the correction changes translation and rotation, never the gripper command
                acts[k, :6] = np.clip(acts[k, :6] + sample_np[n_], -1.0, 1.0)
                if active[i]["spec"].mode == "sample":
                    active[i]["gated"].append({"priv": privs[n_], "plan": plans[n_], "phase": float(ph),
                                               "delta": sample_np[n_].astype(np.float32), "logp": float(logp_np[n_]),
                                               "t": int(active[i]["t"])})
        t_c = time.time()
        tm["res"] += t_c - t_b
        for k, i in enumerate(stepping):
            st = active[i]
            st["queue"].popleft()
            act = acts[k]
            if st["spec"].hook is not None:
                act = st["spec"].hook.act(st["t"], act, lambda cmd, arg=None, i=i: pool.call(i, cmd, arg))
            exe = act.copy() if clip is None else np.clip(act, clip[0], clip[1]).astype(np.float32)
            pool.send(i, "step", {"action": exe, "want_obs": len(st["queue"]) == 0})
            st["cmd"].append(acts[k])
            if st["spec"].trace:
                st["exe"].append(exe)
        for i in stepping:
            take(i, pool.recv(i))
            active[i]["t"] += 1
        tm["env"] += time.time() - t_c
        tm["steps"] += len(stepping)
        if progress_every and time.time() - tm["last"] > progress_every:
            tm["last"] = time.time()
            log("  episodes %d  env-steps %d  %.1f steps/s  busy %d/%d  (policy %.0fs in %d calls, env %.0fs)" % (
                tm["episodes"], tm["steps"], tm["steps"] / max(1e-6, time.time() - tm["t0"]), len(active), pool.n,
                tm["policy"], policy.calls, tm["env"]))
    return tm


def run_rollouts(specs, pool, policy, residual=None, norm=None, torch=None, gen=None, progress_every=0):
    """Run every spec to success or to its horizon; one result per spec, in the same order."""
    todo = collections.deque(specs)
    index = {id(s): n for n, s in enumerate(specs)}
    results = [None] * len(specs)

    def on_done(spec, res):
        results[index[id(spec)]] = res

    run_stream(pool, policy, lambda: todo.popleft() if todo else None, on_done, residual=residual, norm=norm,
               torch=torch, gen=gen, progress_every=progress_every)
    return results
