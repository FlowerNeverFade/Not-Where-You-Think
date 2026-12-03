"""Environment worker: serves one EnvAdapter over a socket.

    <sim python> -m nwyt.envs.worker <address> <authkey hex> <adapter module> <render> <device>

The orchestrator starts several of these (nwyt.runtime.pool.EnvPool) inside the simulator's own Python environment.
Requests are (command, argument) and replies ("ok", payload) or ("err", traceback):

    make        {suite, task_id, n_history, history_stride, options}
                -> {language, n_init, horizon, priv_names, blas, action_clip}
    reset       {init_id | init_state, seed, record} -> state reply
    restore     {snapshot, t, hist_snaps, want_obs}  -> state reply
                with edit = (name, arguments): that adapter command is applied to every restored state, the states of
                the history frames included, before the reply is made; its reply comes back as "edit"
    step        {action, want_obs}                   -> state reply
    fresh_init  {seed}                               -> {init_state}
    command     {name, args}                         -> the reply of EnvAdapter.command (nwyt/why)
    close

A state reply holds t, success, priv, eef, contact and nearest for the state after the command, and "ended" if the
simulator cannot continue the episode.  With want_obs it also holds "item", the policy's observation (with the
earlier frames in item["history"] for policies that read history); with record it holds "snapshot", the state from
which the episode can be continued exactly.
"""
from __future__ import annotations

import importlib
import os
import sys
import traceback

import numpy as np

from ..runtime import blas
from ..wire import connect


def serve(conn, module, render, device):
    st = {"adapter": None, "record": False, "t": 0, "frames": {}, "n_hist": 0, "stride": 0}

    def history_steps(t):
        out = []
        for j in range(st["n_hist"], 0, -1):
            tt = max(0, t - j * st["stride"])
            while tt not in st["frames"] and tt < t:
                tt += 1  # the earliest frame there is (the first frame is repeated at the start of an episode)
            out.append(tt if tt in st["frames"] else t)
        return out

    def pack(want_obs):
        adapter, t = st["adapter"], st["t"]
        frame = adapter.frame(drawable=bool(st["n_hist"] or want_obs))
        if st["n_hist"]:
            st["frames"][t] = frame
            keep = t - st["n_hist"] * st["stride"]
            for k in [k for k in st["frames"] if k < keep]:
                del st["frames"][k]
        out = {"t": t, "success": bool(adapter.success()), "priv": adapter.privileged(),
               "eef": np.asarray(adapter.hand_position(), np.float32).copy(), "contact": int(adapter.contact_mask()),
               "nearest": adapter.nearest()}
        ended = adapter.ended()
        if ended:
            out["ended"] = str(ended)
        if want_obs:
            hist = history_steps(t) if st["n_hist"] else []
            obs = adapter.observe([frame] + [st["frames"][tt] for tt in hist])
            out["item"] = dict(obs[0])
            if st["n_hist"]:
                out["item"]["history"] = obs[1:]
                # step 0 has no earlier frame (history repeats it); a policy may then use its no-history prompt
                out["item"]["first_query"] = t == 0
        return out

    while True:
        try:
            cmd, arg = conn.recv()
        except EOFError:
            break
        try:
            adapter = st["adapter"]
            if cmd == "close":
                conn.send(("ok", None))
                break
            if cmd == "make":
                task = arg["task_id"] if isinstance(arg["task_id"], str) else int(arg["task_id"])
                adapter = module.build(str(arg["suite"]), task, render=render, device=device,
                                       **(arg.get("options") or {}))
                st["adapter"] = adapter
                st["n_hist"], st["stride"] = int(arg.get("n_history", 0)), int(arg.get("history_stride", 0))
                reply = {"language": adapter.language, "n_init": int(adapter.n_init), "horizon": int(adapter.horizon),
                         "priv_names": list(adapter.priv_names), "blas": blas.kernel(),
                         "action_clip": adapter.action_clip}
            elif cmd == "reset":
                st["record"] = bool(arg.get("record", False))
                st["t"], st["frames"] = 0, {}
                if arg.get("init_state") is not None:
                    adapter.reset_to(arg["init_state"], int(arg.get("seed", 0)))
                else:
                    adapter.reset(int(arg["init_id"]), int(arg.get("seed", 0)))
                reply = pack(True)
                if st["record"]:
                    reply["snapshot"] = adapter.snapshot()
            elif cmd == "restore":
                st["record"], st["frames"] = False, {}
                edit = arg.get("edit")
                for tt, snap in sorted((arg.get("hist_snaps") or {}).items()):
                    adapter.restore(snap)
                    if edit:
                        adapter.command(edit[0], **edit[1])
                    st["frames"][int(tt)] = adapter.frame(drawable=True)
                adapter.restore(arg["snapshot"])
                edited = adapter.command(edit[0], **edit[1]) if edit else None
                st["t"] = int(arg.get("t", 0))
                reply = pack(bool(arg.get("want_obs", True)))
                if edit:
                    reply["edit"] = edited
            elif cmd == "step":
                action = np.asarray(arg["action"], np.float32).reshape(-1)
                if adapter.action_clip is not None:
                    action = np.clip(action, adapter.action_clip[0], adapter.action_clip[1]).astype(np.float32)
                adapter.step(action)
                st["t"] += 1
                reply = pack(bool(arg.get("want_obs", False)))
                if st["record"]:
                    reply["snapshot"] = adapter.snapshot()
            elif cmd == "fresh_init":
                reply = {"init_state": adapter.sample_init(int(arg["seed"]))}
            elif cmd == "command":
                reply = adapter.command(str(arg["name"]), **(arg.get("args") or {}))
            else:
                raise ValueError("unknown command %r" % (cmd,))
            conn.send(("ok", reply))
        except Exception:
            conn.send(("err", traceback.format_exc()))
    try:
        if st["adapter"] is not None:
            st["adapter"].close()
    except Exception:
        pass


def main(argv=None):
    address, authkey_hex, module_name, render, device = (argv or sys.argv[1:])[:5]
    module = importlib.import_module(module_name)
    if hasattr(module, "prepare"):  # before any simulator import: rendering backend, device
        module.prepare(render, int(device))
    serve(connect(address, authkey_hex), module, render, int(device))
    # Rendering libraries can abort while the interpreter tears their objects down in an arbitrary order.
    # Everything is closed and flushed at this point, so the process ends here.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
