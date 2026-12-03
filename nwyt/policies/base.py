"""Policy-worker protocol (numpy and the standard library only, so it imports in any policy's environment).

A policy runs in its own process, inside its own Python environment:

    <policy python> -m nwyt.policies.<name> <address> <authkey hex> --suite <suite> [options]

It loads the frozen policy, connects back and answers until "close":

    ("info", None)    -> {"name", "chunk", "exec_steps", "n_history", "history_stride", "stochastic", "notes"}
                         optional: "action_dim" (values per action if not 7; dims 0-6 keep their meaning) and
                         "env_options" (options that the simulator adapter of the benchmark needs for this
                         policy, e.g. the image format)
    ("infer", items)  -> {"actions": float32 [B, chunk, 7], "extras": list of length B or None}
    ("close", None)   -> None

One item is one observation.  On LIBERO it holds

    agent         uint8 [256, 256, 3]   third-person render, rotated by 180 degrees (raw[::-1, ::-1]),
                                        the convention of the official OpenVLA-OFT and openpi LIBERO clients
    wrist         uint8 [256, 256, 3]   wrist-camera render, rotated the same way
    eef_pos       float32 [3]           end-effector position
    eef_quat      float32 [4]           end-effector quaternion (x, y, z, w)
    gripper_qpos  float32 [2]           finger joint positions
    state8        float32 [8]           eef_pos, axis-angle of eef_quat, gripper_qpos (the LIBERO 8-D state)
    language      str                   task instruction
    seed          int                   noise seed of this query: same item and seed -> same actions
    history       list of items         earlier frames, oldest first; only if the worker declares n_history > 0
                                        (frames history_stride steps apart; the first frame is repeated at the
                                        start of an episode, and first_query is then True)

The returned actions are what the policy's official evaluation passes to env.step: dims 0-5 the end-effector command
after the policy's own un-normalization, dim 6 the gripper command (-1 open, +1 close).  The engine executes the first
exec_steps actions of a chunk and queries again.

Two properties make paired branches possible; a new worker has to keep both:
  * an item's actions depend only on the item and its seed, not on the other items of the call (use a fixed batch
    shape, or one item at a time);
  * all randomness of a query comes from the item's seed.
"""
from __future__ import annotations

import sys
import traceback

from ..wire import connect


class Policy:
    """Subclass and pass the class to `main`."""

    def __init__(self, argv):
        raise NotImplementedError

    def info(self):
        raise NotImplementedError

    def infer(self, items):
        raise NotImplementedError


def serve(policy, address, authkey_hex):
    conn = connect(address, authkey_hex)
    action_dim = int(policy.info().get("action_dim", 7))
    while True:
        try:
            cmd, arg = conn.recv()
        except EOFError:
            break
        try:
            if cmd == "close":
                conn.send(("ok", None))
                break
            if cmd == "info":
                conn.send(("ok", policy.info()))
            elif cmd == "infer":
                out = policy.infer(arg)
                acts = out["actions"]
                if acts.ndim != 3 or acts.shape[0] != len(arg) or acts.shape[2] != action_dim:
                    raise RuntimeError("the policy returned actions of shape %s for %d items" % (acts.shape, len(arg)))
                conn.send(("ok", out))
            else:
                raise ValueError("unknown command %r" % (cmd,))
        except Exception:
            conn.send(("err", traceback.format_exc()))
    try:
        conn.close()
    except Exception:
        pass


def main(build, argv=None):
    """Entry point of a worker module: `main(MyPolicy)`."""
    argv = sys.argv[1:] if argv is None else argv
    address, authkey_hex = argv[0], argv[1]
    serve(build(argv[2:]), address, authkey_hex)
