"""The two kinds of worker processes behind every rollout.

EnvPool       N environment workers (nwyt.envs.worker) in the simulator's Python environment
PolicyClient  one frozen-policy worker (nwyt.policies.<name>) in the policy's own Python environment

Simulators and policies need different, often incompatible, Python environments, so each runs in its own process and
talks to the orchestrator over a local socket.  Where each one lives is read from configs/machine.toml.
"""
from __future__ import annotations

import hashlib
import os
import secrets
import subprocess
import tempfile
import threading
import time
from multiprocessing.connection import Listener

import numpy as np

from .. import config
from . import blas
from . import gpu as gpus


def log(*args):
    print(time.strftime("%m-%d %H:%M:%S"), *args, flush=True)


def socket_dir():
    """AF_UNIX paths are short: keep the sockets in a node-local temporary folder."""
    path = os.environ.get("NWYT_SOCKET_DIR") or os.path.join(tempfile.gettempdir(), "nwyt_%d" % os.getuid())
    os.makedirs(path, exist_ok=True)
    return path


def _listener(name):
    """A listener for the workers of this process: a Unix socket, or a local TCP port where there are none."""
    authkey = secrets.token_bytes(16)
    if hasattr(os, "getuid"):
        address = os.path.join(socket_dir(), "%s_%d.sock" % (name, os.getpid()))
        if len(os.fsencode(address)) > 100:  # a Unix socket path holds about 100 bytes; task names can be long
            short = hashlib.sha256(name.encode()).hexdigest()[:16]
            address = os.path.join(socket_dir(), "%s_%d.sock" % (short, os.getpid()))
        if os.path.exists(address):
            os.unlink(address)
        return Listener(address, family="AF_UNIX", authkey=authkey), address, authkey
    listener = Listener(("127.0.0.1", 0), authkey=authkey)
    return listener, "%s:%d" % listener.address, authkey


def _accept(listener, procs, timeout, what):
    box = {}

    def run():
        try:
            box["conn"] = listener.accept()
        except Exception as exc:  # listener closed
            box["err"] = exc
    th = threading.Thread(target=run, daemon=True)
    th.start()
    t0 = time.time()
    while th.is_alive():
        th.join(2.0)
        dead = [p for p in procs if p.poll() is not None]
        if th.is_alive() and dead:
            raise RuntimeError("%s exited during startup (rc %s); see its log" % (what, dead[0].returncode))
        if th.is_alive() and time.time() - t0 > timeout:
            raise RuntimeError("%s did not connect within %d s" % (what, timeout))
    if "conn" not in box:
        raise RuntimeError("%s: accept failed: %s" % (what, box.get("err")))
    return box["conn"]


def _child_env(extra=None):
    """Environment of a worker: this process's, with the repository importable and no inherited device choice."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "CUDA_VISIBLE_DEVICES")}
    env["PYTHONPATH"] = config.REPO
    for k, v in (extra or {}).items():
        env[k] = (str(v) + os.pathsep + config.REPO) if k == "PYTHONPATH" else str(v)
    return env


def _fill(value, fields):
    return str(value).format(**fields) if isinstance(value, str) else value


class PolicyClient:
    """A frozen policy in its own process.  `info` describes it (chunk length, executed actions per query, history
    frames); `infer(items)` returns one action chunk per observation."""

    def __init__(self, policy, suite, gpu, log_path, exec_steps=0, timeout=1800, cfg=None):
        entry = config.policy_entry(policy, cfg, suite)
        self.name = policy
        self.listener, address, authkey = _listener("policy_%s" % policy)
        env = _child_env(entry.get("env"))
        if entry.get("gpu", True):
            env["CUDA_VISIBLE_DEVICES"] = gpus.gpu_uuid(gpu)
        fields = {"suite": suite, "suite_dash": suite.replace("_", "-")}
        args = ["--suite", suite]
        for key, value in entry.items():
            if key in ("python", "worker", "env", "gpu", "cwd", "args"):
                continue
            args += ["--" + key.replace("_", "-"), str(_fill(value, fields))]
        args += [str(_fill(a, fields)) for a in entry.get("args", [])]
        if exec_steps:
            args += ["--exec-steps", str(int(exec_steps))]
        self.log = open(log_path, "a")
        self.proc = subprocess.Popen([entry["python"], "-m", entry["worker"], address, authkey.hex()] + args,
                                     env=env, cwd=entry.get("cwd") or config.REPO, stdout=self.log,
                                     stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        self.conn = _accept(self.listener, [self.proc], timeout, "policy worker %s" % policy)
        self.info = self.call("info")
        if exec_steps and int(self.info["exec_steps"]) != int(exec_steps):
            raise RuntimeError("policy %s executes %s actions per query, the run needs %s" % (
                policy, self.info["exec_steps"], exec_steps))
        self.calls, self.seconds = 0, 0.0
        self.card = env.get("CUDA_VISIBLE_DEVICES") if entry.get("gpu", True) else None
        self.memory = {"policy_gpu_mb": None, "card_gpu_mb": None}
        self._sampled = 0.0

    def sample_memory(self):
        """Peak GPU memory so far, in MiB: of the policy process (where the driver lists processes; inside some
        containers it does not) and of the whole card (equal to the policy's when nothing else uses the card)."""
        if self.card is None:
            return self.memory
        self._sampled = time.time()
        try:
            apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                   "--format=csv,noheader,nounits"],
                                  stdout=subprocess.PIPE, universal_newlines=True, timeout=30).stdout
            cards = subprocess.run(["nvidia-smi", "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"],
                                   stdout=subprocess.PIPE, universal_newlines=True, timeout=30).stdout
        except (OSError, subprocess.TimeoutExpired):
            return self.memory
        for line in apps.strip().splitlines():
            pid, _, used = line.partition(",")
            if pid.strip() == str(self.proc.pid) and used.strip().isdigit():
                self.memory["policy_gpu_mb"] = max(self.memory["policy_gpu_mb"] or 0, int(used))
        for line in cards.strip().splitlines():
            uuid, _, used = line.partition(",")
            if uuid.strip() == self.card and used.strip().isdigit():
                self.memory["card_gpu_mb"] = max(self.memory["card_gpu_mb"] or 0, int(used))
        return self.memory

    def call(self, cmd, arg=None, timeout=1800):
        self.conn.send((cmd, arg))
        t0 = time.time()
        while not self.conn.poll(2.0):
            if self.proc.poll() is not None:
                raise RuntimeError("policy worker %s died (rc %s)" % (self.name, self.proc.returncode))
            if time.time() - t0 > timeout:
                raise RuntimeError("policy worker %s: no reply to %s within %d s" % (self.name, cmd, timeout))
        status, reply = self.conn.recv()
        if status != "ok":
            raise RuntimeError("policy worker %s failed:\n%s" % (self.name, reply))
        return reply

    def infer(self, items):
        t0 = time.time()
        out = self.call("infer", items)
        self.calls += 1
        self.seconds += time.time() - t0
        if time.time() - self._sampled > 60:
            self.sample_memory()
        return np.asarray(out["actions"], dtype=np.float32), out.get("extras")

    def close(self):
        try:
            self.call("close", timeout=60)
        except Exception:
            pass
        try:
            self.proc.wait(timeout=60)
        except Exception:
            self.proc.kill()
        try:
            self.listener.close()
        except Exception:
            pass
        self.log.close()


class EnvPool:
    """N workers on one task.  render: "gpu" (the simulator draws on the given card at every step) or "cpu" (images
    drawn on demand by Mesa's software rasterizer; no GPU needed for the simulator).  Every worker runs with one
    thread and one named linear-algebra kernel (nwyt.runtime.blas)."""

    def __init__(self, n, suite, task_id, gpu, tag, log_dir, render="cpu", n_history=0, history_stride=0,
                 timeout=900, cfg=None, options=None):
        """options: adapter options that the policy asks for (info "env_options"), added to those of the [sim.*]
        entry."""
        if render not in ("gpu", "cpu"):
            raise ValueError("render is 'gpu' or 'cpu'")
        _, entry = config.sim_for(suite, cfg)
        options = dict(entry.get("options") or {}, **(options or {}))
        task_id = task_id if isinstance(task_id, str) else int(task_id)
        self.n, self.suite, self.task_id, self.render = int(n), suite, task_id, render
        self.listener, address, authkey = _listener("env_%s" % tag)
        env = _child_env(entry.get("env"))
        blas_env, warning = blas.environment(entry.get("blas_core", blas.DEFAULT_CORE))
        env.update(blas_env)
        if warning:
            log("WARNING:", warning)
        device = 0
        if entry.get("egl", True) and render == "cpu":
            egl_env, device = gpus.software_egl()
            env.update(egl_env)
        elif entry.get("egl", True):
            device = gpus.egl_index(gpu)
        if entry.get("cuda", False):  # a simulator that picks its card through CUDA_VISIBLE_DEVICES
            env["CUDA_VISIBLE_DEVICES"] = gpus.gpu_uuid(gpu)
        os.makedirs(log_dir, exist_ok=True)
        self.procs = []
        for i in range(self.n):
            out = open(os.path.join(log_dir, "env_%s_%d.log" % (tag, i)), "w")
            self.procs.append(subprocess.Popen(
                [entry["python"], "-m", "nwyt.envs.worker", address, authkey.hex(), entry["adapter"], render,
                 str(device)], env=env, cwd=config.REPO, stdout=out, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL))
        self.conns = [_accept(self.listener, self.procs, timeout, "env worker") for _ in range(self.n)]
        info = self.call_all([("make", {"suite": suite, "task_id": task_id, "n_history": int(n_history),
                                        "history_stride": int(history_stride),
                                        "options": options or None})] * self.n)
        self.language = info[0]["language"]
        self.n_init = info[0]["n_init"]
        self.horizon = info[0]["horizon"]
        self.priv_names = info[0]["priv_names"]
        self.blas = info[0].get("blas", "")   # linear-algebra kernel of the workers (nwyt.runtime.blas)
        self.options = options   # options of the simulator adapter
        self.action_clip = info[0].get("action_clip", (-1.0, 1.0))  # None: the benchmark executes actions as given

    def check_kernel(self, base):
        """Warn if the base run was simulated with another linear-algebra kernel, or with other options of the
        simulator adapter, than this pool uses."""
        if dict(base.get("sim_options") or {}) != self.options:
            log("WARNING: the base run was simulated with the adapter options %s, this run uses %s" % (
                dict(base.get("sim_options") or {}), self.options))
        recorded = base.get("blas_core") or ""
        if recorded and self.blas and recorded != self.blas:
            log("WARNING: the base run was simulated with the linear-algebra kernel %s, this machine uses %s. "
                "Branches still start from the exact recorded states and share this machine's kernel, so they stay "
                "paired; an unpushed branch can differ from the base run (docs/running.md)" % (recorded, self.blas))

    def send(self, i, cmd, arg=None):
        self.conns[i].send((cmd, arg))

    def recv(self, i):
        status, reply = self.conns[i].recv()
        if status != "ok":
            raise RuntimeError("env worker %d failed:\n%s" % (i, reply))
        return reply

    def call(self, i, cmd, arg=None):
        self.send(i, cmd, arg)
        return self.recv(i)

    def call_all(self, cmds):
        for i, (cmd, arg) in enumerate(cmds):
            self.send(i, cmd, arg)
        return [self.recv(i) for i in range(len(cmds))]

    def close(self):
        for i in range(self.n):
            try:
                self.send(i, "close")
                self.recv(i)
            except Exception:
                pass
        for p in self.procs:
            try:
                p.wait(timeout=20)
            except Exception:
                p.kill()
        try:
            self.listener.close()
        except Exception:
            pass
