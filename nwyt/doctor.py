"""Check configs/machine.toml: interpreters, importable simulators, drawing devices, checkpoints.

    python -m nwyt doctor            # every entry
    python -m nwyt doctor --run oft  # also start that policy's worker and ask it to describe itself
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile

from . import config

PATH_KEYS = ("checkpoint", "lora_checkpoint", "base_checkpoint", "backbone", "repo")


def _run(python, code, env=None, timeout=300):
    full = dict(os.environ)
    full.update({k: str(v) for k, v in (env or {}).items()})
    full["PYTHONPATH"] = os.pathsep.join(p for p in (full.get("PYTHONPATH", ""), config.REPO) if p)
    try:
        out = subprocess.run([python, "-c", code], env=full, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             universal_newlines=True, timeout=timeout)
        return out.returncode, out.stdout.strip().splitlines()[-1] if out.stdout.strip() else ""
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, str(exc)


def cli(argv=None):
    ap = argparse.ArgumentParser(prog="nwyt doctor", description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", default="", help="start this policy's worker (loads the checkpoint)")
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args(argv)
    cfg = config.machine()
    bad = 0

    def report(ok, what, detail=""):
        nonlocal bad
        bad += 0 if ok else 1
        print("  %-4s %s%s" % ("ok" if ok else "FAIL", what, ("  " + detail) if detail else ""))

    import numpy
    print("this environment: python %d.%d, numpy %s" % (sys.version_info[0], sys.version_info[1], numpy.__version__))
    for name, entry in cfg["sim"].items():
        print("[sim.%s]" % name)
        if not os.path.exists(entry["python"]):
            report(False, "interpreter", entry["python"])
            continue
        rc, line = _run(entry["python"], "import numpy, importlib; m = importlib.import_module(%r); "
                        "getattr(m, 'ensure_config', lambda: None)(); print(numpy.__version__)" % entry["adapter"],
                        entry.get("env"))
        report(rc == 0, "adapter %s imports" % entry["adapter"], "numpy %s" % line if rc == 0 else line)
        if rc == 0 and int(numpy.__version__.split(".")[0]) >= 2 > int(line.split(".")[0]):
            report(False, "numpy", "this environment has numpy %s, the simulator's has %s: arrays pickled by numpy 2 "
                   "cannot be read by numpy 1 (install numpy<2 here)" % (numpy.__version__, line))
        from .runtime import blas
        blas_env, warning = blas.environment(entry.get("blas_core", blas.DEFAULT_CORE))
        rc, line = _run(entry["python"], "from nwyt.runtime import blas; print(blas.kernel() or 'none')",
                        dict(entry.get("env") or {}, **blas_env))
        if rc == 0 and line != "none":
            print("       linear-algebra kernel of the simulator: %s%s" % (line, " (left to OpenBLAS)" if (
                "OPENBLAS_CORETYPE" not in blas_env) else ""))
            if blas_env.get("OPENBLAS_CORETYPE", line) != line:
                report(False, "kernel", "asked for %s; numpy in this environment has no such kernel" % (
                    blas_env["OPENBLAS_CORETYPE"]))
        if warning:
            print("       note: " + warning)
        if entry.get("egl", True):
            try:
                from .runtime import gpu
                print("       software rasterizer (render cpu): EGL device %d" % gpu.software_egl()[1])
            except Exception as exc:
                report(False, "software rasterizer (render cpu)", str(exc))
            try:
                from .runtime import gpu
                print("       GPU %d (render gpu): EGL device %d" % (args.gpu, gpu.egl_index(args.gpu)))
            except Exception as exc:
                print("       GPU drawing (render gpu) not available: %s" % exc)
    for name, entry in cfg["policy"].items():
        print("[policy.%s]" % name)
        if not os.path.exists(entry["python"]):
            report(False, "interpreter", entry["python"])
            continue
        fields = {"suite": args.suite, "suite_dash": args.suite.replace("_", "-")}
        for key in PATH_KEYS:
            if key in entry:
                path = str(entry[key]).format(**fields)
                report(os.path.exists(path), key, path)
        rc, line = _run(entry["python"], "import numpy, %s; print(numpy.__version__)" % entry["worker"],
                        entry.get("env"))
        report(rc == 0, "worker %s imports" % entry["worker"], "" if rc == 0 else line)
    if args.run:
        from .runtime.pool import PolicyClient
        with tempfile.TemporaryDirectory() as tmp:
            log = os.path.join(tmp, "policy.log")
            try:
                policy = PolicyClient(args.run, args.suite, args.gpu, log)
                print("[policy.%s] loaded: %s" % (args.run, policy.info))
                policy.close()
            except Exception as exc:
                report(False, "start %s" % args.run, str(exc))
                if os.path.exists(log):
                    print(open(log).read()[-3000:])
    print("all checks passed" if not bad else "%d check(s) failed" % bad)
    return 1 if bad else 0
