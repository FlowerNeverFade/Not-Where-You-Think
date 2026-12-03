"""The linear-algebra kernel of the simulator processes.

robosuite's controller computes each torque with numpy, and numpy's OpenBLAS picks its kernel by the CPU model.  Two
kernels give results that differ in the last bits, and contact amplifies the difference: the same actions from the
same state then give another trajectory on another machine.  Every environment worker is therefore started with one
thread and one named kernel (OPENBLAS_CORETYPE):

    SkylakeX   the default; needs AVX-512
    Prescott   runs on every x86-64 CPU

`blas_core` in a [sim.*] entry of configs/machine.toml chooses another one ("" leaves the choice to OpenBLAS).  If the
CPU cannot run the kernel that is asked for, the next one of SkylakeX, Haswell, Prescott that it can run is used and
a warning is printed.  The kernel that was used is stored in every base-run file.  Python 3.8 syntax: the
environment workers import this module.
"""
import ctypes
import os

DEFAULT_CORE = "SkylakeX"
FALLBACK = ("SkylakeX", "Haswell", "Prescott")
THREADS = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "LP_NUM_THREADS": "1"}
# CPU flags (as /proc/cpuinfo names them) that a kernel needs; other kernel names are passed on unchecked
NEEDS = {
    "SkylakeX": ("avx512f", "avx512cd", "avx512bw", "avx512dq", "avx512vl"),
    "Haswell": ("avx2", "fma"),
    "Zen": ("avx2", "fma"),
    "Sandybridge": ("avx",),
    "Nehalem": ("sse4_2",),
    "Prescott": (),
}


def cpu_flags():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("flags"):
                    return set(line.split(":", 1)[1].split())
    except OSError:
        pass
    return set()


def supported(core):
    """Whether this CPU can run the kernel; True for names this module does not know."""
    return set(NEEDS.get(core, ())) <= cpu_flags()


def environment(core=DEFAULT_CORE):
    """Environment variables of a simulator process, and a warning text (or "")."""
    env = dict(THREADS)
    if not core:
        return env, ""
    if not cpu_flags():  # not Linux on x86-64
        return env, "the CPU's features cannot be read on this system: the linear-algebra kernel is left to OpenBLAS"
    use = core if supported(core) else next(c for c in FALLBACK if supported(c))
    env["OPENBLAS_CORETYPE"] = use
    if use == core:
        return env, ""
    return env, ("this CPU lacks %s, which the linear-algebra kernel %s needs: the simulator uses %s. Runs repeat on "
                 "this machine; on a machine with another kernel the same actions give trajectories that differ in "
                 "the last bits (docs/running.md)" % (", ".join(sorted(set(NEEDS[core]) - cpu_flags())), core, use))


def kernel():
    """Name of the OpenBLAS kernel that numpy uses in this process ("" if numpy has no OpenBLAS)."""
    try:
        import numpy as np
        np.linalg.inv(np.eye(2))
        with open("/proc/self/maps") as f:
            paths = {line.split()[-1] for line in f if "openblas" in os.path.basename(line.split()[-1]).lower()}
        for path in sorted(paths, key=lambda p: ("numpy" not in p, p)):   # numpy's own library first
            lib = ctypes.CDLL(path)
            # numpy 2 ships its OpenBLAS with prefixed symbol names
            for name in ("scipy_openblas_get_corename64_", "scipy_openblas_get_corename", "openblas_get_corename64_",
                         "openblas_get_corename"):
                if hasattr(lib, name):
                    f = getattr(lib, name)
                    f.restype = ctypes.c_char_p
                    return f().decode()
    except Exception:  # noqa: BLE001
        pass
    return ""
