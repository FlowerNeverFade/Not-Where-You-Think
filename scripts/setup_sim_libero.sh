#!/bin/bash
# Simulator environment for LIBERO: Python 3.8, MuJoCo 3.2.3, robosuite 1.4.1, pinned as in the paper's runs.
# usage: scripts/setup_sim_libero.sh <env dir> <source dir>      (LIBERO is cloned into <source dir>/LIBERO)
set -euo pipefail
ENV=${1:?usage: setup_sim_libero.sh <env dir> <source dir>}
SRC=${2:?usage: setup_sim_libero.sh <env dir> <source dir>}
HERE=$(cd "$(dirname "$0")/.." && pwd)
LIBERO_COMMIT=${LIBERO_COMMIT:-8f1084e3132a39270c3a13ebe37270a43ece2a01}
[ -x "$ENV/bin/python" ] || uv venv --python 3.8 --seed "$ENV"
PY=$ENV/bin/python
# LIBERO loads its initial states with torch.load; nothing computes with torch here
uv pip install --python "$PY" torch==1.11.0+cpu --index-url https://download.pytorch.org/whl/cpu
uv pip install --python "$PY" -r "$HERE/envs/sim-libero.txt"
mkdir -p "$SRC"
[ -d "$SRC/LIBERO/.git" ] || git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "$SRC/LIBERO"
git -C "$SRC/LIBERO" checkout -q "$LIBERO_COMMIT"
# LIBERO's top folder has no __init__.py: it is imported through PYTHONPATH (set in configs/machine.toml)
# (MUJOCO_GL=glx: load no EGL here, so that the check also passes on a machine without a GPU)
PYTHONPATH="$SRC/LIBERO:$HERE" LIBERO_CONFIG_PATH="$ENV/libero_config" MUJOCO_GL=glx "$PY" - <<'PY'
from nwyt.envs import libero
libero.ensure_config()
import mujoco, robosuite
from libero.libero import benchmark
suite = benchmark.get_benchmark_dict()["libero_10"]()
print("simulator environment ok: mujoco", mujoco.__version__, "robosuite", robosuite.__version__,
      "| LIBERO-Long task 0:", suite.get_task(0).language)
PY
echo "LIBERO commit: $(git -C "$SRC/LIBERO" rev-parse HEAD)"
