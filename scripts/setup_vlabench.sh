#!/bin/bash
# VLABench: the simulator environment and the policy environments of pi0 and pi0.5, pinned as in the paper's runs.
# usage: scripts/setup_vlabench.sh <env dir> <source dir> [sim] [pi0] [pi05]        (default: all three parts)
#   sim    <env dir>/sim   Python 3.10, MuJoCo 3.2.2, dm_control 1.0.22; VLABench and rrt-algorithms are cloned into
#                          <source dir>, and the benchmark's assets are downloaded into the VLABench checkout (two
#                          archives, 6.0 GB; 12 GB unpacked)
#   pi0    <env dir>/pi0   Python 3.11, jax 0.5.0; openpi fork of the VLABench authors, branch main, cloned into
#                          <source dir>/openpi-vlabench-pi0
#   pi05   <env dir>/pi05  Python 3.11, jax 0.5.3; the same fork, branch pi05, in <source dir>/openpi-vlabench-pi05
set -euo pipefail
USAGE="usage: setup_vlabench.sh <env dir> <source dir> [sim] [pi0] [pi05]"
ENV=${1:?$USAGE}
SRC=${2:?$USAGE}
shift 2
PARTS=${*:-sim pi0 pi05}
HERE=$(cd "$(dirname "$0")/.." && pwd)
VLABENCH_COMMIT=cf588fe60c0c7282174fe979f5913170cfe69017       # github.com/OpenMOSS/VLABench
RRT_COMMIT=14e47963780affe3ff3bb9fc33a4b14e1a733e85            # github.com/motion-planning/rrt-algorithms
OPENPI_PI0_COMMIT=4483d1da6332da44115fe530e4e6fdd89bd57b13     # github.com/Shiduo-zh/openpi, branch main
OPENPI_PI05_COMMIT=788ef1f20e655de5bb40869fb7b7fcdd49732387    # github.com/Shiduo-zh/openpi, branch pi05
export GIT_LFS_SKIP_SMUDGE=1   # lerobot, which the fork depends on, keeps large test files in git-lfs
mkdir -p "$ENV" "$SRC"
ENV=$(cd "$ENV" && pwd)
SRC=$(cd "$SRC" && pwd)

checkout() {  # <url> <folder> <commit>
  [ -d "$2/.git" ] || git clone "$1" "$2"
  git -C "$2" checkout -q "$3"
}

setup_sim() {
  [ -x "$ENV/sim/bin/python" ] || uv venv --python 3.10 --seed "$ENV/sim"
  local PY=$ENV/sim/bin/python
  # the file lists every other package of the environment, so nothing is resolved
  uv pip install --python "$PY" --no-deps -r "$HERE/envs/sim-vlabench.txt"
  checkout https://github.com/OpenMOSS/VLABench.git "$SRC/VLABench" "$VLABENCH_COMMIT"
  checkout https://github.com/motion-planning/rrt-algorithms.git "$SRC/rrt-algorithms" "$RRT_COMMIT"
  # rrt-algorithms as an editable install, as VLABench's requirements ask: a built copy lacks its sub-package rrt
  uv pip install --python "$PY" --no-deps -e "$SRC/VLABench" -e "$SRC/rrt-algorithms"
  export VLABENCH_ROOT=$SRC/VLABench/VLABench
  # object meshes and scenes, from the Google Drive files that the benchmark's own script names
  if [ ! -d "$VLABENCH_ROOT/assets/obj" ] || [ ! -d "$VLABENCH_ROOT/assets/scenes" ]; then
    "$PY" "$SRC/VLABench/scripts/download_assets.py"
  fi
  # the check builds one scene and draws nothing (MUJOCO_GL unset: dm_control takes whichever backend loads)
  env -u MUJOCO_GL PYTHONPATH="$HERE" "$PY" - <<'PY'
import mujoco, dm_control, numpy
from nwyt.benchmarks import vlabench as rules
from nwyt.envs import vlabench
adapter = vlabench.build("vlabench", rules.TASKS[0])
adapter.reset(0, 0)
print("VLABench simulator environment ok: mujoco", mujoco.__version__, "numpy", numpy.__version__, "|", rules.TASKS[0],
      "configuration 0 of %d:" % adapter.n_init, adapter.prompt)
PY
  echo "VLABench commit: $(git -C "$SRC/VLABench" rev-parse HEAD)"
}

setup_openpi() {  # <pi0 | pi05> <commit> <training config>
  [ -x "$ENV/$1/bin/python" ] || uv venv --python 3.11 --seed "$ENV/$1"
  local PY=$ENV/$1/bin/python REPO=$SRC/openpi-vlabench-$1
  uv pip install --python "$PY" --no-deps -r "$HERE/envs/openpi-vlabench-$1-freeze.txt"
  checkout https://github.com/Shiduo-zh/openpi.git "$REPO" "$2"
  uv pip install --python "$PY" --no-deps -e "$REPO" -e "$REPO/packages/openpi-client"
  PYTHONPATH="$HERE" "$PY" - "$3" <<'PY'
import sys
import jax, flax
from openpi.models import pi0
from openpi.training import config
from nwyt.policies import openpi_vlabench
cfg = config.get_config(sys.argv[1])
print("openpi environment ok: jax", jax.__version__, "flax", flax.__version__, "|", sys.argv[1], "predicts",
      cfg.model.action_horizon, "actions | the sampler takes the noise as an argument:",
      "noise" in openpi_vlabench.inspect.signature(pi0.Pi0.sample_actions).parameters)
PY
  echo "openpi fork commit ($1): $(git -C "$REPO" rev-parse HEAD)"
}

for part in $PARTS; do
  case $part in
    sim) setup_sim ;;
    pi0) setup_openpi pi0 "$OPENPI_PI0_COMMIT" pi0_ft_vlabench_primitive ;;
    pi05) setup_openpi pi05 "$OPENPI_PI05_COMMIT" pi05_ft_vlabench_primitive ;;
    *) echo "$USAGE" >&2; exit 2 ;;
  esac
done
