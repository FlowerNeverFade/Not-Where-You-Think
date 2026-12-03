#!/bin/bash
# Simulator environment of the suite robocasa365: Python 3.11, RoboCasa 1.0.1 on robosuite and MuJoCo 3.3.1, with
# the package versions of the paper's runs (envs/sim-robocasa365.txt), and the kitchen assets (an 11 GB download).
# usage: scripts/setup_robocasa365.sh <env dir> <source dir>     (clones into <source dir>/robosuite and /robocasa)
set -euo pipefail
ENV=$(realpath -m "${1:?usage: setup_robocasa365.sh <env dir> <source dir>}")
SRC=$(realpath -m "${2:?usage: setup_robocasa365.sh <env dir> <source dir>}")
HERE=$(cd "$(dirname "$0")/.." && pwd)
ROBOSUITE_COMMIT=5ce6643f3092639d08f7b0f90ed1c6a84f50552c
ROBOCASA_COMMIT=3443cdf3dd20f9ae8ed41adba442059b506891d0

clone() {  # clone <url> <dir> <commit>: that commit only
  if [ ! -d "$2/.git" ]; then
    mkdir -p "$2"
    git -C "$2" init -q
    git -C "$2" remote add origin "$1"
    git -C "$2" fetch -q --depth 1 origin "$3"
    git -C "$2" checkout -q --detach FETCH_HEAD
  fi
  [ "$(git -C "$2" rev-parse HEAD)" = "$3" ] || { echo "$2 is not at commit $3"; exit 1; }
}
mkdir -p "$SRC"
clone https://github.com/ARISE-Initiative/robosuite.git "$SRC/robosuite" "$ROBOSUITE_COMMIT"
clone https://github.com/robocasa/robocasa.git "$SRC/robocasa" "$ROBOCASA_COMMIT"

# One line of RoboCasa is changed.  The counter removes duplicate geoms through a set of objects, whose order follows
# memory addresses, so the same seed can build another kitchen in another process.  A dict keeps the first-seen order.
COUNTER=$SRC/robocasa/robocasa/models/fixtures/counter.py
if ! grep -q 'valid_geoms = list(dict.fromkeys(valid_geoms))' "$COUNTER"; then
  grep -q 'valid_geoms = list(set(valid_geoms))' "$COUNTER" || { echo "unexpected $COUNTER"; exit 1; }
  sed -i 's/valid_geoms = list(set(valid_geoms))/valid_geoms = list(dict.fromkeys(valid_geoms))/' "$COUNTER"
fi

[ -x "$ENV/bin/python" ] || uv venv --python 3.11 --seed "$ENV"
PY=$ENV/bin/python
uv pip install --python "$PY" -c "$HERE/envs/sim-robocasa365.txt" -e "$SRC/robosuite" -e "$SRC/robocasa"
PKG=$SRC/robocasa/robocasa
[ -f "$PKG/macros_private.py" ] || cp "$PKG/macros.py" "$PKG/macros_private.py"

# kitchen assets, with RoboCasa's own downloader; a finished pack leaves a marker and is not fetched again
# (SKIP_ASSETS=1: no download, e.g. to copy the asset folders from another machine)
[ "${SKIP_ASSETS:-0}" = 1 ] || MUJOCO_GL=egl "$PY" - <<'PY'
import os
import robocasa.scripts.download_kitchen_assets as d
for name in ("tex", "tex_generative", "fixtures_lw", "objs_objaverse", "objs_aigen", "objs_lw"):
    entry = dict(d.DOWNLOAD_ASSET_REGISTRY[name])
    marker = os.path.join(os.path.dirname(entry["folder"]), ".%s.done" % name)
    if os.path.exists(marker):
        continue
    d.download_and_extract_zip(**entry)
    if not os.path.isdir(entry["folder"]):
        raise SystemExit("asset pack %s was not downloaded" % name)
    open(marker, "w").close()
PY

# (MUJOCO_GL=egl without a device: nothing is drawn here)
PYTHONPATH="$HERE" PYTHONHASHSEED=0 NUMBA_OPT=0 MUJOCO_GL=egl "$PY" - <<'PY'
import mujoco, numpy, robosuite, robocasa
from robocasa.utils.dataset_registry_utils import get_task_horizon
from nwyt.benchmarks import robocasa as rules
print("simulator environment ok: mujoco", mujoco.__version__, "numpy", numpy.__version__, "robosuite",
      robosuite.__version__, "robocasa", robocasa.__version__, "| step limits:",
      {t: int(get_task_horizon(t)) for t in rules.TASKS["robocasa365"]})
PY
echo "robosuite commit: $(git -C "$SRC/robosuite" rev-parse HEAD)"
echo "robocasa commit:  $(git -C "$SRC/robocasa" rev-parse HEAD)"
