#!/bin/bash
# Environment of the suite robocasa: the Cosmos Policy environment (Python 3.10, torch 2.7.0 with CUDA 12.8) with its
# RoboCasa group (robosuite 1.5.1, MuJoCo 3.2.6), the RoboCasa fork of the Cosmos Policy authors, and the kitchen
# assets (a 3 GB download, 8 GB on disk).  The same environment runs the simulator workers and the Cosmos Policy
# worker.
# usage: scripts/setup_robocasa.sh <env dir> <source dir>   (clones into <source dir>/cosmos-policy and
#                                                            <source dir>/robocasa-cosmos-policy)
set -euo pipefail
ENV=$(realpath -m "${1:?usage: setup_robocasa.sh <env dir> <source dir>}")
SRC=$(realpath -m "${2:?usage: setup_robocasa.sh <env dir> <source dir>}")
HERE=$(cd "$(dirname "$0")/.." && pwd)
COSMOS_COMMIT=18a2accadf4e7a3531e56754102af5a24d2316da
ROBOCASA_COMMIT=edd9a328b3ec98050f42d194c1419307a79c4d87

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
clone https://github.com/NVlabs/cosmos-policy.git "$SRC/cosmos-policy" "$COSMOS_COMMIT"
clone https://github.com/moojink/robocasa-cosmos-policy.git "$SRC/robocasa-cosmos-policy" "$ROBOCASA_COMMIT"

# every version comes from the lock file of cosmos-policy at this commit
(cd "$SRC/cosmos-policy" && UV_PROJECT_ENVIRONMENT="$ENV" uv sync --frozen --extra cu128 --group robocasa --python 3.10)
PY=$ENV/bin/python
# The fork goes in without its own requirements: they pin numpy 1.23 and numba 0.56, the environment has numpy 2.
# Call this interpreter directly afterwards: `uv run` would synchronize the environment again and drop the fork.
uv pip install --python "$PY" --no-deps -e "$SRC/robocasa-cosmos-policy"
uv pip install --python "$PY" -r "$HERE/envs/robocasa.txt"
PKG=$SRC/robocasa-cosmos-policy/robocasa
[ -f "$PKG/macros_private.py" ] || cp "$PKG/macros.py" "$PKG/macros_private.py"
RS=$("$PY" -c "import importlib.util as u, os; print(os.path.dirname(u.find_spec('robosuite').origin))")
[ -f "$RS/macros_private.py" ] || cp "$RS/macros.py" "$RS/macros_private.py"

# kitchen assets, with RoboCasa's own downloader; a finished pack leaves a marker and is not fetched again
# (SKIP_ASSETS=1: no download, e.g. to copy the asset folders from another machine)
[ "${SKIP_ASSETS:-0}" = 1 ] || MUJOCO_GL=egl "$PY" - <<'PY'
import os
import robocasa.scripts.download_kitchen_assets as d
for name in ("textures", "fixtures", "objaverse"):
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
PYTHONPATH="$HERE" PYTHONHASHSEED=0 MUJOCO_GL=egl "$PY" - <<'PY'
import mujoco, numpy, robosuite, robocasa, torch
from nwyt.envs import robocasa as adapter
print("environment ok: mujoco", mujoco.__version__, "numpy", numpy.__version__, "robosuite", robosuite.__version__,
      "torch", torch.__version__, "| controller configuration:", adapter.controller_config_path())
PY
echo "cosmos-policy commit:          $(git -C "$SRC/cosmos-policy" rev-parse HEAD)"
echo "robocasa-cosmos-policy commit: $(git -C "$SRC/robocasa-cosmos-policy" rev-parse HEAD)"
