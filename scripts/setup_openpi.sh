#!/bin/bash
# openpi policy environment (pi0 and pi0.5): Python 3.11, jax 0.5.0 (CUDA 12), numpy 2.4.6, the package versions of
# the paper's runs (envs/openpi-freeze.txt).
# usage: scripts/setup_openpi.sh <env dir> <source dir>      (openpi and lerobot are cloned into <source dir>)
set -euo pipefail
ENV=${1:?usage: setup_openpi.sh <env dir> <source dir>}
SRC=${2:?usage: setup_openpi.sh <env dir> <source dir>}
HERE=$(cd "$(dirname "$0")/.." && pwd)
OPENPI_COMMIT=c23745b5ad24e98f66967ea795a07b2588ed6c79
LEROBOT_COMMIT=6674e368249472c91382eb54bb8501c94c7f0c56
[ -x "$ENV/bin/python" ] || uv venv --python 3.11 --seed "$ENV"
PY=$ENV/bin/python
# the file lists every package of the environment except the three installed below, so nothing is resolved
uv pip install --python "$PY" --no-deps -r "$HERE/envs/openpi-freeze.txt"
mkdir -p "$SRC"
[ -d "$SRC/openpi/.git" ] || git clone https://github.com/Physical-Intelligence/openpi.git "$SRC/openpi"
git -C "$SRC/openpi" checkout -q "$OPENPI_COMMIT"
# openpi imports lerobot's dataset module when a policy is created; lerobot's test files (git LFS) are not needed
export GIT_LFS_SKIP_SMUDGE=1
[ -d "$SRC/lerobot/.git" ] || git clone https://github.com/huggingface/lerobot.git "$SRC/lerobot"
git -C "$SRC/lerobot" checkout -q "$LEROBOT_COMMIT"
uv pip install --python "$PY" --no-deps -e "$SRC/lerobot" -e "$SRC/openpi/packages/openpi-client" -e "$SRC/openpi"
XLA_PYTHON_CLIENT_PREALLOCATE=false "$PY" - <<'PY'
import jax, numpy, lerobot
from openpi.models import model
from openpi.policies import policy_config
from openpi.training import config
from openpi_client import image_tools
for name in ("pi0_libero", "pi05_libero"):
    config.get_config(name)
try:
    devices = jax.devices()
except RuntimeError:  # the CUDA backend of jax does not start without a GPU; the environment is complete anyway
    devices = "no GPU visible"
print("openpi environment ok: jax", jax.__version__, "numpy", numpy.__version__, "| devices", devices)
PY
echo "openpi commit: $(git -C "$SRC/openpi" rev-parse HEAD) | lerobot commit: $(git -C "$SRC/lerobot" rev-parse HEAD)"
