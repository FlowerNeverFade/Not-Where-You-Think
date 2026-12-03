#!/bin/bash
# OpenVLA-OFT policy environment: Python 3.10, torch 2.7.1 (CUDA 12.8), the package versions of the paper's runs
# (envs/oft-freeze.txt).
# usage: scripts/setup_oft.sh <env dir> <source dir>      (needs <source dir>/LIBERO, see setup_sim_libero.sh)
set -euo pipefail
ENV=${1:?usage: setup_oft.sh <env dir> <source dir>}
SRC=${2:?usage: setup_oft.sh <env dir> <source dir>}
HERE=$(cd "$(dirname "$0")/.." && pwd)
OFT_COMMIT=e4287e94541f459edc4feabc4e181f537cd569a8
[ -x "$ENV/bin/python" ] || uv venv --python 3.10 --seed "$ENV"
PY=$ENV/bin/python
TORCH_INDEX=https://download.pytorch.org/whl/cu128
uv pip install --python "$PY" torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url "$TORCH_INDEX"
# the file lists every other package of the environment, so nothing is resolved
uv pip install --python "$PY" --no-deps -r "$HERE/envs/oft-freeze.txt"
[ -d "$SRC/openvla-oft/.git" ] || git clone https://github.com/moojink/openvla-oft.git "$SRC/openvla-oft"
git -C "$SRC/openvla-oft" checkout -q "$OFT_COMMIT"
uv pip install --python "$PY" --no-deps -e "$SRC/openvla-oft"
# the official LIBERO evaluation module, which the worker imports, needs LIBERO importable
PYTHONPATH="$SRC/LIBERO:$HERE" LIBERO_CONFIG_PATH="$ENV/libero_config" MUJOCO_GL=glx "$PY" - <<'PY'
from nwyt.envs import libero
libero.ensure_config()
import torch, tensorflow as tf
from experiments.robot.libero.run_libero_eval import GenerateConfig
print("OpenVLA-OFT environment ok: torch", torch.__version__, "cuda", torch.cuda.is_available(), "| tensorflow",
      tf.__version__)
PY
