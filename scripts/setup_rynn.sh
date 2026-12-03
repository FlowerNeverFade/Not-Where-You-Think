#!/bin/bash
# RynnVLA-002 policy environment: Python 3.10, torch 2.2.0 (CUDA 12.1), transformers 4.43.0, numpy 1.24.4, the
# package versions of the paper's runs (envs/rynn-freeze.txt).
# usage: scripts/setup_rynn.sh <env dir> <source dir>      (RynnVLA-002 is cloned into <source dir>/RynnVLA-002)
set -euo pipefail
ENV=${1:?usage: setup_rynn.sh <env dir> <source dir>}
SRC=${2:?usage: setup_rynn.sh <env dir> <source dir>}
HERE=$(cd "$(dirname "$0")/.." && pwd)
RYNN_COMMIT=e548ccc2977ba4fc06013de18192fa6245e454a4
[ -x "$ENV/bin/python" ] || uv venv --python 3.10 --seed "$ENV"
PY=$ENV/bin/python
# the file lists every package of the environment, so nothing is resolved
uv pip install --python "$PY" --no-deps -r "$HERE/envs/rynn-freeze.txt"
mkdir -p "$SRC"
[ -d "$SRC/RynnVLA-002/.git" ] || git clone https://github.com/alibaba-damo-academy/RynnVLA-002.git "$SRC/RynnVLA-002"
git -C "$SRC/RynnVLA-002" checkout -q "$RYNN_COMMIT"
# the package xllmx; the modules `model` and `data` of the repository are plain folders, which the worker finds
# through its option `repo`
uv pip install --python "$PY" --no-deps -e "$SRC/RynnVLA-002"
PYTHONPATH="$SRC/RynnVLA-002/rynnvla-002:$SRC/RynnVLA-002" "$PY" - <<'PY'
import numpy, torch, transformers
from data.pre_tokenize_action_state import ItemProcessor
from model import ChameleonXLLMXForConditionalGeneration_ck_action_head
print("RynnVLA-002 environment ok: torch", torch.__version__, "cuda", torch.cuda.is_available(), "| transformers",
      transformers.__version__, "| numpy", numpy.__version__)
PY
echo "RynnVLA-002 commit: $(git -C "$SRC/RynnVLA-002" rev-parse HEAD)"
