#!/bin/bash
# Main environment: orchestrator, residual training, analysis, tables and figures.
# usage: scripts/setup_main.sh <env dir>
set -euo pipefail
ENV=${1:?usage: setup_main.sh <env dir>}
HERE=$(cd "$(dirname "$0")/.." && pwd)
[ -x "$ENV/bin/python" ] || uv venv --python 3.10 --seed "$ENV"
PY=$ENV/bin/python
# the residual is a small MLP: the CPU build of torch is enough
uv pip install --python "$PY" torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python "$PY" -r "$HERE/envs/main.txt"
uv pip install --python "$PY" --no-deps -e "$HERE"
"$PY" -c "import numpy, torch, nwyt; print('main environment ok: numpy', numpy.__version__, 'torch', torch.__version__)"
