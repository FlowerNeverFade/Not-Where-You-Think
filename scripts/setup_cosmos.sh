#!/bin/bash
# Cosmos Policy environment: Python 3.10, torch 2.7.0 (CUDA 12.8), transformers 4.57.1, numpy 2.2.6.  This is the
# authors' LIBERO setup; the lock file of cosmos-policy at the pinned commit gives the package versions of the
# paper's runs (listed in envs/cosmos-freeze.txt).
# usage: scripts/setup_cosmos.sh <env dir> <source dir>     (cosmos-policy is cloned into <source dir>/cosmos-policy)
set -euo pipefail
ENV=${1:?usage: setup_cosmos.sh <env dir> <source dir>}
SRC=${2:?usage: setup_cosmos.sh <env dir> <source dir>}
COSMOS_COMMIT=18a2accadf4e7a3531e56754102af5a24d2316da
# egl-probe, a dependency of the authors' LIBERO packages, is built from source; the policy compiles with a C
# compiler when it first runs
for tool in cmake make cc c++; do
    command -v "$tool" > /dev/null || { echo "setup_cosmos.sh: $tool not found (builds egl-probe)" >&2; exit 1; }
done
mkdir -p "$SRC"
[ -d "$SRC/cosmos-policy/.git" ] || git clone https://github.com/NVlabs/cosmos-policy.git "$SRC/cosmos-policy"
git -C "$SRC/cosmos-policy" checkout -q "$COSMOS_COMMIT"
# CMake 4 rejects the project file of egl-probe unless this is set; older versions ignore it
export CMAKE_POLICY_VERSION_MINIMUM=3.5
# --frozen: install what uv.lock lists, without resolving again.  only-managed: a Python installed by uv, which
# has the C headers that triton needs when the policy compiles
UV_PROJECT_ENVIRONMENT=$(realpath -m "$ENV") uv sync --frozen --extra cu128 --group libero --python 3.10 \
    --python-preference only-managed --project "$SRC/cosmos-policy"
"$ENV/bin/python" - <<'PY'
import os, sysconfig
import numpy, torch, transformers
from cosmos_policy.experiments.robot import cosmos_utils
from cosmos_policy.utils.utils import duplicate_array, set_seed_everywhere
assert os.path.isfile(os.path.join(sysconfig.get_paths()["include"], "Python.h")), "this Python has no C headers"
print("Cosmos Policy environment ok: torch", torch.__version__, "cuda", torch.cuda.is_available(), "| transformers",
      transformers.__version__, "| numpy", numpy.__version__)
PY
echo "cosmos-policy commit: $(git -C "$SRC/cosmos-policy" rev-parse HEAD)"
