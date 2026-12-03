#!/bin/bash
# GR00T N1.7 policy environment: Python 3.10, torch 2.7.1 (CUDA 12.8), flash-attn 2.7.4.post1.  The lock file of
# Isaac-GR00T at the pinned commit gives the package versions of the paper's runs (listed in envs/groot-freeze.txt).
# usage: scripts/setup_groot.sh <env dir> <source dir>      (Isaac-GR00T is cloned into <source dir>/Isaac-GR00T)
set -euo pipefail
ENV=${1:?usage: setup_groot.sh <env dir> <source dir>}
SRC=${2:?usage: setup_groot.sh <env dir> <source dir>}
GROOT_COMMIT=3df8b3825d67f755e69141446f4315f281b9b7e6
mkdir -p "$SRC"
# media, demonstration data and wheels for other platforms are stored with git LFS and are not needed
export GIT_LFS_SKIP_SMUDGE=1
[ -d "$SRC/Isaac-GR00T/.git" ] || git clone https://github.com/NVIDIA/Isaac-GR00T.git "$SRC/Isaac-GR00T"
git -C "$SRC/Isaac-GR00T" checkout -q "$GROOT_COMMIT"
# --frozen: install what uv.lock lists, without resolving again
UV_PROJECT_ENVIRONMENT=$(realpath -m "$ENV") uv sync --frozen --python 3.10 --project "$SRC/Isaac-GR00T"
"$ENV/bin/python" - <<'PY'
import flash_attn, torch, transformers
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.policy.gr00t_policy import Gr00tPolicy, Gr00tSimPolicyWrapper
print("GR00T environment ok: torch", torch.__version__, "cuda", torch.cuda.is_available(), "| transformers",
      transformers.__version__, "| flash-attn", flash_attn.__version__, "| tag", EmbodimentTag.LIBERO_PANDA.value)
PY
echo "Isaac-GR00T commit: $(git -C "$SRC/Isaac-GR00T" rev-parse HEAD)"
