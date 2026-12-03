#!/bin/bash
# SimplerEnv (WidowX): the simulator environment and the GR00T N1.7 policy environment, pinned as in the paper's runs.
# usage: scripts/setup_simplerenv.sh <env dir> <source dir> [sim] [groot]            (default: both parts)
#   sim    <env dir>/sim    Python 3.10, SAPIEN 2.2.2; SimplerEnv (the fork that the GR00T evaluation uses) and its
#                           submodule ManiSkill2_real2sim are cloned into <source dir>/SimplerEnv
#   groot  <env dir>/groot  Python 3.10, torch 2.7.1; Isaac-GR00T is cloned into <source dir>/Isaac-GR00T and read
#                           from there (`repo` in configs/machine.toml)
set -euo pipefail
USAGE="usage: setup_simplerenv.sh <env dir> <source dir> [sim] [groot]"
ENV=${1:?$USAGE}
SRC=${2:?$USAGE}
shift 2
PARTS=${*:-sim groot}
HERE=$(cd "$(dirname "$0")/.." && pwd)
SIMPLERENV_COMMIT=8a2d286c926c1371927caa7651a412b4cc331756   # github.com/squarefk/SimplerEnv
MANISKILL_COMMIT=c2a9e87c186300b694da6f2497dd68d2c347a4b7    # github.com/youliangtan/ManiSkill2_real2sim
GROOT_COMMIT=3df8b3825d67f755e69141446f4315f281b9b7e6        # github.com/NVIDIA/Isaac-GR00T
export GIT_LFS_SKIP_SMUDGE=1   # Isaac-GR00T keeps demonstration data in git-lfs; the policy does not need it
mkdir -p "$ENV" "$SRC"
ENV=$(cd "$ENV" && pwd)
SRC=$(cd "$SRC" && pwd)

checkout() {  # <url> <folder> <commit>
  [ -d "$2/.git" ] || git clone "$1" "$2"
  git -C "$2" checkout -q "$3"
}

setup_sim() {
  [ -x "$ENV/sim/bin/python" ] || uv venv --python 3.10 --seed "$ENV/sim"
  local PY=$ENV/sim/bin/python PINS=$HERE/envs/sim-simplerenv.txt
  # opencv-python-headless first, then the rest: cv2 is then the one of opencv-python (see the pins file)
  uv pip install --python "$PY" --no-deps "$(grep '^opencv-python-headless==' "$PINS")"
  uv pip install --python "$PY" --no-deps -r "$PINS"
  checkout https://github.com/squarefk/SimplerEnv.git "$SRC/SimplerEnv" "$SIMPLERENV_COMMIT"
  git -C "$SRC/SimplerEnv" submodule update --init ManiSkill2_real2sim
  [ "$(git -C "$SRC/SimplerEnv/ManiSkill2_real2sim" rev-parse HEAD)" = "$MANISKILL_COMMIT" ]
  uv pip install --python "$PY" --no-deps -e "$SRC/SimplerEnv/ManiSkill2_real2sim" -e "$SRC/SimplerEnv"
  # imports only: making an environment needs a GPU with Vulkan
  PYTHONPATH="$HERE" "$PY" - <<'PY'
import cv2, gymnasium, numpy, sapien
import mani_skill2_real2sim, simpler_env
from nwyt.benchmarks import simplerenv as rules
from nwyt.envs import simplerenv
missing = [t for t in rules.TASKS if t not in simpler_env.ENVIRONMENTS]
assert not missing, missing
print("SimplerEnv simulator environment ok: sapien", sapien.__version__, "numpy", numpy.__version__, "cv2",
      cv2.__version__, "gymnasium", gymnasium.__version__, "|", len(rules.TASKS), "WidowX tasks")
PY
  echo "SimplerEnv commit: $(git -C "$SRC/SimplerEnv" rev-parse HEAD)"
  echo "ManiSkill2_real2sim commit: $(git -C "$SRC/SimplerEnv/ManiSkill2_real2sim" rev-parse HEAD)"
}

setup_groot() {
  [ -x "$ENV/groot/bin/python" ] || uv venv --python 3.10 --seed "$ENV/groot"
  local PY=$ENV/groot/bin/python
  uv pip install --python "$PY" --no-deps -r "$HERE/envs/groot-simplerenv-freeze.txt"
  checkout https://github.com/NVIDIA/Isaac-GR00T.git "$SRC/Isaac-GR00T" "$GROOT_COMMIT"
  PYTHONPATH="$SRC/Isaac-GR00T:$HERE" "$PY" - <<'PY'
import flash_attn, torch, transformers
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.policy.gr00t_policy import Gr00tPolicy, Gr00tSimPolicyWrapper
from nwyt.policies import groot_simplerenv
print("GR00T environment ok: torch", torch.__version__, "cuda", torch.cuda.is_available(), "| flash_attn",
      flash_attn.__version__, "| transformers", transformers.__version__, "|",
      getattr(EmbodimentTag, groot_simplerenv.GrootSimplerEnv.embodiment))
PY
  echo "Isaac-GR00T commit: $(git -C "$SRC/Isaac-GR00T" rev-parse HEAD)"
}

for part in $PARTS; do
  case $part in
    sim) setup_sim ;;
    groot) setup_groot ;;
    *) echo "$USAGE" >&2; exit 2 ;;
  esac
done
