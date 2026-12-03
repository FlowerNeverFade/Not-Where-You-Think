#!/bin/bash
# Policy environments of the RoboCasa suites, each built from the lock file of its repository at a pinned commit.
# usage: scripts/setup_robocasa_policies.sh <source dir> <name> [<name> ...]
#   openpi        pi0 and pi0.5 on robocasa365: the benchmark authors' fork of openpi  -> <source dir>/openpi-robocasa
#   groot16-365   GR00T N1.6 on robocasa365: the benchmark authors' fork of the code -> <source dir>/grootn16-robocasa
#   groot16       GR00T N1.6 on robocasa: Isaac-GR00T, tag n1.6.1-release             -> <source dir>/Isaac-GR00T-n1.6
# Each environment is <checkout>/.venv.  Cosmos Policy on robocasa runs in the environment that
# scripts/setup_robocasa.sh builds.
set -euo pipefail
SRC=$(realpath -m "${1:?usage: setup_robocasa_policies.sh <source dir> <name> [<name> ...]}")
shift
[ $# -gt 0 ] || { echo "name at least one of: openpi groot16-365 groot16"; exit 1; }
HERE=$(cd "$(dirname "$0")/.." && pwd)
export GIT_LFS_SKIP_SMUDGE=1   # the checkouts hold demonstration data in git-lfs that inference does not need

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

for name in "$@"; do
  case $name in
    openpi)
      D=$SRC/openpi-robocasa
      clone https://github.com/robocasa-benchmark/openpi.git "$D" 5a6beda9ff99da30b4e1b59320f6a32971d7c397
      (cd "$D" && uv sync --frozen && uv pip install -e packages/openpi-client)
      PYTHONPATH="$HERE" "$D/.venv/bin/python" -c "
import jax, openpi_client, nwyt.policies.openpi_robocasa as w
w.install_robocasa_stand_ins()
from openpi.training import config
print('openpi environment ok: jax', jax.__version__, '| configs', [config.get_config(n).name for n in (
    'pi0_robocasa_pretrain_human300', 'pi05_pretrain_human300')])" ;;
    groot16-365)
      D=$SRC/grootn16-robocasa
      clone https://github.com/Abhiram824/grootn16.git "$D" a21fc9af9a93a0b87bee534083b82d8f0b47d733
      (cd "$D" && uv sync --frozen --python 3.10)
      PYTHONPATH="$HERE" "$D/.venv/bin/python" -c "
import torch, flash_attn, gr00t, nwyt.policies.groot16_robocasa
print('GR00T N1.6 (robocasa365) environment ok: torch', torch.__version__, 'flash_attn', flash_attn.__version__)" ;;
    groot16)
      D=$SRC/Isaac-GR00T-n1.6
      clone https://github.com/NVIDIA/Isaac-GR00T.git "$D" 5dc80c4afd726b34faad1d8f7e007a13b34e4c88
      (cd "$D" && uv sync --frozen --python 3.10 && uv pip install -e .)
      PYTHONPATH="$HERE" "$D/.venv/bin/python" -c "
import torch, flash_attn, gr00t, nwyt.policies.groot16_robocasa
print('GR00T N1.6 (robocasa) environment ok: torch', torch.__version__, 'flash_attn', flash_attn.__version__)" ;;
    *) echo "unknown environment $name (openpi, groot16-365, groot16)"; exit 1 ;;
  esac
  echo "$name: $D at $(git -C "$D" rev-parse HEAD)"
done
