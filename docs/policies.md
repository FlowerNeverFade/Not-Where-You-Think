# Policies

The six policies of the paper on LIBERO. Each runs in the environment of its authors' code, in a worker process of its own; a worker is a module of `nwyt/policies/` whose docstring lists its options. Nothing of the authors' code or weights is in this repository.

| Policy (`--policy`) | Code | Checkpoint | Licence of the code / of the checkpoint | Actions executed per query | GPU memory of the policy process |
| :-- | :-- | :-- | :-- | --: | --: |
| OpenVLA-OFT (`oft`) | [openvla-oft](https://github.com/moojink/openvla-oft) `e4287e9` | `moojink/openvla-7b-oft-finetuned-libero-{10,spatial,object,goal}` | MIT / MIT | 8 | 21.5 GB |
| π0 (`pi0`) | [openpi](https://github.com/Physical-Intelligence/openpi) `c23745b` | `gs://openpi-assets/checkpoints/pi0_libero` | Apache-2.0 / see below | 5 | 8.7 GB |
| π0.5 (`pi05`) | the same | `gs://openpi-assets/checkpoints/pi05_libero` | Apache-2.0 / see below | 5 | 16.9 GB |
| GR00T N1.7 (`groot`) | [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) `3df8b38` | `nvidia/GR00T-N1.7-LIBERO` (backbone `nvidia/Cosmos-Reason2-2B`, gated) | Apache-2.0 / NVIDIA Open Model License | 8 | 7.3 GB |
| Cosmos Policy (`cosmos`) | [cosmos-policy](https://github.com/NVlabs/cosmos-policy) `18a2acc` | `nvidia/Cosmos-Policy-LIBERO-Predict2-2B` | Apache-2.0 / NVIDIA One-Way Noncommercial License | 16 | 6.4 GB |
| RynnVLA-002 (`rynn`) | [RynnVLA-002](https://github.com/alibaba-damo-academy/RynnVLA-002) `e548ccc` | `Alibaba-DAMO-Academy/RynnVLA-002`, `VLA_model_256/<suite>` | Apache-2.0 as its README states (the repository has no licence file) / Apache-2.0 as the model card states (no licence tag in its metadata) | 10 on LIBERO-Long and LIBERO-Spatial, 5 on LIBERO-Object and LIBERO-Goal | 18.0 GB |

GPU memory is that of the policy process with batches of 8 observations, on an NVIDIA L40S. Check the licence of a checkpoint yourself before you use it: the Cosmos Policy weights are for non-commercial use.

Every worker keeps the two properties that paired branches rest on ([extend.md](extend.md)): the noise of a query comes from the seed of its observation, and a call runs a batch of fixed shape. The ports of the six workers were compared with the workers of the paper's runs on one machine: for each policy the base runs of 10 initial states of LIBERO-Long task 0 were identical in every executed action, saved simulator state and policy output (OpenVLA-OFT: 100 initial states).

The pre- and post-processing of each worker follows the authors' LIBERO evaluation (details in the docstring of each module). Every episode starts with 10 no-op steps, as in those evaluations.

| Policy | Images | State | Gripper command | Noise of a query |
| :-- | :-- | :-- | :-- | :-- |
| OpenVLA-OFT | the rotated 256 px renders through the official JPEG and Lanczos resize and the 224 px center crop | 8-D, normalized with the checkpoint's statistics | binarized and inverted | none (L1 head) |
| π0, π0.5 | the rotated renders, resized with padding to 224 px | 8-D | as the openpi LIBERO client returns it | flow-matching noise drawn per observation from its seed |
| GR00T N1.7 | the rotated 256 px renders | 8-D, split into position, rotation and gripper | mapped from [0, 1] to {-1, +1} and flipped | start noise drawn per observation from its seed on the GPU: the same seed gives other noise on another GPU model |
| Cosmos Policy | wrist and third-person render, flipped as in the official evaluation, JPEG at quality 95, 224 px with a 90% center crop | 9-D (gripper joints, end-effector position and quaternion), scaled with the checkpoint's statistics | continuous, as predicted | start noise of the 5 denoising steps drawn per observation from its seed |
| RynnVLA-002 | the 256 px renders as they are; the prompt holds both views of the previous and of the current step | 8-D of the current step, in 256 bins | continuous, as predicted | none |

A worker computes a batch of fixed shape, so that an observation meets the same GPU kernels whatever else is in the call. For each of the six policies the chunk of an observation was the same alone and at the first, a middle and the last position of calls of 2 to 8 observations, and equal to the chunk stored by the base run (largest difference 0, on an NVIDIA L40S). Between GPU models the last bits of an output differ: see [running.md](running.md#repeatability).

## OpenVLA-OFT

| | |
| :-- | :-- |
| Code | [openvla-oft](https://github.com/moojink/openvla-oft), commit `e4287e9`, MIT |
| Checkpoints | Hugging Face `moojink/openvla-7b-oft-finetuned-libero-10`, `-libero-spatial`, `-libero-object`, `-libero-goal`; MIT; not gated |
| Environment | Python 3.10, torch 2.7.1 (CUDA 12.8), tensorflow 2.15.0; the other 153 packages pinned in [`envs/oft-freeze.txt`](../envs/oft-freeze.txt) |
| Actions | 8 executed per query; a chunk has 8 |
| GPU memory of the policy process | 21,536 MiB (batches of 8 observations) |
| Build | 124 s with nothing cached; environment 9.3 GB |

Setup, checkpoint download and the `configs/machine.toml` entry are in [setup.md](setup.md).

Notes:

- The policy's torch build matters: with torch 2.2.0 the first actions differ by about 0.001 action units from those under torch 2.7.1, and 43 instead of 46 of the 50 official episodes of LIBERO-Long task 0 succeed.
- The loader rewrites configuration files inside the checkpoint folder. If that folder is shared or read-only, add `overlay = "/some/writable/folder/oft_{suite}"` to the entry; the worker then loads from a private view (weights linked, small files copied).
- A LoRA fine-tune of the OpenVLA base model runs through the same worker (`lora_checkpoint`, `base_checkpoint`, `unnorm_key`).
- Check: from a fresh clone, with the environment built by `scripts/setup_oft.sh`, 100 of 100 base episodes were identical to those of the code and the environment of the paper's runs on the same machine.

## The other five policies

One script per code base builds the environment with [`uv`](https://docs.astral.sh/uv/): `scripts/setup_<name>.sh <environment folder> <source folder>` clones the authors' repository at the commit of the paper's runs, installs pinned packages (the authors' lock file where it gives the versions of the paper's runs, else a pin file in `envs/`) and ends with an import check. Requirements as in [setup.md](setup.md); the main and the simulator environment are those of setup.md.

Each section was checked on one NVIDIA L40S (46 GB): environment built from nothing by the script, checkpoint downloaded with the commands shown, then `python -m nwyt base --policy <p> --suite libero_10 --task 0 --fixed 10 --checks 2 --render gpu` compared with the same run in the environment of the paper's runs on the same GPU model.

### π0 and π0.5 (openpi)

One environment serves both policies.

| | |
| :-- | :-- |
| Code | [openpi](https://github.com/Physical-Intelligence/openpi), commit `c23745b`, Apache-2.0 |
| Also from source | [lerobot](https://github.com/huggingface/lerobot), commit `6674e36`, Apache-2.0: openpi imports it when a policy is created |
| Checkpoints | `gs://openpi-assets/checkpoints/pi0_libero` and `gs://openpi-assets/checkpoints/pi05_libero`, a public bucket; the same checkpoint serves the four LIBERO suites. The openpi repository names no separate licence for them; it carries the Gemma Terms of Use (`LICENSE_GEMMA.txt`) next to its Apache-2.0 licence |
| Environment | Python 3.11, jax 0.5.0 with the CUDA 12 plugin, flax 0.10.2, numpy 2.4.6; all 225 packages pinned in [`envs/openpi-freeze.txt`](../envs/openpi-freeze.txt) |
| Actions | 5 executed per query; a chunk has 50 (π0) or 10 (π0.5) |
| GPU memory of the policy process | π0 8,752 MiB, π0.5 16,912 MiB (batches of 8 observations) |
| Build | 165 s with nothing cached; environment 11.2 GB, sources 0.3 GB |

```bash
scripts/setup_openpi.sh envs/openpi src      # clones openpi into src/openpi and lerobot into src/lerobot
```

Checkpoints: 12.0 GB (19 files) and 12.4 GB (16 files), no account needed. Both took 5.6 min.

```bash
envs/openpi/bin/python - <<'PY'
import gcsfs
fs = gcsfs.GCSFileSystem(token="anon")
for name in ("pi0_libero", "pi05_libero"):
    fs.get("openpi-assets/checkpoints/%s/" % name, "checkpoints/%s/" % name, recursive=True)
PY
```

`configs/machine.toml`:

```toml
[policy.pi0]
python     = "/path/to/envs/openpi/bin/python"
worker     = "nwyt.policies.openpi"
config     = "pi0_libero"
checkpoint = "/path/to/checkpoints/pi0_libero"
env        = { XLA_PYTHON_CLIENT_PREALLOCATE = "false", XLA_FLAGS = "--xla_gpu_enable_triton_gemm=false" }

[policy.pi05]
python     = "/path/to/envs/openpi/bin/python"
worker     = "nwyt.policies.openpi"
config     = "pi05_libero"
checkpoint = "/path/to/checkpoints/pi05_libero"
env        = { XLA_PYTHON_CLIENT_PREALLOCATE = "false", XLA_FLAGS = "--xla_gpu_enable_triton_gemm=false" }
```

The two variables are the settings of the paper's runs (JAX allocates GPU memory as it needs it instead of reserving most of the card; XLA's Triton GEMM path is off).

Notes:

- Nothing is gated. On its first start a worker downloads the PaliGemma tokenizer (4.3 MB, `gs://big_vision/paligemma_tokenizer.model`, no account) into `~/.cache/openpi`; add `OPENPI_DATA_HOME = "/some/folder"` to `env` to keep it elsewhere.
- `uv` installs the newest Python 3.11 (3.11.17 in the check; the paper's runs used 3.11.15).
- Check: the executed actions, the saved simulator states and the queries were identical to those of the environment of the paper's runs for 10 of 10 initial states, for π0 and for π0.5; 9 of 10 episodes succeeded in each.

### GR00T N1.7

| | |
| :-- | :-- |
| Code | [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T), commit `3df8b38`, Apache-2.0 |
| Checkpoint | Hugging Face `nvidia/GR00T-N1.7-LIBERO`, revision `6585403`, one folder per suite (`libero_10`, `libero_spatial`, `libero_object`, `libero_goal`); NVIDIA Open Model License; not gated |
| Backbone of the checkpoint | Hugging Face `nvidia/Cosmos-Reason2-2B`; NVIDIA Open Model License; **gated** |
| Environment | Python 3.10, torch 2.7.1 (CUDA 12.8), transformers 4.57.3, flash-attn 2.7.4.post1, numpy 1.26.4; installed from the `uv.lock` of the repository, which gives the versions of the paper's runs ([`envs/groot-freeze.txt`](../envs/groot-freeze.txt) lists them) |
| Actions | 8 executed per query; a chunk has 16 |
| GPU memory of the policy process | 7,306 MiB (batches of 8 observations) |
| Build | 520 s with nothing cached; environment 15.8 GB, source 0.1 GB |

```bash
scripts/setup_groot.sh envs/groot src        # clones Isaac-GR00T into src/Isaac-GR00T
```

Checkpoint: 6.9 GB (7 files) per suite; 80 s. The folder of a suite on the hub also holds 29 GB of training state, which the patterns leave out. For another suite replace `libero_10` in the two `--include` patterns.

```bash
envs/groot/bin/huggingface-cli download nvidia/GR00T-N1.7-LIBERO \
    --revision 658540327860f93dd2cb9c1ed3e3b10fb792a0eb --local-dir checkpoints/GR00T-N1.7-LIBERO \
    --include "libero_10/*.json" "libero_10/*.safetensors" \
    --exclude "*/experiment_cfg/*" "*/trainer_state.json" "*/wandb_config.json"
```

The gated backbone: the loader builds the backbone and its processor from `nvidia/Cosmos-Reason2-2B` (the name is in the checkpoint's `config.json`) before it loads the checkpoint, so that repository must be readable. Open the model page on Hugging Face with an account, accept the terms, and log in on the machine (`envs/groot/bin/huggingface-cli login`). Then either leave the entry below as it is (the worker fetches the backbone into the Hugging Face cache on its first start), or download it once and name the folder:

```bash
envs/groot/bin/huggingface-cli download nvidia/Cosmos-Reason2-2B \
    --revision 9ce19a195e423419c349abfc86fd07178b230561 --local-dir checkpoints/Cosmos-Reason2-2B     # 4.9 GB
```

`configs/machine.toml`:

```toml
[policy.groot]
python     = "/path/to/envs/groot/bin/python"
worker     = "nwyt.policies.groot"
checkpoint = "/path/to/checkpoints/GR00T-N1.7-LIBERO/{suite}"
# with a local copy of the backbone (also for machines without access to the hub):
# backbone = "/path/to/checkpoints/Cosmos-Reason2-2B"
# overlay  = "/path/to/cache/groot_{suite}"     # writable; the worker builds a view of the checkpoint there
```

Notes:

- The repository stores media, demonstration data and wheels for other platforms with git LFS; the script clones with `GIT_LFS_SKIP_SMUDGE=1` and they stay pointers (source folder 91 MB).
- `uv` installs the newest Python 3.10 (3.10.22 in the check; the paper's runs used 3.10.12). The environment of the paper's runs also had `websockets`, which is not in the lock file; the worker does not need it.
- Check: with `backbone` and `overlay`, 10 of 10 initial states identical to the environment of the paper's runs (executed actions, saved simulator states, queries); 8 of 10 episodes succeeded in both. The backbone was the copy of the paper's runs: its nine configuration and tokenizer files equal revision `9ce19a1` on the hub, and its weight file has the size listed there (4,877,470,304 B; without an account the hub does not show the hash of that file). The download of the backbone and the entry without `backbone` were not run.

### Cosmos Policy

| | |
| :-- | :-- |
| Code | [cosmos-policy](https://github.com/NVlabs/cosmos-policy), commit `18a2acc`, Apache-2.0 |
| Checkpoint | Hugging Face `nvidia/Cosmos-Policy-LIBERO-Predict2-2B`, revision `cb689ec`; NVIDIA One-Way Noncommercial License (NSCLv1); not gated; the same checkpoint serves the four LIBERO suites |
| Video tokenizer | the code asks the hub for `tokenizer/tokenizer.pth` of `nvidia/Cosmos-Predict2-2B-Video2World`, a **gated** repository. The same file is `Wan2.1_VAE.pth` of `Wan-AI/Wan2.1-T2V-1.3B` (Apache-2.0, not gated) |
| Environment | Python 3.10, torch 2.7.0 (CUDA 12.8), transformers 4.57.1, numpy 2.2.6, flash-attn 2.7.3; the authors' LIBERO setup, installed from the `uv.lock` of the repository ([`envs/cosmos-freeze.txt`](../envs/cosmos-freeze.txt) lists the result) |
| Actions | 16 executed per query; a chunk has 16 |
| GPU memory of the policy process | 6,392 MiB (batches of 8 observations) |
| Build | 139 s with nothing cached; environment 13.6 GB, source 21 MB |

The machine needs `cmake`, `make` and a C and C++ compiler: one dependency (egl-probe) is built from source, and the policy compiles a small helper with the C compiler at its first start.

```bash
scripts/setup_cosmos.sh envs/cosmos src      # clones cosmos-policy into src/cosmos-policy
```

Checkpoint (3.95 GB, 35 s) and the tokenizer file (508 MB, 7 s), no account needed:

```bash
envs/cosmos/bin/huggingface-cli download nvidia/Cosmos-Policy-LIBERO-Predict2-2B \
    --revision cb689ec0e3347c13667d70a78a3447388f5c3bb8 --local-dir checkpoints/Cosmos-Policy-LIBERO-Predict2-2B
envs/cosmos/bin/huggingface-cli download Wan-AI/Wan2.1-T2V-1.3B Wan2.1_VAE.pth \
    --revision 37ec512624d61f7aa208f7ea8140a131f93afc9a --local-dir checkpoints/Wan2.1-VAE
```

The gated tokenizer: building the model, cosmos-policy resolves three files of other repositories through the hub client: the video tokenizer, which it loads, and two checkpoints that LIBERO inference never loads. The commands below build a hub cache folder that answers all three without the network and without an account: the tokenizer is a link to the file downloaded above, the other two are placeholders. The worker reads the folder with `hf_cache` and then works offline.

```bash
HUB=checkpoints/cosmos_hf_cache/hub
VAE=$(realpath checkpoints/Wan2.1-VAE/Wan2.1_VAE.pth)
mk() { d=$HUB/models--${1//\//--}; mkdir -p "$d/refs" "$d/snapshots/$2"; printf "%s" "$2" > "$d/refs/main"; echo "$d/snapshots/$2"; }
S=$(mk nvidia/Cosmos-Predict2-2B-Video2World f50c09f5d8ab133a90cac3f4886a6471e9ba3f18)
mkdir -p "$S/tokenizer" && ln -sfn "$VAE" "$S/tokenizer/tokenizer.pth"
echo "placeholder, never loaded for LIBERO inference" > "$S/model-480p-16fps.pt"
S=$(mk nvidia/Cosmos-Policy-ALOHA-Predict2-2B 68e3f927e98e464a954cc157fd0b37e65e185b45)
echo "placeholder, never loaded for LIBERO inference" > "$S/Cosmos-Policy-ALOHA-Predict2-2B.pt"
```

`configs/machine.toml`:

```toml
[policy.cosmos]
python     = "/path/to/envs/cosmos/bin/python"
worker     = "nwyt.policies.cosmos"
checkpoint = "/path/to/checkpoints/Cosmos-Policy-LIBERO-Predict2-2B"
hf_cache   = "/path/to/checkpoints/cosmos_hf_cache/hub"
```

Notes:

- With an account that has access to `nvidia/Cosmos-Predict2-2B-Video2World`, the cache folder is not needed: log in and leave out `hf_cache`; the hub client then downloads the three files in full. This path was not run.
- CMake 4 refuses the project file of egl-probe ("Compatibility with CMake < 3.5 has been removed"); the script sets `CMAKE_POLICY_VERSION_MINIMUM=3.5`, with which it builds (checked with CMake 4.4.5 and 3.28.3).
- At its first start the worker compiles a helper of triton (`cuda_utils.so`) with the C compiler, against the C headers of Python. The script therefore asks `uv` for a Python of its own, which has them, and its final check looks for `Python.h`.
- Keep the checkpoint folder writable: the code creates `libero_t5_embeddings.pkl.lock` in it.
- The helper and the GPU kernels that torch compiles are kept in the cache folders of triton and torch in the home folder; `env = { TRITON_CACHE_DIR = "/some/folder/triton", XDG_CACHE_HOME = "/some/folder" }` in the entry moves them (the check ran with both set).
- Check: 10 of 10 initial states identical to the environment of the paper's runs (executed actions, saved simulator states, queries); 9 of 10 episodes succeeded in both. The downloaded checkpoint files and `Wan2.1_VAE.pth` have the sha256 of the files of the paper's runs. Package lists of the two environments: 236 of the 238 shared packages have the same version, among them torch, transformers, numpy and every CUDA package; mujoco and robosuite differ, and 8 and 24 packages exist in only one of the two (the reference environment had been installed without the LIBERO group of the lock file). The policy worker imports none of mujoco, robosuite and libero.

### RynnVLA-002

| | |
| :-- | :-- |
| Code | [RynnVLA-002](https://github.com/alibaba-damo-academy/RynnVLA-002), commit `e548ccc`; its README states Apache-2.0, the repository holds no licence file |
| Checkpoint | Hugging Face `Alibaba-DAMO-Academy/RynnVLA-002`, folder `VLA_model_256/<suite>`, revision `be44787`; not gated; the model page repeats the README ("all assets and code are under the Apache 2.0 license") |
| Image tokenizer | Hugging Face `Alibaba-DAMO-Academy/WorldVLA`, folder `chameleon/tokenizer`, revision `5952d61`; Apache-2.0; not gated |
| Text tokenizer | Hugging Face `Alpha-VLLM/Lumina-mGPT-7B-768`, revision `9624463`, five JSON files (no weights); the model page states no licence; not gated |
| Environment | Python 3.10, torch 2.2.0 (the build on PyPI, CUDA 12.1), transformers 4.43.0, numpy 1.24.4; all 269 packages pinned in [`envs/rynn-freeze.txt`](../envs/rynn-freeze.txt); no flash-attn (the model then uses the `sdpa` attention of torch, as in the paper's runs) |
| Actions | a whole chunk is executed per query: 10 actions on `libero_10` and `libero_spatial`, 5 on `libero_object` and `libero_goal` |
| GPU memory of the policy process | 17,978 MiB (batches of 8 prompts) |
| Build | 351 s with nothing cached; environment 8.2 GB, source 0.1 GB |

```bash
scripts/setup_rynn.sh envs/rynn src          # clones RynnVLA-002 into src/RynnVLA-002
```

Checkpoint: 14.1 GB (7 files) per suite; 274 s. For another suite replace `libero_10` in the `--include` pattern. The image tokenizer (287 MB) has to sit inside the clone, where the code opens it through a relative path; the second command puts it there. The text tokenizer is 10 MB. No account needed.

```bash
envs/rynn/bin/huggingface-cli download Alibaba-DAMO-Academy/RynnVLA-002 \
    --revision be44787bfdf010799129dbd3752637f5c52ca957 --include "VLA_model_256/libero_10/*" \
    --local-dir checkpoints/RynnVLA-002
envs/rynn/bin/huggingface-cli download Alibaba-DAMO-Academy/WorldVLA \
    --revision 5952d61278d52608b2f141ef5b155d42e237165b --include "chameleon/tokenizer/*" \
    --local-dir src/RynnVLA-002/rynnvla-002/ckpts
envs/rynn/bin/huggingface-cli download Alpha-VLLM/Lumina-mGPT-7B-768 \
    config.json generation_config.json special_tokens_map.json tokenizer.json tokenizer_config.json \
    --revision 9624463a82ea5ce814af9b561dcd08a31082c3af --local-dir checkpoints/Lumina-mGPT-7B-768
```

`configs/machine.toml`:

```toml
[policy.rynn]
python     = "/path/to/envs/rynn/bin/python"
worker     = "nwyt.policies.rynn"
repo       = "/path/to/src/RynnVLA-002"
checkpoint = "/path/to/checkpoints/RynnVLA-002/VLA_model_256/{suite}"
tokenizer  = "/path/to/checkpoints/Lumina-mGPT-7B-768"
```

Notes:

- Nothing is gated.
- The `requirements.txt` of the repository cannot be installed as it is: it pins `nvidia-cublas-cu12==12.4.5.8`, and torch 2.2.0 requires 12.1.3.1. The script installs the pin file instead, without resolving. Against `requirements.txt` the pin file has torch's version of that package, lacks `evdev` and `wavedrom`, and adds the twelve packages that the file leaves to the installer (`certifi`, `packaging`, `setuptools`, ...).
- LIBERO is not installed in this environment: the simulator runs in its own.
- `uv` warns that `patsy==0.5.5` is withdrawn from PyPI; it installs.
- Check: 10 of 10 initial states identical to the environment of the paper's runs (executed actions, saved simulator states, queries); 10 of 10 episodes succeeded in both. The downloaded checkpoint (7 files), image tokenizer (4 files) and text tokenizer (5 files) have the sha256 of the files of the paper's runs, and the 269 packages have the same versions.
