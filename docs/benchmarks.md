# VLABench and SimplerEnv

The breaking measure on two more benchmarks (paper Table 1 and Sec. S3.10). The commands are those of LIBERO: `base`, `break`, `break-analyze`. What differs is in the simulator adapters (`nwyt/envs/vlabench.py`, `nwyt/envs/simplerenv.py`), the rules (`nwyt/benchmarks/`) and the policy workers (`nwyt/policies/openpi_vlabench.py`, `nwyt/policies/groot_simplerenv.py`). The fixing measure is not defined on these suites.

| | VLABench | SimplerEnv (WidowX) |
| :-- | :-- | :-- |
| Suite | `vlabench` | `simplerenv` |
| Tasks (`--task`) | the ten tasks of Track 1: `select_fruit`, `select_toy`, `select_mahjong`, `insert_flower`, `select_book`, `select_drink`, `select_chemistry_tube`, `select_poker`, `add_condiment`, `select_painting` | `widowx_carrot_on_plate`, `widowx_spoon_on_towel`, `widowx_put_eggplant_in_basket`, `widowx_stack_cube` |
| Initial states | the 50 stored configurations of a task | seeds; the paper ran seeds 0 to 49 (`--fixed 50`, the default) |
| Policies (`--policy`) | `pi0`, `pi05`: checkpoints of the benchmark's authors | `groot`: GR00T N1.7, Bridge checkpoint |
| Control | 10 Hz, absolute end-effector targets (metres, Euler angles) | 5 Hz, changes of the end-effector target |
| Actions executed per query | 5 | 4 |
| Step limit | 200; `select_poker` and `select_painting` 100, `add_condiment` 300 | 300 |
| Push (size 1.0 = 4 cm) | offset of the commanded position, half of it in the first step, held up to the next query: `H2_<dir>_<size>`. Removed after the second step: `P2_<dir>_<size>` (`--push-variant P`) | added to the first action of the chunk: `P1_<dir>_<size>` |
| Saved state | MuJoCo integration state and the attributes of the task | none: a restore rebuilds the scene from its seed and executes the actions again |
| Drawing | EGL on the GPU (`--render cpu`: Mesa); three cameras at 480 px, no multisampling | Vulkan on the GPU only |

Phases are taken as on LIBERO, with the time constants converted to the control rate (`nwyt/benchmarks/vlabench.py`, `simplerenv.py`). Actions are executed as the policy gives them (no clipping to [-1, 1]).

## Setup

Linux on x86-64, an NVIDIA GPU, `git` and [`uv`](https://docs.astral.sh/uv/). VLABench draws through EGL (`libegl1`); SimplerEnv needs the Vulkan driver file of the NVIDIA driver (`nvidia_icd.json`). The main environment is the one of [setup.md](setup.md) (`scripts/setup_main.sh envs/main`).

### VLABench

```bash
scripts/setup_vlabench.sh envs/vlabench src            # parts sim, pi0, pi05; or name them: ... src sim pi0
envs/vlabench/pi0/bin/huggingface-cli download VLABench/pi0-primitive-10task \
    --revision 1ad73753a74d5cd97e67856664350f3f0baa21dc --exclude "*train_state*" --local-dir checkpoints/pi0-vlabench
envs/vlabench/pi05/bin/huggingface-cli download VLABench/pi05-primitive-10task \
    --revision f658a8bec801aab960fe0ceab370a123b31c1837 --exclude "*train_state*" --local-dir checkpoints/pi05-vlabench
```

| Part | Environment | Pins | Installed from |
| :-- | :-- | :-- | :-- |
| `sim` | `envs/vlabench/sim`: Python 3.10, MuJoCo 3.2.2, dm_control 1.0.22, numpy 1.25.0 | [`envs/sim-vlabench.txt`](../envs/sim-vlabench.txt) | VLABench `cf588fe` and rrt-algorithms `14e4796`, both as editable installs; the benchmark's assets, by its own `scripts/download_assets.py` (two archives from Google Drive, 5.0 and 1.0 GB; 12 GB unpacked) |
| `pi0` | `envs/vlabench/pi0`: Python 3.11, jax 0.5.0 | [`envs/openpi-vlabench-pi0-freeze.txt`](../envs/openpi-vlabench-pi0-freeze.txt) | openpi fork of the VLABench authors, branch `main`, `4483d1d` |
| `pi05` | `envs/vlabench/pi05`: Python 3.11, jax 0.5.3 | [`envs/openpi-vlabench-pi05-freeze.txt`](../envs/openpi-vlabench-pi05-freeze.txt) | the same fork, branch `pi05`, `788ef1f` |

Each part ends with a check: `sim` builds the scene of one configuration, a policy part loads its training config. The pins are the package versions of the paper's runs. At its first start a policy worker downloads the PaliGemma tokenizer (4 MB) into `~/.cache/openpi` (or `OPENPI_DATA_HOME`).

Measured: the `sim` part with the asset download 4 minutes; `sim` and `pi0` 138 s with the assets in place; `pi05` 104 s. `sim` takes 2.0 GB, `pi0` 7.6 GB, the checkouts with the assets 12 GB, the checkpoints 12.0 GB (π0, 3 minutes) and 12.4 GB (π0.5, 2 minutes).

### SimplerEnv

```bash
scripts/setup_simplerenv.sh envs/simplerenv src        # parts sim, groot
envs/simplerenv/groot/bin/huggingface-cli download nvidia/GR00T-N1.7-SimplerEnv-Bridge \
    --revision 31733e3dc9981c13dba8c4e6bf374c982c4ba8c3 --local-dir checkpoints/GR00T-N1.7-SimplerEnv-Bridge \
    --exclude "global_step*" "rng_state_*" "optimizer*" "scheduler*" "trainer_state*" "*.png"
```

| Part | Environment | Pins | Installed from |
| :-- | :-- | :-- | :-- |
| `sim` | `envs/simplerenv/sim`: Python 3.10, SAPIEN 2.2.2, numpy 1.26.4 | [`envs/sim-simplerenv.txt`](../envs/sim-simplerenv.txt) | SimplerEnv, the fork that the GR00T evaluation uses, `8a2d286`, with its submodule ManiSkill2_real2sim `c2a9e87` (the task assets are part of that repository) |
| `groot` | `envs/simplerenv/groot`: Python 3.10, torch 2.7.1 (the build that PyPI serves, CUDA 12.6), flash-attn 2.7.4.post1 | [`envs/groot-simplerenv-freeze.txt`](../envs/groot-simplerenv-freeze.txt) | Isaac-GR00T `3df8b38`, read from the checkout (`repo` below) |

The checkpoint builds on the vision-language backbone `nvidia/Cosmos-Reason2-2B`, a gated model (4.6 GB): accept its terms on Hugging Face and download it to a folder. Name that folder in `backbone` and a writable folder in `overlay`; the worker then loads from a private view of the checkpoint that points at the local backbone. This is the route of the paper's runs and the one tested here.

Measured: both parts 157 s. `sim` takes 0.9 GB, `groot` 7.4 GB, the checkouts 0.6 GB, the checkpoint 6.5 GB (1 minute).

### configs/machine.toml

```toml
[sim.vlabench]
python  = "/path/to/envs/vlabench/sim/bin/python"
adapter = "nwyt.envs.vlabench"
render  = "gpu"         # renderer of `base` when --render is not given; the paper's runs drew on the GPU

[sim.simplerenv]
python  = "/path/to/envs/simplerenv/sim/bin/python"
adapter = "nwyt.envs.simplerenv"
render  = "gpu"         # Vulkan: there is no CPU renderer
egl     = false
cuda    = true          # start the simulator with CUDA_VISIBLE_DEVICES set to the card of --gpu

[policy."pi0@vlabench"]     # --policy pi0 on the suite vlabench
python     = "/path/to/envs/vlabench/pi0/bin/python"
worker     = "nwyt.policies.openpi_vlabench"
config     = "pi0_ft_vlabench_primitive"
checkpoint = "/path/to/checkpoints/pi0-vlabench"
env        = { XLA_FLAGS = "--xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0", XLA_PYTHON_CLIENT_MEM_FRACTION = "0.24" }

[policy."pi05@vlabench"]
python     = "/path/to/envs/vlabench/pi05/bin/python"
worker     = "nwyt.policies.openpi_vlabench"
config     = "pi05_ft_vlabench_primitive"
checkpoint = "/path/to/checkpoints/pi05-vlabench"
env        = { XLA_FLAGS = "--xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0", XLA_PYTHON_CLIENT_MEM_FRACTION = "0.24" }

[policy."groot@simplerenv"]
python     = "/path/to/envs/simplerenv/groot/bin/python"
worker     = "nwyt.policies.groot_simplerenv"
checkpoint = "/path/to/checkpoints/GR00T-N1.7-SimplerEnv-Bridge"
repo       = "/path/to/src/Isaac-GR00T"
backbone   = "/path/to/Cosmos-Reason2-2B"
overlay    = "/path/to/a/writable/folder/groot_simplerenv"
```

A policy whose worker, environment or checkpoint differ on a benchmark has an entry named `<policy>@<suite>` for it: `--policy pi0 --suite vlabench` takes `[policy."pi0@vlabench"]`, and `[policy.pi0]` where there is no such entry. Result files carry the policy id (`pi0`).

`XLA_FLAGS` as above is needed for pi0.5. Without it two processes can compile different GPU kernels: a base run of pi0.5 then gave commanded positions up to 0.1 mm from the recorded ones in the first chunk, and the two episodes left the record within 20 steps. With the flags 40 queries took 36 s, without them 33 s. `XLA_PYTHON_CLIENT_MEM_FRACTION` is the share of the card that JAX reserves (0.24 of 46 GB in the paper's runs); the VLABench simulator workers draw on the same card and need about 1 GB each.

## Running

```bash
P=envs/main/bin/python
$P -m nwyt doctor --run pi0 --suite vlabench

# VLABench: one policy on one task (base runs of the 50 configurations, then the branches)
$P -m nwyt base  --policy pi0 --suite vlabench --task select_fruit --gpu 0 --out runs/base/pi0_vlabench_select_fruit.pkl
$P -m nwyt break --base runs/base/pi0_vlabench_select_fruit.pkl --cell runs/break/vlabench/pi0_select_fruit --gpu 0 \
      --mags 1.0,0.5 --resample --zcheck frac:0.05
$P -m nwyt break --base runs/base/pi0_vlabench_select_fruit.pkl --cell runs/break/vlabench/pi0_select_fruit --gpu 0 \
      --push-variant P --zcheck none --name break_removed   # the 4 cm push removed after the second step

# SimplerEnv
$P -m nwyt base  --policy groot --suite simplerenv --task widowx_carrot_on_plate --gpu 0 \
      --out runs/base/groot_simplerenv_widowx_carrot_on_plate.pkl
$P -m nwyt break --base runs/base/groot_simplerenv_widowx_carrot_on_plate.pkl \
      --cell runs/break/simplerenv/groot_widowx_carrot_on_plate --gpu 0 --resample --zcheck frac:0.05

$P -m nwyt break-analyze rows  runs/break --out runs/break/branches.csv.gz
$P -m nwyt break-analyze table runs/break/branches.csv.gz
```

- `--mags 1.0,0.5` runs the 4 cm and the 2 cm push, `--resample` the branch `S` (new policy noise, no push), `--zcheck frac:0.05` the zero push `Z` on the starts that carry it in the released rows. `--fixed N` and `--inits` restrict a run to the first initial states.
- Both benchmarks start from stored configurations or seeds only: `--fresh` and `--extend` do not apply. `--pushes` (other action dimensions) is refused, because these suites define their push themselves. `--delayed` was not run on these suites.
- `break-analyze rows` writes the columns of the released files, and a column `diverged` if a branch ended because MuJoCo became unstable. `break-analyze table` takes the pushed branches of a suite by its prefix (`H2_` on VLABench, `P1_` on SimplerEnv) and counts free-motion starts as late within 15 and 8 steps of the first closure.

## Cost

Measured on one NVIDIA L40S (46 GB) with 8 simulator workers, drawing on the same card.

| Step | Time | Simulator steps |
| :-- | --: | --: |
| VLABench, π0, `select_fruit`: `base --fixed 6` (with its replay checks) | 2.3 min | |
| the same: `break --inits 0-5 --mags 1.0,0.5 --zcheck all --resample`, 19 starts, 209 branches | 16.7 min | 25,449 |
| VLABench, π0.5, `select_book`: `base --fixed 2` | 2.3 min | |
| the same: `break --inits 0-1 --mags 1.0,0.5 --zcheck all --resample`, 6 starts, 66 branches | 7.3 min | 9,282 |
| SimplerEnv, GR00T N1.7, `widowx_carrot_on_plate`: `base --fixed 6` | 1.7 min | |
| the same: `break --inits 0-5 --zcheck all --resample`, 16 starts, 112 branches | 8.7 min | 18,776 |

GPU memory of the policy process: 11.4 GB for π0 and π0.5 (the share that JAX reserves), 6.9 GB for GR00T N1.7. The eight simulator workers add 8 to 9 GB on the card for VLABench and 3 GB for SimplerEnv. A VLABench simulator worker takes about 5 GB of memory (4.7 to 5.4 GB measured), eight of them 41 GB.

## What to expect

Released results of the paper's runs (Table 1): VLABench, 20 policy-task cells, 2,603 starts: base success 42% (π0 232 of 500, π0.5 192 of 500), loss 18.6 pp during the approach and 6.4 pp at the grasp, approach minus grasp 11.0 pp (p < 0.001). SimplerEnv, 4 cells, 445 starts: base success 62% (123 of 200), 8.1 pp and 4.4 pp, approach minus grasp 3.8 pp (p = 0.43).

Successes of the unpushed base runs, of 50 (`results/breaking/base_success.csv`):

| VLABench task | π0 | π0.5 | | SimplerEnv task | GR00T N1.7 |
| :-- | --: | --: | :-- | :-- | --: |
| `add_condiment` | 40 | 27 | | `widowx_carrot_on_plate` | 34 |
| `insert_flower` | 8 | 9 | | `widowx_put_eggplant_in_basket` | 30 |
| `select_book` | 38 | 19 | | `widowx_spoon_on_towel` | 41 |
| `select_chemistry_tube` | 28 | 29 | | `widowx_stack_cube` | 18 |
| `select_drink` | 29 | 16 | | | |
| `select_fruit` | 16 | 24 | | | |
| `select_mahjong` | 7 | 23 | | | |
| `select_painting` | 17 | 11 | | | |
| `select_poker` | 28 | 23 | | | |
| `select_toy` | 21 | 11 | | | |

**Against the paper's records, on the GPU model of the paper's runs of these two benchmarks (NVIDIA L40S).** The runs repeat the records: every base episode has the recorded actions and policy outputs in every bit, and the recorded privileged state at the precision the run files store (half precision); every branch has the recorded outcome, length, query steps and privileged state.

| Run | Environments | Base episodes identical | Branches identical | Branches with the released outcome |
| :-- | :-- | --: | --: | --: |
| π0, `select_fruit`, configurations 0-5: `N`, `S`, held push 4 cm and 2 cm, removed push | of the paper's runs | 6 of 6 | 267 of 267 | 267 of 267 |
| π0.5, `select_book`, configurations 0-1: `N`, `S`, held push 4 cm and 2 cm | of the paper's runs | 2 of 2 | 60 of 60 | 60 of 60 |
| GR00T N1.7, `widowx_carrot_on_plate`, seeds 0-5: `N`, `S`, push | of the paper's runs | 6 of 6 | 96 of 96 | 96 of 96 |
| π0, `select_fruit`, configurations 0-1: `N`, held push 4 cm | built by `scripts/setup_vlabench.sh`, checkpoint downloaded as above | 2 of 2 | 30 of 30 | 30 of 30 |
| GR00T N1.7, `widowx_carrot_on_plate`, seeds 0-1: `N`, push | built by `scripts/setup_simplerenv.sh`, checkpoint downloaded as above | 2 of 2 | 30 of 30 | 30 of 30 |
| π0, `select_chemistry_tube`, configurations 0-1, approach and grasp: `N`, held push 4 cm | built by `scripts/setup_vlabench.sh` | 2 of 2 | 20 of 20 | 20 of 20 |
| GR00T N1.7, `widowx_put_eggplant_in_basket`, seeds 0-1: `N`, `S`, push | built by `scripts/setup_simplerenv.sh` | 2 of 2 | 24 of 24 | 24 of 24 |

In all of these runs the unpushed branch `N` repeats the base run (61 of 61 starts) and the zero push `Z` repeats `N` (61 of 61). Another GPU model was not tried; on LIBERO a policy's output differs in its last bits between GPU models, and episodes then diverge ([running.md](running.md), "Repeatability").

**The simulator adapters against the paper's records, without the policy.** The recorded actions, executed again through the adapters, give the recorded states at every step: all 1,000 VLABench base episodes (155,786 steps; privileged state and joint targets equal in every bit, 30,920 stored MuJoCo states equal in every value) and 763 branches of 73 starts; all 200 SimplerEnv base episodes (31,054 steps) and 281 branches of 54 starts. The 15 VLABench base episodes that became unstable in the paper's runs do so at the same step. With the linear-algebra kernel `SkylakeX` (the default of this repository; the paper's VLABench and SimplerEnv runs left the choice to OpenBLAS) a subset repeats as well: 24 VLABench base episodes and 156 branches, 8 SimplerEnv base episodes and 25 branches. The runs in the environments built by the setup scripts used this default.

**Statistics.** With the rows of one push size, `break-analyze table` gives the stored statistics of `results/breaking/cells_<suite>.csv` exactly (checked for the 4 cm push, the 2 cm push and the removed push of VLABench and for SimplerEnv: every estimate and standard error). The released `vlabench_branches.csv.gz` holds two sizes; `table` analyses them from one random generator, the stored analysis took each size on its own, so the standard errors of the 4 cm cells differ slightly and the pooled table reads 18.6, 6.5, 10.9 and 15.8 pp (approach, grasp, approach minus grasp, approach minus free motion) against 18.6, 6.4, 11.0 and 15.7 pp in Table 1. `python -m nwyt paper tables` prints Table 1 from the stored statistics.

## Repeatability

- VLABench images are drawn without multisampling. With the default 4x multisampling two renders of one state differ by one gray level in some pixels, and no rollout repeats.
- A restored MuJoCo state is set once more after `mj_forward`, which overwrites the warm-start accelerations.
- Every VLABench episode builds its scene anew, seeded from the task and the configuration. `break` hands the branches of an initial state to the simulator workers that hold its scene.
- VLABench ends an episode at success, often with the object still held, so release starts are rare (13 of 2,603 starts in the paper). `select_painting` presses a button and has no grasp.
- MuJoCo becomes unstable in a small share of the VLABench runs (15 of the paper's 1,000 base runs). Such a run or branch ends there and counts as a failure.
- SimplerEnv has no saved state. Restoring the state before step t rebuilds the scene and executes t actions again, so a branch from a late start costs up to twice its length in simulator steps, and a base-run file holds the executed actions once per step.
- SimplerEnv seeds 0 to 49 select 21 of the 24 object layouts of a task; seeds that share a layout differ in the policy's noise.
- `--render cpu` works for VLABench (Mesa draws the same image for a state every time; checked on one scene), but the paper's runs and every check above drew on the GPU.

## Upstream code, checkpoints and assets

| What | Source | Version | License |
| :-- | :-- | :-- | :-- |
| VLABench | [OpenMOSS/VLABench](https://github.com/OpenMOSS/VLABench) | `cf588fe60c0c7282174fe979f5913170cfe69017` | MIT |
| VLABench assets (object meshes, scenes) | the two Google Drive archives named in the benchmark's `scripts/download_assets.py` | as downloaded by that script | no license file in the archives; the benchmark's `VLABench/assets` page on Hugging Face states MIT; the robot models inside carry their own (Franka Emika Panda: Apache-2.0, xArm7: BSD 3-Clause) |
| rrt-algorithms | [motion-planning/rrt-algorithms](https://github.com/motion-planning/rrt-algorithms) | `14e47963780affe3ff3bb9fc33a4b14e1a733e85` | MIT |
| openpi for VLABench, π0 | [Shiduo-zh/openpi](https://github.com/Shiduo-zh/openpi), branch `main` | `4483d1da6332da44115fe530e4e6fdd89bd57b13` | Apache-2.0 |
| openpi for VLABench, π0.5 | the same repository, branch `pi05` | `788ef1f20e655de5bb40869fb7b7fcdd49732387` | Apache-2.0 |
| π0 checkpoint | Hugging Face `VLABench/pi0-primitive-10task` | `1ad73753a74d5cd97e67856664350f3f0baa21dc` | Apache-2.0 |
| π0.5 checkpoint | Hugging Face `VLABench/pi05-primitive-10task` | `f658a8bec801aab960fe0ceab370a123b31c1837` | Apache-2.0 |
| PaliGemma tokenizer | `gs://big_vision/paligemma_tokenizer.model`, fetched by openpi | | not stated by openpi |
| SimplerEnv | [squarefk/SimplerEnv](https://github.com/squarefk/SimplerEnv) | `8a2d286c926c1371927caa7651a412b4cc331756` | MIT |
| ManiSkill2_real2sim, with the task assets | [youliangtan/ManiSkill2_real2sim](https://github.com/youliangtan/ManiSkill2_real2sim) | `c2a9e87c186300b694da6f2497dd68d2c347a4b7` | Apache-2.0; its README states no separate terms for the assets |
| Isaac-GR00T | [NVIDIA/Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) | `3df8b3825d67f755e69141446f4315f281b9b7e6` | Apache-2.0 |
| GR00T N1.7 Bridge checkpoint | Hugging Face `nvidia/GR00T-N1.7-SimplerEnv-Bridge` | `31733e3dc9981c13dba8c4e6bf374c982c4ba8c3` | NVIDIA Open Model License |
| Backbone of that checkpoint | Hugging Face `nvidia/Cosmos-Reason2-2B` (gated) | not pinned | NVIDIA Open Model License |

The git dependencies of the openpi fork are pinned in the freeze files: lerobot `6674e36` (π0) and `0cf8648` (π0.5), Apache-2.0; draccus `9b69073` (π0), MIT.
