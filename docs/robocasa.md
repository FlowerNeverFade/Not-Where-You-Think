# RoboCasa and RoboCasa365

The breaking measure runs on two suites of kitchen tasks. The commands are those of LIBERO; a task is given by name.

| Suite | Simulator | Tasks | Policies |
| :-- | :-- | :-- | :-- |
| `robocasa` | the RoboCasa version of the Cosmos Policy evaluation, robosuite 1.5.1, MuJoCo 3.2.6 | `PnPCounterToCab`, `PnPCabToCounter`, `PnPCounterToSink`, `PnPSinkToCounter`, `CoffeeServeMug`, `OpenDrawer`, `OpenSingleDoor`, `TurnOnStove`, `TurnOnMicrowave`, `TurnOnSinkFaucet` | `cosmos` (Cosmos Policy), `groot16` (GR00T N1.6, the released base model) |
| `robocasa365` | RoboCasa 1.0.1, robosuite, MuJoCo 3.3.1 | `PickPlaceCounterToCabinet`, `PickPlaceCounterToStove`, `PickPlaceDrawerToCounter`, `PickPlaceSinkToCounter`, `OpenCabinet`, `OpenDrawer`, `OpenStandMixerHead`, `CloseFridge` | `pi0`, `pi05`, `groot16` (multi-task checkpoints of the benchmark's authors) |

One adapter, `nwyt/envs/robocasa.py`, serves both suites. `nwyt/benchmarks/robocasa.py` holds the tasks, the phase rules and the push. The fixing measure is not ported to these suites, and the adapter gives the 50 initial states of a task only: `base --fresh` stops with a message.

## How the two suites differ

| | `robocasa` | `robocasa365` |
| :-- | :-- | :-- |
| Initial state k (0-49) | simulator built with seed `195 * k * 256` in test kitchen k // 10 of five, held-out object instances, generators seeded with 195 before the build and before the reset; then ten no-op steps | first reset of a simulator built with seed k on the pretraining split |
| Step limit | 500 (600 `CoffeeServeMug`, 700 `PnPCounterToSink`) | the benchmark's limit of the task (450 to 1,050) |
| Actions | `cosmos`: 7 values, the mobile base is held still; `groot16`: 12 values | 12 values: arm 6, gripper, base 3, torso, base mode |
| Pictures | `cosmos`: 224 px, passed once through JPEG at quality 95; `groot16`: drawn at 512 px, resized to 256 px | 256 px renders |
| Fixtures in a snapshot | on / off flags | every attribute of every fixture that differs from its value after the reset |
| Python of the simulator | 3.10 (the Cosmos Policy environment) | 3.11 |

Both suites use the same phase rules, which differ from those of LIBERO:

- Distances are surface distances from the finger pads to the target: the task object, or the handle, knob, button or door of the target fixture.
- A free-motion step also has no contact between the gripper and the target or its fixture.
- Where no closure occurs near the target (tasks that push or press, and runs that move a handle with open fingers), the first contact of the gripper with the target takes the place of the grasp onset.
- A release counts when the task's success condition without its "gripper has moved away" clause, false at the grasp, holds 15 steps later. Only pick-and-place tasks have a release start.

A push of size 1.0 adds 1.0 to the commanded x or y of the arm for four steps, 5 cm per step.

## Setup

Requirements as in [setup.md](setup.md): Linux, an NVIDIA GPU, `git`, `uv`, EGL. The main environment is the one of LIBERO (`scripts/setup_main.sh`). `envs/cosmos-robocasa` is another environment than the Cosmos Policy environment for LIBERO of [policies.md](policies.md): the same lock file with the RoboCasa packages in place of the LIBERO ones. Both use the checkout `src/cosmos-policy`.

```bash
scripts/setup_robocasa.sh     envs/cosmos-robocasa  src   # suite robocasa: simulator and Cosmos Policy in one environment
scripts/setup_robocasa365.sh  envs/sim365  src   # suite robocasa365: simulator
scripts/setup_robocasa_policies.sh src openpi groot16-365 groot16   # the other policy environments (any subset)
```

| Script | Builds | Download | Disk | Time measured |
| :-- | :-- | --: | --: | --: |
| `setup_robocasa.sh` | `envs/cosmos-robocasa` (Python 3.10, torch 2.7.0 with CUDA 12.8, robosuite 1.5.1, MuJoCo 3.2.6), kitchen assets | assets 3.1 GB | 13 GB + 7.6 GB | 3 min |
| `setup_robocasa365.sh` | `envs/sim365` (Python 3.11, MuJoCo 3.3.1, numpy 2.2.5), kitchen assets | assets 11 GB | 6.7 GB + 23 GB | 10 min |
| `setup_robocasa_policies.sh` | `src/openpi-robocasa/.venv` (Python 3.11, jax 0.5.3), `src/grootn16-robocasa/.venv` and `src/Isaac-GR00T-n1.6/.venv` (Python 3.10, torch 2.7.1 with CUDA 12.8) | | 7.8 + 13 + 13 GB | 8 min |

The times are from one machine with a fast connection. `SKIP_ASSETS=1` skips the asset download.

| Checkout in `src/` | Repository | Commit | License |
| :-- | :-- | :-- | :-- |
| `cosmos-policy` | github.com/NVlabs/cosmos-policy | `18a2accadf4e7a3531e56754102af5a24d2316da` | Apache-2.0 |
| `robocasa-cosmos-policy` | github.com/moojink/robocasa-cosmos-policy | `edd9a328b3ec98050f42d194c1419307a79c4d87` | MIT; no license stated for its assets |
| `robosuite` | github.com/ARISE-Initiative/robosuite | `5ce6643f3092639d08f7b0f90ed1c6a84f50552c` | MIT |
| `robocasa` | github.com/robocasa/robocasa (1.0.1) | `3443cdf3dd20f9ae8ed41adba442059b506891d0` | MIT; assets and datasets CC BY 4.0 |
| `openpi-robocasa` | github.com/robocasa-benchmark/openpi | `5a6beda9ff99da30b4e1b59320f6a32971d7c397` | Apache-2.0; Gemma Terms of Use for the language model |
| `grootn16-robocasa` | github.com/Abhiram824/grootn16 | `a21fc9af9a93a0b87bee534083b82d8f0b47d733` | NVIDIA License (non-commercial use) |
| `Isaac-GR00T-n1.6` | github.com/NVIDIA/Isaac-GR00T, tag `n1.6.1-release` | `5dc80c4afd726b34faad1d8f7e007a13b34e4c88` | NVIDIA License (non-commercial use) |

Versions: the Cosmos Policy environment follows the `uv.lock` of cosmos-policy, plus [`envs/robocasa.txt`](../envs/robocasa.txt). The RoboCasa365 simulator is constrained to [`envs/sim-robocasa365.txt`](../envs/sim-robocasa365.txt), the package versions of the paper's runs. Each of the other policy environments follows the `uv.lock` of its checkout. Checked on one machine: the environment that `setup_robocasa365.sh` builds has the versions of the install log of the paper's runs in all 134 packages.

`setup_robocasa365.sh` changes one line of RoboCasa 1.0.1 (`models/fixtures/counter.py`). The counter removes duplicate regions through a set of objects, whose order follows memory addresses; the changed line keeps the order of first appearance, so that every process builds the same kitchen from a seed. The kitchen assets come from the storage of the RoboCasa authors, through each checkout's own downloader.

### Checkpoints

None of them is gated.

| Policy, suite | Hugging Face repository, revision | Files | Size | License |
| :-- | :-- | :-- | --: | :-- |
| `cosmos`, `robocasa` | `nvidia/Cosmos-Policy-RoboCasa-Predict2-2B`, `4b2a04c80d97202f86127ebec80461e8016ec1dc` | all | 4.4 GB | NVIDIA One-Way Noncommercial License |
| video tokenizer of Cosmos Policy | `Wan-AI/Wan2.1-T2V-1.3B`, `37ec512624d61f7aa208f7ea8140a131f93afc9a` | `Wan2.1_VAE.pth` | 0.5 GB | Apache-2.0 |
| `groot16`, `robocasa` | `nvidia/GR00T-N1.6-3B`, `d0814e7ecb19202e7c8468b46098b0b7ef3a6d61` | all | 6.6 GB | NVIDIA License (non-commercial use) |
| `pi0`, `robocasa365` | `robocasa/robocasa365_checkpoints`, `c484448aba1a9b60a04c9b0ca117241518ea69f3` | `pi0/pi0_robocasa_pretrain_human300/multitask_learning/75000/`: `params`, `assets`, `_CHECKPOINT_METADATA` | 12.0 GB | Apache-2.0 |
| `pi05`, `robocasa365` | same repository and revision | `pi05_pretrain_human300/multitask_learning/75000/`: the same three | 12.4 GB | Apache-2.0 |
| `groot16`, `robocasa365` | `Abhi03/grootn16_robocasa365_multitask_learning`, `a18827d53a713bff27a78925f021bc57e0f55512` | `checkpoint-120000/`: `*.json`, `*.safetensors`, `experiment_cfg/` | 9.8 GB | none stated; fine-tuned from GR00T N1.6 |

```bash
HF=envs/cosmos-robocasa/bin/hf
$HF download nvidia/Cosmos-Policy-RoboCasa-Predict2-2B --revision 4b2a04c80d97202f86127ebec80461e8016ec1dc \
    --local-dir checkpoints/Cosmos-Policy-RoboCasa-Predict2-2B
$HF download Wan-AI/Wan2.1-T2V-1.3B Wan2.1_VAE.pth --revision 37ec512624d61f7aa208f7ea8140a131f93afc9a \
    --local-dir checkpoints/Wan2.1-VAE
$HF download nvidia/GR00T-N1.6-3B --revision d0814e7ecb19202e7c8468b46098b0b7ef3a6d61 \
    --local-dir checkpoints/GR00T-N1.6-3B
P0=pi0/pi0_robocasa_pretrain_human300/multitask_learning/75000
P5=pi05_pretrain_human300/multitask_learning/75000
$HF download robocasa/robocasa365_checkpoints --revision c484448aba1a9b60a04c9b0ca117241518ea69f3 \
    --include "$P0/params/*" "$P0/assets/*" "$P0/_CHECKPOINT_METADATA" \
              "$P5/params/*" "$P5/assets/*" "$P5/_CHECKPOINT_METADATA" \
    --local-dir checkpoints/robocasa365_checkpoints
$HF download Abhi03/grootn16_robocasa365_multitask_learning --revision a18827d53a713bff27a78925f021bc57e0f55512 \
    --include "checkpoint-120000/*.json" "checkpoint-120000/*.safetensors" "checkpoint-120000/experiment_cfg/*" \
    --local-dir checkpoints/grootn16_robocasa365
```

sha256 of `Cosmos-Policy-RoboCasa-Predict2-2B.pt`: `ed4b991612b0d75e5e633fb2ca821e54c66a3b89973eb361e6ca50ba4984506f`; of `robocasa_t5_embeddings.pkl`: `d7f067f0c2c8480e6a400fc1ad3cef87c6c8d42f252169dc537fb6d03f5a68fc`; of `Wan2.1_VAE.pth`: `38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981`.

Cosmos Policy resolves three more files through the Hugging Face hub when it builds the model: its video tokenizer, which lies in the gated repository `nvidia/Cosmos-Predict2-2B-Video2World`, and two checkpoints that inference never loads. The tokenizer is the Wan2.1 VAE (507,609,880 bytes in both repositories), so an offline cache with the public file and two placeholders is enough. Pass its `hub` folder as `hf_cache`:

```bash
HUB=checkpoints/cosmos_hf_cache/hub
VAE=$(realpath checkpoints/Wan2.1-VAE/Wan2.1_VAE.pth)
mk() { d=$HUB/models--${1//\//--}; mkdir -p $d/refs $d/snapshots/$2; printf "%s" "$2" > $d/refs/main; echo $d/snapshots/$2; }
S=$(mk nvidia/Cosmos-Predict2-2B-Video2World f50c09f5d8ab133a90cac3f4886a6471e9ba3f18)
mkdir -p $S/tokenizer && ln -sfn $VAE $S/tokenizer/tokenizer.pth
echo "placeholder, never loaded for inference" > $S/model-480p-16fps.pt
S=$(mk nvidia/Cosmos-Policy-ALOHA-Predict2-2B 68e3f927e98e464a954cc157fd0b37e65e185b45)
echo "placeholder, never loaded for inference" > $S/Cosmos-Policy-ALOHA-Predict2-2B.pt
```

The Cosmos Policy worker reads the T5 embedding of an instruction from `robocasa_t5_embeddings.pkl`. The file holds the instructions of all 500 initial states of the ten tasks (138 different ones). openpi fetches the tokenizer of its language model into `$OPENPI_DATA_HOME` on first use.

## configs/machine.toml

The entries of the two suites are in [`configs/machine.example.toml`](../configs/machine.example.toml), commented out: `[sim.robocasa]`, `[sim.robocasa365]` and one `[policy."<policy>@<suite>"]` entry per policy and suite. A policy whose environment or checkpoint on one suite differs from its others has an entry named `<policy>@<suite>`; it is used before `[policy.<policy>]`.

The three workers of these suites: `nwyt.policies.cosmos_robocasa` and `nwyt.policies.openpi_robocasa` reuse the LIBERO workers (`cosmos.py`, `openpi.py`) and change the observation, the action layout and, for Cosmos Policy, the layout of the latent sequence. `nwyt.policies.groot16_robocasa` is one module for both GR00T N1.6 checkpoints, chosen by the suite; the LIBERO worker `groot.py` is for GR00T N1.7. The XLA settings of the two openpi entries are those of the paper's runs.

## Commands

```bash
P=envs/main/bin/python
$P -m nwyt doctor --suite robocasa365
$P -m nwyt base  --policy pi0 --suite robocasa365 --task OpenDrawer --render gpu --gpu 0 \
      --out runs/base/pi0_robocasa365_OpenDrawer.pkl
$P -m nwyt break --base runs/base/pi0_robocasa365_OpenDrawer.pkl --cell runs/break/robocasa365/pi0_OpenDrawer \
      --mags 0.5,1.0 --resample --gpu 0
$P -m nwyt break-analyze rows  runs/break --out runs/break/branches.csv.gz
$P -m nwyt break-analyze table runs/break/branches.csv.gz
```

`--mags 0.5,1.0 --resample` gives the branches of the paper: the unpushed branch, the same under new policy noise, and four pushed directions at two sizes. The paper's runs drew on the GPU (`--render gpu`, or `render = "gpu"` in the simulator's entry). `--render cpu` draws with Mesa's software rasterizer and gives other pictures.

The rows have the columns of the released `robocasa_branches.csv.gz` and `robocasa365_branches.csv.gz`, with `r` and `length` filled, and can be analysed together with them. On the released rows:

- `break-analyze table robocasa_branches.csv.gz` gives the estimates and standard errors of `results/breaking/cells_robocasa.csv` (620 of 620 values identical), and with `--groups "cosmos;groot16"` the GR00T N1.6 cells of `cells_robocasa_per_policy.csv`. The Cosmos Policy cells of that file were analysed with the push sizes in the order 1.0, 0.5, which the command line does not offer: their estimates are identical, and 32 of their 310 standard errors. `python -m nwyt paper recompute` replays the stored order of every file and gives all estimates and standard errors.
- `break-analyze table robocasa365_branches.csv.gz` gives the estimates of `cells_robocasa365.csv` (744 of 744 identical). The standard errors are identical only if the cells are resampled policy by policy in the order pi0, pi0.5, GR00T N1.6, which the command line does not offer: `nwyt.breaking.analyze.analyze(rows, groups=[["pi0", "pi05", "groot16"]], keep_order=True)`. In the order of the command line 25 of 744 are identical; the largest difference is 0.0075.

## Repeatability

- Every environment worker runs with `PYTHONHASHSEED=0` (the adapter restarts the worker with it if it is not set) and one named linear-algebra kernel, as on LIBERO.
- An initial state depends on the seed and on that kernel. With the default kernel (SkylakeX, needs AVX-512) the simulator rebuilds the initial states of the paper's runs. With the Haswell kernel or the one for CPUs without AVX, 0 of 24 tested initial states came out the same; on `robocasa365` even the kitchen differed in most of them. On a CPU without AVX-512 the measure runs, on other initial states.
- Drawing on a GPU repeats a state only to one or two gray levels in a few pixels. With the option `frames`, a base run stores the pictures of every state it draws, and a branch reads the stored pictures as long as it is in a state of the base run. The unpushed branch then repeats the base run exactly; a pushed branch draws its own pictures once the push has moved it. The paper's runs used this. The pictures are kept per renderer and picture format, so one folder serves all runs. It grows by one file per policy query of a base run: about 0.2 MB with three lossless 256 px pictures (`robocasa365`, and `groot16` on `robocasa`) and 0.05 MB with the three JPEG pictures of `cosmos`. The base runs of eight initial states of `OpenDrawer` left 281 files and 66 MB with `groot16` on `robocasa365`, 99 files and 4.7 MB with `cosmos`.
- A restore in a worker that holds another initial state first rebuilds the scene (7 to 10 s on `robocasa365`) and checks it against the snapshot.
- A base-run file holds a snapshot before every step: 27 KB per step, 108 MB for eight initial states of `OpenDrawer` on `robocasa365`.
- robosuite 1.5.1 (suite `robocasa`) leaves the render context of a discarded simulator behind when it builds an initial state. If Python's garbage collector removes it while an episode runs, every later picture of the episode is invalid: the three cameras then show the same picture. The adapter collects the leftover right after the build and refuses such a picture.

## What to expect

Measured on one 46 GB GPU that also drew the pictures, with `--envs 12`, on the task `OpenDrawer`: `base` on initial states 0-7 (`--fixed 8`), `break` on the 6 starts of initial states 0 and 1 with `--mags 0.5,1.0 --resample --zcheck all` (66 branches). Each number is from one run, on a machine that ran other jobs at the same time.

| Suite | Policy | `base` | `break` | GPU memory of the policy | of each environment worker, about |
| :-- | :-- | --: | --: | --: | --: |
| `robocasa` | `cosmos` | 2.8 min | 6.8 min | 6.9 GB | 1.3 GB |
| `robocasa` | `groot16` | 2.3 min | 6.3 min | 8.2 GB | 1.3 GB |
| `robocasa365` | `pi0` | 4.5 min | 9.8 min | 8.6 GB | 1.1 GB |
| `robocasa365` | `pi05` | 4.1 min | 10.6 min | 16.8 GB | 1.1 GB |
| `robocasa365` | `groot16` | 3.0 min | 5.3 min | 8.2 GB | 1.1 GB |

The other run of `cosmos` took 9.2 min for `break`, the other run of `groot16` on `robocasa365` 5.1 min. `--sim-gpu` puts the environment workers on another card.

In all of these runs the repeated and the resumed episodes of `base` equalled the first run, and at every start the unpushed branch equalled the base run and the zero push equalled the unpushed branch.

Episodes of a new run are not bit-identical to the paper's. In the one base run that was compared step by step (`pi0`, initial state 0), the actions differed from the first query on, by up to 0.013 in the first 50 steps, and the episode took 261 steps instead of 259. Against the released rows of the same policy, task and initial states:

| Suite | Policy | Run | Base runs with the released outcome | with the released first grasp step | Starts at the released step | Branches with the released outcome |
| :-- | :-- | :-- | --: | --: | --: | --: |
| `robocasa` | `cosmos` | 1 | 8 of 8 | 7 of 8 | 24 of 24 | 120 of 120 |
| `robocasa` | `cosmos` | 2 | 8 of 8 | 6 of 8 | 24 of 24 | 58 of 60 |
| `robocasa` | `groot16` | 1 and 2 | 8 of 8 | 8 of 8 | 24 of 24 | 60 of 60 |
| `robocasa365` | `pi0` | 1 | 8 of 8 | 7 of 8 | 22 of 24 | 60 of 60 |
| `robocasa365` | `pi05` | 1 | 8 of 8 | 8 of 8 | 24 of 24 | 56 of 60 |
| `robocasa365` | `groot16` | 1 | 8 of 8 | 8 of 8 | 23 of 24 | 60 of 60 |
| `robocasa365` | `groot16` | 2 | 8 of 8 | 7 of 8 | 22 of 24 | 60 of 60 |

Runs 1 and 2 of a policy are two base runs with their own picture folders, each with its branches (run 1 of `cosmos` also has the starts of initial states 2 and 3). The two runs of `groot16` on `robocasa` were identical. In the other two pairs the drawings of the same state differed in 2 of 76 and 3 of 204 states, by one or two gray levels in at most 37 pixels, and the actions of two and three of the eight episodes then differed, by 0.0007 to 0.0039 at the first step that differed.

Success rates of the paper's base runs per policy and task are in `results/breaking/base_success.csv`.
