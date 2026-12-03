# Running the two measures

[Setup](setup.md) comes first. Below, `P=envs/main/bin/python`, and the example is OpenVLA-OFT on LIBERO-Long task 0.

## Commands

| Command | Does | Writes |
| :-- | :-- | :-- |
| `nwyt base` | unpushed episodes of one policy on one task, a snapshot before every step | `<out>.pkl`, `<out>_summary.json` |
| `nwyt break` | paired branches from the saved states of a base run | `<cell>/<phase>_i<NN>.pkl.gz`, `starts_<name>.json`, `DONE_<name>.json` |
| `nwyt break-analyze rows` | start files to one row per branch | `.csv.gz` |
| `nwyt break-analyze table` | loss per phase, per cell and pooled | text, `--json` |
| `nwyt break-analyze sweep` | loss by the start of the push | text, `--out` |
| `nwyt fix` | trains a residual in one window, then evaluates it | `<out>/metrics.jsonl`, `residual.pt`, `eval_rows.json`, `eval_summary.json` |
| `nwyt fix-analyze rows` | run folders to one row per evaluation rollout | `.csv.gz` |
| `nwyt fix-analyze table` | rescue per window, positive control, 2x2 contrasts | text, `--json` |
| `nwyt doctor` | checks `configs/machine.toml` | text |

Every command prints its options with `-h`. A run stores a hash of the package's source files in its outputs (`code`, 12 hex digits; `nwyt.files.code_version`).

## Breaking

```bash
$P -m nwyt base  --policy oft --suite libero_10 --task 0 --gpu 0 --out runs/base/oft_libero_10_t0.pkl
$P -m nwyt break --base runs/base/oft_libero_10_t0.pkl --cell runs/break/libero_10/oft_t0 --gpu 0
$P -m nwyt break-analyze rows  runs/break --out runs/break/branches.csv.gz
$P -m nwyt break-analyze table runs/break/branches.csv.gz
```

`base` runs the 50 official initial states (`--fixed`). It ends with replay checks: four episodes are run again from
the start and continued from a snapshot inside a chunk, and must repeat the first run (`rerun_first_action_diff_step:
None`, `resume_max_diff: 0.0` in the log and the summary).

`break` picks one start per phase and initial state (free motion, approach, grasp, release; `nwyt/phases.py`) and
runs from each the unpushed branch `N` and four pushed branches, one per horizontal direction.

| Option | Adds |
| :-- | :-- |
| `--mags 0.5,1.0` | both push sizes of the paper (default: 1.0, about 4 cm) |
| `--delayed` | `D0` and `PD4_*`: the policy observes 8 steps later |
| `--resample` | `S`: no push, new policy noise (policies that draw noise) |
| `--zcheck all` | `Z` at every start: a zero push through the push path, which must repeat `N` (default: 2% of the starts) |
| `--pushes +z:1.0,-z:1.0,+rz:0.5` | vertical pushes, tilt (`rx`, `ry`) and yaw (`rz`) |
| `--sweep -30:6:2` | starts at every second step from 30 steps before to 6 steps after the first grasp onset |
| `--inits 0-9`, `--phases approach,grasp` | a part of the cell |

A start file is complete when it is written; a second `break` on the same cell runs only what is missing, so a cell
can be extended (another push size) or continued after an interruption.

`break-analyze table` bootstraps the initial states of each cell (2,000 resamples) and pools the cells with a
DerSimonian-Laird random-effects model. With one cell the pooled row is that cell.

## Fixing

```bash
$P -m nwyt base --policy oft --suite libero_10 --task 0 --fresh 50 --gpu 0 --out runs/base/oft_libero_10_t0.pkl
$P -m nwyt base --policy oft --suite libero_10 --task 0 --extend runs/base/oft_libero_10_t0.pkl --gpu 0 \
      --out runs/base/oft_libero_10_t0_extra.pkl
for W in ALL FREE1 GRASP1 FREE2 GRASP2; do
  $P -m nwyt fix --base runs/base/oft_libero_10_t0.pkl --extra runs/base/oft_libero_10_t0_extra.pkl \
        --window $W --seed 0 --gpu 0 --out runs/fix/oft_t0/${W}_s0
  $P -m nwyt fix --base runs/base/oft_libero_10_t0.pkl --extra runs/base/oft_libero_10_t0_extra.pkl \
        --window $W --untrained --gpu 0 --out runs/fix/oft_t0/${W}_untrained
done
$P -m nwyt fix-analyze rows  runs/fix --out runs/fix/rollouts.csv.gz
$P -m nwyt fix-analyze table runs/fix/rollouts.csv.gz
```

- The first `base` adds 50 initial states drawn from the task's distribution (`--fresh 50`). `--extend` draws
  further ones, 64 at a time, until the pool holds 40 failures or 600 more states are run, and keeps the failures.
- `fix-analyze rows` reads the window, the seed and whether the residual was trained from the files of each run
  folder; the folder names are free. The paper trains seeds 0-2 in the eight main windows and evaluates with one noise
  salt for policies that draw no noise, else two.
- `ALL` (the residual acts at every step) is the positive control: a cell enters the pooled analysis if its `ALL`
  rescue is positive with p < 0.05.
- Windows: `FREE1 GRASP1 CARRY1 REL1 FREE2 GRASP2 RANDOM ALL`, the finer windows and the windows at the first
  closure are listed in `nwyt/phases.py`.
- A training run that is stopped continues from its last iteration when the same command is run again.

## Cost

Measured on one NVIDIA L40S (46 GB) with 8 environment workers, OpenVLA-OFT, LIBERO-Long task 0.

| Step | `--render gpu` | `--render cpu` |
| :-- | --: | --: |
| three environments (`uv`, every package downloaded) | 3 min | |
| checkpoint download (15 GB) | 4 min | |
| `base`, 50 official + 50 drawn initial states | 12 min | 14 to 15 min |
| `break`, 50 initial states, push 1.0: 197 starts, 988 branches | 64 to 66 min | 84 to 90 min |
| `break --delayed --zcheck all`, 10 initial states: 39 starts, 429 branches | 28 min | |
| `base --extend`: 576 initial states, 33 failures | 70 min | |
| `fix`, 16 iterations and the evaluation, window `ALL` / `FREE1` / `GRASP1` / `FREE2` / `GRASP2` | 98 / 86 / 68 / 41 / 29 min | |
| `fix --untrained`, the same windows | 17 / 16 / 12 / 7 / 5 min | |

GPU memory of the policy process: 21.5 GB. With `--render gpu` the eight environment workers add 7.6 GB on the card
they draw on (`--sim-gpu`).

Other policies, `base` on 10 initial states with `--render gpu`:

| Policy | Time | GPU memory of the policy process |
| :-- | --: | --: |
| π0 | 2.1 min | 8.7 GB |
| π0.5 | 2.3 min | 16.8 GB |
| GR00T N1.7 | 1.5 min | 7.3 GB |
| Cosmos Policy | 3.9 min | 6.4 GB |
| RynnVLA-002 | 2.9 min | 18.0 GB |

## What to expect

OpenVLA-OFT, LIBERO-Long task 0, push 1.0, from a fresh clone with the commands above, on another GPU model than the
paper's runs. Loss in pp of success.

| | Success without a push | Free | Approach | Grasp | Release | Branches with the released outcome |
| :-- | --: | --: | --: | --: | --: | --: |
| released rows of this cell (`--render gpu`) | 46/50 | 26.5 | 41.5 | 9.0 | 3.2 | |
| fresh run, `--render gpu` | 45/50 | 26.0 | 40.0 | 6.0 | 3.7 | 917 of 988 (92.8%) |
| fresh run, `--render cpu` | 46/50 | 25.5 | 37.5 | 9.5 | 5.3 | 914 of 988 (92.5%) |

One cell has 50 initial states, so a phase loss of one cell has a standard error of 3 to 5 pp. The paper pools 60
cells on LIBERO-Long. A base run of this cell made again from another clone with rebuilt environments was identical to
the first in 100 of 100 episodes, with either renderer (with `--render gpu` on another card of the same model).

Fixing on the same task, `--render gpu`: the pool of the fresh run holds 42 failures among 676 unpushed runs (17 at
the first object, 25 at the second; released: 43, 18 and 25). Rescue in % of the failures, one training seed here
against the three seeds of the released cell (`ALL`: one seed):

| Window | Failures | Trained | Untrained | Learned (pp) | Released: trained | untrained | learned (pp) |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| `ALL` | 42 | 81.0 | 59.5 | +21.4 | 79.1 | 62.8 | +16.3 |
| `FREE1` | 42 | 90.5 | 59.5 | +31.0 | 80.6 | 65.1 | +15.5 |
| `GRASP1` | 42 | 54.8 | 52.4 | +2.4 | 31.0 | 41.9 | -10.9 |
| `FREE2` | 25 | 68.0 | 64.0 | +4.0 | 52.0 | 36.0 | +16.0 |
| `GRASP2` | 24 | 8.3 | 20.8 | -12.5 | 7.6 | 13.6 | -6.1 |

One run of one cell is a small sample: a rescue rate over 42 failures has a standard error of 5 to 8 pp, over 24 of
6 to 10 pp, and a learned rescue more. The paper pools 15 cells with three seeds per window. With `as_in_paper`, the runs
of `ALL` and `FREE1` are the same as these in every training iteration, and `GRASP1` gives 35.7, 42.9 and -7.1.

## Repeatability

**On one machine.** A run repeats itself bit for bit. With `--render gpu` the renderer breaks this in some scenes ("The renderer" below): the counts of task 8 are from `--render cpu`; on task 0, OpenVLA-OFT was run with both renderers and the five other policies with `--render gpu`.

- Two base runs of a task give the same episodes, whatever the number of environment workers (LIBERO-Long task 8 with 8 and with 5 workers: 10 of 10 episodes identical in every action, saved state and policy output).
- A branch continued from a snapshot repeats the run that saved it: the unpushed branch `N` equals the base run from its start, and the zero push `Z` equals `N` wherever it was run (OpenVLA-OFT: 197 of 197 starts of the cell of "What to expect" with either renderer, 16 of 16 on task 8; π0, π0.5, GR00T N1.7, Cosmos Policy and RynnVLA-002: 8 of 8 starts each on task 0).
- A policy's chunk for an observation does not depend on the rest of the call: it is the same alone, at every position of calls of 2 to 8 observations, and equal to the chunk of the base run (the six policies: largest difference 0).

`base` ends with a check of the second point (the replay checks), and `break --zcheck` runs `Z`.

**The simulator on another CPU.** robosuite's controller computes with numpy, and numpy's OpenBLAS picks its kernel by the CPU model; numpy also uses the CPU's vector instructions in its own loops. Another kernel changes the last bits of a step, and contact amplifies them. The environment workers are therefore started with one thread and a named kernel (`blas_core` of the `[sim.*]` entry, default `SkylakeX`; `nwyt doctor` prints it, every base-run file stores it). Recorded base runs of the paper (OpenVLA-OFT, LIBERO-Long task 0, 50 episodes, recorded on a CPU with AVX-512), replayed without the policy on another machine:

| Kernel, instruction set of numpy | Episodes with the hand position identical at every step | Off by more than 1 mm somewhere | Same success |
| :-- | --: | --: | --: |
| `SkylakeX`, AVX-512 | 50 of 50 (all stored snapshots identical in every field) | 0 | 50 of 50 |
| `Haswell`, AVX2 | 18 of 50 | 8 | |
| `Prescott`, AVX-512 | 0 of 50 | 7 | 49 of 50 |
| `Prescott`, baseline | 0 of 50 | 9 | |

A CPU without AVX-512 cannot run `SkylakeX`; the workers then use `Haswell` or `Prescott` and print a warning. Runs on such a machine repeat themselves, and their branches stay paired; they do not repeat a record made with another kernel. The rows without AVX-512 were computed on a CPU that has it, with those instruction sets switched off (`NPY_DISABLE_CPU_FEATURES`); no run was made on a CPU without AVX-512 or on an AMD CPU.

**The policy on another GPU model.** A policy's output depends on the GPU model in its last bits. With the same packages, the first action of OpenVLA-OFT on an L40S differs from the paper's record by about 0.001 action units, and the episodes then diverge. Outcomes are close: 98 of 100 initial states of task 0 end as in the record, and 45 to 46 of the 50 official initial states succeed against 46. The table above ("What to expect") shows the effect on a breaking cell. On the GPU model of a record the policy repeats it ("Differences from the paper's runs"). Another torch build changes the output as much as another GPU model does: the environment pins torch 2.7.1 with CUDA 12.8.

**The renderer.** `--render cpu` draws the same pixels on two machines with different Mesa versions (23.0 and 25.2: 20 of 20 image pairs identical). `--render gpu` can draw the same state in two or three versions that differ by one gray level in a few pixels, most often in scenes with a stove, a cabinet or a microwave (LIBERO-Long tasks 2, 3, 8 and 9); a run then need not repeat itself. On task 8 drawn on the GPU, two base runs gave the same outcome and length in 10 of 10 episodes and the same actions in 8 of 10, and `N` equalled the base run in 12 of 16 starts. The two renderers give slightly different images, and policies react to the difference (paper, Sec. S2.1). The simulated states do not depend on the renderer.

## Differences from the paper's runs

In four places the LIBERO simulator is exact here where it was not in the paper's runs. `options = { as_in_paper = true }` in the `[sim.libero]` entry of `configs/machine.toml` gives the behaviour of those runs (`nwyt/envs/libero.py`).

| | In the paper's runs | Here |
| :-- | :-- | :-- |
| Fixture placement | In tasks 3, 8 and 9 of LIBERO-Long and task 4 of LIBERO-Spatial, the LIBERO environment places fixtures such as the stove or the cabinet at positions that depend on how many times it has been reset before; in four resets with one seed they lie up to 2.3 cm apart. A snapshot holds these positions, so every branch and RL rollout ran in the scene of its base run (paper, Sec. S2.1). | The placement depends on the seed alone. |
| Restore | A continuation from a snapshot could differ from the run that saved it in the last bits and then leave it: `N` equalled the base run in 163 of 197 starts (drawn on the GPU) and 175 of 197 (drawn in software) of OpenVLA-OFT on LIBERO-Long task 0. | A continuation repeats the run that saved the snapshot: 197 of 197 starts with either renderer. |
| First picture after a restore | It could show the burner flame of the worker's previous episode. | It shows the restored state. |
| Software renderer | An episode drawn in software differed from the same episode drawn on the GPU from its first state on, by about 1e-11 in the joint positions, in scenes with several objects on the table (LIBERO-Object). | Both renderers simulate the same states. |

The two restores seldom change an outcome: on the cell of "What to expect" they give the same outcome in 982 of 988 branches drawn on the GPU and in 985 of 988 drawn in software, and the same actions in 813 and 855.

With `as_in_paper` and `--render gpu`, this repository gives the outputs of the code that produced the paper's results, bit for bit (actions, snapshots, policy queries), when both run on one machine with the same kernel:

| | Base episodes | Breaking branches | Fixing |
| :-- | --: | --: | :-- |
| OpenVLA-OFT, LIBERO-Long task 0 | 100 of 100 | 429 of 429 (with delayed feedback) | window GRASP1: every training iteration, 236 of 236 evaluation rollouts |
| OpenVLA-OFT, task 0 of LIBERO-Object, LIBERO-Goal, LIBERO-Spatial | 10 of 10 each | 48 of 48, 12 of 12, 36 of 36 | |
| π0, LIBERO-Long task 0 | 10 of 10 | 56 of 56 | |
| π0.5, GR00T N1.7, Cosmos Policy, RynnVLA-002, LIBERO-Long task 0 | 10 of 10 each | | |

On the GPU model of a record, a fresh clone repeats it. The paper's records of the two cells below were made on NVIDIA L40S cards. With `as_in_paper`, `blas_core = "Prescott"`, `--render gpu`, the checkpoints downloaded as in [setup.md](setup.md) and the commands of "Breaking", OpenVLA-OFT gives on such a card:

| Cell | Base episodes identical to the paper's record | Branches with the released start step and outcome | Loss here / released (pp) | `base`, `break` |
| :-- | --: | --: | :-- | --: |
| LIBERO-Goal task 0 | 50 of 50 (7,055 stored states) | 252 of 252 | free 6.5 / 6.5 | 3.6 min, 6.4 min |
| LIBERO-Spatial task 0 | 50 of 50 (3,898 stored states) | 754 of 754 | free 1.5 / 1.5, approach 26.0 / 26.0, grasp 10.0 / 10.0 | 3.0 min, 14.5 min |

The paper's runs were also made with two kernels: numpy 1.22 does not know the CPUs of one of the two kinds of machine, and its OpenBLAS fell back to `Prescott` there. Ten recorded episodes of one task per row, replayed without the policy; a set is repeated when the hand position is identical at every step:

| Records | Kernel that repeats them | Episodes |
| :-- | :-- | :-- |
| LIBERO-Long, the four VLAs | `SkylakeX` | OpenVLA-OFT tasks 0 and 2, π0 task 0, GR00T N1.7 task 5: 10 of 10 each |
| LIBERO-Long, Cosmos Policy and RynnVLA-002 | `Prescott` | tasks 0, 4, 6 and 0, 1, 4: 10 of 10 each |
| LIBERO-Goal, the six policies | `Prescott` | one task per policy: 10 of 10 each |
| LIBERO-Spatial, the six policies | `Prescott` | five policies, one task each: 10 of 10 each |
| LIBERO-Object, the four VLAs | `SkylakeX` | one task per policy: 10 of 10 each |
| LIBERO-Object, Cosmos Policy and RynnVLA-002 | `Prescott` | one task each: 10 of 10 each |
| the four tasks with a fixture placed anew | as above | 4 to 8 of 10: the placement of a recorded episode depends on the resets before it (π0.5 tasks 3 and 9 and GR00T N1.7 task 8 of LIBERO-Long, Cosmos Policy task 4 of LIBERO-Spatial) |

The replays ran with the default settings and `--render cpu`. The LIBERO-Object records were drawn on the GPU: with `as_in_paper` and `--render cpu` the replay repeats 3 to 6 of 10 episodes of the four VLAs (the software renderer of the paper's runs, last row of the first table of this section).

Set `blas_core = "Prescott"` to simulate with the kernel of the second kind of machine.
