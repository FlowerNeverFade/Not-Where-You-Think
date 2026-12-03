# Data

Two places hold released results.

| Place | Holds | Size |
| :-- | :-- | :-- |
| [`results/`](../results/) in this repository | per-cell statistics, figure data, the real-robot table: what the tables and figures of the paper are printed from | 3 MB |
| the data package | one row per branch, per evaluation rollout and per policy query, and the real-robot videos | 13 MB of tables, 192 MB of videos |

The commands of this page run in the main environment of [setup.md](setup.md), or in any Python environment after `pip install -e ".[paper]"` (numpy, scipy, matplotlib).

```bash
python -m nwyt data list                       # files of the package with their sizes
python -m nwyt data fetch --dir data           # download and check against results/data_manifest.json
python -m nwyt data fetch --dir data --only breaking,fixing,model,why     # without the videos
python -m nwyt data verify --dir data          # check a folder that is already there
```

The address of the package is the entry `data` of `configs/links.toml`: a URL below which the files lie under their paths, or the URL of one `.zip` file of the package. `--from` reads another copy: a URL, a folder or a `.zip` file.
`fetch` tries a download that fails again, seven times in all with pauses that double from 1 to 32 seconds, and waits at most 30 seconds for the connection and for each read. If it stops before the package is complete, run the same command again: complete files are kept and only the missing ones are downloaded (a `.zip` address is downloaded again as a whole).
Commands that need the package take `--data <folder>`, else `$NWYT_DATA`, else `./data`.

## results/

| Folder | File | One row per | Used by |
| :-- | :-- | :-- | :-- |
| `breaking/` | `cells_<suite>.csv` | policy, task, push size and statistic: estimate, bootstrap standard error, initial states | Tables 1 and 2 |
| | `cells_robocasa_per_policy.csv` | the same, each RoboCasa policy analysed alone | per-policy values of Sec. 4.1 |
| | `base_success.csv`, `starts.csv` | policy and task: successes without a push; starts per phase | Table 1 (Base), counts |
| | `sweep_libero_10.csv` | scope and start of the push: loss with its interval | banner of the README, Fig. S2 |
| `fixing/` | `cells_libero_10.csv` | policy, task, half of the initial states and statistic: estimate, interval, p, failures | Table 3, Sec. 4.2 |
| | `cells_libero_10_finer.csv`, `cells_libero_10_attempts.csv` | the finer windows and the windows at the first closure; the split by attempt | Sec. 4.3, Tables S20 and S21 |
| | `pools.csv`, `positive_control.csv` | policy and task: failures and successes of the pool; the control with the residual at every step | Table S3 |
| `model/` | `gain.csv`, `contact.csv`, `fig3_*.csv`, `fig3_scalars.json`, `failure_*.csv` | time bin, policy or start group | Fig. 3, Table S25; written by `python -m nwyt model` |
| `figures/` | `fig1_*`, `fig2_*`, `fig4_*` | values and simulator frames of Figures 1, 2 and 4 | `python -m nwyt paper figures` |
| `realrobot/` | `rollouts.csv` | real-robot rollout | Sec. 4.1, Table S43, Fig. S6 |
| `why/` | `exec_length_cells.json` | policy, number of executed actions per query and task: estimates with standard errors | Sec. S5.5, Table S29 (`python -m nwyt why exec-length pool`) |
| (top) | `data_manifest.json` | file of the data package: size and SHA-256 | `python -m nwyt data` |

Statistics of a breaking cell are named `<phase>|loss`, `A-G`, `A-F`, `G-F`, `R-F`, `A-R`, `GR-F`, `free_late`,
`free_early`, `Fl-Fe`, and with delayed feedback `<phase>|loss_delayed`, `<phase>|delay_cost`, `H2`; with new
policy noise `<phase>|loss_resampled`, `<phase>|flip_resampled` (`nwyt/breaking/analyze.py`). Values are fractions,
stored unrounded.

## Data package

Every folder has a `README.md` with its columns, counts and what is not stored.

| Folder | Files | Content |
| :-- | :-- | :-- |
| `breaking/` | `<suite>_branches.csv.gz` for the eight suites | every branch of the breaking measure: start, branch, push, success |
| | `libero_10_sweep_branches.csv.gz` | the push-timing sweep on LIBERO-Long |
| | `libero_10_wam_starts.csv.gz` | delayed-feedback branches of the two WAMs, per start |
| `fixing/` | `libero_10_rollouts.csv.gz` | every evaluation rollout of the fixing measure: window, run, kind, noise salt, initial state, success |
| | `libero_10_rollouts_held_noise.csv.gz` | the runs with the exploration noise held in one direction (Sec. S5.7) |
| | `libero_10_windows.csv.gz` | where each window of an initial state starts; first attempt or retry |
| `model/` | `pushed_branches.csv.gz`, `pushed_queries.csv.gz`, `probe_queries_oft.csv` | inputs of the closed-loop model: offsets, misalignment at the closure, commanded correction per query |
| `why/` | `held_starts.csv`, `held_queries.csv.gz` | the wrist image held after a push: outcome per start, commanded gain per query |
| | `loop_branches.csv.gz`, `loop_queries.csv` | loop interventions: correction amplified, controller stiffness, no finger contact |
| | `probe_queries.csv.gz` | single-query probes: the target or the robot state moved, an older image, another noise draw |
| `realrobot/` | `rollouts.csv`, `videos/<task>/*.mp4` | the 288 perturbed and 4 unperturbed real-robot rollouts |

The format of the branch and rollout tables is the one that `python -m nwyt break-analyze rows` and
`python -m nwyt fix-analyze rows` write from your own runs, so released rows and new rows can be analysed together.

```bash
python -m nwyt paper recompute --data data     # the per-cell statistics of results/ again, from the rows
python -m nwyt model --data data
python -m nwyt break-analyze table data/breaking/libero_10_branches.csv.gz --groups "oft,pi0,pi05,groot;cosmos,rynn"
python -m nwyt fix-analyze table data/fixing/libero_10_rollouts.csv.gz
python -m nwyt why loop table data/why/loop_branches.csv.gz --queries data/why/loop_queries.csv
```

`recompute` reproduces the 7,604 breaking statistics of the eight suites digit for digit and the 2,637 fixing
estimates exactly ([reproduce.md](reproduce.md) lists what differs in the intervals of fixing).

## Not released

- Base runs with their simulator snapshots, the start files of the branches (actions and states per step), trained
  residuals and training rollouts. `base`, `break` and `fix` write them again; a base run of 100 episodes is a file
  of 0.4 GB.
- Policy checkpoints and simulator assets: they come from their authors ([policies.md](policies.md)).
