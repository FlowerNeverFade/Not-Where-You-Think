# Reproduce

Every number of the main text of the paper: the released file that holds it, the command that gives it, and how far
it reproduces. `results/` is in this repository; `data/` is the data package (pass `--data`, or set `NWYT_DATA`).
The last two sections cover the supplement and every value that depends on how it is computed.

## Commands and statuses

```bash
pip install -e ".[paper]"                   # numpy, scipy, matplotlib
python -m nwyt paper check                  # Tables 1-3, Secs. 4.2 and 4.3, the real-robot numbers against the printed values; exit code 1 on a difference
python -m nwyt paper tables                 # Tables 1-3
python -m nwyt.paper.fixing_tables          # Table 3 and the numbers of Secs. 4.2 and 4.3
python -m nwyt paper realrobot              # Table S43, Fig. S6 and the real-robot numbers of Secs. 4.1 and S7
python -m nwyt paper figures --out out/     # Figures 1-4
python -m nwyt model --data data            # closed-loop model; --out <folder> also writes its result files
python -m nwyt paper recompute --data data  # the per-cell statistics of results/ again, from the rows
python -m nwyt break-analyze table data/breaking/libero_10_branches.csv.gz --groups "oft,pi0,pi05,groot;cosmos,rynn"
python -m nwyt break-analyze sweep data/breaking/libero_10_sweep_branches.csv.gz --scopes "vla=oft,pi0,pi05,groot"
python -m nwyt fix-analyze table data/fixing/libero_10_rollouts.csv.gz
python -m nwyt why wrist-held table data/why --policies oft,pi0,pi05,groot
python -m nwyt why loop table data/why/loop_branches.csv.gz --queries data/why/loop_queries.csv --groups "oft,pi05;rynn"
python -m nwyt why probe table data/why/probe_queries.csv.gz
python -m nwyt why exec-length pool results/why/exec_length_cells.json
```

The tables below shorten these to `paper tables`, `fixing_tables`, `realrobot`, `model`, `break-analyze table`,
`why loop table`, and so on. The commands that read the data package take up to three minutes each, the others a few seconds.

| Command column | Meaning |
| :-- | :-- |
| a command | it prints the number (`paper figures`: draws it as a label) |
| writes: | the command stores the number in the named file and does not print it |
| call: | no command prints it; one function call returns it (see below) |
| none: | no command and no function; the cell says what to compute from the file |

```python
from nwyt import stats
from nwyt.paper import breaking_tables as B, fixing_tables as F
B.pool(suite, size, statistic, policy=None)    # pool over the cells of results/breaking/cells_<suite>.csv
F.pool(statistic, part="all", keep=None)       # pool over the passing cells of results/fixing/cells_libero_10.csv
F.finer_pool(window, statistic, group="finer", part="all", policies=None)      # cells_libero_10_finer.csv
```

Each returns `mean`, `low`, `high` and `p` as fractions. Breaking statistics are named `free|loss`, `approach|loss`,
`grasp|loss`, `release|loss`, `A-G`, `A-F`, `G-F`; sizes are `"1.00"` and `"0.50"`, on SimplerEnv `"4cm"`, on
VLABench `"4cm"` and `"2cm"`.

| Status | Meaning |
| :-- | :-- |
| `exact` | the released files give the number at the printed precision |
| `not from released files` | the runs or measurements behind the number are not in the repository or the data package |

The tables cover 388 printed numbers (a row may hold several): 320 `exact` (270 printed by a command, 6 written to
a file by a command, 16 by one function call, 28 by a few lines of code) and 68 `not from released files`; no number
that the released files give differs from the printed one at the printed precision.
Settings of the protocol (rates, step limits, window lengths, bounds) are not listed.

Checked with three sets of packages: Python 3.13 with numpy 2.3, scipy 1.16 and matplotlib 3.10 (Windows); Python 3.13
with numpy 2.5, scipy 1.18 and matplotlib 3.11 (Windows); Python 3.10 with numpy 1.26, scipy 1.15 and matplotlib 3.10
(Linux, the main environment of `envs/main.txt`). The printed numbers are the same with all three, and `paper
recompute` gives the stored breaking statistics digit for digit with all three. The tables that `python -m nwyt model`
writes depend on the numpy and scipy versions in their last digits: with the third set they differ from
`results/model/`, written with the first, by at most 2e-14 (relative). The figures depend on the matplotlib version: 3.11 sets text
about 5% wider than 3.10 (the name boxes of Fig. 1 are 4 to 9 px wider at 300 dpi, and its key moves by 16 px) and
resamples the frames differently (about half of their pixels change, most by one gray level). `assets/teaser.png` is
Fig. 1 as matplotlib 3.10.5 writes it, the version of `envs/main.txt`. With that version the four figures have the
same pixels on Windows (Python 3.13, numpy 2.3) and on Linux (Python 3.10, numpy 1.26); the PNG files differ only in
their compression, and two runs on one machine give the same bytes.

## Abstract and Sec. 1

| Number as printed | Where | File | Command | Status |
| :-- | :-- | :-- | :-- | :-- |
| 7.4 to 34.1 pp against 4.4 to 13.6 pp | Abstract | `results/breaking/cells_<suite>.csv` | `paper tables`: smallest and largest A and G of Table 1 | `exact` |
| significantly more on six | Abstract, Sec. 1 | same | `paper tables`: p of Table 1 is below 0.05 on six of the eight suites | `exact` |
| at most 3.9% of the offset per control step | Abstract, Sec. 1 | | | `not from released files`: needs the hand position at every step of pushed and unpushed branches, six policies |
| 34.1 pp, 13.6 pp | Sec. 1 | `results/breaking/cells_libero_10.csv` | `paper tables` (Table 2, row `all`) | `exact` |
| 0.5-1.25 s before the gripper closes | Sec. 1 | `data/breaking/libero_10_branches.csv.gz` | none: smallest and largest `g - s` of the approach starts, divided by 20 | `exact` |
| 10.3 pp | Sec. 1 | `results/fixing/cells_libero_10.csv` | `fixing_tables` | `exact` |

## Secs. 2 and 3

| Number as printed | Where | File | Command | Status |
| :-- | :-- | :-- | :-- | :-- |
| less than half as much | Sec. 2 | `results/breaking/cells_<suite>.csv` | `paper tables`: G over A is 0.19 to 0.40 on the four LIBERO suites of Table 1 | `exact` |
| e = 8, 5, 5, 8, 16, 10 | Sec. 3.1 | `data/breaking/libero_10_branches.csv.gz` | none: column `exec_steps` per policy | `exact` |
| 0.5-0.85 s, 0.95 s, 1.25 s | Sec. 3.1 | same | none: `g - s` of the approach starts per policy, divided by 20 | `exact` |
| about 4 cm, about 2 cm | Sec. 3.2 | `data/model/pushed_queries.csv.gz` | none: median `offset_cm` of the queries with `query_step` = `exec_steps`: 4.4 and 4.2 cm at push 1.0, 2.3 and 2.2 cm at push 0.5 (free-motion and approach starts, four VLAs) | `exact` |
| 11,254 starts | Sec. 3.2 | `data/breaking/libero_10_branches.csv.gz`, `results/breaking/starts.csv` | `break-analyze table` (header of the output) | `exact` |

## Tables 1-3

| Number as printed | Where | File | Command | Status |
| :-- | :-- | :-- | :-- | :-- |
| 56 values: Base, A, G, R, A-G, p, A-F of eight suites | Table 1 | `results/breaking/cells_<suite>.csv`, `base_success.csv`, `starts.csv` | `paper tables`, `paper check` | `exact` |
| 70 values: F, A, G, R, A-G, p at push 1.0 and F, A, G, R at push 0.5, six policies and pooled | Table 2 | `results/breaking/cells_libero_10.csv` | `paper tables`, `paper check`; with intervals: `break-analyze table` (add `--size 0.5`) | `exact` |
| release on nine of the ten tasks | Table 2, caption | `results/breaking/starts.csv` | none: tasks of `libero_10` with release starts | `exact` |
| 24 values: trained, untrained, learned of eight windows; 15 cells | Table 3 | `results/fixing/cells_libero_10.csv`, `positive_control.csv` | `paper tables`, `paper check` | `exact` |

The per-cell statistics in `results/` follow from the rows of the data package. `paper recompute` gives the 7,604
breaking statistics of the eight suites digit for digit (estimates and bootstrap standard errors) and the 2,637
fixing estimates exactly; the intervals, p values and standard errors of fixing differ (Known differences). The
resamples of a cell depend on the cells analysed before it, so `recompute` replays each stored analysis in its own
order (`ANALYSES` in `nwyt/paper/recompute.py`): RoboCasa365 policy by policy in the order π0, π0.5, GR00T N1.6;
VLABench one push size at a time, with the held push `H2_*`; the per-policy file of RoboCasa one policy at a time.

## Figures 1-4

| Number as printed | Where | File | Command | Status |
| :-- | :-- | :-- | :-- | :-- |
| 7.6, 34.1, 13.6, -, 7.3 | Fig. 1, upper bars | `results/figures/fig1_values.csv` (Table 2, row `all`) | `paper figures` | `exact` |
| 8.3, 7.8, 4.6, 11.0, 12.6 | Fig. 1, lower bars | `results/figures/fig1_values.csv` (Table 3, learned, of FREE1, GRASP1, CARRY1, REL1; 7.8: `F.finer_pool("APP1", "learned")`) | `paper figures` | `exact` |
| 4.7 cm | Fig. 2b | `results/figures/fig2_episode.csv` | `paper figures` | `exact` |
| 26.5% per step | Fig. 3a | `results/model/fig3_scalars.json` | `model`, `paper figures` | `exact` |
| points and curves of panels b and c | Fig. 3 | `results/model/fig3_offset.csv`, `fig3_failure_time.csv`, `fig3_failure_policy.csv` | `model` recomputes them from `data/model/`; they are the values of Table S25 | `exact` |
| lines of panel d | Fig. 3d | `results/model/fig3_residual_shift.csv` | `model` | `exact` (slopes 5.8, 19.0, 9.7 cm per unit, Sec. S5.7) |
| bands of panel d: 0.014 to 0.027 units, 2.7 to 3.6 cm | Fig. 3d | `results/model/fig3_scalars.json` | constants typed from Sec. S5.7 | `not from released files` |
| points of both panels | Fig. 4 | `results/figures/fig4_loop_interventions.csv`, `fig4_retraining.csv` | `paper figures` draws them; the files hold values of Tables S28 and S33 as printed. The measured values of panel a follow from `data/why/loop_branches.csv.gz` (`why loop table`) | `not from released files`: the model's values of panel a, the retraining runs of panel b |

## Sec. 4.1: breaking

| Number as printed | Where | File | Command | Status |
| :-- | :-- | :-- | :-- | :-- |
| 34.1, 13.6, 20.1 pp (p < 0.001), 7.6, 7.3 pp | first paragraph | `results/breaking/cells_libero_10.csv` | `paper tables` (Table 2, row `all`) | `exact` |
| most fragile phase in every policy, at both push sizes | first paragraph | same | `paper tables` (Table 2) | `exact` |
| more than the grasp on six | first paragraph | `results/breaking/cells_<suite>.csv` | `paper tables` (Table 1, p) | `exact` |
| more than free motion on seven | first paragraph | same | call: `B.pool(suite, size, "A-F")["p"]` for the eight suites: below 0.05 on all but SimplerEnv | `exact` |
| about 4 cm in every phase | Displacement | | | `not from released files`: offsets are released for free-motion and approach starts of the four VLAs only (4.4 and 4.2 cm) |
| 35.5 pp, at most 18.2 pp | Displacement | | | `not from released files`: displacement of every pushed branch |
| 13.1 pp (p < 0.001), significantly for each; 24.6 pp (p < 0.001); every suite except SimplerEnv | Displacement | | | `not from released files`: branches of the equal-displacement control |
| 17.4 pp at the same push command | Displacement | `results/breaking/cells_libero_10.csv` | none: `stats.pooled(cells, "A-G", floor=0.5)` over the 40 cells of the four VLAs in `B.cells("libero_10", "1.00")` | `exact` |
| 2.7 cm, 4.2 cm | Displacement | `data/model/pushed_branches.csv.gz` | none: median `offset_cm` of the pushed branches of size 1.0, grasp and approach starts | `exact` |
| 9.2 pp less, about half of the gap | Displacement | same | none: loss (`success_unpushed - success`) of the grasp pushes per 1 cm bin of `offset_cm` (5 cm and more in one bin), weighted by the share of the approach pushes in each bin; approach loss minus it; push 1.0 | `exact` |
| 21.8 pp, 7.1 pp | Timing | `data/breaking/libero_10_branches.csv.gz` | none: mean loss of the free-motion rows of `breaking.analyze.start_rows()` for the four VLAs at push 1.0 with a closure (`g` not empty): `late` true (264 starts) and false (1,690) | `exact` |
| 14.3 pp, 31.3 pp 0.7 s before the closure, 12.5 pp | Timing | `data/breaking/libero_10_sweep_branches.csv.gz` | `break-analyze sweep` | `exact` |
| each WAM: most 0.7 to 0.9 s before the closure, less than half at the closure | Timing | same | `break-analyze sweep` without `--scopes` (rows `cosmos`, `rynn`) | `exact` |
| 18.7, 18.5, 21.1 pp (p < 0.001 each) | Other LIBERO suites | `results/breaking/cells_<suite>.csv` | `paper tables` (Table 1) | `exact` |
| significantly for each of the six policies | Other LIBERO suites | `data/breaking/libero_spatial_branches.csv.gz`, `libero_object_branches.csv.gz`, `libero_goal_branches.csv.gz` | `break-analyze table` on each file (`--groups` as above for LIBERO-Object): interval and p of A-G per policy | `exact` |
| 9.3, 13.9, 11.6 pp (p < 0.001 each); five, six and five of the six policies | Other LIBERO suites | | | `not from released files`: equal-displacement control |
| 13.5 pp | Other LIBERO suites | `data/breaking/libero_goal_branches.csv.gz` | `break-analyze table` (row `all`, free) | `exact` |
| more than one at the grasp (p < 0.001) | Other LIBERO suites | `results/breaking/cells_libero_goal.csv` | call: `B.pool("libero_goal", "1.00", "G-F")` | `exact` |
| 75.2 pp, the most of the four phases for each policy | Other LIBERO suites | same | none: `stats.pooled()` of the release loss over the six cells of task 6; largest loss per cell | `exact` |
| 0.6 pp less (p = 0.78) | Other LIBERO suites | | | `not from released files`: equal-displacement control |
| more than free motion (p < 0.001 each) | RoboCasa | `results/breaking/cells_robocasa_per_policy.csv` | call: `B.pool("robocasa_per_policy", "1.00", "A-F", policy)` for `cosmos`, `groot16` | `exact` |
| 6.6 pp (p = 0.04) | RoboCasa | same | call: `B.pool("robocasa_per_policy", "1.00", "A-G", "cosmos")` | `exact` |
| 8.8 pp, 9.5 pp (p = 0.55) | RoboCasa | same | call: the same with the approach loss, the grasp loss and `"A-G"` of `"groot16"` | `exact` |
| 2.5 pp (p = 0.21) | RoboCasa | `results/breaking/cells_robocasa.csv` | `paper tables` (Table 1) | `exact` |
| 7.4, 4.8, 2.3 pp (p = 0.013), 4.2 pp | RoboCasa | `results/breaking/cells_robocasa365.csv` | `paper tables` (Table 1) | `exact` |
| (p = 0.001) | RoboCasa | same | call: `B.pool("robocasa365", "1.00", "A-F")` | `exact` |
| significant for GR00T N1.6 alone | RoboCasa | same | call: `B.pool("robocasa365", "1.00", "A-G", policy)` | `exact` |
| about 3 cm at the grasp, about 4 cm during the approach | RoboCasa | | | `not from released files`: displacement of the pushed branches |
| 0.3 pp (p = 0.64), 2.3 pp less (p = 0.074) | RoboCasa | | | `not from released files`: equal-displacement control |
| 8.1, 4.4 pp (p = 0.43) | SimplerEnv and VLABench | `results/breaking/cells_simplerenv.csv` | `paper tables` (Table 1) | `exact` |
| (p = 0.14) | SimplerEnv and VLABench | same | call: `B.pool("simplerenv", "4cm", "A-F")` | `exact` |
| 18.6, 6.4, 11.0 pp (p < 0.001) | SimplerEnv and VLABench | `results/breaking/cells_vlabench.csv` | `paper tables` (Table 1) | `exact` |
| significant for both policies and for a 2 cm push | SimplerEnv and VLABench | same | call: `B.pool("vlabench", "4cm", "A-G", policy)`, `B.pool("vlabench", "2cm", "A-G")` | `exact` |
| less than a third; significantly for three; 11 to 13 degrees; 0.4 and 1.2 cm; 1.9 and 18.3 pp; 21.8 pp | Other pushes | | | `not from released files`: branches of the vertical and rotational pushes |
| 33.9 pp | Other pushes | `data/breaking/libero_10_branches.csv.gz` | none: `breaking.analyze.analyze(start_rows(rows), groups=[["oft", "pi05"], ["groot", "pi0"]], sizes=[1.0])` on the rows of the four VLAs, tasks 0, 1, 4, 5, 6, 7, initial states 0-24; approach loss of `all` | `exact` |
| 288 rollouts; 16 of 96, 4, 10; three of the four tasks; 12.5 pp (p = 0.008); 30 failures, 13; 10, 4 and 3 of 84 (p = 0.17); no failure in 36 rollouts | Real robot | `results/realrobot/rollouts.csv` | `realrobot` | `exact` |

## Sec. 4.2: fixing

| Number as printed | Where | File | Command | Status |
| :-- | :-- | :-- | :-- | :-- |
| 15 cells; GR00T N1.7 fails in each of its three cells | first paragraph | `results/fixing/positive_control.csv` | `fixing_tables`; per cell: `fix-analyze table` (first line) | `exact` |
| 352 base failures; 12.2 pp; p = 0.84; 10.3 pp (p < 0.001) | first paragraph | `results/fixing/cells_libero_10.csv` | `fixing_tables` | `exact` |
| 9.8 pp, 8.0 pp, both significantly; 9.3 to 11.7 pp | first paragraph | same | `fixing_tables` | `exact` |
| 17.7 pp, 3.7 pp (p = 0.14), 7.7 pp more | Second object | same | `fixing_tables` | `exact` |
| negative for each of the six policies | Second object | same | call: `F.pool("2x2 learned/grasp-free", keep=cells)` with the cells of one policy | `exact` |
| 255 failures; 23.3 pp, -2.7 pp; 1.5 cm; 31% against 97% | Second object | | | `not from released files`: object and hand positions of the base runs |
| two of three tasks, one; 12.0 pp (p = 0.19); 27.8 pp (p < 0.001) | RoboCasa | | | `not from released files`: fixing runs on RoboCasa |

## Sec. 4.3: finer fixing windows

| Number as printed | Where | File | Command | Status |
| :-- | :-- | :-- | :-- | :-- |
| no window learns significantly more than free motion | first paragraph | `results/fixing/cells_libero_10_finer.csv` | `fixing_tables` | `exact` |
| 11 to 18 pp less (p <= 0.03; four of the eight) | first paragraph | same | `fixing_tables` | `exact` |
| also learn no more; 13.2 pp less (p = 0.09); 22.3 pp less (p = 0.08) | second paragraph | same | `fixing_tables` | `exact` |
| free motion learns less than for the other three policies | second paragraph | same | call: `F.finer_pool(w, "learned", "anchored", policies=...)` for `w` in FREE1, FREE2: 7.4 against 13.2 pp, 3.9 against 15.8 pp | `exact` |
| none differs significantly (5.9 pp less to 1.8 pp more) | second paragraph | same | `fixing_tables` | `exact` |

## Sec. 5: why the contact events matter less

| Number as printed | Where | File | Command | Status |
| :-- | :-- | :-- | :-- | :-- |
| 0.17 per step, 0.10 (six policies) | Commanded correction | `results/model/fig3_scalars.json`: `gain_push1` holds 0.170 and 0.100 for the four VLAs | `model` writes them | `not from released files`: queries of the two WAMs |
| 0.14 to 0.17 per step | Commanded correction | | | `not from released files`: demonstrations |
| 0.19 to 0.02; 0.12 to 0.00; 0.08 of 0.18 | Commanded correction | `data/why/held_queries.csv.gz` | `why wrist-held table`, first block: the rows `all` 0.8-1.2 s, `rynn` and `cosmos` | `exact` |
| 12.6%, 26.5% | Slow tracking | none needed | `model` (line `controller`) | `exact` |
| 3.9%, 1.6% | Slow tracking | | | `not from released files`: hand position at every step |
| 94 to 98% | Slow tracking | `data/model/pushed_branches.csv.gz` | none: median `misalignment_cm / offset_cm` per policy over the approach pushes of size 1.0 with `same_object` = 1 and `steps_to_closure - exec_steps` from 2 to 9 | `exact` for the four VLAs |
| 52% against 95% | Closure timing | | | `not from released files`: whether a closure holds the object |
| 3 to 7 steps; 99%; 37%; 74 to 85% | Closure timing | `data/model/pushed_branches.csv.gz` | none: over the approach pushes of size 1.0 with `same_object` = 1 and `steps_to_closure - exec_steps` >= 1: median `closure_delay` per policy; mean `misalignment_cm / offset_cm` (capped at 3) at a delay of 0 to 2; share with a delay above 8; means at 9-16, 17-32 and more than 32 | `exact` |
| 98 to 100%; 32 to 93%; 7 to 22%; 68% | Closure timing | `data/why/probe_queries.csv.gz` | `why probe table`, block "Closures that still happen": the rows of the hand height in the robot state; 100 minus the rows with an image 0.4 s older, of the VLAs and of the WAMs; the pooled row of the object 3-4 cm sideways | `exact` |
| 48% of the queries (six policies) | Closed-loop model | `results/model/fig3_scalars.json`: `contact_share_last` holds 47.7% for the four VLAs | `model` writes it | `not from released files`: queries of the two WAMs |
| 3% against 12% | Closed-loop model | | | `not from released files`: hand position at every step |
| a = 0.126, b = 0.542, a' = 0.203, b' = 0.210 | Eq. 1 | `results/model/fig3_scalars.json` | writes: `model` (`controller.coefficients_closed_form`); call: `closed_loop.controller_coefficients()` | `exact` |
| 26.5%; 89.8% against 91.5%; 31.4% against 34.6%; within 5 pp | Closed-loop model | `data/model/`, `results/model/` | `model` | `exact` |
| 1.1 pp more (p = 0.57) | Closed-loop model | | | `not from released files`: closures of the two WAMs |
| about 91% | Closed-loop model | `data/model/` | none: mean of `model.export.branch_values()["model"]` over the approach pushes of the row above | `exact` |
| 24.4 and 12.1 pp less | Closed-loop model | | | `not from released files`: the model for swept push starts is not in the package |
| 55.9% against 54.9%; 15.1% against 25.0% | Closed-loop model | | | `not from released files`: model inputs of the two WAMs |
| 9.0 against 1.0 pp (p < 0.001); -2.0 pp at both times; 0.8 to 4.7 points | Loop interventions | `data/why/loop_branches.csv.gz` | `why loop table`: block "Doubled correction" (rows `all clusters` and `pi05`), and the drops of the block "No finger contact" | `exact` |
| nine of twelve; five of eight | Loop interventions | `results/figures/fig4_loop_interventions.csv` holds 24 values of Table S28 as printed | | `not from released files`: the model's failure changes of Table S28 |
| 6 to 14 points in the model without the contact term | Loop interventions | `results/model/gain.csv`, `contact.csv` | none: `closed_loop.share_left(n, curve(k), curve(p), e)` minus the same with `contact=None`, for `n` = 24 - e and 12 - e, with `k` the column `gain_oft` or `gain_pi05` and `p` the column `contact_share`: 14.4, 5.8, 11.6 and 9.6 points | `exact` |
| 0.16 to 0.18 per step | Origins of the parts | `results/model/fig3_scalars.json` | writes: `model` (`gain_push1[0].mean_by_policy`: 0.159 to 0.181) | `exact` for the four VLAs |
| 0.181 and 0.065; AUC of 0.97; 4.5% | Origins of the parts | | | `not from released files`: demonstrations |
| 12.8 and 27.2 pp | Origins of the parts | `results/figures/fig4_retraining.csv` holds 8 values of Table S33 as printed | | `not from released files`: retraining runs |
| 0.010 to 0.027 action units | Fixing at the grasp | `results/model/fig3_scalars.json`: `residual.learned_units` holds 0.014 and 0.027, the range of three policies | writes: `model`, from constants typed from Sec. S5.7 | `not from released files`: trained residuals (0.010 is the lower end over all six policies, Sec. S5.7) |
| at most 0.5 cm | Fixing at the grasp | same | writes: `model` (`residual.windows.approach.shift_at_learned_cm`: 0.51) | `exact` |
| 2.7 to 3.6 cm | Fixing at the grasp | | | `not from released files`: hand positions at the closures of the base runs |
| 5.7 to 7.7 and 1.0 to 1.3 standard deviations | Fixing at the grasp | | | `not from released files`: needed correction per failure (0.143 to 0.193 per step, Sec. S5.7) |
| 1.4 pp, 35.4 pp | Fixing at the grasp | `data/fixing/libero_10_rollouts_held_noise.csv.gz` | none: `cells, _ = fixing.analyze.analyze(rows)` on the rows of the set `held_noise` without evaluation 2 of GRASP2, then `fixing.analyze.pool(cells, "GRASP2/learned")` and `pool(cells, "FREE2/learned")` | `exact` with the default seed (see Known differences) |
| 24% against 77% | Fixing at the grasp | | | `not from released files`: training rollouts |
| every failure of the 2x2 design occurs at the second object | Fixing at the grasp | `data/fixing/libero_10_rollouts.csv.gz` | none: `base_stage` of the 352 base failures that have all four windows (set `main`) | `exact` |

Sec. 6 prints no result.

## Supplement

Covered: the released files give the printed values. Checked: compared with the printed table.

| Item | Covered | File | Command or call |
| :-- | :-- | :-- | :-- |
| Table S1 | yes, checked | `results/breaking/base_success.csv`; `exec_steps` of the branch rows | none: successes over runs per policy of `libero_10` |
| Table S2 | settings | constants of `nwyt/fixing/residual.py`, defaults of `fix` | `fix -h` |
| Table S3 | yes, checked | `results/fixing/pools.csv`, `positive_control.csv`, `cells_libero_10.csv` (`ALL/trained`) | none: read the files |
| Table S4 | three of four blocks, checked | `data/breaking/libero_10_branches.csv.gz` | none: `breaking.analyze.analyze(start_rows(rows), groups=[["oft", "pi0", "pi05", "groot"]])` on the rows of the four VLAs: all rows; tasks 0, 1, 4, 5, 6, 7; without the release starts whose `N` has `length - s <= exec_steps + 8`. The block without the starts that touch a fixture or the table is not covered |
| Table S5 | yes, checked | same | upper block: `break-analyze table`, also with `--size 0.5`; lower block: the analysis of tasks 0, 1, 4, 5, 6, 7 of Table S4 |
| Table S6 | partly, checked | same | none: outcome of `D0` and of `S` against `N` per start, zero-size pushes run per task; actions that differ are not covered |
| Table S7 | no | | |
| Table S8 | yes, checked | same | none: as 21.8 and 7.1 pp above, per policy and push size; means exact, intervals from new resamples |
| Table S9 | no | | |
| Table S10 | partly, checked | `data/model/pushed_branches.csv.gz` | none: loss by 1 cm bin of `offset_cm`; medians of `offset_cm`, `closure_delay` and `misalignment_cm`; share with a delay within 4 steps among the pairs that both close; "holds the object" is not covered |
| Table S11 | partly, checked | `data/breaking/libero_10_branches.csv.gz` | none: rollouts and success per phase and branch; subtasks and failure types are not covered |
| Table S12 | no | | |
| Table S13 | yes, checked | `results/breaking/cells_libero_*.csv`, `starts.csv`, `base_success.csv` | `break-analyze table` on each suite; late minus early: `B.pool(suite, "1.00", "Fl-Fe", policy)` |
| Table S14 | yes, checked | `results/breaking/cells_robocasa.csv`, `cells_robocasa_per_policy.csv` (rows per policy), `cells_robocasa365.csv`, `cells_simplerenv.csv`, `cells_vlabench.csv` | call: `B.pool()` |
| Table S15 | no | | |
| Table S16 | yes, checked | the same five files (statistics `<phase>\|loss_resampled`); shares from `data/breaking/<suite>_branches.csv.gz` | call: `B.pool()`; none: starts whose `S` and `N` differ |
| Table S17 | horizontal rows, checked | `data/breaking/libero_10_branches.csv.gz` | none: as 33.9 pp above; the other push types are not covered |
| Tables S18, S19 | yes, checked | `results/fixing/cells_libero_10.csv`, parts `all`, `heldout`, `train` | call: `F.pool(statistic, part)` |
| Table S20 | yes, checked | `results/fixing/cells_libero_10_finer.csv` | call: `F.finer_pool()` |
| Table S21 | yes, checked | `results/fixing/cells_libero_10_attempts.csv` | none: `stats.dersimonian_laird()` over the rows of a window, attempt and statistic |
| Table S22 | yes, checked | `results/fixing/cells_libero_10.csv` | call: `F.pool(statistic, part, keep=cells)` with the cells of one policy |
| Tables S23, S24 | no | | |
| Table S25 | yes, checked | `results/model/` | `model` |
| Table S26 | partly, checked | `data/model/pushed_branches.csv.gz`, `pushed_queries.csv.gz` | none: measured share and `model.export.branch_values()["model"]` by `closure_delay`; the variant with a delayed closure is not in the package |
| Table S27 | no | | |
| Table S28 | measured columns and the column Model of the share left, checked | `data/why/loop_branches.csv.gz`, `loop_queries.csv`; `results/model/gain.csv`, `contact.csv` | measured: `why loop table`; model: none: `closed_loop.share_left()` as for "6 to 14 points" above, also with 2 and 4 times `k` (16 values). The model's failure changes and the column +Delay are not covered (`results/figures/fig4_loop_interventions.csv` holds 24 of the printed values) |
| Table S29 | yes, checked | `results/why/exec_length_cells.json` (statistics per policy, execution length and task; the rows per start are not released) | `why exec-length pool` |
| Tables S30, S31 | partly | `data/fixing/libero_10_rollouts_held_noise.csv.gz` | learned column only |
| Table S32 | yes, checked | `data/why/probe_queries.csv.gz` | `why probe table` |
| Table S33 | no | `results/figures/fig4_retraining.csv`: 8 values as printed | |
| Tables S34-S38 | no | | |
| Table S39 | yes, checked | `results/breaking/cells_libero_10.csv` (statistics `<phase>\|delay_cost`, `H2`, `H2_approach`) | none: pool over the cells of the four VLAs or of one |
| Tables S40, S42 | no | | |
| Table S41 | yes, checked | `data/why/held_starts.csv` | `why wrist-held table`; the block of the six tasks: add `--tasks 0,1,4,5,6,7` |
| Table S43 | yes, checked | `results/realrobot/rollouts.csv` | `realrobot` |
| Fig. S1 | partly | panel a: `results/breaking/cells_libero_10.csv`; panel c, free motion: Table S8; panel b is not covered | no drawing code |
| Fig. S2 | yes, losses checked | `data/breaking/libero_10_sweep_branches.csv.gz`, `results/breaking/sweep_libero_10.csv` | `break-analyze sweep`; no drawing code |
| Fig. S3 | values, checked | Tables 3, S20, S21, S22; share of first attempts: `data/fixing/libero_10_windows.csv.gz` | no drawing code |
| Fig. S4 | partly | panel a: `results/model/gain.csv` (not checked); panel b: `data/why/held_queries.csv.gz`, first block of `why wrist-held table` (the values printed in Sec. S5.1 checked); panel c is not covered | no drawing code |
| Fig. S5 | partly | panel c: Table S39; the other panels are not covered | no drawing code |
| Fig. S6 | values, checked | `results/realrobot/rollouts.csv` | `realrobot`; no drawing code |

Text of the supplement, where checked against the released files: Sec. S3.1 (phase contrasts: `break-analyze table`,
`B.pool()`); Sec. S3.10, push timing (`break-analyze sweep`); Secs. S4.1 and S4.4 (`fixing_tables`, `F.pool()`,
`F.finer_pool()`); Sec. S5.2 (steady share at other stiffness and control rates: `controller.other_controllers` of
`fig3_scalars.json`); Sec. S5.4 (k and p per bin: `gain.csv`, `contact.csv`; start groups and push 0.5:
`failure_group.csv`, `failure_push05.csv`; k from the probes: `fig3_offset.csv`); Sec. S5.7 (5.8, 19.0 and 9.7 cm
per unit and the two ranges per window derived from them: `residual.windows` of `fig3_scalars.json`; `model`
computes them from the printed, rounded 0.014, 0.027, 2.7 and 3.6, and they print as in the paper); Secs. S5.1 and
S6.2 (`why wrist-held table`), S5.5 (`why exec-length pool`), S5.6 (`why loop table`) and S5.8 (`why probe table`),
with the two intervals listed in [why.md](why.md) that differ in the third decimal; Sec. S7 (`realrobot`).

## Known differences

- **Size of the learned residual (Sec. 5).** The main text gives 0.010 to 0.027 action units, the range over the six
  policies (Sec. S5.7). The repository holds 0.014 to 0.027, the range over OpenVLA-OFT, π0.5 and RynnVLA-002 of the
  same section, as constants of `nwyt/model/export.py`; Fig. 3d draws this band. "At most 0.5 cm" uses the upper
  end. The trained residuals themselves are not released.
- **Exploration held in one direction (Sec. 5): 1.4 pp and 35.4 pp.** The learned rescue per cell is exact (GRASP2:
  -2.3, -8.1, +3.8, +8.5 pp; FREE2: -2.0, +71.4, +15.7, +55.3 pp). The pool over the four cells weights them by
  bootstrap standard errors, and those of the paper's analysis are not stored. `analyze()` gives 1.41 and 35.40 pp
  with its default seed, and 1.32 to 1.48 pp and 35.33 to 35.43 pp over the seeds 0 to 7: three of the eight seeds
  print 1.3 or 1.5, two print 35.3.
- **Fixing from the rollouts.** `fix-analyze table` and `paper recompute` give every per-cell estimate exactly. The
  intervals, p values and standard errors per cell come from another order of resamples (largest differences on all
  initial states: interval end 0.056, p 0.033, standard error 0.0043, as fractions), and the pools weight the cells
  by these standard errors. `fix-analyze table` prints, with the paper's value in brackets: Table 3, FREE1 untrained
  25.1 (25.0), GRASP1 learned +4.7 (+4.6), CARRY1 untrained 8.2 (8.3); Sec. 4.2, learned grasp minus free motion
  -10.4 (-10.3), FREE2 minus FREE1 +7.6 (+7.7), p 0.86 (0.84) and p 0.12 (0.14); interval ends by up to 0.2 pp.
- **Held-out half.** `fix-analyze table --split heldout` pools the 13 cells that pass the positive control on that
  half. The paper pools the 15 cells that pass on all initial states: `F.pool(statistic, "heldout")`.
- **RoboCasa per policy.** `break-analyze table data/breaking/robocasa_branches.csv.gz` and `cells_robocasa.csv` give
  6.5 pp (p = 0.041) for Cosmos Policy and p = 0.56 for GR00T N1.6, against 6.6 pp (p = 0.04) and p = 0.55 in the
  paper. The paper's values per policy come from an analysis of each policy alone, stored in
  `cells_robocasa_per_policy.csv`: the same estimates per cell with other resamples (`analyze()` on the rows of one
  policy; Cosmos Policy with `sizes=[1.0, 0.5]`).
- **RoboCasa365 from the rows.** `break-analyze table data/breaking/robocasa365_branches.csv.gz` prints p = 0.014 for
  A-G, against 0.013: the stored analysis resampled the cells in the order π0, π0.5, GR00T N1.6. Estimates are
  identical.
- **VLABench from the rows.** `break-analyze table data/breaking/vlabench_branches.csv.gz` analyses both sizes of
  the held push `H2_*` in one run and prints 6.5 pp at the grasp and 10.9 pp for A-G, against 6.4 and 11.0 in
  Table 1, whose analysis ran one size at a time: the same estimates per cell with other resamples. `--push P`
  analyses the push removed after the second step (6.2 and 3.3 pp).
- **Order of resamples in breaking.** The resamples of a cell depend on the cells analysed before it. With another
  grouping the estimates per cell stay the same and pooled values move in the first decimal: the 33.9 pp of Sec. 4.1
  is 33.8 to 33.9 pp over the orders of the four VLAs, and the intervals of Tables S4, S5 and S17 move by 0.1 pp.
- **p values with two decimals.** The paper prints p = 0.04 (Sec. 4.1) and p = 0.09, 0.08 and <= 0.03 (Sec. 4.3);
  the unrounded values are 0.0404, 0.0857, 0.0764 and 0.0267.
- **Push timing (Sec. S3.10, Fig. S2).** `break-analyze sweep` gives every loss exactly; the ends of the intervals
  differ from the printed ones by up to 0.5 pp (new resamples).
