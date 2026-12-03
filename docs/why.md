# How the policies correct a push: four experiments on LIBERO

Paper: Sec. 5; Secs. S5.1, S5.5, S5.6, S5.8, S6.2; Tables S28, S29, S32, S41; Fig. 4a (measured values).

| Experiment | Paper | Command | What it runs |
| :-- | :-- | :-- | :-- |
| Wrist image held | Secs. S5.1, S6.2, Table S41 | `python -m nwyt why wrist-held` | from every start of the breaking measure, branches whose queries in the 8 steps after the chunk receive the wrist image of the start |
| Execution length | Sec. S5.5, Table S29 | `python -m nwyt base --exec-steps`, `break`, `why exec-length` | the breaking measure with fewer executed actions per query |
| Loop interventions | Sec. S5.6, Table S28, Fig. 4a | `python -m nwyt why loop` | correction times 2 or 4, controller stiffness 300 or 600, finger-target collisions off, from starts 1.2 s and 0.6 s before the first closure |
| Single-query probes | Sec. S5.8, Table S32 | `python -m nwyt why probe` | one policy query from a restored state after moving the object, changing the hand position in the robot state, or replacing an image by an older one |

## Setup

Nothing beyond the environments of [setup.md](setup.md): LIBERO and a policy with an entry in
`configs/machine.toml`. Every experiment starts from a base run (`python -m nwyt base`) and uses its renderer.
The experiments use four commands of the LIBERO adapter (`nwyt/envs/libero_edit.py`): controller stiffness,
collision bits between the fingers and one object, moving an object without a physics step, and drawing the scene
again. Another benchmark's adapter has to provide `EnvAdapter.command` to run them; the toy world does.

The paper ran them on LIBERO-Long with these policies and tasks (50 official initial states per task):

| Experiment | Policies | Tasks |
| :-- | :-- | :-- |
| Wrist image held | four VLAs; Cosmos Policy and RynnVLA-002 for the gain | 0-9; the two WAMs 0, 6, 8 |
| Execution length | OpenVLA-OFT 8, 4, 1 actions; π0.5 5, 2, 1; RynnVLA-002 10, 5, 1 | 0, 1, 4, 6, 7 |
| Loop interventions | OpenVLA-OFT, π0.5, RynnVLA-002 (no finger contact: the first two) | 0, 1, 4, 6, 7 (π0.5: 0, 1, 4 and initial states 0-29 of 6) |
| Single-query probes | six policies | 0, 6, 8; 25 initial states (the two WAMs 15) |

## Commands

```bash
P=envs/main/bin/python
B=runs/base/oft_libero_10_t0.pkl          # python -m nwyt base --policy oft --suite libero_10 --task 0 ...
```

**Wrist image held.** The branches `W`, `PW4_<dir>_<size>` and `WZ` are added to the start files of a cell of
`break`, which must hold `N` and the pushed branches. Do not run it while `break` writes to the same cell.

```bash
$P -m nwyt break --base $B --cell runs/break/libero_10/oft_t0 --gpu 0
$P -m nwyt why wrist-held run   --base $B --cell runs/break/libero_10/oft_t0 --gpu 0
$P -m nwyt why wrist-held rows  runs/break --out runs/why/held
$P -m nwyt why wrist-held table runs/why/held
```

`--check all` adds `WZ` (nothing held, same code path) to every start; the default is 2% of the starts. `--keys`
names the entries of the observation that are held (default `wrist`). `break-analyze rows` lists the added branches
(`W` and `PW4_*` with `feedback` = `held`); `break-analyze table` does not use them.

**Execution length.** Base runs and `break` for every execution length, the official one included, each in its
own folder; then one analysis over them.

```bash
for E in 8 4 1; do
  $P -m nwyt base  --policy oft --suite libero_10 --task 0 --exec-steps $E --gpu 0 --out runs/exec/base/oft_e${E}_t0.pkl
  $P -m nwyt break --base runs/exec/base/oft_e${E}_t0.pkl --cell runs/exec/e$E/libero_10/oft_t0 \
        --phases free,approach --zcheck frac:0.05 --gpu 0
done
$P -m nwyt why exec-length rows  runs/exec --out runs/exec
$P -m nwyt why exec-length table runs/exec --official 8 --cells runs/exec/exec_cells.json
```

With fewer than four actions per query a push covers the next four actions of the unpushed branch (this is what
`break` does for any base run). `table --cells` also writes the per-task statistics; `pool` prints the table from
such a file.

**Loop interventions.**

```bash
$P -m nwyt why loop run   --base $B --cell runs/why/loop/libero_10/oft_t0 --gpu 0
$P -m nwyt why loop rows  runs/why/loop --out runs/why/loop/loop_branches.csv.gz --queries runs/why/loop/loop_queries.csv.gz
$P -m nwyt why loop table runs/why/loop/loop_branches.csv.gz --queries runs/why/loop/loop_queries.csv.gz
```

A start runs 28 branches: `N`, four pushes, 8 with the amplified correction, 2 + 8 with the stiffer controller,
1 + 4 without finger contact (`--changes correction,stiffness,contact` selects the groups). On 10% of the starts
(`--checks`) it also runs the neutral changes `C1_P4_+x_1.00`, `K150_N`, `F0_N`, and on 2% (`--zcheck`) the zero
push `Z`. `--compare <cell of break --sweep=-24:-12:12>` compares `N` and the pushed branches with that cell's
start files. A job that stops is continued by the same command; a start whose
branches are incomplete is run again.

**Single-query probes.**

```bash
$P -m nwyt why probe run   --base $B --out runs/why/probe --inits 0-24 --gpu 0
$P -m nwyt why probe rows  runs/why/probe --out runs/why/probe/probe_queries.csv.gz
$P -m nwyt why probe table runs/why/probe/probe_queries.csv.gz
```

The two WAMs were probed with `--taus 2.0,1.6,1.2,0.8,0.4,0.2 --gain-cm 2 --side-cm 2,4 --height-cm=-2,2
--state-height-cm=-2,2 --inits 0-14`. An option value that starts with a minus sign needs the `=` form.

## Checks to read first

- `wrist-held`: `WZ` repeats `N` (line "WZ (nothing held)" of `table`).
- `loop`: the neutral changes repeat their unchanged branch (last line of `table`; `run` prints a warning when one
  does not), and with `--compare` the summary counts the starts whose `N` and pushed branches repeat the sweep's.
- `probe`: the unchanged query at a query step repeats the base run's chunk (first lines of `table`; `run` prints
  the largest difference per initial state).
- `exec-length`: the zero push repeats `N` (printed per execution length).

If a check fails, the policy is not deterministic given its seed or the simulator does not restore exactly on the
machine ([extend.md](extend.md)); differences between branches then mix the change with noise.

## The paper's numbers from the released rows

```bash
python -m nwyt why wrist-held  table data/why --policies oft,pi0,pi05,groot                       # Table S41 (a), (b); gains of Sec. S5.1
python -m nwyt why wrist-held  table data/why --policies oft,pi0,pi05,groot --tasks 0,1,4,5,6,7   # six bit-exact tasks
python -m nwyt why loop        table data/why/loop_branches.csv.gz --queries data/why/loop_queries.csv --groups "oft,pi05;rynn"   # Table S28 (Meas.), Sec. S5.6
python -m nwyt why probe       table data/why/probe_queries.csv.gz                                # Table S32
python -m nwyt why exec-length pool  results/why/exec_length_cells.json                           # Table S29
```

- Table S41 and Table S28 (measured shares, failures, changes) come out with the printed intervals; so do the
  no-contact shares and drops, the pooled change under the doubled correction (resampled and DerSimonian-Laird),
  the clipped shares, and the realized correction with and without finger contact (0.011, 0.111 [0.045, 0.185]).
  `--groups` gives the two VLAs and RynnVLA-002 their own resampling generators, as in the paper's analysis; without
  it the intervals of RynnVLA-002 differ in the last digit.
- Table S32 comes out in every cell. Table S29 comes out from the per-task statistics; the rows per start of the
  execution-length runs are not part of the data package.
- Two intervals differ from the paper in the third decimal because they were drawn with another resampling order:
  the cost of the held image for starts first re-observed 0.5-1.25 s before the closure (+6.7 [+1.6, +11.6] against
  [+1.5, +11.7]) and the commanded gain without finger contact as a share of that with it (0.957 [0.908, 1.015]
  against [0.906, 1.014]). The estimates are the same.
- Not computed here: the columns "Model" and "+Delay" of Table S28 (the closed-loop model with a gain factor, a
  stiffer controller or without the contact term), and the analyses of "What holds the correction back".

## What to expect from a short run

Measured with OpenVLA-OFT on LIBERO-Long task 0, 10 initial states, `--render gpu`, 8 environment workers, one job
per GPU on a machine that other jobs shared. The policy process used 21.5 GB of GPU memory in every run.

| Run | Work | Minutes |
| :-- | :-- | --: |
| `why wrist-held run --check all` | 39 starts, 234 branches | 15.4 |
| `why loop run --checks all --zcheck all` | 20 starts, 640 branches, in four jobs | 60.4 |
| `why probe run --gain-cm 1,2,4` | 10 initial states, 3,715 queries | 5.3 |
| `base --exec-steps 4 --fixed 10` | 10 episodes and the replay checks | 3.9 |
| `break --phases free,approach --zcheck all`, 4 actions per query | 20 starts, 120 branches | 17.9 |
| `base --exec-steps 1 --fixed 3 --checks 2` | 3 episodes and the replay checks | 10.5 |
| `break --phases approach --zcheck all`, 1 action per query | 1 start, 6 branches | 7.4 |

`why probe run` with `--render cpu` (3 initial states, 858 queries): 2.4 min, of which 33 s for the simulator.

- `WZ` repeated `N` in 39 of 39 starts; the held queries were the queries of steps s+e to s+e+7 in all 195 branches.
- Every neutral change repeated its unchanged branch (80 of 80), and `N` and the pushed branches repeated those of
  `break --sweep` in 20 of 20 starts.
- 43 of 43 unchanged probe queries at query steps repeated the base run's chunk (11 of 11 with `--render cpu`).
- Unpushed closures: a median of 20 and 16 steps after the start at stiffness 300 and 600 against 24 at 150
  (start 1.2 s before the closure), 10.5 and 9.5 against 12 (0.6 s); the paper has 20, 16 and 11, 9.
- Share of the offset left at the closure, 1.2 s / 0.6 s: unchanged push 0.74 / 1.04, correction times 2
  0.41 / 0.98, times 4 0.64 / 0.88. The paper's rows of the same policy, task and initial states give
  0.70 / 1.06, 0.41 / 0.99 and 0.52 / 0.92.
- Gain of the object-move probe, moves of 1-2 cm: 0.128, 0.131 and 0.130 at 1-1.6 s, 0.4-0.8 s and 0.1-0.3 s; hand
  moved in the robot state 0.000.

Ten initial states of one task cannot reproduce a pooled number. A failure change from them has an interval of
plus or minus 10 to 20 pp, and the cost of the held image one of plus or minus 20 pp. Episodes also differ between
machines: against the paper's rows of the same starts, 84% of the loop branches had the same outcome, and 99% of
the closure-probe queries gave the same answer.

## Files

| File | Written by | Content |
| :-- | :-- | :-- |
| `<cell>/<phase>_i<NN>.pkl.gz` | `wrist-held run` | the start file of `break`, with `W`, `PW4_*`, `WZ` added; each added branch stores the held query steps and the target object |
| `<cell>/t-24_i<NN>.pkl.gz`, `t-12_i<NN>.pkl.gz` | `loop run` | all branches of a start; per branch the commanded and the executed actions, the privileged state, contacts, and the steps at which its change began and ended |
| `<cell>/scene_<name>.json` | `loop run` | finger and object geoms, their collision bits and the bits that switch the finger-target pairs off, controller gains |
| `<out>/<policy>_t<task>/i<NN>.json`, `.npz` | `probe run` | one row per query; the first 16 actions of every predicted chunk |
| `held_starts.csv`, `held_queries.csv.gz`, `loop_branches.csv.gz`, `loop_queries.csv.gz`, `probe_queries.csv.gz`, `exec_starts.csv`, `exec_base.csv` | the `rows` steps | the tables of `data/why/README.md` |
