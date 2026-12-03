# results/figures/

The data that `python -m nwyt paper figures` draws Figures 1, 2 and 4 from. Figure 3 is drawn from
[`results/model/`](../model/), the output of `python -m nwyt model`.

## Figure 1

| File | Content |
| :-- | :-- |
| `fig1_values.csv` | the bars and dots; 58 rows |
| `fig1_episode.json` | the episode of the frames (OpenVLA-OFT, LIBERO-Long task 0, initial state 0): step of each frame, the object nearest to the hand and its distance, camera, crop |
| `fig1_frame_<phase>.png` | the five frames (825 x 626 px), simulator renders |

Columns of `fig1_values.csv`:

| Column | Content |
| :-- | :-- |
| `row` | `breaking`: success lost to a push of size 1.0 on LIBERO-Long; `fixing`: learned rescue, first object |
| `phase` | `free`, `approach`, `grasp`, `carry`, `release` |
| `window` | fixing: the window of the phase (`FREE1`, `APP1`, `GRASP1`, `CARRY1`, `REL1`) |
| `scope` | `pooled` (the bar) or a policy (a dot) |
| `value_pp` | percentage points, unrounded |

The pooled breaking values are the row `all` of Table 2; the breaking dots are its rows per policy. The pooled fixing
values are the column "learned" of Table 3; `APP1`, the window centered 0.4 s before the first closure, is printed in
Sec. S4.1 and Table S21 (+7.8 pp). The dots of the fixing row are pools over the cells of one policy and are not
printed in the paper. Every value follows from `results/breaking/cells_libero_10.csv` and `results/fixing/`.

## Figure 2

| File | Content |
| :-- | :-- |
| `fig2_episode.csv` | the branches of the four starts of one run (OpenVLA-OFT, LIBERO-Long task 0, initial state 0); 36 rows |
| `fig2_frames.json` | frame file by branch and step; the pushed branch shown (`P4_+y_1.00` of the approach start); the box of the gripper's base plate on the two frames of the first re-observation |
| `fig2_frame_<branch>_s<step>.png` | the frames, from the policy's third-person camera |

Columns of `fig2_episode.csv`: those of the branch tables of the data package (`breaking/README.md`: `suite` ...
`length`), and `offset_cm`, the horizontal distance between the hand of the pushed and of the unpushed branch at the
first re-observation.

## Figure 4

| File | Content |
| :-- | :-- |
| `fig4_loop_interventions.csv` | panel a: change of the failure after an approach push (pp) when one part of the loop is changed, in the closed-loop model (`model_pp`) and measured (`measured_pp`); values of Table S28 as printed |
| `fig4_retraining.csv` | panel b: OpenVLA-OFT fine-tuned with recovery segments, change (pp) against the same recipe without segments, per training seed; values of Table S33 as printed |

`intervention`: `correction_x2` (the commanded correction doubled), `stiffness_300`, `stiffness_600` (controller
stiffness; 150 in LIBERO). `push_start_s`: start of the push before the first closure, in seconds. `group`,
`segments`: `R1` with segments in which the gripper waits until the hand is aligned (`wait`), `R2` with the same
pushes and a gripper that closes at once (`no_wait`). The measured loop interventions follow from the data package
(`why/loop_branches.csv.gz`, `python -m nwyt why loop table`); the retraining runs are not released.
