<div align="center">

<img src="assets/banner.png" alt="Not Where You Think: success lost to a push of the hand, by when the push starts" width="100%">

<h2 align="center">Not Where You Think: Which Steps Matter to Robot Policies</h2>

<p align="center">
  <b>Haoyun Yang</b><sup>1,2</sup>&emsp;
  <b>Ziheng Huang</b><sup>1,3</sup>&emsp;
  <b>Ruixi Zhou</b><sup>1</sup>&emsp;
  <b>Junhao Wu</b><sup>1,4</sup>&emsp;
  <b>Xueyang Zhou</b><sup>1,5</sup>&emsp;
  <b>Yi Ding</b><sup>1</sup>&emsp;
  <b>Yongchao Chen</b><sup>1,*</sup>
</p>

<p align="center">
  <sup>1</sup>Tsinghua University&emsp;
  <sup>2</sup>Chongqing University&emsp;
  <sup>3</sup>Zhejiang University<br>
  <sup>4</sup>Dalian University of Technology&emsp;
  <sup>5</sup>Huazhong University of Science and Technology<br>
  <sup>*</sup>Corresponding author
</p>

<h3 align="center">
  <a href="https://arxiv.org/abs/2612.03212">Paper</a> |
  <a href="https://not-where-you-think.github.io/">Project Page</a> |
  <a href="https://not-where-you-think.github.io/#film">Video</a> |
  <a href="https://huggingface.co/datasets/FlowerNeverFade/Not-Where-You-Think">Data</a>
</h3>

<p align="center">
  <a href="https://www.python.org/"><img alt="Python 3.8+" src="https://img.shields.io/badge/Python-3.8%2B-475569?style=flat-square&logo=python&logoColor=white&labelColor=64748b" height="22"/></a>&nbsp;
  <a href="LICENSE"><img alt="License MIT" src="https://img.shields.io/badge/License-MIT-475569?style=flat-square&labelColor=64748b" height="22"/></a>&nbsp;
  <a href="https://arxiv.org/abs/2612.03212"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2612.03212-475569?style=flat-square&labelColor=64748b" height="22"/></a>&nbsp;
  <a href="https://not-where-you-think.github.io/"><img alt="Project page" src="https://img.shields.io/badge/Project-Page-475569?style=flat-square&labelColor=64748b" height="22"/></a>
</p>

</div>

> A common assumption in robot learning is that the steps that matter are the contact events: the grasp and the release.
> For closed-loop vision-language-action models and world action models it does not hold: an error costs the most
> during the approach before contact, and a correction is hardest to learn at the grasp.

<p align="center">
  <img src="assets/teaser.png" alt="Assumed vs. measured: cost of an error and what a correction can learn, per phase" width="100%">
</p>

<p align="center"><em>Five phases of one LIBERO-Long episode (OpenVLA-OFT). Upper bars: success lost when the hand is pushed by about 4 cm at each phase (4 VLAs and 2 WAMs × 10 tasks; –: no pushes were made while carrying). Lower bars: failures rescued by a residual trained with RL to act only in one 0.8 s window, beyond those an untrained residual rescues (first object, 5 policies × 3 tasks).</em></p>

- **Breaking** measures what an error costs. Two branches from the same saved simulator state share the policy's noise and differ only by a brief horizontal push of the hand; the difference in their success is the cost of a push at that phase.
- **Fixing** measures what a correction can recover. The policy is frozen; a small residual trained with RL may change the actions only inside one 0.8 s window.
- On LIBERO-Long, pooled over six policies, a push of about 4 cm costs **34.1 pp** of success during the approach and **13.6 pp** at the grasp (difference 20.1 pp, p < 0.001). Across eight task suites from four benchmarks the approach costs significantly more than the grasp on six.
- A correction trained at the grasp learns to rescue **10.3 pp** fewer failures than one trained in free motion (p < 0.001).
- The cause is in the closed loop: after a push the hand recovers at most 3.9% of the offset per control step, and the gripper closes without waiting for alignment. A model built from these measured parts predicts 31.4% failure after an approach push; the runs give 34.6%.

This repository holds the code of both measures and the results of the paper.

| Use | Needs | Start at |
| :-- | :-- | :-- |
| [1. Run breaking and fixing](#1-breaking-and-fixing-on-libero) on LIBERO with a released policy | one GPU with 24 GB | [Quick start](#-quick-start) |
| [2. Run breaking on another benchmark](#2-other-benchmarks): RoboCasa, RoboCasa365, SimplerEnv, VLABench | the environments of that benchmark | [docs/robocasa.md](docs/robocasa.md), [docs/benchmarks.md](docs/benchmarks.md) |
| [3. Measure your own policy or benchmark](#3-your-own-policy-or-benchmark) | two small interfaces | [docs/extend.md](docs/extend.md) |

## ⚡ Quick start

The breaking measure on one task: OpenVLA-OFT on LIBERO-Long task 0. Requirements: Linux on x86-64, an NVIDIA GPU with 24 GB, `git`, [`uv`](https://docs.astral.sh/uv/) and EGL ([docs/setup.md](docs/setup.md)).

```bash
git clone https://github.com/FlowerNeverFade/Not-Where-You-Think.git
cd Not-Where-You-Think
scripts/setup_main.sh        envs/main          # orchestrator, residual training, analysis
scripts/setup_sim_libero.sh  envs/sim  src      # LIBERO on robosuite 1.4.1, MuJoCo 3.2.3 (Python 3.8)
scripts/setup_oft.sh         envs/oft  src      # OpenVLA-OFT (Python 3.10, torch 2.7.1)
envs/oft/bin/huggingface-cli download moojink/openvla-7b-oft-finetuned-libero-10 \
    --local-dir checkpoints/openvla-7b-oft-finetuned-libero-10                  # 15 GB
sed "s#/path/to#$PWD#g" configs/machine.example.toml > configs/machine.toml
envs/main/bin/python -m nwyt doctor --run oft   # checks interpreters, drawing devices and the checkpoint

P=envs/main/bin/python
$P -m nwyt base  --policy oft --suite libero_10 --task 0 --gpu 0 --out runs/base/oft_libero_10_t0.pkl
$P -m nwyt break --base runs/base/oft_libero_10_t0.pkl --cell runs/break/libero_10/oft_t0 --gpu 0
$P -m nwyt break-analyze rows  runs/break --out runs/break/branches.csv.gz
$P -m nwyt break-analyze table runs/break/branches.csv.gz
```

`base` records the unpushed episodes of the 50 official initial states with a snapshot before every step. `break` picks one start per phase and initial state and runs the unpushed branch and the four pushed ones from each. The last command prints the success lost to a push in each phase: free motion, approach, grasp, release.

On one NVIDIA L40S the three environments build in 3 minutes, `base` takes 12 to 15 minutes and `break` 64 to 90 minutes; OpenVLA-OFT needs 21.5 GB of GPU memory. `base --fixed 10` with `break --inits 0-9` runs ten initial states instead of fifty.

## 1. Breaking and fixing on LIBERO

Simulator and policies need different Python environments, so each runs in its own process: one orchestrator, a pool of environment workers, one policy worker. [docs/setup.md](docs/setup.md) builds the three environments for LIBERO and OpenVLA-OFT with `uv`; [docs/policies.md](docs/policies.md) covers the other five policies of the paper.

**Breaking** is the run of the quick start. `break --mags 0.5,1.0 --delayed --resample` adds the other branches of the paper (the smaller push, delayed feedback, and new policy noise for policies that draw noise), `--sweep -30:6:2` the push-timing sweep, `--pushes +z:1.0,-z:1.0` other push types.

**Fixing** on the same task needs failures, so the pool is extended until it holds 40:

```bash
P=envs/main/bin/python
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

On one NVIDIA L40S the fixing loop above (five windows, trained and untrained) takes 6.3 hours. A fresh run of this cell on another GPU model than the paper's gave 26.0 / 40.0 / 6.0 / 3.7 pp of loss (free, approach, grasp, release) against 26.5 / 41.5 / 9.0 / 3.2 pp in the released results, with 93% of the branches ending as released; a residual trained in the free-motion window learned to rescue 31.0 pp more failures than an untrained one, and one trained in the grasp window 2.4 pp (released cell: 15.5 and -10.9 pp). On the GPU model of the paper's runs the released rows come out exactly: 1,006 of 1,006 branches of two cells of LIBERO-Goal and LIBERO-Spatial. [docs/running.md](docs/running.md) has every command, the cost table and what repeats exactly: on one machine, across CPUs, and across GPU models.

The experiments of Sec. 5 on how a policy corrects a push (held wrist image, execution length, loop interventions, single-query probes) are `python -m nwyt why` ([docs/why.md](docs/why.md)).

## 2. Other benchmarks

`base`, `break` and `break-analyze` run the breaking measure on four more suites. Each has its own simulator environment and policy workers, and a task is given by name. The fixing measure runs on LIBERO only.

| Benchmark | Policies | Setup, commands, checks |
| :-- | :-- | :-- |
| RoboCasa | Cosmos Policy, GR00T N1.6 | [docs/robocasa.md](docs/robocasa.md) |
| RoboCasa365 | π0, π0.5, GR00T N1.6 | [docs/robocasa.md](docs/robocasa.md) |
| SimplerEnv (WidowX) | GR00T N1.7 | [docs/benchmarks.md](docs/benchmarks.md) |
| VLABench | π0, π0.5 | [docs/benchmarks.md](docs/benchmarks.md) |

## 3. Your own policy or benchmark

Both measures need two things from you:

- a **policy worker**: `info()` and `infer(observations) -> action chunks`, where an observation's actions depend only on the observation and its seed ([`nwyt/policies/base.py`](nwyt/policies/base.py); [`nwyt/policies/toy.py`](nwyt/policies/toy.py) is a complete one in 93 lines);
- an **environment adapter**: one task with `reset`, `step`, `success`, `snapshot` / `restore` that repeat exactly, and the privileged state the phase rules read ([`nwyt/envs/base.py`](nwyt/envs/base.py); [`nwyt/envs/toy.py`](nwyt/envs/toy.py) is a complete one in 172 lines).

Register them in `configs/machine.toml` and every command above works on them. [docs/extend.md](docs/extend.md) has the checklist, including the two checks that tell whether paired branches are valid for your setup: the zero push must repeat the unpushed branch, and a re-run from a snapshot must repeat the base run.

The toy policy and the toy world run the whole pipeline of both measures on the CPU (numpy for breaking, PyTorch for fixing); the tests use them:

```bash
pip install -e ".[fix,paper,test]"          # torch, scipy, matplotlib, pytest
python -m pytest tests                      # a few minutes: phase rules, statistics, tables, toy pipeline
```

## 📊 Results

Breaking across benchmarks (Table 1 of the paper): success lost (pp) to a push of about 4 cm during the approach (A), at the grasp (G) and at the release (R; –: too few starts). Base: success without a push; A−G, A−F: approach minus grasp and minus free motion, each pooled on its own; *p* is for A−G.

| Benchmark | Policies | Base | A | G | R | A−G | *p* | A−F |
| :-- | :-- | --: | --: | --: | --: | --: | --: | --: |
| LIBERO-Long | 4 VLAs, 2 WAMs | 91% | **34.1** | 13.6 | 7.3 | 20.1 | <0.001 | 25.7 |
| LIBERO-Spatial | 4 VLAs, 2 WAMs | 98% | **24.6** | 5.6 | 15.5 | 18.7 | <0.001 | 20.2 |
| LIBERO-Object | 4 VLAs, 2 WAMs | 97% | **23.7** | 4.5 | 3.5 | 18.5 | <0.001 | 16.1 |
| LIBERO-Goal | 4 VLAs, 2 WAMs | 96% | **26.2** | 5.2 | 18.2 | 21.1 | <0.001 | 10.2 |
| RoboCasa | Cosmos Policy, GR00T N1.6 | 63% | **12.6** | 9.3 | 1.2 | 2.5 | 0.21 | 10.2 |
| RoboCasa365 | π0, π0.5, GR00T N1.6 | 57% | **7.4** | 4.8 | 3.1 | 2.3 | 0.013 | 4.2 |
| SimplerEnv | GR00T N1.7 | 62% | **8.1** | 4.4 | – | 3.8 | 0.43 | 12.9 |
| VLABench | π0, π0.5 | 42% | **18.6** | 6.4 | – | 11.0 | <0.001 | 15.7 |

<sub>The per-cell statistics behind the tables and figures of the paper are in [`results/`](results/); one row per branch, rollout and policy query, and the real-robot videos, are in the data package ([docs/data.md](docs/data.md)). [docs/reproduce.md](docs/reproduce.md) lists the file and the command behind each number.</sub>

## 🗂️ Repository structure

```text
Not-Where-You-Think/
├── nwyt/
│   ├── phases.py  seeds.py  stats.py    # phase rules, seeds, bootstrap and random-effects pooling
│   ├── base_run.py                      # unpushed episodes with a snapshot before every step
│   ├── breaking/                        # paired pushed and unpushed branches; loss per phase
│   ├── fixing/                          # residual, GRPO, training confined to one window; rescue per window
│   ├── why/                             # held wrist image, execution length, loop interventions, probes (Sec. 5)
│   ├── model/                           # the closed-loop model of Sec. 5
│   ├── runtime/                         # worker pools and the rollout engine both measures share
│   ├── envs/                            # adapter interface, LIBERO with exact snapshots, other benchmarks, toy world
│   ├── benchmarks/                      # phase rules and pushes of the benchmarks other than LIBERO
│   ├── policies/                        # worker interface, the policies of the paper, toy policy
│   └── paper/                           # tables and figures of the paper from results/
├── results/                             # per-cell statistics, figure data, manifest of the data package
├── configs/                             # links.toml, machine.example.toml
├── envs/  scripts/                      # pinned requirements and setup scripts of each environment
├── docs/                                # setup, running, policies, benchmarks, robocasa, why, extend, data, reproduce
├── tests/                               # CPU tests, including the whole pipeline on the toy world
└── assets/                              # images of this README, the font of the figures
```

## 📚 Documentation

| Document | Content |
| :-- | :-- |
| [Setup](docs/setup.md) | The three environments for LIBERO and OpenVLA-OFT, `configs/machine.toml`, rendering on the GPU or on the CPU |
| [Running](docs/running.md) | Every command of the two measures with its options, the files it writes, measured time and GPU memory |
| [Policies](docs/policies.md) | The six policies: upstream code, checkpoints, setup of each, how each worker follows the authors' evaluation |
| [Benchmarks](docs/benchmarks.md) | The breaking measure on VLABench and SimplerEnv: setup, commands, checks |
| [RoboCasa](docs/robocasa.md) | The breaking measure on RoboCasa and RoboCasa365: setup, commands, checks |
| [Why](docs/why.md) | The experiments of Sec. 5: held wrist image, execution length, loop interventions, single-query probes |
| [Extend](docs/extend.md) | A new policy, a new benchmark; the checks to run first |
| [Data](docs/data.md) | The data package: files, columns, sizes |
| [Reproduce](docs/reproduce.md) | Each table, figure and number of the main text: file, command, and how far it reproduces |

## 📝 Citation

```bibtex
@misc{yang2026notwhere,
  title         = {Not Where You Think: Which Steps Matter to Robot Policies},
  author        = {Yang, Haoyun and Huang, Ziheng and Zhou, Ruixi and Wu, Junhao and Zhou, Xueyang and Ding, Yi and Chen, Yongchao},
  year          = {2026},
  eprint        = {2612.03212},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.03212}
}
```

## 🙏 Acknowledgements

The measures run on [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) (on [robosuite](https://github.com/ARISE-Initiative/robosuite) and [MuJoCo](https://github.com/google-deepmind/mujoco)), [RoboCasa](https://github.com/robocasa/robocasa), [SimplerEnv](https://github.com/simpler-env/SimplerEnv) and [VLABench](https://github.com/OpenMOSS/VLABench), with the released checkpoints of [OpenVLA-OFT](https://github.com/moojink/openvla-oft), [π0 and π0.5](https://github.com/Physical-Intelligence/openpi), [GR00T](https://github.com/NVIDIA/Isaac-GR00T), [Cosmos Policy](https://github.com/nvlabs/cosmos-policy) and [RynnVLA-002](https://github.com/alibaba-damo-academy/RynnVLA-002). We thank their authors for releasing code and weights.

For questions, please open an issue or email the corresponding author, [Yongchao Chen](mailto:chenyongchao@mail.tsinghua.edu.cn).

## ⚖️ License

The code and the result files of this repository are released under the [MIT License](LICENSE). Simulators, policy code and checkpoints are installed from their own sources and keep their licenses ([docs/policies.md](docs/policies.md), [docs/benchmarks.md](docs/benchmarks.md), [docs/robocasa.md](docs/robocasa.md)); none of them is copied here. Some of the checkpoints are for non-commercial use only (Cosmos Policy, GR00T N1.6). The figures use the Arimo font ([SIL Open Font License](assets/fonts/OFL.txt)).
