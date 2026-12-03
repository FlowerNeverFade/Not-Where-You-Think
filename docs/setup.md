# Setup

This page builds the environments that run the two measures. The commands that read released results ([reproduce.md](reproduce.md), [data.md](data.md)) need only `pip install -e ".[paper]"`.

## Processes and environments

| Process | Environment | Runs |
| :-- | :-- | :-- |
| orchestrator | main: Python 3.10 or 3.11, numpy < 2, torch (CPU build) | `python -m nwyt ...`: rollout engine, residual training, analysis |
| environment workers (8 by default) | simulator: Python 3.8, MuJoCo 3.2.3, robosuite 1.4.1, LIBERO | `nwyt.envs.worker` with the adapter `nwyt.envs.libero` |
| policy worker (1) | the policy's own, e.g. OpenVLA-OFT: Python 3.10, torch 2.7.1 | `nwyt.policies.<name>` |

The orchestrator starts the workers itself and talks to them over local sockets. It reads the interpreter of each environment from `configs/machine.toml`. The workers import this repository through `PYTHONPATH`; it does not have to be installed in their environments.

Requirements: Linux on x86-64, an NVIDIA GPU with 24 GB for OpenVLA-OFT, `git`, [`uv`](https://docs.astral.sh/uv/), and EGL (`libegl1`; `libegl-mesa0` for drawing on the CPU).

## Build

```bash
scripts/setup_main.sh        envs/main
scripts/setup_sim_libero.sh  envs/sim  src      # clones LIBERO into src/LIBERO
scripts/setup_oft.sh         envs/oft  src      # clones openvla-oft into src/openvla-oft
```

Each script creates the environment with `uv`, installs the pinned packages of `envs/*.txt` and ends with an import check. Measured with nothing cached, on a data-center connection: 12 s, 37 s and 124 s. The environments take 1.0, 1.8 and 9.3 GB, the LIBERO checkout 0.7 GB.

| Environment | Pins | Upstream code |
| :-- | :-- | :-- |
| simulator | [`envs/sim-libero.txt`](../envs/sim-libero.txt), torch 1.11.0 (CPU build; LIBERO loads its initial states with it) | LIBERO, commit `8f1084e` |
| OpenVLA-OFT | [`envs/oft-freeze.txt`](../envs/oft-freeze.txt), torch 2.7.1 with CUDA 12.8 | openvla-oft, commit `e4287e9` |
| main | [`envs/main.txt`](../envs/main.txt), torch 2.7.1 (CPU build) | |

The pins are the package versions of the paper's runs. Those ran LIBERO at commit `f78abd6`; the three later commits change only its dataset download scripts and `requirements.txt`.

The policy's torch build matters: with torch 2.2.0 the first actions of OpenVLA-OFT differ by about 0.001 action units from those under torch 2.7.1, and the episodes then diverge (43 instead of 46 of 50 successes on LIBERO-Long task 0).

## Checkpoint

```bash
envs/oft/bin/huggingface-cli download moojink/openvla-7b-oft-finetuned-libero-10 \
    --local-dir checkpoints/openvla-7b-oft-finetuned-libero-10
```

15 GB; 4 to 6 minutes on a data-center connection. The other suites use `...-libero-spatial`, `...-libero-object` and `...-libero-goal`, 15 GB each; the entry of `configs/machine.example.toml` names the folder of the suite of a run.

## configs/machine.toml

```bash
sed "s#/path/to#$PWD#g" configs/machine.example.toml > configs/machine.toml
```

The file holds the absolute paths of the three interpreters, of `src/LIBERO` and of the checkpoint; the command above fills them in for the layout of this page. `{suite}` in a value is replaced by the suite of the run (`libero_10`), `{suite_dash}` by the same with dashes (`libero-10`). Then:

```bash
envs/main/bin/python -m nwyt doctor            # interpreters, imports, kernel, drawing devices, checkpoint paths
envs/main/bin/python -m nwyt doctor --run oft  # also loads the policy and prints its description
```

Keys of a `[policy.<name>]` entry: `python` and `worker` are required; `env` sets environment variables of the worker; every other key is passed to the worker as `--key value` (see the docstring of the worker module). The OpenVLA-OFT loader rewrites configuration files inside the checkpoint folder; if that folder is shared or read-only, add `overlay = "/some/writable/folder/oft_{suite}"` and the worker loads from a private view of it.

Keys of a `[sim.<name>]` entry: `python`, `adapter`, `env`, and `blas_core`, the linear-algebra kernel of the simulator processes (default `SkylakeX`; see [running.md](running.md#repeatability)).

## Rendering: `--render cpu` or `--render gpu`

LIBERO's policies read two 256 px camera images.

- `--render cpu` (default): the camera observables are switched off and the two images are drawn only when the policy is queried, by Mesa's software rasterizer. The simulator uses no GPU, and two machines draw the same pixels (checked across Mesa 23.0 and 25.2).
- `--render gpu`: robosuite draws both images at every step on the GPU through EGL (`--sim-gpu N` picks another card than the policy's). `base` and `break` then take about a quarter less time (see [running.md](running.md#cost)). Two renders of the same state can differ by one gray level in a few pixels, most often in scenes with a stove, a cabinet or a microwave (LIBERO-Long tasks 2, 3, 8 and 9); a run drawn on the GPU then need not repeat itself.

The two renderers give slightly different images, and a policy can react to the difference. The paper lists which experiment used which renderer and what the change costs (Sec. S2.1): the breaking measure of the four VLAs was drawn on the GPU, that of the two WAMs on LIBERO-Long on the CPU. The simulated states do not depend on the renderer; in the paper's runs they did in some scenes, by about 1e-11 ([running.md](running.md#differences-from-the-papers-runs)).

A base run and everything started from it use the same renderer by default (`break` and `fix` read it from the base file).

On a machine with several GPUs the software rasterizer sits behind the cards in the EGL device list, beyond the entries MuJoCo reads; the environment workers therefore load Mesa's EGL library alone. The lookup was run with 0 to 4 and with 8 cards in Mesa's device list (1 to 4 emulated on a machine with 8); with 10 or more the software device lies beyond the 10 entries MuJoCo reads, and `--render cpu` stops with a message. If drawing on the GPU fails or returns wrong images while a policy computes on the same card, draw on another card (`--sim-gpu`) or on the CPU.

## Other policies and benchmarks

[policies.md](policies.md) has the environments and checkpoints of π0, π0.5, GR00T N1.7, Cosmos Policy and RynnVLA-002. Their workers follow the same pattern: an environment built from the authors' repository, one entry in `configs/machine.toml`.
