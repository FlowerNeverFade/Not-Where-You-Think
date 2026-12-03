# A new policy, a new benchmark

Both measures are written against two interfaces. The toy world and the toy policy implement them with numpy only; read them first.

| Interface | File | Complete example |
| :-- | :-- | :-- |
| policy worker | [`nwyt/policies/base.py`](../nwyt/policies/base.py) | [`nwyt/policies/toy.py`](../nwyt/policies/toy.py), [`nwyt/policies/openpi.py`](../nwyt/policies/openpi.py) |
| environment adapter | [`nwyt/envs/base.py`](../nwyt/envs/base.py) | [`nwyt/envs/toy.py`](../nwyt/envs/toy.py), [`nwyt/envs/libero.py`](../nwyt/envs/libero.py) |

## A new policy on LIBERO

1. Build the policy's environment from its authors' repository and run their LIBERO evaluation once, so that you know the success rate to expect.
2. Write `nwyt/policies/<name>.py` with a class that has
   - `__init__(self, argv)`: parse options (`--suite` is always passed, `--exec-steps` when the caller overrides the execution length; every other option comes from `configs/machine.toml`) and load the checkpoint;
   - `info()`: `chunk` (actions predicted per query), `exec_steps` (actions executed before the next query: use what the authors' evaluation uses), `n_history` and `history_stride` (earlier frames the policy reads; 0 if none), `stochastic` (whether a query draws noise);
   - `infer(items)`: one chunk per observation, `float32 [B, chunk, 7]`, in the units the authors' evaluation passes to `env.step`.

   End the module with `base.main(YourClass)`.
3. Keep two properties. Paired branches rest on them.
   - **Seeded.** All randomness of a query comes from `item["seed"]`. The engine derives the seed from a salt, the initial state and the step, so two branches with the same salt draw the same noise at the same step.
   - **Batch-independent.** An observation's actions do not depend on the other observations of the call. Run a fixed batch shape (pad a short batch by repeating its last item and drop the padded outputs) or one observation at a time. Libraries pick kernels by batch size, so a variable batch changes low bits, and low bits change episodes.
4. Add `[policy.<name>]` to `configs/machine.toml` with `python`, `worker = "nwyt.policies.<name>"` and your options.
5. Check, in this order:

   ```bash
   python -m nwyt doctor --run <name>
   python -m nwyt base --policy <name> --suite libero_10 --task 0 --fixed 10 --out runs/check/base.pkl
   python -m nwyt break --base runs/check/base.pkl --cell runs/check/cell --inits 0-9 --zcheck all
   ```

   - The success of `base` should match the authors' evaluation.
   - The log line `replay checks` of `base` should show `rerun_first_action_diff_step: None` and `resume_max_diff: 0.0`: an episode run again, and one continued from a snapshot inside a chunk, repeat the first run.
   - In every start file the branch `Z` (a push of size zero through the push path) should have the actions and the outcome of `N`. `tests/test_toy_pipeline.py` shows the check.

   If a check fails, the policy is not seeded or not batch-independent, or the simulator does not restore exactly. Paired differences then mix the push with noise. The branch `S` (`break --resample`) measures how often new noise alone changes an outcome.

## A new benchmark

Write an adapter module with `build(suite, task_id, render, device, **options)` that returns an `EnvAdapter`, and, if the simulator needs environment variables before it is imported, `prepare(render, device)`. Register it:

```toml
[sim.mybench]
python  = "/path/to/its/python"
adapter = "my_package.mybench_adapter"
suites  = ["mybench_kitchen", "mybench_table"]   # default: suites named mybench or mybench_*
egl     = true                                   # false if it never draws with EGL
```

What the adapter has to get right:

- **Exact snapshots.** `snapshot()` holds everything the continuation depends on, and `restore()` puts all of it back. For a MuJoCo simulator on robosuite that is the integration state, `ctrl`, the warm-start accelerations, applied forces, mocap bodies, model fields that a reset redraws (fixture positions), the controller and gripper state, the step counter, and the state of every random number generator the simulator reads. `nwyt/envs/libero.py` is a worked example. Test it as above: a continuation from a snapshot must repeat the base run.
- **The observation after the step.** Give the policy the state that the snapshot holds. Some simulators sample observations inside the last physics substep; the policy then sees a state that no snapshot can restore.
- **Privileged state.** `privileged()` returns a vector whose names are `priv_names`: the hand position first, each object's position relative to the hand, joints of articulated fixtures, and one 0/1 entry per goal predicate, named `goal:<predicate>`. The phase rules read the goal entries (a release counts when an `on` or `in` goal becomes true; a subtask is complete when a goal becomes true and stays true), the residual of the fixing measure reads all of it.
- **`nearest()`**: the distance from the hand to the nearest object. Free motion is defined by it (more than 12 cm), and a closure counts as a grasp onset only within it.
- **Actions.** The engine handles 7-D actions: three translation and three rotation commands in [-1, 1] and the gripper command (positive closes). A push adds to one of the first six. If the action space differs, map it in the adapter (or let the policy worker declare more values per action, `action_dim` below) and keep the mapping in mind when you choose a push size: the paper's size 1.0 moves the controller target by 5 cm per step on LIBERO, and the hand ends about 4 cm from the unpushed branch.

Phase rules that depend on the benchmark (what counts as a closure on a task without one, which fixture part is the target) belong in the adapter's `nearest()` and goal entries, not in `nwyt/phases.py`.

### What a benchmark can define

A benchmark whose control rate, action units or push differ from LIBERO's adds a module `nwyt/benchmarks/<name>.py` (numpy only) next to its adapter. `nwyt/benchmarks/vlabench.py` and `nwyt/benchmarks/robocasa.py` are complete ones.

| Name | Meaning | Default (LIBERO) |
| :-- | :-- | :-- |
| `SUITES` | the suites the module is for | |
| `breaking_starts(rec, priv_names, exec_steps, rng_key)` | start step per phase on a base run, and the events | `nwyt.phases.breaking_starts` |
| `PUSH` | `steps`, `directions`, `prefix` of the pushed branches; `variants` if there are several kinds of push | 4 steps, `P` |
| `pushed(raw_actions, steps, direction, size[, variant])` | the actions of a chunk with the push added | the size is added to one action dimension |
| `DELAY`, `LATE` | steps replayed by the delayed-feedback branches; steps before the first closure that count as late | 8, 30 |
| `KEEP_WORKER_ON_INIT` | hand the branches of an initial state to the workers that hold its scene | off |
| `RUN_SUITE` | suite name in the keys from which starts are drawn, if it differs from the suite id | the suite id |

An adapter can set `action_clip = None` (actions are executed as given) and return a text from `ended()` when the simulator cannot continue an episode; the rollout then ends as a failure with `diverged` set. An adapter whose `language` is empty puts the instruction into each observation (on RoboCasa the instruction depends on the initial state). Keys of a `[sim.*]` entry: `render` (renderer of `base` when `--render` is not given), `cuda = true` (the simulator is started with `CUDA_VISIBLE_DEVICES` set to the card of `--gpu`), `egl = false`.

A policy worker can declare two more things in `info()`:

- `action_dim`: the values per action if not 7. Values 0-6 keep their meaning, and a push adds to value 0 or 1. On RoboCasa the 12 values are arm 6, gripper, base 3, torso and base mode.
- `env_options`: options that the adapter needs for this policy, such as the picture format. They are added to the `options` of the `[sim.*]` entry and stored with them in the base run.

## Other perturbations and windows

- A push is `(steps, direction, size)`; `break --pushes` takes any of the six action dimensions. For a perturbation of another kind, build the action queue of a branch yourself: `nwyt/breaking/run.py` shows how a branch is a `Spec` with a snapshot, a queue of actions to execute before the next query, and a noise salt.
- Fixing windows are defined in `phases.window_starts`. A window is a list of eligible start steps on a base run; add a name and its rule there.
