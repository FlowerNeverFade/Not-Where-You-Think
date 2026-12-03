"""pi0 and pi0.5 on VLABench (runs in the environment of the openpi fork of the benchmark's authors,
https://github.com/Shiduo-zh/openpi: branch `main` for pi0, branch `pi05` for pi0.5).

The policy receives what the fork's VLABench client (examples/vlabench/eval.py) sends: the three 480 px renders as
drawn, the 7-D state (end-effector position in the shifted frame, Euler angles, open flag) and the instruction of
the configuration.  Resizing, normalization and the conversion between relative and absolute actions are the
policy's own transforms.  The client re-plans every 5 steps, so 5 actions of a chunk are executed.

Sampling, batching and seeding are those of nwyt/policies/openpi.py, which this worker subclasses: every call runs
a batch of exactly `--pad` items, and the flow-matching noise of an item is drawn from numpy's generator seeded with
the item's seed and passed to the sampler.  Only the observation mapping and the loading differ.

The sampler of the fork's `main` branch takes no noise argument.  Where that is so, its source is compiled again
with one added (`with_noise_argument`): the noise is then drawn from the key only if none is given.  Nothing else
of the model changes.

options:  --config NAME        pi0_ft_vlabench_primitive (branch main) or pi05_ft_vlabench_primitive (branch pi05)
          --checkpoint DIR     the downloaded checkpoint (VLABench/pi0-primitive-10task, VLABench/pi05-primitive-10task)
          --repo DIR           checkout of the fork's branch, if it is not installed in this environment

pi0.5 needs XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0" (set in configs/machine.toml):
without it two processes can compile different kernels, and the same query then gives other actions.
"""
from __future__ import annotations

import argparse
import inspect
import os
import sys
import textwrap

import numpy as np

from . import base
from .openpi import OpenPI

SIGNATURE = '    num_steps: int | at.Int[at.Array, ""] = 10,\n) -> _model.Actions:'
DRAW = "    noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))"


def with_noise_argument(pi0_module):
    """Give Pi0.sample_actions a `noise` argument if it has none.  Returns whether the method was replaced."""
    method = pi0_module.Pi0.sample_actions
    if "noise" in inspect.signature(method).parameters:
        return False
    source = textwrap.dedent(inspect.getsource(method))
    if source.count(SIGNATURE) != 1 or source.count(DRAW) != 1:
        raise RuntimeError("Pi0.sample_actions is not the source this worker knows: no noise argument was added")
    source = source.replace(SIGNATURE, SIGNATURE.replace("\n)", "\n    noise=None,\n)"))
    source = source.replace(DRAW, "    if noise is None:\n    " + DRAW)
    scope = {}
    exec(compile(source, "<Pi0.sample_actions with a noise argument>", "exec"), vars(pi0_module), scope)
    pi0_module.Pi0.sample_actions = scope["sample_actions"]
    return True


class OpenPIVLABench(OpenPI):
    def __init__(self, argv):
        ap = argparse.ArgumentParser()
        ap.add_argument("--suite", default="")
        ap.add_argument("--config", required=True)
        ap.add_argument("--checkpoint", required=True)
        ap.add_argument("--repo", default="")
        ap.add_argument("--exec-steps", type=int, default=5)
        ap.add_argument("--pad", type=int, default=8)
        args = ap.parse_args(argv)
        if args.repo:
            for p in (os.path.join(args.repo, "src"), os.path.join(args.repo, "packages", "openpi-client", "src")):
                if p not in sys.path:
                    sys.path.insert(0, p)
        import jax
        import jax.numpy as jnp
        from openpi.models import pi0
        self.patched = with_noise_argument(pi0)
        from openpi.models import model as openpi_model
        from openpi.policies import policy_config
        from openpi.training import config as training_config

        self.jax, self.jnp, self.openpi_model = jax, jnp, openpi_model
        config = training_config.get_config(args.config)
        self.policy = policy_config.create_trained_policy(config, args.checkpoint)
        # the policy object of the fork's main branch does not keep the model: the sizes come from the config
        self.H, self.D = int(config.model.action_horizon), int(config.model.action_dim)
        self.name, self.exec_steps, self.pad = args.config, int(args.exec_steps), int(args.pad)

    def info(self):
        return {"name": self.name, "chunk": self.H, "exec_steps": self.exec_steps, "n_history": 0,
                "history_stride": 0, "stochastic": True,
                "notes": "inputs of the fork's VLABench client; flow noise seeded per item; fixed batch %d%s" % (
                    self.pad, "; noise argument added to the sampler" if self.patched else "")}

    def _payload(self, it):
        return {"observation/image": np.asarray(it["image"]),
                "observation/second_image": np.asarray(it["second_image"]),
                "observation/wrist_image": np.asarray(it["wrist_image"]),
                "observation/state": np.asarray(it["state"]), "prompt": str(it["language"])}


if __name__ == "__main__":
    base.main(OpenPIVLABench)
