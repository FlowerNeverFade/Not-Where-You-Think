"""pi0 and pi0.5 on LIBERO (runs in the openpi environment; https://github.com/Physical-Intelligence/openpi).

Preprocessing follows the official openpi LIBERO client (examples/libero/main.py): the rotated renders are resized
with padding to 224 px, and the policy receives them with the 8-D state and the task instruction.  The client
re-plans every 5 steps, so 5 actions of a chunk are executed.

The flow-matching noise of an item is drawn from numpy's generator seeded with the item's seed and passed to the
sampler, and every call runs a batch of exactly `--pad` items, so an item's actions depend only on the item and its
seed.

options:  --config NAME        openpi training config of the checkpoint: pi0_libero or pi05_libero
          --checkpoint DIR     the downloaded checkpoint (gs://openpi-assets/checkpoints/<config>)
          --repo DIR           openpi checkout, if openpi is not installed in this environment
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from . import base


class OpenPI(base.Policy):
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
        from openpi.models import model as openpi_model
        from openpi.policies import policy_config
        from openpi.training import config as training_config
        from openpi_client import image_tools

        self.jax, self.jnp, self.openpi_model, self.image_tools = jax, jnp, openpi_model, image_tools
        self.policy = policy_config.create_trained_policy(training_config.get_config(args.config), args.checkpoint)
        m = self.policy._model
        self.H = int(getattr(m, "action_horizon", getattr(getattr(m, "config", None), "action_horizon", 0)))
        self.D = int(getattr(m, "action_dim", getattr(getattr(m, "config", None), "action_dim", 0)))
        self.name, self.exec_steps, self.pad = args.config, int(args.exec_steps), int(args.pad)

    def info(self):
        return {"name": self.name, "chunk": self.H, "exec_steps": self.exec_steps, "n_history": 0,
                "history_stride": 0, "stochastic": True,
                "notes": "official openpi LIBERO client preprocessing; flow noise seeded per item; fixed batch %d"
                         % self.pad}

    def _payload(self, it):
        tools = self.image_tools
        agent = tools.convert_to_uint8(tools.resize_with_pad(np.asarray(it["agent"]), 224, 224))
        wrist = tools.convert_to_uint8(tools.resize_with_pad(np.asarray(it["wrist"]), 224, 224))
        return {"observation/image": agent, "observation/wrist_image": wrist,
                "observation/state": np.asarray(it["state8"], dtype=np.float32), "prompt": str(it["language"])}

    def _call(self, items):
        jax, jnp = self.jax, self.jnp
        tr = [self.policy._input_transform(self._payload(it)) for it in items]
        noises = [np.random.default_rng(int(it["seed"]) & 0xFFFFFFFFFFFF).standard_normal((self.H, self.D))
                  .astype(np.float32) for it in items]
        n = len(items)
        if n < self.pad:
            tr = tr + [tr[-1]] * (self.pad - n)
            noises = noises + [noises[-1]] * (self.pad - n)
        inputs = jax.tree.map(lambda *v: jnp.asarray(np.stack(v)), *tr)
        obs = self.openpi_model.Observation.from_dict(inputs)
        kw = dict(self.policy._sample_kwargs)
        kw["noise"] = jnp.asarray(np.stack(noises))
        acts = self.policy._sample_actions(jax.random.key(0), obs, **kw)
        outs = jax.tree.map(np.asarray, {"state": inputs["state"], "actions": acts})
        res = []
        for i in range(n):
            one = self.policy._output_transform(jax.tree.map(lambda v: v[i], outs))
            res.append(self._actions(one["actions"]))
        return res

    def _actions(self, chunk):
        """The policy's output chunk in the layout of the protocol."""
        return np.asarray(chunk, dtype=np.float32)[:, :7]

    def infer(self, items):
        out = []
        for s in range(0, len(items), self.pad):
            out += self._call(items[s: s + self.pad])
        return {"actions": np.stack(out).astype(np.float32), "extras": None}


if __name__ == "__main__":
    base.main(OpenPI)
