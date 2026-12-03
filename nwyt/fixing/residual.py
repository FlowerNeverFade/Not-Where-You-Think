"""The residual policy and its GRPO update (paper Secs. 3.3 and S2.4, Tab. S2).

The residual adds a correction to the six translation and rotation commands of the frozen policy's action during
one window and does nothing elsewhere; it never changes the gripper command.  The correction is Gaussian.  Its mean
is 0.3 tanh(.) per dimension, computed by a small MLP from the normalized privileged state, the frozen policy's next
four planned actions and the time within the window; the output layer starts at zero, so an untrained residual has
zero mean and adds only its exploration noise.
"""
from __future__ import annotations

import math

import numpy as np

from ..runtime.rollouts import PLAN_STEPS

MAX_CORRECTION = 0.3
SIGMA0 = (0.1, 0.1, 0.1, 0.05, 0.05, 0.05)   # initial standard deviation: translation, rotation
SIGMA_RANGE = (0.02, 0.6)
HIDDEN = 256


def make_residual(torch, priv_dim, hidden=HIDDEN, max_correction=MAX_CORRECTION, sigma0=SIGMA0):
    nn = torch.nn

    class Residual(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Sequential(nn.Linear(priv_dim + 7 * PLAN_STEPS + 1, hidden), nn.GELU(),
                                     nn.Linear(hidden, hidden), nn.GELU())
            self.out = nn.Linear(hidden, 6)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)
            self.log_std = nn.Parameter(torch.log(torch.tensor(sigma0, dtype=torch.float32)))
            self.max_correction = float(max_correction)

        def forward(self, priv, plan, phase):
            h = self.mlp(torch.cat([priv, plan.reshape(plan.shape[0], -1), phase.reshape(-1, 1)], dim=1))
            mean = self.max_correction * torch.tanh(self.out(h))
            log_std = self.log_std.clamp(math.log(SIGMA_RANGE[0]), math.log(SIGMA_RANGE[1])).expand_as(mean)
            return mean, log_std

    return Residual()


def grpo_update(torch, residual, opt, results, groups, epochs=4, minibatch=256, clip=0.2):
    """One GRPO iteration: the clipped objective of PPO with advantages normalized within each group.

    results: rollouts of the sampling residual; groups[i] names the group of results[i] (the rollouts of one
    initial state, which share the window and the policy's noise).  The reward is 1 for task success and 0
    otherwise.  A group whose rollouts all end alike carries no signal and is skipped.  Every rollout has the same
    total weight, however many steps of its window were executed."""
    by = {}
    for g, r in zip(groups, results):
        by.setdefault(g, []).append(r)
    privs, plans, phases, deltas, logps, advs, weights = [], [], [], [], [], [], []
    informative, n_roll = 0, 0
    for rs in by.values():
        rew = np.array([float(r["success"]) for r in rs])
        if rew.std() < 1e-8:
            continue
        informative += 1
        adv = (rew - rew.mean()) / (rew.std() + 1e-6)
        for r, a in zip(rs, adv):
            if not r["gated"]:
                continue
            n_roll += 1
            w = 1.0 / len(r["gated"])
            for g in r["gated"]:
                privs.append(g["priv"])
                plans.append(g["plan"])
                phases.append(g["phase"])
                deltas.append(g["delta"])
                logps.append(g["logp"])
                advs.append(a)
                weights.append(w)
    stats = {"groups": len(by), "informative_groups": informative, "train_steps": len(advs)}
    if not advs:
        return stats
    dev = next(residual.parameters()).device
    T = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float32), device=dev)  # noqa: E731
    priv, plan, phase, delta, logp_old, adv, weight = (T(privs), T(plans), T(phases), T(deltas), T(logps), T(advs),
                                                       T(weights))
    weight = weight * (len(weights) / weight.sum())
    n = len(advs)
    losses, clipfrac = [], []
    for _ in range(epochs):
        perm = torch.randperm(n, device=dev)
        for idx in perm.split(minibatch):
            mean, log_std = residual(priv[idx], plan[idx], phase[idx])
            logp = torch.distributions.Normal(mean, log_std.exp()).log_prob(delta[idx]).sum(-1)
            ratio = (logp - logp_old[idx]).exp()
            a = adv[idx]
            obj = torch.min(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a)
            loss = -(obj * weight[idx]).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(residual.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
            clipfrac.append(float(((ratio - 1).abs() > clip).float().mean()))
    with torch.no_grad():
        mean, log_std = residual(priv, plan, phase)
    stats.update({"loss": float(np.mean(losses)), "clipfrac": float(np.mean(clipfrac)), "rollouts_used": n_roll,
                  "mean_abs_residual": float(mean.abs().mean()),
                  "mean_abs_residual_translation": float(mean[:, :3].abs().mean()),
                  "std": [round(float(x), 4) for x in log_std[0].exp().tolist()]})
    return stats
