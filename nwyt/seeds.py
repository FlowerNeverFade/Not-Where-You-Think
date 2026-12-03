"""Seeds.

Every random draw of a rollout is a function of names, so two branches that share a name share the draw:

* policy noise: one seed per query, from (salt, initial state, step).  Two rollouts with the same salt draw the
  same noise at the same step of the same initial state (paper Sec. S2.1);
* simulator: one seed per initial state;
* choices among eligible steps (the free-motion start, the zero-push check): a generator keyed by what is chosen.
"""
from __future__ import annotations

import hashlib

import numpy as np

BASE_SALT = "base"            # base runs and every branch of the breaking measure, except the resampled one
RESAMPLE_SALT = "fb_resample"  # branch S: the unpushed branch under new policy noise


def _hash48(text):
    """First 48 bits of the SHA-256 hash of `text`."""
    return int(hashlib.sha256(text.encode()).hexdigest()[:12], 16)


def policy_seed(salt, init_key, step):
    """Noise seed of one policy query.  `init_key` names the initial state, e.g. ``init_key("fixed", 3)``."""
    return _hash48("%s|%s|%d" % (salt, init_key, int(step)))


def init_key(kind, index):
    """Name of an initial state: ("fixed", i) is the i-th official initial state of the task, ("fresh", i) the i-th
    state drawn from the task's initial-state distribution."""
    return str((str(kind), int(index)))


def env_seed(kind, task, index):
    """Simulator seed of an initial state.  A task with a name instead of a number counts as a number below 1000
    derived from the name."""
    number = int(task) if str(task).lstrip("-").isdigit() else _hash48("task|%s" % task) % 1000
    return {"fixed": 100000, "fresh": 900000}[kind] + 1000 * number + int(index)


def keyed_rng(*parts):
    """A numpy generator that depends only on `parts`."""
    return np.random.default_rng(_hash48("|".join(map(str, parts))))
