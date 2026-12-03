"""Configuration files.

configs/machine.toml   where the simulator and the policies live on this machine: one interpreter per environment,
                       checkpoints, upstream repositories (copy configs/machine.example.toml; or set NWYT_MACHINE)
configs/links.toml     paper, code, page and data URLs

The toy simulator and the toy policy need no entry: they run in the current interpreter.
"""
from __future__ import annotations

import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = os.path.join(REPO, "configs")

BUILTIN = {
    "sim": {"toy": {"python": sys.executable, "adapter": "nwyt.envs.toy", "egl": False, "blas_core": ""}},
    "policy": {"toy": {"python": sys.executable, "worker": "nwyt.policies.toy", "args": [], "gpu": False}},
}


def read_toml(path):
    try:
        import tomllib
    except ImportError:  # Python < 3.11
        import tomli as tomllib
    with open(path, "rb") as f:
        return tomllib.load(f)


def machine(path=None):
    """The machine configuration, merged over the built-in toy entries."""
    path = path or os.environ.get("NWYT_MACHINE") or os.path.join(CONFIGS, "machine.toml")
    cfg = {kind: dict(entries) for kind, entries in BUILTIN.items()}
    if os.path.exists(path):
        user = read_toml(path)
        for kind in ("sim", "policy"):
            cfg[kind].update(user.get(kind, {}))
    return cfg


def sim_for(suite, cfg=None):
    """(name, entry) of the simulator that provides `suite`: the entry that lists it in `suites`, else the one whose
    name is a prefix of the suite name (libero -> libero_10)."""
    sims = (cfg or machine())["sim"]
    for name, entry in sims.items():
        if suite in entry.get("suites", ()):
            return name, entry
    for name, entry in sims.items():
        if suite == name or suite.startswith(name + "_"):
            return name, entry
    raise KeyError("no [sim.*] entry for suite %r in configs/machine.toml (have: %s)" % (suite, ", ".join(sims)))


def policy_entry(policy, cfg=None, suite=""):
    """The entry of a policy.  A policy whose environment or checkpoint on one benchmark differs from its others has
    an entry for that suite, named "<policy>@<suite>" ([policy."pi0@robocasa365"]), which is used before
    [policy.<policy>]."""
    policies = (cfg or machine())["policy"]
    for name in ("%s@%s" % (policy, suite), policy):
        if name in policies:
            return policies[name]
    raise KeyError("no [policy.%s] entry in configs/machine.toml (have: %s)" % (policy, ", ".join(policies)))


def links():
    return read_toml(os.path.join(CONFIGS, "links.toml"))
