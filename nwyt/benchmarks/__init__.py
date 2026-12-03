"""What the orchestrator knows about a benchmark other than LIBERO (numpy only; no simulator is imported).

One module per benchmark.  It lists its suites in SUITES and exposes what differs from the LIBERO rules of
nwyt/phases.py:

    TASKS            the tasks of each suite ({suite: {task name: ...}})
    PUSH             the push of the breaking measure: steps, directions, sizes of the paper, branch prefix
    breaking_starts  (rec, priv_names, exec_steps, rng_key) -> (starts, info), as phases.breaking_starts
"""
from __future__ import annotations

import importlib
import pkgutil

from .. import phases


def rules(suite):
    """The module with the rules of `suite`; nwyt.phases (the LIBERO rules) if no benchmark module lists it."""
    for found in pkgutil.iter_modules(__path__):
        module = importlib.import_module("%s.%s" % (__name__, found.name))
        if suite in getattr(module, "SUITES", ()):
            return module
    return phases


def task(text):
    """A task as the command line names it: a number (LIBERO) or a name."""
    return int(text) if str(text).isdigit() else str(text)
