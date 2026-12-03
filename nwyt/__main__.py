"""python -m nwyt <command> [options]      (python -m nwyt <command> -h for the options)"""
from __future__ import annotations

import importlib
import sys

COMMANDS = {
    "base": ("nwyt.base_run", "base runs of a policy on a task, with a snapshot before every step"),
    "break": ("nwyt.breaking.run", "breaking: paired pushed and unpushed branches from a base run"),
    "break-analyze": ("nwyt.breaking.analyze", "perturbation loss per phase from the branches"),
    "fix": ("nwyt.fixing.train", "fixing: train and evaluate a residual confined to one window"),
    "fix-analyze": ("nwyt.fixing.analyze", "rescue per window and the contrasts between windows"),
    "why": ("nwyt.why.cli", "how the policies correct a push: held wrist image, execution length, loop, probes"),
    "paper": ("nwyt.paper.cli", "tables, figures and numbers of the paper from the released results"),
    "model": ("nwyt.model.export", "the closed-loop model: the numbers of Fig. 3 from the data package"),
    "data": ("nwyt.data", "fetch and verify the released data package"),
    "doctor": ("nwyt.doctor", "check configs/machine.toml: interpreters, devices, checkpoints"),
}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        print(__doc__)
        for name, (_, text) in COMMANDS.items():
            print("  %-14s %s" % (name, text))
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    module = importlib.import_module(COMMANDS[argv[0]][0])
    return module.cli(argv[1:])


if __name__ == "__main__":
    sys.exit(main())
