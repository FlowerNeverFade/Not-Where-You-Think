"""Experiments on how the policies correct a push (paper Sec. 5 and Sec. S5), on LIBERO.

    python -m nwyt why <experiment> <step> [options]      (-h after a step lists its options)

    wrist-held    run | rows | table    branches that keep the wrist image of the start after the push (Sec. S5.1,
                                        Table S41)
    exec-length   rows | table          the breaking measure with fewer executed actions per query (Sec. S5.5,
                                        Table S29); its runs are made with `base --exec-steps` and `break`
    loop          run | rows | table    amplified correction, stiffer controller, no finger contact (Sec. S5.6,
                                        Table S28)
    probe         run | rows | table    single policy queries from restored states with one input changed
                                        (Sec. S5.8, Table S32)

`run` needs a base run (python -m nwyt base) and the environments of docs/setup.md; `rows` turns its files into a
CSV table; `table` prints the values the paper reports from such a table.
"""
from __future__ import annotations

import importlib
import sys

EXPERIMENTS = {"wrist-held": "wrist_held", "exec-length": "exec_length", "loop": "loop", "probe": "probe"}


def cli(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in EXPERIMENTS:
        print(__doc__)
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    return importlib.import_module("nwyt.why." + EXPERIMENTS[argv[0]]).cli(argv[1:])
