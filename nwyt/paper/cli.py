"""Tables, figures and numbers of the paper from the released results.

    python -m nwyt paper check                    # every table against the paper's printed values
    python -m nwyt paper tables                   # Tables 1-3 as text
    python -m nwyt paper figures --out out/       # Figures 1-4 as PDF and PNG
    python -m nwyt paper realrobot                # the real-robot counts and statistics (Sec. 4.1, Table S43, Fig. S6)
    python -m nwyt paper recompute --data data/   # per-cell statistics again, from the rows of the data package

The closed-loop model has its own command: python -m nwyt model --data data/

`check`, `tables` and `figures` read only the files in results/, which come with the repository.
"""
from __future__ import annotations

import sys

from . import breaking_tables, fixing_tables, realrobot

FIGURES = ("fig1", "fig2", "fig3", "fig4")


def tables():
    out = []
    for title, rows in (("Table 1. Breaking across benchmarks (pp)", breaking_tables.table1()),
                        ("Table 2. Breaking on LIBERO-Long, per policy (pp)", breaking_tables.table2()),
                        ("Table 3. Fixing, per window (% of base failures; learned in pp)", fixing_tables.table3())):
        out += [title, breaking_tables.text(rows) if isinstance(rows[0], dict) else fixing_tables.text(rows), ""]
    return "\n".join(out)


def check():
    """Every regenerated value against the paper's printed one; returns the number of mismatches."""
    bad = 0
    for name, module in (("Tables 1 and 2", breaking_tables), ("Table 3, Secs. 4.2 and 4.3", fixing_tables),
                         ("Real robot, Sec. 4.1 and Table S43", realrobot)):
        mismatches = module.check()
        bad += len(mismatches)
        print("%-36s %s" % (name, "match the paper" if not mismatches else "%d mismatches" % len(mismatches)))
        for m in mismatches:
            print("   ", m)
    return bad


def figures(out_dir):
    import importlib
    written = []
    for name in FIGURES:
        written += importlib.import_module("nwyt.paper." + name).draw(out_dir)
    for path in written:
        print(path)
    return written


def cli(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv.pop(0) if argv else ""
    if cmd == "check":
        bad = check()
        print("all values match" if not bad else "%d value(s) differ" % bad)
        return 1 if bad else 0
    if cmd == "tables":
        print(tables())
        return 0
    if cmd == "figures":
        out = argv[argv.index("--out") + 1] if "--out" in argv else "out"
        figures(out)
        return 0
    if cmd == "realrobot":
        return realrobot.cli(argv)
    if cmd == "recompute":
        from . import recompute
        return recompute.cli(argv)
    print(__doc__)
    return 0 if cmd in ("-h", "--help") else 2
