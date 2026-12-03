"""Breaking across benchmarks and on LIBERO-Long: Tables 1 and 2 from the stored per-cell statistics.

    python -m nwyt.paper.breaking_tables      prints both tables and compares them with the paper's values

Reads only results/breaking/ of the repository:
    cells_<suite>.csv    per policy-task cell, push size and statistic: the estimate, its bootstrap standard error
                         (fractions) and the number of initial states of the cell.  Statistics are named as in
                         nwyt.breaking.analyze: "<phase>|loss" and the contrasts "A-G", "A-F", ...
    base_success.csv     per cell: successes and runs of the unpushed base runs
    starts.csv           per cell and phase: the number of starts

Every value is a DerSimonian-Laird pool over cells; a cell whose bootstrap standard error is zero gets
0.5 / initial states.  Each statistic is pooled on its own, so the A-G column is not the difference of the A and G
columns.  p is the two-sided z-test of the pooled A-G.

Table 1 pools all cells of a suite, at push 1.0 or, on SimplerEnv and VLABench, at the 4 cm push.  Table 2 pools the
ten LIBERO-Long cells of each policy and, in its last row, all 60 cells, at push 1.0 and at push 0.5.
"""
from __future__ import annotations

import csv
import functools
import os
import sys

from .. import stats
from ..config import REPO

RESULTS = os.path.join(REPO, "results", "breaking")
FLOOR = 0.5
# suite and the push size of its Table 1 row
SUITES = (("libero_10", "1.00"), ("libero_spatial", "1.00"), ("libero_object", "1.00"), ("libero_goal", "1.00"),
          ("robocasa", "1.00"), ("robocasa365", "1.00"), ("simplerenv", "4cm"), ("vlabench", "4cm"))
POLICIES = ("oft", "pi0", "pi05", "groot", "cosmos", "rynn")
PHASE_COLUMNS = (("F", "free|loss"), ("A", "approach|loss"), ("G", "grasp|loss"), ("R", "release|loss"))
# Table 1 prints no release loss for the suites with this many release starts ("too few starts")
RELEASE_OMITTED = {"simplerenv": 21, "vlabench": 13}

TABLE1_COLUMNS = ("suite", "base", "A", "G", "R", "A-G", "p", "A-F")
TABLE2_COLUMNS = ("policy", "F", "A", "G", "R", "A-G", "p", "F 0.5", "A 0.5", "G 0.5", "R 0.5")


def _rows(columns, values):
    return [dict(zip(columns, v)) for v in values]


# The tables as printed ("-": the dash of an omitted value).
EXPECTED_TABLE1 = _rows(TABLE1_COLUMNS, (
    ("libero_10", "91%", "34.1", "13.6", "7.3", "20.1", "<0.001", "25.7"),
    ("libero_spatial", "98%", "24.6", "5.6", "15.5", "18.7", "<0.001", "20.2"),
    ("libero_object", "97%", "23.7", "4.5", "3.5", "18.5", "<0.001", "16.1"),
    ("libero_goal", "96%", "26.2", "5.2", "18.2", "21.1", "<0.001", "10.2"),
    ("robocasa", "63%", "12.6", "9.3", "1.2", "2.5", "0.21", "10.2"),
    ("robocasa365", "57%", "7.4", "4.8", "3.1", "2.3", "0.013", "4.2"),
    ("simplerenv", "62%", "8.1", "4.4", "-", "3.8", "0.43", "12.9"),
    ("vlabench", "42%", "18.6", "6.4", "-", "11.0", "<0.001", "15.7"),
))
EXPECTED_TABLE2 = _rows(TABLE2_COLUMNS, (
    ("oft", "12.3", "41.1", "16.2", "7.2", "24.5", "<0.001", "3.4", "13.2", "2.0", "1.0"),
    ("pi0", "7.0", "27.3", "12.4", "7.1", "14.9", "0.002", "2.3", "8.0", "2.7", "2.2"),
    ("pi05", "5.0", "19.6", "11.0", "4.8", "8.4", "0.015", "1.5", "5.9", "2.5", "0.8"),
    ("groot", "10.9", "35.7", "13.5", "10.6", "22.0", "<0.001", "3.0", "13.9", "3.7", "1.3"),
    ("cosmos", "2.1", "27.3", "11.0", "7.2", "15.6", "0.003", "0.7", "9.8", "3.3", "2.2"),
    ("rynn", "9.7", "53.0", "17.1", "8.6", "36.1", "<0.001", "1.6", "17.7", "3.0", "0.5"),
    ("all", "7.6", "34.1", "13.6", "7.3", "20.1", "<0.001", "1.9", "11.4", "2.9", "1.1"),
))


@functools.lru_cache(maxsize=None)
def _read(name):
    with open(os.path.join(RESULTS, name), newline="", encoding="utf-8") as f:
        return tuple(csv.DictReader(f))


def cells(suite, size, policy=None):
    """{(policy, task): {"stats": {statistic: (estimate, standard error)}, "n": initial states}} of one suite and
    push size, for one policy or all."""
    out = {}
    for r in _read("cells_%s.csv" % suite):
        if r["size"] == size and policy in (None, r["policy"]):
            cell = out.setdefault((r["policy"], r["task"]), {"stats": {}, "n": int(r["n_inits"])})
            cell["stats"][r["statistic"]] = (float(r["estimate"]), float(r["se"]))
    return out


def pool(suite, size, statistic, policy=None):
    """DerSimonian-Laird pool of one statistic over the cells of a suite (of one policy): mean, low, high, se, p,
    cells; fractions."""
    return stats.pooled(cells(suite, size, policy), statistic, floor=FLOOR)


def base_success(suite):
    """(successes, runs) of the unpushed base runs of a suite."""
    rows = [r for r in _read("base_success.csv") if r["suite"] == suite]
    return sum(int(r["successes"]) for r in rows), sum(int(r["runs"]) for r in rows)


def starts(suite, phase):
    return sum(int(r["starts"]) for r in _read("starts.csv") if r["suite"] == suite and r["phase"] == phase)


def pp(x):
    """A fraction as percentage points with one decimal; a value that rounds to zero carries no sign."""
    text = stats.printed(100 * abs(x))
    return text if float(text) == 0 or x > 0 else "-" + text


def table1():
    """Table 1: per suite the base success, the loss to a push during the approach (A), at the grasp (G) and at
    the release (R), approach minus grasp with its p, and approach minus free motion."""
    rows = []
    for suite, size in SUITES:
        successes, runs = base_success(suite)
        ag = pool(suite, size, "A-G")
        release = "-" if suite in RELEASE_OMITTED else pp(pool(suite, size, "release|loss")["mean"])
        rows.append({"suite": suite, "base": stats.printed(100.0 * successes / runs, 0) + "%",
                     "A": pp(pool(suite, size, "approach|loss")["mean"]),
                     "G": pp(pool(suite, size, "grasp|loss")["mean"]), "R": release, "A-G": pp(ag["mean"]),
                     "p": stats.format_p(ag["p"]), "A-F": pp(pool(suite, size, "A-F")["mean"])})
    return rows


def table2():
    """Table 2: LIBERO-Long per policy and pooled ("all"): the loss per phase, approach minus grasp and its p at
    push 1.0, and the loss per phase at push 0.5."""
    rows = []
    for policy in POLICIES + ("all",):
        which = None if policy == "all" else policy
        row = {"policy": policy}
        for column, statistic in PHASE_COLUMNS:
            row[column] = pp(pool("libero_10", "1.00", statistic, which)["mean"])
        ag = pool("libero_10", "1.00", "A-G", which)
        row["A-G"], row["p"] = pp(ag["mean"]), stats.format_p(ag["p"])
        for column, statistic in PHASE_COLUMNS:
            row[column + " 0.5"] = pp(pool("libero_10", "0.50", statistic, which)["mean"])
        rows.append(row)
    return rows


def check():
    """Every difference from the paper's printed values, as text ([] if there is none)."""
    bad = []
    for name, got, want, key in (("Table 1", table1(), EXPECTED_TABLE1, "suite"),
                                 ("Table 2", table2(), EXPECTED_TABLE2, "policy")):
        if [r[key] for r in got] != [r[key] for r in want]:
            bad.append("%s: rows %s, paper %s" % (name, [r[key] for r in got], [r[key] for r in want]))
            continue
        for g, w in zip(got, want):
            bad += ["%s, %s, %s: %s, paper %s" % (name, g[key], c, g[c], w[c]) for c in w if g[c] != w[c]]
    for suite, n in RELEASE_OMITTED.items():
        if starts(suite, "release") != n:
            bad.append("%s: %d release starts, paper %d" % (suite, starts(suite, "release"), n))
    return bad


def text(rows):
    """A table as aligned text."""
    columns = list(rows[0])
    width = [max(len(c), max(len(r[c]) for r in rows)) for c in columns]
    lines = [[c.ljust(w) for c, w in zip(columns, width)]]
    lines += [[r[c].ljust(w) for c, w in zip(columns, width)] for r in rows]
    return "\n".join("  ".join(line).rstrip() for line in lines)


def cli(argv=None):
    print("Table 1: breaking across benchmarks (pp; base: success without a push)")
    print(text(table1()))
    print("\nTable 2: breaking on LIBERO-Long (pp; push 1.0, then push 0.5)")
    print(text(table2()))
    bad = check()
    print("\n%s" % ("all values equal the paper's" if not bad else "\n".join(["differences from the paper:"] + bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(cli())
