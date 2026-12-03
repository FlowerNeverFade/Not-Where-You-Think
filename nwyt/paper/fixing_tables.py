"""Fixing on LIBERO-Long: Table 3 and the numbers of Secs. 4.2 and 4.3 from the stored per-cell statistics.

    python -m nwyt.paper.fixing_tables        prints the table and the numbers and compares them with the paper

Reads only results/fixing/ of the repository (all values are fractions of the base failures):
    cells_libero_10.csv         per policy-task cell, part of the initial states (all, heldout, train) and
                                statistic: the rescue (estimate), its bootstrap interval (low, high), the sign-flip
                                p, the number of base failures (n) and the bootstrap standard error (se).
                                Statistics are named as in nwyt.fixing.analyze: "<WINDOW>/trained",
                                "<WINDOW>/untrained", "<WINDOW>/learned", "2x2 <kind>/<contrast>" and "<A>-<B>"
                                (trained residual, window A minus window B).
    positive_control.csv        per cell and part: the rescue of the residual trained at every step (ALL), its p,
                                and whether the cell passes (positive rescue with p < 0.05)
    pools.csv                   per cell, the pool of initial states (Tab. S3): its base failures, those at the
                                first and at the second object, its successes, and the failures and runs that the
                                pool was drawn from
    cells_libero_10_finer.csv   per cell, the finer windows and the windows anchored on the first closure or opening
                                (Sec. 4.3, Tab. S20): window, free_window (the free-motion window of the same
                                object), statistic (trained, untrained, learned; learned-free and trained-free: the
                                window minus its free-motion window on the initial states that have both), estimate,
                                se (the bootstrap standard error, or 1.5 / n where it is zero) and n.  The groups
                                "finer" and "anchored" hold the 15 passing cells.  "finer_pi0_cosmos" and
                                "anchored_pi0_cosmos" hold the six cells of pi0 and Cosmos Policy analysed alone:
                                the same estimates with the standard errors of that analysis, from which the paper
                                quotes the six-cell pools.
results/fixing/cells_libero_10_attempts.csv holds the closure windows split by attempt (Tab. S21) in the layout of
the finer file, with the column attempt (first, retry) in place of part and group.

The paper pools the per-cell values with a DerSimonian-Laird random-effects model over the 15 cells that pass the
positive control on all initial states; a cell whose bootstrap standard error is zero gets 1.5 / n.  Every statistic
is pooled on its own, so the learned column of Table 3 is not the difference of the two other columns.

The stored statistics are those of the paper's analysis.  nwyt.fixing.analyze recomputes them from the released
rollouts with the same point estimates; its intervals, p-values and standard errors come from new bootstrap draws
and differ slightly, and so do the pools, which weight the cells by these standard errors.
"""
from __future__ import annotations

import csv
import functools
import os
import sys

from .. import stats
from ..config import REPO
from ..phases import CORE_WINDOWS

RESULTS = os.path.join(REPO, "results", "fixing")
FLOOR = 1.5
WINDOWS = CORE_WINDOWS + ("ALL",)
TABLE3_COLUMNS = ("window", "trained", "untrained", "learned")


def _rows(columns, values):
    return [dict(zip(columns, v)) for v in values]


# Table 3 as printed ("-": the paper's minus sign).
EXPECTED_TABLE3 = _rows(TABLE3_COLUMNS, (
    ("FREE1", "34.7", "25.0", "+8.3"),
    ("GRASP1", "26.3", "19.0", "+4.6"),
    ("CARRY1", "21.1", "8.3", "+11.0"),
    ("REL1", "23.1", "9.1", "+12.6"),
    ("FREE2", "28.5", "11.5", "+15.2"),
    ("GRASP2", "7.5", "8.9", "-0.3"),
    ("RANDOM", "10.4", "9.3", "+0.9"),
    ("ALL", "50.1", "26.5", "+22.7"),
))

# The contrasts of Sec. 4.2: name, statistic, part of the initial states, cells ("passing": the 15 cells that pass
# the positive control; "all": with the three cells of GR00T N1.7), and the paper's values.  The 2x2 contrasts use
# the base failures that have all four windows FREE1, GRASP1, FREE2 and GRASP2.  Values and p are those of
# Sec. 4.2; the intervals are printed in Secs. S4.1 and S4.4, the failures of the held-out half in Tab. S19.
CONTRASTS = (
    ("learned, grasp minus free motion", "2x2 learned/grasp-free", "all", "passing",
     {"value": "-10.3", "interval": "[-15.5, -5.2]", "p": "<0.001", "failures": 352}),
    ("trained, grasp minus free motion", "2x2 trained/grasp-free", "all", "passing",
     {"value": "-12.2", "interval": "[-20.7, -3.7]", "failures": 352}),
    ("untrained, grasp minus free motion", "2x2 untrained/grasp-free", "all", "passing",
     {"value": "-0.4", "interval": "[-4.7, +3.8]", "p": "0.84", "failures": 352}),
    ("learned, second object: GRASP2 minus FREE2", "2x2 learned/GRASP2-FREE2", "all", "passing",
     {"value": "-17.7", "interval": "[-28.6, -6.9]", "failures": 352}),
    ("learned, first object: GRASP1 minus FREE1", "2x2 learned/GRASP1-FREE1", "all", "passing",
     {"value": "-3.7", "interval": "[-8.5, +1.2]", "p": "0.14", "failures": 352}),
    ("learned, FREE2 minus FREE1", "2x2 learned/FREE2-FREE1", "all", "passing",
     {"value": "+7.7", "interval": "[+0.2, +15.3]", "failures": 352}),
    ("learned, grasp minus free motion, GR00T N1.7 included", "2x2 learned/grasp-free", "all", "all",
     {"value": "-9.8", "interval": "[-14.4, -5.1]"}),
    ("learned, grasp minus free motion, held-out half", "2x2 learned/grasp-free", "heldout", "passing",
     {"value": "-8.0", "interval": "[-12.7, -3.3]", "failures": 185}),
)
# "with any one cell left out it stays between 9.3 and 11.7 pp lower"
EXPECTED_LEAVE_ONE_OUT = ("-11.7", "-9.3")
EXPECTED_PASSING = 15

# Sec. 4.3: finer windows at fixed offsets from a grasp or release onset, and windows anchored on the first closure
# or opening; each is compared with the free-motion window of the same object.
SECOND_OBJECT = ("FAR2", "APP2", "GRASP2", "LIFT2", "TRANS2", "PLACE2", "REL2", "LEAVE2")
FINER = ("FAR1", "APP1", "GRASP1", "LIFT1", "TRANS1", "LATECARRY1", "PLACE1", "REL1", "LEAVE1", "EXIT1") + SECOND_OBJECT
ANCHORED = ("GRASP1F", "REL1F", "GRASP2F")
THREE_POLICIES = ("oft", "pi05", "rynn")
EXPECTED_FINER = {
    "finer windows that learn significantly more than free motion": "0 of 18",
    "second-object windows, less than free motion (pp)": "11 to 18",
    "second-object windows, largest p": "0.03",
    "second-object windows significant after Bonferroni correction": "4 of 8",
    "anchored windows that learn significantly more than free motion": "0 of 3",
    "anchored on the first closure, second object": "-13.2, p 0.09",
    "the same for OpenVLA-OFT, pi0.5 and RynnVLA-002": "-22.3, p 0.08",
    "second-object windows of pi0 and Cosmos Policy": "-5.9 to +1.8, 0 significant",
}


@functools.lru_cache(maxsize=None)
def _read(name):
    with open(os.path.join(RESULTS, name), newline="", encoding="utf-8") as f:
        return tuple(csv.DictReader(f))


def cells(part="all"):
    """{(policy, task): {statistic: {"estimate", "low", "high", "p", "n", "se"}}} on one part of the initial states."""
    out = {}
    for r in _read("cells_libero_10.csv"):
        if r["part"] == part:
            e = {k: float(r[k]) for k in ("estimate", "low", "high", "p", "se")}
            e["n"] = int(r["n"])
            out.setdefault((r["policy"], int(r["task"])), {})[r["statistic"]] = e
    return out


def passing(part="all"):
    """The cells that pass the positive control on this part of the initial states."""
    return {(r["policy"], int(r["task"])) for r in _read("positive_control.csv")
            if r["part"] == part and int(r["passes"])}


def pool(statistic, part="all", keep=None):
    """DerSimonian-Laird pool of one statistic over the cells in `keep` (default: the cells that pass the positive
    control on all initial states): mean, low, high, se, p, cells, and "failures", the base failures summed over
    the cells; fractions."""
    keep = passing() if keep is None else keep
    sub = {}
    for cell, res in cells(part).items():
        if cell in keep and statistic in res:
            e = res[statistic]
            sub[cell] = {"stats": {statistic: (e["estimate"], e["se"])}, "n": e["n"]}
    out = stats.pooled(sub, statistic, floor=FLOOR)
    if out is not None:
        out["failures"] = sum(v["n"] for v in sub.values())
    return out


def finer_pool(window, statistic, group="finer", part="all", policies=None):
    """DerSimonian-Laird pool of one statistic of a finer or anchored window over the cells of `policies` (default:
    every cell of the group), as pool()."""
    items = [(float(r["estimate"]), float(r["se"]), int(r["n"])) for r in _read("cells_libero_10_finer.csv")
             if (r["group"], r["part"], r["window"], r["statistic"]) == (group, part, window, statistic)
             and (policies is None or r["policy"] in policies)]
    out = stats.dersimonian_laird([(e, s) for e, s, _ in items])
    if out is None:
        return None
    return {"mean": out[0], "low": out[1], "high": out[2], "tau2": out[3], "cells": out[4], "se": out[5],
            "p": stats.p_value(out[0], out[5]), "failures": sum(n for _, _, n in items)}


def pp(x, signed=False):
    """A fraction as percentage points with one decimal; a value that rounds to zero carries no sign."""
    text = stats.printed(100 * abs(x))
    if float(text) == 0:
        return text
    return ("-" if x < 0 else "+" if signed else "") + text


def table3():
    """Table 3: per window, the base failures rescued (%) by the trained and by the untrained residual and the
    learned rescue (pp), each pooled over the passing cells."""
    rows = []
    for w in WINDOWS:
        rows.append({"window": w, "trained": pp(pool(w + "/trained")["mean"]),
                     "untrained": pp(pool(w + "/untrained")["mean"]),
                     "learned": pp(pool(w + "/learned")["mean"], signed=True)})
    return rows


def contrasts():
    """The contrasts of Sec. 4.2 as printed (pp of base failures), each with the paper's values under "expected"."""
    every = set(cells())
    out = []
    for name, statistic, part, which, expected in CONTRASTS:
        v = pool(statistic, part, every if which == "all" else None)
        out.append({"name": name, "statistic": statistic, "part": part, "cells": v["cells"],
                    "failures": v["failures"], "value": pp(v["mean"], signed=True),
                    "interval": "[%s, %s]" % (pp(v["low"], signed=True), pp(v["high"], signed=True)),
                    "p": stats.format_p(v["p"]), "expected": expected})
    return out


def leave_one_out(statistic="2x2 learned/grasp-free", part="all"):
    """Lowest and highest pooled value (as printed) when one passing cell at a time is left out."""
    keep = passing()
    means = [pool(statistic, part, keep - {cell})["mean"] for cell in sorted(keep)]
    return pp(min(means), signed=True), pp(max(means), signed=True)


def finer_windows():
    """The numbers of Sec. 4.3: the learned rescue of a window minus that of free motion of the same object, pooled
    over the 15 passing cells unless a row says otherwise.  {name: value as printed}, names as in EXPECTED_FINER."""
    def differs(v):
        return v["low"] > 0 or v["high"] < 0

    finer = {w: finer_pool(w, "learned-free") for w in FINER}
    second = [finer[w] for w in SECOND_OBJECT]
    anchored = {w: finer_pool(w, "learned-free", "anchored") for w in ANCHORED}
    three = finer_pool("GRASP2F", "learned-free", "anchored", policies=THREE_POLICIES)
    # pi0 and Cosmos Policy analysed alone; their window centered on the second closure is not part of that analysis
    two = [finer_pool(w, "learned-free", "finer_pi0_cosmos") for w in SECOND_OBJECT if w != "GRASP2"]
    names = list(EXPECTED_FINER)
    values = (
        "%d of %d" % (sum(v["low"] > 0 for v in finer.values()), len(finer)),
        "%.0f to %.0f" % (min(-100 * v["mean"] for v in second), max(-100 * v["mean"] for v in second)),
        "%.2f" % max(v["p"] for v in second),
        "%d of %d" % (sum(v["p"] < 0.05 / len(finer) for v in second), len(second)),
        "%d of %d" % (sum(v["low"] > 0 for v in anchored.values()), len(anchored)),
        "%s, p %.2f" % (pp(anchored["GRASP2F"]["mean"], signed=True), anchored["GRASP2F"]["p"]),
        "%s, p %.2f" % (pp(three["mean"], signed=True), three["p"]),
        "%s to %s, %d significant" % (pp(min(v["mean"] for v in two), signed=True),
                                      pp(max(v["mean"] for v in two), signed=True), sum(differs(v) for v in two)),
    )
    return dict(zip(names, values))


def check():
    """Every difference from the paper's printed values, as text ([] if there is none)."""
    bad = []
    keep = passing()
    if len(keep) != EXPECTED_PASSING or any(policy == "groot" for policy, _ in keep):
        bad.append("positive control: %d cells pass (%s), paper %d, none of GR00T N1.7" % (
            len(keep), ", ".join(sorted({policy for policy, _ in keep})), EXPECTED_PASSING))
    for g, w in zip(table3(), EXPECTED_TABLE3):
        bad += ["Table 3, %s, %s: %s, paper %s" % (w["window"], c, g[c], w[c]) for c in TABLE3_COLUMNS if g[c] != w[c]]
    for c in contrasts():
        bad += ["%s, %s: %s, paper %s" % (c["name"], k, c[k], want) for k, want in c["expected"].items()
                if c[k] != want]
    if leave_one_out() != EXPECTED_LEAVE_ONE_OUT:
        bad.append("one cell left out: %s to %s, paper %s to %s" % (leave_one_out() + EXPECTED_LEAVE_ONE_OUT))
    bad += ["Sec. 4.3, %s: %s, paper %s" % (name, value, EXPECTED_FINER[name])
            for name, value in finer_windows().items() if value != EXPECTED_FINER[name]]
    return bad


def text(rows):
    """A table as aligned text."""
    columns = list(rows[0])
    width = [max(len(c), max(len(r[c]) for r in rows)) for c in columns]
    lines = [[c.ljust(w) for c, w in zip(columns, width)]]
    lines += [[r[c].ljust(w) for c, w in zip(columns, width)] for r in rows]
    return "\n".join("  ".join(line).rstrip() for line in lines)


def cli(argv=None):
    print("Table 3: fixing per window (trained, untrained: %% of base failures rescued; learned: pp; %d cells)"
          % len(passing()))
    print(text(table3()))
    print("\nSec. 4.2: contrasts between windows (pp of base failures)")
    rows = [{"contrast": c["name"], "value": c["value"], "interval": c["interval"], "p": c["p"],
             "cells": str(c["cells"]), "failures": str(c["failures"])} for c in contrasts()]
    print(text(rows))
    print("learned, grasp minus free motion, one passing cell left out: %s to %s" % leave_one_out())
    print("\nSec. 4.3: learned rescue of a window minus that of free motion of the same object (pp)")
    print(text([{"finer and anchored windows": name, "value": value} for name, value in finer_windows().items()]))
    bad = check()
    print("\n%s" % ("all values equal the paper's" if not bad else "\n".join(["differences from the paper:"] + bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(cli())
