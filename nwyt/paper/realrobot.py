"""Real-robot perturbations: Table S43, Fig. S6 and the real-robot numbers of Secs. 4.1 and S7.

    python -m nwyt.paper.realrobot        prints the counts and the statistics and compares them with the paper

Reads only results/realrobot/rollouts.csv of the repository: one row per rollout of pi0.5 on the left arm of a
bimanual Franka.  288 rollouts are perturbed (4 tasks x 3 phases x 8 perturbations x 3 repeats).  The other 4 are
the unperturbed rollouts that they replay (perturbation "none"; the natural rollouts of Sec. S7); no count uses
them.  Columns read here:
    task, perturbation     p01-p08 (names in perturbation_name), phase (approach, grasp, carry)
    start_from_close_s     start of the perturbed cycle minus the first close command of the gripper in the
                           unperturbed rollout, in seconds of executed actions (a cycle is 0.5 s)
    cycle                  that cycle in the unperturbed rollout, numbered from 0
    gripper_at_start       measured state of the gripper at the start of the cycle (open, closed)
    commanded_size         p01, p02: distance (m); p03, p04: angle (rad); p06: largest joint offset (rad)
    measured_size          p01, p02: distance that the hand moved over the cycle (m)
    success                1 or 0, as labeled
    outcome_source         operator, or cycle_limit for a rollout that ended at the limit of 40 cycles
The videos of the rollouts are in the data package (realrobot/).

A failure rate has a Wilson score interval, the difference of two rates Newcombe's hybrid score interval; both
treat rollouts as independent.  The p of a difference between two phases comes from an exact permutation test
within task and perturbation: each of these strata holds three rollouts per phase, the phase labels are permuted
within the strata, and p is the probability of a difference in the number of failures at least as large in
absolute value as the observed one.

Values are printed with half-up rounding of the exact value, so 16/96 - 10/96 = 6.25 pp prints as 6.3.
"""
from __future__ import annotations

import csv
import functools
import math
import os
import statistics
import sys
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction

from ..config import REPO

RESULTS = os.path.join(REPO, "results", "realrobot")
PHASES = ("approach", "grasp", "carry")
TASKS = ("bowl_on_cabinet", "bowl_on_plate", "cup_on_tray", "tape_in_basket")
PERTURBATIONS = ("p01", "p02", "p03", "p04", "p05", "p06", "p07", "p08")
INVERTED_GRIPPER, LATERAL_SHIFT = "p05", "p02"
# p01-p04 and p06 hold the gripper command at its value at the start of their cycle; p07 and p08 are applied by hand
HOLD_GRIPPER = ("p01", "p02", "p03", "p04", "p06")
BY_HAND = ("p07", "p08")
CYCLE_S = Fraction(1, 2)
Z = statistics.NormalDist().inv_cdf(0.975)

TABLE_S43_COLUMNS = ("perturbation", "name", "commanded size", "A", "G", "C", "all")
TOTALS_COLUMNS = ("perturbations", "A", "G", "C", "all")
PER_TASK_COLUMNS = ("task", "A", "G", "C")


def _rows(columns, values):
    return [dict(zip(columns, v)) for v in values]


# Table S43 as printed: failures of 12 per phase and of 36 in all ("-": the dash of p05).  The last column is also
# the sum column of Fig. S6a.
EXPECTED_TABLE_S43 = _rows(TABLE_S43_COLUMNS, (
    ("p01", "reverse_translation", "3.2-4.6 cm", "1", "1", "0", "2"),
    ("p02", "lateral_offset", "2.0-3.0 cm", "0", "0", "0", "0"),
    ("p03", "forward_axis_rotation", "8.6-12.7 deg", "0", "0", "0", "0"),
    ("p04", "lateral_axis_rotation", "13.9-20.3 deg", "3", "1", "0", "4"),
    ("p05", "inverted_gripper", "-", "6", "0", "7", "13"),
    ("p06", "joint_noise", "peak 0.051-0.079 rad", "2", "1", "0", "3"),
    ("p07", "one_distractor_moved", "not logged", "1", "0", "2", "3"),
    ("p08", "two_distractors_moved", "not logged", "3", "1", "1", "5"),
    ("all", "", "", "16", "4", "10", "30"),
))
# The two rows of totals of Fig. S6a and the panel of Fig. S6b (failures of 24).
EXPECTED_TOTALS = _rows(TOTALS_COLUMNS, (
    ("all 8 types", "16/96", "4/96", "10/96", "30/288"),
    ("without the inverted gripper", "10/84", "4/84", "3/84", "17/252"),
))
EXPECTED_PER_TASK = _rows(PER_TASK_COLUMNS, (
    ("bowl_on_cabinet", "1", "3", "3"),
    ("bowl_on_plate", "4", "1", "3"),
    ("cup_on_tray", "5", "0", "2"),
    ("tape_in_basket", "6", "0", "2"),
))
# The numbers of the text as printed ("-": the paper's minus sign).  The first group is Sec. 4.1, the rest Sec. S7
# and the header of Fig. S6a.
EXPECTED_NUMBERS = {
    "perturbed rollouts, tasks, perturbations": "288, 4, 8",
    "failures at the approach, at the grasp, while carrying": "16, 4, 10 of 96",
    "tasks in which the approach led": "3 of 4",
    "approach minus grasp": "+12.5 pp [3.9, 21.6], p 0.008",
    "failures, of them from the inverted gripper command": "30, 13",
    "without the inverted gripper command": "10, 4, 3 of 84",
    "approach minus grasp without it": "+7.1 pp [-1.5, +16.3], p 0.17",
    "failures after the lateral shift": "0 of 36",

    "approach minus carry": "+6.3 pp [-3.6, +16.1], p 0.23",
    "approach minus carry without the inverted gripper command": "+8.3 pp [0.0, 17.3], p 0.08",
    "failed rollouts at the cycle limit, marked by the operator": "25, 5",
    "inverted gripper command, failures per phase": "6, 0, 7",
    "p01-p04 and p06 at the approach where they delay the first close command": "6 of 45",
    "the same in the fourth task": "0 of 15",
    "failures at the approach from p07 and p08": "4",
    "without the inverted gripper command, tasks in which the approach leads, ties": "2, 1",
    "perturbed cycle of the unperturbed rollout": "approach 4 or 5, grasp 7 or 8, carry 8 to 10",
    "start of the approach cycle before the first close command (s)": "0.25 to 0.5",
    "start of the grasp cycle after it (s)": "1.05 to 1.5",
    "start of the carry cycle after it (s)": "1.7 to 2.5",
    "gripper at the start of the cycle": "open, closed, closed",
    "median start over the tasks, from the first close command (s)": "-0.4, +1.2, +1.9",
    "p01, measured displacement of the hand (cm)": "2.4 to 4.0, median 3.2, a median 20% less than commanded",
    "p02, measured displacement of the hand (cm)": "1.4 to 2.4, median 1.8, a median 26% less than commanded",
}


@functools.lru_cache(maxsize=None)
def rollouts():
    """Every row of the table, unperturbed rollouts included."""
    with open(os.path.join(RESULTS, "rollouts.csv"), newline="", encoding="utf-8") as f:
        return tuple(csv.DictReader(f))


def perturbed(phase=None, perturbation=None, task=None, without=()):
    """The perturbed rollouts of one phase, perturbation and task (None: all), leaving out those in `without`."""
    return [r for r in rollouts() if r["perturbation"] != "none" and r["perturbation"] not in without
            and phase in (None, r["phase"]) and perturbation in (None, r["perturbation"])
            and task in (None, r["task"])]


def failures(phase=None, perturbation=None, task=None, without=()):
    """(failures, rollouts) among the perturbed rollouts selected as in perturbed()."""
    rows = perturbed(phase, perturbation, task, without)
    return sum(r["success"] == "0" for r in rows), len(rows)


def wilson(k, n):
    """Wilson score interval of k failures in n rollouts: rate, low, high (fractions)."""
    p = k / n
    scale = 1 + Z * Z / n
    center = (p + Z * Z / (2 * n)) / scale
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / scale
    return p, center - half, center + half


def newcombe(k1, n1, k2, n2):
    """Difference of two independent rates with Newcombe's hybrid score interval: the exact difference (a
    Fraction), low, high (fractions)."""
    p1, low1, high1 = wilson(k1, n1)
    p2, low2, high2 = wilson(k2, n2)
    d = Fraction(k1, n1) - Fraction(k2, n2)
    return d, float(d) - math.hypot(p1 - low1, high2 - p2), float(d) + math.hypot(high1 - p1, p2 - low2)


def exact_permutation_p(strata):
    """Two-sided exact permutation test of the failures of group a minus those of group b, with the group labels
    permuted within strata.  strata: per stratum (failures in a, rollouts in a, failures in b, rollouts in b).
    Under the permutation the failures of a stratum that fall in a are hypergeometric; the null distribution of
    the difference is the convolution over the strata."""
    null = {0: Fraction(1)}
    observed = 0
    for fa, na, fb, nb in strata:
        k, n = fa + fb, na + nb
        observed += fa - fb
        stratum = {2 * z - k: Fraction(math.comb(k, z) * math.comb(n - k, na - z), math.comb(n, na))
                   for z in range(max(0, k - nb), min(k, na) + 1)}
        convolved = {}
        for d0, p0 in null.items():
            for d1, p1 in stratum.items():
                convolved[d0 + d1] = convolved.get(d0 + d1, 0) + p0 * p1
        null = convolved
    return float(sum(p for d, p in null.items() if abs(d) >= abs(observed)))


def phase_difference(a, b, without=()):
    """Failure rate of phase a minus that of phase b: difference, low, high (Newcombe) and the p of the exact
    permutation test within task and perturbation."""
    d, low, high = newcombe(*(failures(a, without=without) + failures(b, without=without)))
    strata = [failures(a, p, task) + failures(b, p, task)
              for task in TASKS for p in PERTURBATIONS if p not in without]
    return {"difference": d, "low": low, "high": high, "p": exact_permutation_p(strata)}


def half_up(x, digits=1):
    """A number as printed: `digits` decimals with half-up rounding; a value that rounds to zero has no sign."""
    exact = Decimal(x.numerator) / Decimal(x.denominator) if isinstance(x, Fraction) else Decimal(repr(float(x)))
    text = str(exact.quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))
    return text.lstrip("-") if float(text) == 0 else text


def signed(text):
    """A printed number with a plus sign if it is positive."""
    return text if text.startswith("-") or float(text) == 0 else "+" + text


def format_p(p):
    """p as Secs. 4.1 and S7 print it: two decimals, three below 0.01."""
    if p < 0.001:
        return "<0.001"
    return "%.3f" % p if p < 0.01 else "%.2f" % p


def printed_difference(a, b, without=()):
    """A difference between two phases as printed: pp, interval, p.  The bounds carry signs if the lower one is
    negative."""
    v = phase_difference(a, b, without)
    low, high = half_up(100 * v["low"]), half_up(100 * v["high"])
    if low.startswith("-"):
        low, high = signed(low), signed(high)
    return "%s pp [%s, %s], p %s" % (signed(half_up(100 * v["difference"])), low, high, format_p(v["p"]))


def commanded_size(perturbation):
    """The range of the commanded size over the 36 rollouts of a perturbation, as Table S43 prints it."""
    sizes = [float(r["commanded_size"]) for r in perturbed(perturbation=perturbation) if r["commanded_size"]]
    if not sizes:
        return "-" if perturbation == INVERTED_GRIPPER else "not logged"
    low, high = min(sizes), max(sizes)
    if perturbation in ("p01", "p02"):
        return "%s-%s cm" % (half_up(100 * low), half_up(100 * high))
    if perturbation in ("p03", "p04"):
        return "%s-%s deg" % (half_up(math.degrees(low)), half_up(math.degrees(high)))
    return "peak %s-%s rad" % (half_up(low, 3), half_up(high, 3))


def table_s43():
    """Table S43: per perturbation the commanded size and the failures at the approach (A), at the grasp (G) and
    while carrying (C), of 12 each, and in all, of 36; the last row sums the eight perturbations."""
    rows = []
    for p in PERTURBATIONS + (None,):
        counts = [failures(phase, p)[0] for phase in PHASES]
        rows.append({"perturbation": p or "all",
                     "name": perturbed(perturbation=p)[0]["perturbation_name"] if p else "",
                     "commanded size": commanded_size(p) if p else "",
                     "A": str(counts[0]), "G": str(counts[1]), "C": str(counts[2]), "all": str(sum(counts))})
    return rows


def totals():
    """The totals of Fig. S6a: failures over rollouts per phase and in all, for the eight perturbations and
    without the inverted gripper command."""
    rows = []
    for name, without in (("all 8 types", ()), ("without the inverted gripper", (INVERTED_GRIPPER,))):
        row = {"perturbations": name}
        for column, phase in zip(("A", "G", "C", "all"), PHASES + (None,)):
            row[column] = "%d/%d" % failures(phase, without=without)
        rows.append(row)
    return rows


def per_task():
    """Fig. S6b: failures per task and phase, of 24."""
    return [dict([("task", task)] + [(column, str(failures(phase, task=task)[0]))
                                     for column, phase in zip(("A", "G", "C"), PHASES)]) for task in TASKS]


def rates():
    """Fig. S6c: the failure rate per phase (%) with its Wilson interval, for the eight perturbations and without
    the inverted gripper command."""
    rows = []
    for phase in PHASES:
        row = {"phase": phase}
        for column, without in (("all types", ()), ("without the inverted gripper", (INVERTED_GRIPPER,))):
            k, n = failures(phase, without=without)
            rate, low, high = wilson(k, n)
            row[column] = "%s [%s, %s] (%d/%d)" % (half_up(100 * rate), half_up(100 * low), half_up(100 * high),
                                                   k, n)
        rows.append(row)
    return rows


def starts(phase):
    """Per task: the start of the perturbed cycle of a phase, in seconds from the first close command."""
    return [Fraction(perturbed(phase, task=task)[0]["start_from_close_s"]) for task in TASKS]


def displacement(perturbation):
    """The measured displacement of the hand in the rollouts of p01 or p02, as printed."""
    rows = perturbed(perturbation=perturbation)
    moved = [100 * float(r["measured_size"]) for r in rows]
    share = statistics.median(float(r["measured_size"]) / float(r["commanded_size"]) for r in rows)
    return "%s to %s, median %s, a median %s%% less than commanded" % (
        half_up(min(moved)), half_up(max(moved)), half_up(statistics.median(moved)), half_up(100 * (1 - share), 0))


def numbers():
    """The real-robot numbers of Secs. 4.1 and S7 as printed: {name: value}, names as in EXPECTED_NUMBERS."""
    no_inv = (INVERTED_GRIPPER,)
    by_task = [[failures(phase, task=task)[0] for phase in PHASES] for task in TASKS]
    by_task_no_inv = [[failures(phase, task=task, without=no_inv)[0] for phase in PHASES] for task in TASKS]
    failed = [r for r in perturbed() if r["success"] == "0"]
    # the tasks whose approach cycle holds the first close command: p01-p04 and p06 delay it there
    delayed = [task for task, start in zip(TASKS, starts("approach")) if -CYCLE_S < start <= 0]
    hold = [r for r in perturbed("approach") if r["perturbation"] in HOLD_GRIPPER]
    cycles = {phase: sorted({int(r["cycle"]) for r in perturbed(phase)}) for phase in PHASES}
    median_start = [statistics.median(starts(phase)) for phase in PHASES]
    names = list(EXPECTED_NUMBERS)
    values = (
        "%d, %d, %d" % (len(perturbed()), len({r["task"] for r in perturbed()}),
                        len({r["perturbation"] for r in perturbed()})),
        "%d, %d, %d of %d" % (tuple(failures(phase)[0] for phase in PHASES) + (failures("approach")[1],)),
        "%d of %d" % (sum(a > max(g, c) for a, g, c in by_task), len(TASKS)),
        printed_difference("approach", "grasp"),
        "%d, %d" % (failures()[0], failures(perturbation=INVERTED_GRIPPER)[0]),
        "%d, %d, %d of %d" % (tuple(failures(phase, without=no_inv)[0] for phase in PHASES)
                              + (failures("approach", without=no_inv)[1],)),
        printed_difference("approach", "grasp", no_inv),
        "%d of %d" % failures(perturbation=LATERAL_SHIFT),

        printed_difference("approach", "carry"),
        printed_difference("approach", "carry", no_inv),
        "%d, %d" % (sum(r["outcome_source"] == "cycle_limit" for r in failed),
                    sum(r["outcome_source"] == "operator" for r in failed)),
        "%d, %d, %d" % tuple(failures(phase, INVERTED_GRIPPER)[0] for phase in PHASES),
        "%d of %d" % (sum(r["success"] == "0" for r in hold if r["task"] in delayed),
                      sum(r["task"] in delayed for r in hold)),
        "%d of %d" % (sum(r["success"] == "0" for r in hold if r["task"] not in delayed),
                      sum(r["task"] not in delayed for r in hold)),
        "%d" % sum(failures("approach", p)[0] for p in BY_HAND),
        "%d, %d" % (sum(a > max(g, c) for a, g, c in by_task_no_inv),
                    sum(a == max(g, c) for a, g, c in by_task_no_inv)),
        ", ".join("%s %s" % (phase, " or ".join(map(str, c)) if len(c) == 2 else "%d to %d" % (c[0], c[-1]))
                  for phase, c in cycles.items()),
        "%g to %g" % (float(-max(starts("approach"))), float(-min(starts("approach")))),
        "%g to %g" % (float(min(starts("grasp"))), float(max(starts("grasp")))),
        "%g to %g" % (float(min(starts("carry"))), float(max(starts("carry")))),
        ", ".join("/".join(sorted({r["gripper_at_start"] for r in perturbed(phase)})) for phase in PHASES),
        ", ".join(signed(half_up(v)) for v in median_start),
        displacement("p01"),
        displacement("p02"),
    )
    return dict(zip(names, values))


def design():
    """Differences from the design of the study, as text: 4 tasks x 3 phases x 8 perturbations x 3 repeats."""
    bad = []
    for task in TASKS:
        for phase in PHASES:
            for p in PERTURBATIONS:
                n = failures(phase, p, task)[1]
                if n != 3:
                    bad.append("%s, %s, %s: %d rollouts, paper 3" % (task, phase, p, n))
    if len(perturbed()) != len(TASKS) * len(PHASES) * len(PERTURBATIONS) * 3:
        bad.append("%d perturbed rollouts, paper 288" % len(perturbed()))
    return bad


def check():
    """Every difference from the paper's printed values, as text ([] if there is none)."""
    bad = design()
    for name, got, want, key in (("Table S43", table_s43(), EXPECTED_TABLE_S43, "perturbation"),
                                 ("Fig. S6a, totals", totals(), EXPECTED_TOTALS, "perturbations"),
                                 ("Fig. S6b", per_task(), EXPECTED_PER_TASK, "task")):
        if [r[key] for r in got] != [r[key] for r in want]:
            bad.append("%s: rows %s, paper %s" % (name, [r[key] for r in got], [r[key] for r in want]))
            continue
        for g, w in zip(got, want):
            bad += ["%s, %s, %s: %s, paper %s" % (name, g[key], c, g[c], w[c]) for c in w if g[c] != w[c]]
    bad += ["%s: %s, paper %s" % (name, value, EXPECTED_NUMBERS[name])
            for name, value in numbers().items() if value != EXPECTED_NUMBERS[name]]
    return bad


def text(rows):
    """A table as aligned text."""
    columns = list(rows[0])
    width = [max(len(c), max(len(r[c]) for r in rows)) for c in columns]
    lines = [[c.ljust(w) for c, w in zip(columns, width)]]
    lines += [[r[c].ljust(w) for c, w in zip(columns, width)] for r in rows]
    return "\n".join("  ".join(line).rstrip() for line in lines)


def cli(argv=None):
    print("Table S43: failures per perturbation at the approach (A), at the grasp (G) and while carrying (C),")
    print("of 12 each; all: of 36")
    print(text(table_s43()))
    print("\nFig. S6a: failures over rollouts")
    print(text(totals()))
    print("\nFig. S6b: failures per task (of 24)")
    print(text(per_task()))
    print("\nFig. S6c: failure rate (%) with its Wilson interval")
    print(text(rates()))
    print("\nSecs. 4.1 and S7")
    print(text([{"number": name, "value": value} for name, value in numbers().items()]))
    bad = check()
    print("\n%s" % ("all values equal the paper's" if not bad else "\n".join(["differences from the paper:"] + bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(cli())
