"""What the experiments of nwyt/why share: the target object, closures, and the steps of a branch.

All of it reads the privileged state of a base run or of a branch, whose columns are named by `priv_names`: the hand
position in columns 0-2 and, for every object o, its position relative to the hand in the columns o_dx, o_dy, o_dz.
"""
from __future__ import annotations

import csv
import gzip
import io

import numpy as np

from .. import stats
from ..phases import NEAR

ACTION_CM = 5.0     # one action unit shifts the controller target by 5 cm (LIBERO)
RATE_HZ = 20.0      # control steps per second


def object_columns(priv_names):
    """{object: columns of its position relative to the hand}."""
    index = {n: k for k, n in enumerate(priv_names)}
    return {n[:-3]: [index[n], index[n[:-3] + "_dy"], index[n[:-3] + "_dz"]] for n in priv_names if n.endswith("_dx")}


def target_object(priv, columns, step):
    """The object nearest to the hand at `step` of a base run (at its first grasp onset: the target object)."""
    priv = np.asarray(priv, np.float32)
    return min(columns, key=lambda o: float(np.linalg.norm(priv[step, columns[o]])))


def closure_onset(grip, rel, near=NEAR):
    """First step at which the gripper command turns positive (closing) with the target within `near` m of the hand,
    or None.  grip: the executed gripper commands; rel: the target's position relative to the hand per state."""
    grip, rel = np.asarray(grip, np.float64), np.asarray(rel, np.float64)
    for j in range(min(len(grip), len(rel))):
        if grip[j] > 0 and (j == 0 or grip[j - 1] <= 0) and np.linalg.norm(rel[j]) <= near:
            return j
    return None


def followed_steps(phase, s, g):
    """How many states of a branch the gain analyses read, counted from its start: up to 30 steps past the first
    grasp onset g of the base run (at most 200) from a free-motion start, 80 from an approach start."""
    return 80 if phase == "approach" else int(min(g - s + 30, 200))


def steps_of(branch, columns, bit=None, limit=None):
    """A branch of a start file as arrays over its steps, counted from the start: hand [n, 3] and rel [n, 3]
    (target minus hand) for its states, u [m, 3] and grip [m] (executed translation and gripper commands; one
    action less than states when the branch is read to its end), touch [n] (1 where the robot touches the target;
    needs `bit`, the target's index among the objects).  limit: read only the first `limit` states."""
    priv = np.asarray(branch["priv"], np.float64)[:limit]
    actions = np.asarray(branch["actions"], np.float64).reshape(-1, 7)[:len(priv)]
    out = {"hand": priv[:, 0:3], "rel": priv[:, columns], "u": actions[:, 0:3], "grip": actions[:, 6]}
    if bit is not None and branch.get("contact") is not None:
        contact = np.asarray(branch["contact"], np.int64)[:len(priv)]
        out["touch"] = ((contact >= 0) & ((contact & (1 << int(bit))) > 0)).astype(np.float64)
    return out


def same_branch(a, b):
    """Two branches with the same executed actions, length and outcome."""
    return (int(a["length"]) == int(b["length"]) and bool(a["success"]) == bool(b["success"])
            and np.array_equal(np.asarray(a["actions"], np.float32), np.asarray(b["actions"], np.float32)))


def query_gains(pushed, reference, queries, exec_steps, closure, min_offset_cm=0.5, touch=None):
    """Commanded gain of a pushed branch at each of its queries (paper Sec. S5.1).

    pushed, reference: `steps_of` a pushed branch and of its unpushed branch; queries: the pushed branch's query
    steps, counted from the start; closure: the reference's first closure.  A query q counts from the first
    re-observation (q >= exec_steps) up to the reference's closure.  Per query:

        offset_cm   horizontal distance between the two hands at q
        gain        the shift of the controller target that the pushed branch commands back toward the reference's
                    path, per step, as a share of the offset: minus the mean difference of the two branches'
                    executed translation over the chunk (up to the next query or the closure), projected on the
                    direction of the offset, times 5 cm per action unit, divided by the offset
        realized    the share of the offset that is gone at the end of the chunk, per step
        touch       1 if `touch` (default: the pushed branch) touches the target at a step of the chunk

    Queries with an offset below `min_offset_cm` are left out.  Returns a list of dicts."""
    hand_p, hand_n = pushed["hand"], reference["hand"]
    touched = (touch if touch is not None else pushed).get("touch")
    m = min(len(hand_p), len(hand_n)) if touched is None else min(len(hand_p), len(hand_n), len(touched))
    qs = [int(q) for q in queries if exec_steps <= q < min(m - 1, closure)]
    out = []
    for k, q in enumerate(qs):
        q2 = min(qs[k + 1] if k + 1 < len(qs) else q + exec_steps, m - 1, closure)
        if q2 <= q:
            continue
        d = (hand_p[q, 0:2] - hand_n[q, 0:2]) * 100.0
        offset = float(np.linalg.norm(d))
        if offset < min_offset_cm:
            continue
        along = d / offset
        commanded = -float((pushed["u"][q:q2, 0:2] - reference["u"][q:q2, 0:2]).mean(0) @ along) * ACTION_CM
        offset2 = float(np.linalg.norm(hand_p[q2, 0:2] - hand_n[q2, 0:2]) * 100.0)
        row = {"query_step": q, "steps_to_closure": int(closure - q), "offset_cm": offset, "gain": commanded / offset,
               "realized": (offset - offset2) / offset / (q2 - q)}
        if touched is not None:
            row["touch"] = float(np.max(touched[q: q2 + 1])) if len(touched[q: q2 + 1]) else float("nan")
        out.append(row)
    return out


# --------------------------------------------------------------------------------------------------- printing
def signed(value, digits=1):
    """A value with its sign, as the paper prints differences; a value that prints as zero has none."""
    text = ("%." + str(digits) + "f") % abs(value)
    return text if float(text) == 0.0 else ("+" if value > 0 else "-") + text


def interval(mean, low, high, scale=100.0, digits=1):
    """An estimate with its interval, e.g. "+2.3 [+0.8, +3.7]"; the values are multiplied by `scale`."""
    return "%s [%s, %s]" % tuple(signed(scale * v, digits) for v in (mean, low, high))


# ------------------------------------------------------------------------------------------------- csv tables
def write_csv(path, columns, rows):
    """Rows (dicts) as CSV with a header; None is an empty field; floats are written unrounded.  A .gz file is
    compressed without a time stamp, so the same rows give the same bytes."""
    text = io.StringIO(newline="")
    w = csv.writer(text, lineterminator="\n")
    w.writerow(columns)
    for r in rows:
        w.writerow(["" if r.get(c) is None else (repr(float(r[c])) if isinstance(r[c], (float, np.floating))
                                                 else r[c]) for c in columns])
    data = text.getvalue().encode("utf-8")
    with open(path, "wb") as f:
        if str(path).endswith(".gz"):
            with gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as gz:
                gz.write(data)
        else:
            f.write(data)


def read_csv(path, numbers=(), integers=()):
    """Rows of a CSV as dicts; the named columns become float or int, an empty field None.  A task that is a number
    becomes an int (LIBERO numbers its tasks)."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for c in numbers:
            if c in r:
                r[c] = float(r[c]) if r[c] != "" else None
        for c in integers:
            if c in r:
                r[c] = int(float(r[c])) if r[c] != "" else None
        if "task" in r and str(r["task"]).lstrip("-").isdigit():
            r["task"] = int(r["task"])
    return rows


def cluster_mean(rows, value, rng, n_boot=2000, cluster=("policy", "task", "init")):
    """Mean of `value` over rows (ratio of sums) with a 95% interval from resampling the clusters; rows whose value
    is None or not finite are left out.  Returns (mean, low, high, rows used), or None without rows."""
    rows = [r for r in rows if r.get(value) is not None and np.isfinite(r[value])]
    if not rows:
        return None
    names = sorted({tuple(r[c] for c in cluster) for r in rows}, key=str)
    index = {c: j for j, c in enumerate(names)}
    sums, counts = np.zeros((len(names), 1)), np.zeros((len(names), 1))
    for r in rows:
        j = index[tuple(r[c] for c in cluster)]
        sums[j, 0] += r[value]
        counts[j, 0] += 1
    return stats.cluster_bootstrap(sums, counts, rng, n_boot)[0]
