"""Statistics shared by the two measures (paper Secs. 3.4, S2.3 and S2.4).

Within a policy-task cell the unit of resampling is the initial state; cells are pooled with a DerSimonian-Laird
random-effects model, whose z-test gives the p-values.
"""
from __future__ import annotations

import math

import numpy as np

Z = 1.96


def dersimonian_laird(estimates):
    """Pool (mean, standard error) pairs.  Returns (mean, low, high, tau^2, cells, standard error) or None."""
    est = [(m, s) for m, s in estimates if np.isfinite(m) and np.isfinite(s) and s > 0]
    if not est:
        return None
    m = np.array([e[0] for e in est])
    v = np.array([e[1] ** 2 for e in est])
    w = 1 / v
    fixed = (w * m).sum() / w.sum()
    q = (w * (m - fixed) ** 2).sum()
    c = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = max(0.0, (q - (len(m) - 1)) / c) if c > 0 else 0.0
    ws = 1 / (v + tau2)
    mu = (ws * m).sum() / ws.sum()
    se = np.sqrt(1 / ws.sum())
    return float(mu), float(mu - Z * se), float(mu + Z * se), float(tau2), len(m), float(se)


def p_value(mean, se):
    """Two-sided p-value of the z-test mean / se."""
    if se is None or not se > 0:
        return float("nan")
    return math.erfc(abs(mean / se) / math.sqrt(2.0))


def pooled(cells, key, floor):
    """Pool one statistic over cells.  cells: {cell: {"stats": {key: (estimate, bootstrap se, ...)}, "n": units}}.
    A cell whose bootstrap standard error is zero (no unit changed) gets floor / n instead of being dropped."""
    est = []
    for st in cells.values():
        if key not in st["stats"]:
            continue
        value, se = st["stats"][key][0], st["stats"][key][1]
        if not np.isfinite(value) or not np.isfinite(se):
            continue
        est.append((value, se if se > 0 else floor / st["n"]))
    out = dersimonian_laird(est)
    if out is None:
        return None
    return {"mean": out[0], "low": out[1], "high": out[2], "tau2": out[3], "cells": out[4], "se": out[5],
            "p": p_value(out[0], out[5])}


def hksj(estimates):
    """Hartung-Knapp-Sidik-Jonkman interval for the DerSimonian-Laird mean: a t distribution with k - 1 degrees of
    freedom and a variance no smaller than DerSimonian-Laird's.  Returns (mean, low, high, cells) or None."""
    from scipy import stats as st
    est = [(m, s) for m, s in estimates if np.isfinite(m) and np.isfinite(s) and s > 0]
    dl = dersimonian_laird(est)
    if dl is None or len(est) < 2:
        return None
    m = np.array([e[0] for e in est])
    v = np.array([e[1] ** 2 for e in est])
    ws = 1 / (v + dl[3])
    k = len(m)
    var = max((ws * (m - dl[0]) ** 2).sum() / ((k - 1) * ws.sum()), 1 / ws.sum())
    half = st.t.ppf(0.975, k - 1) * math.sqrt(var)
    return dl[0], dl[0] - half, dl[0] + half, k


def cluster_bootstrap(sums, counts, rng, n_boot=2000):
    """Ratio-of-sums means with a cluster bootstrap.  sums, counts: [clusters, groups] (per cluster the sum and the
    number of its observations in each group).  Returns per group (mean, low, high, observations)."""
    sums, counts = np.asarray(sums, float), np.asarray(counts, float)
    point = sums.sum(0) / np.maximum(counts.sum(0), 1)
    boots = np.empty((n_boot, sums.shape[1]))
    for b in range(n_boot):
        ix = rng.integers(0, len(sums), len(sums))
        boots[b] = sums[ix].sum(0) / np.maximum(counts[ix].sum(0), 1)
    return [(float(point[j]), float(np.percentile(boots[:, j], 2.5)), float(np.percentile(boots[:, j], 97.5)),
             int(counts[:, j].sum())) for j in range(sums.shape[1])]


def printed(x, digits=1):
    """A value as the paper's tables print it: `digits` decimals of the unrounded value."""
    return ("%." + str(digits) + "f") % x


def format_p(p):
    """p as printed: three decimals below 0.1, two above, "<0.001" below 0.001."""
    if p < 0.001:
        return "<0.001"
    return "%.3f" % p if p < 0.1 else "%.2f" % p
