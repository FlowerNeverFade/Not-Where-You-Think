"""Tests of the closed-loop model (paper Sec. 5, Secs. S5.2 and S5.4).

    python -m pytest tests/test_closed_loop.py

They need no data, except the last one, which runs when NWYT_DATA points to the data package and checks the paper's
numbers.
"""
from __future__ import annotations

import csv
import gzip
import math
import os

import numpy as np
import pytest

from nwyt.model import closed_loop as cl
from nwyt.model import export

GAIN = cl.curve(np.linspace(0.12, 0.02, cl.N_BINS))
CONTACT = cl.curve(np.linspace(0.5, 0.0, cl.N_BINS))


def no_gain(tau):
    return 0.0


# ------------------------------------------------------------------------------------------------- controller
def test_coefficients_and_shares_as_printed():
    coefficients = cl.controller_coefficients()
    assert ["%.3f" % x for x in coefficients] == ["0.126", "0.542", "0.203", "0.210"]
    first, steady = cl.controller_shares(coefficients)
    assert "%.1f" % (100 * first) == "12.6"
    assert "%.1f" % (100 * steady) == "26.5"


@pytest.mark.parametrize("stiffness, rate_hz, percent", [(300, 20, "36"), (1500, 20, "65"), (150, 10, "47"),
                                                         (150, 40, "14")])
def test_other_controllers(stiffness, rate_hz, percent):
    steady = cl.controller_shares(cl.controller_coefficients(stiffness, rate_hz))[1]
    assert "%.0f" % (100 * steady) == percent


def test_coefficients_of_the_recursion():
    closed = cl.controller_coefficients()
    assert cl.COEFFICIENTS == cl.controller_coefficients(substeps=cl.SUBSTEPS)
    assert ["%.6f" % x for x in cl.COEFFICIENTS] == ["0.126068", "0.541806", "0.203302", "0.210053"]
    # the same to three decimals as the closed form, different in the fourth
    assert ["%.3f" % x for x in cl.COEFFICIENTS] == ["%.3f" % x for x in closed]
    assert all(1e-5 < abs(x - y) < 5e-4 for x, y in zip(cl.COEFFICIENTS, closed))
    # a finer integration converges to the closed form
    fine = cl.controller_coefficients(substeps=100 * cl.SUBSTEPS)
    assert max(abs(x - y) for x, y in zip(fine, closed)) < 5e-6


def test_constant_command():
    first, steady = cl.controller_shares(cl.COEFFICIENTS)
    d = cl.simulate(np.ones(200), no_gain)
    assert d[1] == pytest.approx(first, rel=1e-12)
    assert d[-1] - d[-2] == pytest.approx(steady, rel=1e-9)


# ------------------------------------------------------------------------------------------------- Eq. 1
@pytest.mark.parametrize("exec_steps", [5, 8])
def test_share_left_does_not_depend_on_the_push_size(exec_steps):
    for steps_left in (1, 7, 20, 60):
        shares = [cl.share_left(steps_left, GAIN, CONTACT, exec_steps, size=m) for m in (0.25, 0.5, 1.0, 3.0)]
        assert np.allclose(shares, shares[0], rtol=1e-12, atol=0.0)


def test_zero_gain_leaves_what_the_controller_gives():
    a, b, a1, b1 = cl.COEFFICIENTS
    free = np.array([[1.0, b], [0.0, b1]])           # (d, v) -> (d, v) over one step without a command
    state = np.zeros(2)
    for _ in range(cl.PUSH_STEPS):
        state = free @ state + np.array([a, a1]) * cl.ACTION_CM

    def offset(t):
        return (np.linalg.matrix_power(free, t - cl.PUSH_STEPS) @ state)[0]

    for exec_steps, steps_left in ((8, 5), (5, 12), (8, 40)):
        expected = offset(exec_steps + steps_left) / offset(exec_steps)
        assert cl.share_left(steps_left, no_gain, None, exec_steps) == pytest.approx(expected, rel=1e-12)
        assert expected > 1.0                        # the hand still coasts outward after the push
    # at rest: the offset at the end of the push plus b v / (1 - b')
    assert cl.simulate(cl.push(400), no_gain)[-1] == pytest.approx(state[0] + b * state[1] / (1.0 - b1), rel=1e-12)


def test_contact_term():
    assert cl.share_left(30, GAIN, lambda tau: 1.0, 8) == pytest.approx(cl.share_left(30, no_gain, None, 8), rel=1e-12)
    assert cl.share_left(30, GAIN, lambda tau: 0.0, 8) == pytest.approx(cl.share_left(30, GAIN, None, 8), rel=1e-12)
    assert cl.share_left(30, GAIN, None, 8) < cl.share_left(30, GAIN, CONTACT, 8) < 1.0


def test_closure_before_the_first_reobservation():
    assert math.isnan(cl.share_left(0, GAIN, CONTACT, 8))
    assert math.isnan(cl.share_left(-3, GAIN, CONTACT, 5))


def test_residual_shift():
    shifts = [cl.residual_shift(u, 16, 16, GAIN, CONTACT, 8) for u in (0.0, 0.01, 0.02, 0.3)]
    assert shifts[0] == 0.0
    assert shifts[2] == pytest.approx(2 * shifts[1], rel=1e-12)
    assert shifts[3] == pytest.approx(30 * shifts[1], rel=1e-12)
    # in a window of e steps the only plan is made before the residual has moved the hand
    alone = cl.simulate(np.full(8, cl.ACTION_CM * 0.1), no_gain)[-1]
    assert cl.residual_shift(0.1, 8, 8, GAIN, CONTACT, 8) == pytest.approx(alone, rel=1e-12)
    assert cl.residual_shift(0.1, 8, 8, GAIN, CONTACT, 5) < alone


# ------------------------------------------------------------------------------------------ gain and contact
def test_binned_mean_and_curve():
    steps = np.array([1, 4, 5, 8, 88, 89, 200])      # bins 0, 0, 1, 1, 21, and two queries beyond 4.4 s
    mean, count = cl.binned_mean(steps, np.array([1.0, 3.0, 10.0, 20.0, 7.0, 99.0, 99.0]))
    assert count.sum() == 5 and list(count[[0, 1, 21]]) == [2, 2, 1]
    assert list(mean[[0, 1, 21]]) == [2.0, 15.0, 7.0]
    assert mean[11] == pytest.approx(11.0)           # empty bins: between their neighbours
    k = cl.curve(mean)
    assert k(0.1) == 2.0 and k(0.01) == 2.0 and k(9.0) == 7.0
    assert k(0.2) == pytest.approx(8.5)


def test_gain_queries():
    use = cl.gain_queries([1.0, 1.0, 0.5, 0.5, 0.25], [0.99, 1.0, 0.49, 0.5, 2.0])
    assert use.tolist() == [False, True, False, True, False]


# ------------------------------------------------------------------------------------------------- Eq. 3
def test_failure_curve():
    n = 20000
    rng = np.random.default_rng(1)
    d = rng.uniform(0.0, 8.0, n)
    truth = (-3.0, 0.7, -0.02)
    failed = (rng.random(n) < cl.failure_curve(truth, d)).astype(float)
    grid = np.linspace(0.0, 8.0, 33)
    beta = cl.fit_failure_curve(d, failed)
    assert np.abs(cl.failure_curve(beta, grid) - cl.failure_curve(truth, grid)).max() < 0.02
    # the fit stops where the gradient of its objective is small: the penalty is on b1 and b2, not on b0
    for penalty in (1.0, 50.0):
        b0, b1, b2 = cl.fit_failure_curve(d, failed, penalty=penalty)
        error = cl.failure_curve((b0, b1, b2), d) - failed
        gradient = [error.mean(), (d @ error + penalty * b1) / n, ((d * d) @ error + penalty * b2) / n]
        assert max(abs(x) for x in gradient) < 2e-4
    assert float(cl.failure_curve((0.0, 0.0, 0.0), 3.0)) == 0.5
    assert float(cl.predict_failure(beta, 4.0, 0.5)) == pytest.approx(float(cl.failure_curve(beta, 2.0)))


# ------------------------------------------------------------------------------------------------- export
def write_table(path, names, rows):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "wt", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(names)
        w.writerows(rows)


def test_export_runs_on_made_up_tables(tmp_path):
    rng = np.random.default_rng(0)
    exec_steps = {"oft": 8, "pi0": 5, "pi05": 5, "groot": 8}
    branches, queries = [], []
    for policy, e in exec_steps.items():
        for init in range(12):
            for phase, s, g in (("free", 0, 90), ("free", 60, 90), ("approach", 78, 90), ("grasp", 88, 90),
                                ("grasp", 91, 90)):
                for direction in ("+x", "-x", "+y", "-y"):
                    for size in (0.5, 1.0):
                        closure = g - s if g > s else ""
                        offset = 4.0 * size * rng.uniform(0.8, 1.2)
                        left = offset * rng.uniform(0.2, 1.1)
                        failed = rng.random() < 0.1 + 0.08 * left
                        branches.append([policy, 0, init, phase, direction, size, e, s, g, closure, offset,
                                         left if closure else "", int(bool(closure)),
                                         int(rng.integers(0, 6)) if closure else "", 1, int(not failed)])
                        for q in range(e, g - s, e):
                            queries.append([policy, 0, init, phase, direction, size, q, g - s - q, offset,
                                            0.15 * offset * rng.uniform(0.0, 2.0), int(rng.random() < 0.2)])
    probes = [["oft", 0, 0, steps, "+x", 1.0, rng.uniform(0.05, 0.15)] for steps in (2, 8, 20, 40) for _ in range(3)]
    folder = tmp_path / "data" / "model"
    folder.mkdir(parents=True)
    write_table(str(folder / "pushed_branches.csv.gz"),
                ["policy", "task", "init", "phase", "direction", "size", "exec_steps", "s", "g", "steps_to_closure",
                 "offset_cm", "misalignment_cm", "same_object", "closure_delay", "success_unpushed", "success"],
                branches)
    write_table(str(folder / "pushed_queries.csv.gz"),
                ["policy", "task", "init", "phase", "direction", "size", "query_step", "steps_to_closure", "offset_cm",
                 "commanded_shift_cm", "contact"], queries)
    write_table(str(folder / "probe_queries_oft.csv"),
                ["policy", "task", "init", "steps_to_closure", "direction", "moved_cm", "gain"], probes)
    out = tmp_path / "out"
    assert export.cli(["--data", str(tmp_path / "data"), "--out", str(out)]) == 1     # made-up values: not the paper's
    names = sorted(p.name for p in out.iterdir())
    assert names == sorted(["gain.csv", "contact.csv", "fig3_offset.csv", "fig3_failure_time.csv",
                            "fig3_failure_policy.csv", "failure_group.csv", "failure_push05.csv",
                            "fig3_residual_shift.csv", "fig3_scalars.json"])
    with open(out / "fig3_failure_policy.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["policy"] for r in rows] == ["oft", "pi0", "pi05", "groot", "pooled"]
    assert int(rows[-1]["n"]) == 4 * 12 * 4 and all(0.0 <= float(r["model"]) <= 1.0 for r in rows)
    assert b"\r" not in (out / "fig3_offset.csv").read_bytes()


needs_data = pytest.mark.skipif(not os.environ.get("NWYT_DATA"), reason="needs the data package (NWYT_DATA)")


@needs_data
def test_paper_values_from_the_data_package(tmp_path):
    assert export.cli(["--out", str(tmp_path)]) == 0


@needs_data
def test_paper_values_with_the_closed_form_coefficients():
    out = export.compute(os.path.join(os.environ["NWYT_DATA"], "model"), coefficients=cl.controller_coefficients())
    assert export.report(out) == []
