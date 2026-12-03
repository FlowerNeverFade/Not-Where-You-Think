"""Closed-loop model of the offset that a push leaves at the closure (paper Sec. 5 with Eqs. 1-3, Secs. S5.2, S5.4).

After a push of size m that starts at step s, the policy first sees the offset d of the hand from the unpushed path
at its next query, s + e.  At every query q from then on it commands c = -k(tau_q) (1 - p(tau_t)) d_q for the e steps
of its chunk, and the controller follows each commanded shift with a lag (Eq. 1):

    d[t+1] = d[t] + a c[t] + b v[t]       d   lateral offset of the pushed hand from the unpushed path (cm)
    v[t+1] = a' c[t] + b' v[t]            v   the hand's velocity times the control step (cm)

    tau     time to the unpushed closure g, in seconds (control steps / 20)
    k(tau)  commanded gain: the share of the offset that the policy commands back per step
    p(tau)  contact share: the share of queries whose pushed hand touches the target

Between queries the hand removes about r(tau) = alpha k(tau) (1 - p(tau)) of the offset per step, alpha being the
share of a constant command that the controller carries out per step in steady motion (Eq. 2).  The share
S = d[g] / d[s+e] of the offset is still there at the unpushed closure, and a failure curve fitted on free-motion
pushes gives P(fail) = L(S d[s+e]), logit L(d) = b0 + b1 d + b2 d^2 (Eq. 3).

    controller_coefficients, controller_shares          the controller's step map (Sec. S5.2)
    gain_queries, binned_mean, curve                    k(tau) and p(tau) from the queries of pushed branches
    simulate, push, share_left, residual_shift          the recursion of Eq. 1 and what the paper reads from it
    fit_failure_curve, failure_curve, predict_failure   Eq. 3

The recursion uses COEFFICIENTS, the controller's equation integrated numerically with 2,000 sub-steps per control
step (a, b, a', b' = 0.126068, 0.541806, 0.203302, 0.210053), with which the paper's Fig. 3 and Table S25 were
computed; the closed form of the same equation, controller_coefficients() (0.125992, 0.542063, 0.203274, 0.210119,
which give the 12.6% and 26.5% that the paper prints), differs from it in the fourth decimal.

Pure functions, numpy and scipy only.  `python -m nwyt model` recomputes the paper's numbers with them.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import optimize
from scipy.special import expit

RATE_HZ = 20.0         # control rate of LIBERO
ACTION_CM = 5.0        # one action unit shifts the controller target by 5 cm
PUSH_STEPS = 4         # a push lasts four steps
BIN_STEPS = 4          # k(tau) and p(tau) are measured in 0.2 s bins of tau ...
N_BINS = 22            # ... up to 4.4 s before the closure
TAU_EDGES = np.round(np.arange(N_BINS + 1) * BIN_STEPS / RATE_HZ, 2)
TAU_MID = (TAU_EDGES[:-1] + TAU_EDGES[1:]) / 2
SUBSTEPS = 2000        # sub-steps per control step of the numerical step map


# ------------------------------------------------------------------------------------------------- controller
def controller_coefficients(stiffness=150.0, rate_hz=RATE_HZ, substeps=None):
    """(a, b, a', b') of Eq. 1 for an operational-space controller with critical damping whose target is set, at
    every control step, to the hand position plus the commanded shift (Sec. S5.2).

    The distance x of the hand to its target follows x'' = -w^2 x - 2 w x' with w = sqrt(stiffness).  Over one
    control step T = 1 / rate_hz this gives (Sec. S5.4)

        a = 1 - (1 + wT) exp(-wT),   b = exp(-wT),   a' = (wT)^2 exp(-wT),   b' = (1 - wT) exp(-wT).

    substeps: integrate the equation with this many semi-implicit Euler steps per control step instead."""
    period = 1.0 / rate_hz
    if substeps is None:
        x = math.sqrt(stiffness) * period
        ex = math.exp(-x)
        return 1.0 - (1.0 + x) * ex, ex, x * x * ex, (1.0 - x) * ex
    a, a1 = _integrate(1.0, 0.0, stiffness, period, substeps)
    b, b1 = _integrate(0.0, 1.0, stiffness, period, substeps)
    return a, b, a1, b1


def _integrate(command, velocity, stiffness, period, substeps):
    """One control step: displacement of the hand and its new velocity times the period, for a commanded shift and a
    start velocity (times the period)."""
    damping = 2.0 * math.sqrt(stiffness)
    dt = period / substeps
    x, rate = command, -velocity / period
    for _ in range(substeps):
        rate += (-stiffness * x - damping * rate) * dt
        x += rate * dt
    return command - x, -rate * period


def controller_shares(coefficients):
    """Share of a constant commanded step that the hand covers in the first control step from rest, a, and per step
    in steady motion, a + b a' / (1 - b'): the alpha of Eq. 2."""
    a, b, a1, b1 = coefficients
    return a, a + b * a1 / (1.0 - b1)


COEFFICIENTS = controller_coefficients(substeps=SUBSTEPS)


# ----------------------------------------------------------------------------------------- gain and contact share
def gain_queries(size, offset_cm):
    """The queries that enter k(tau) and p(tau): push 1.0 with an offset of at least 1 cm and push 0.5 with at
    least 0.5 cm (Sec. S5.4, "Parameters")."""
    size, offset_cm = np.asarray(size, float), np.asarray(offset_cm, float)
    return ((size == 1.0) & (offset_cm >= 1.0)) | ((size == 0.5) & (offset_cm >= 0.5))


def binned_mean(steps_to_closure, values):
    """Mean of `values` in the 0.2 s bins of tau, (0, 0.2] ... (4.2, 4.4] s, and the number of values per bin.
    steps_to_closure: control steps from each query to the unpushed closure.  A bin without values gets the linear
    interpolation of its neighbours."""
    index = (np.asarray(steps_to_closure, int) - 1) // BIN_STEPS
    values = np.asarray(values, float)
    keep = (index >= 0) & (index < N_BINS)
    count = np.bincount(index[keep], minlength=N_BINS)
    total = np.bincount(index[keep], weights=values[keep], minlength=N_BINS)
    filled = count > 0
    mean = np.interp(np.arange(N_BINS), np.flatnonzero(filled), total[filled] / count[filled])
    return mean, count


def curve(bin_values):
    """k(tau) or p(tau) as a function of tau in seconds from its values in the bins: linear between the bin
    centers, constant before the first and after the last."""
    bin_values = np.asarray(bin_values, float)
    return lambda tau: float(np.interp(tau, TAU_MID, bin_values))


# ------------------------------------------------------------------------------------------------- Eq. 1
def simulate(added, gain, contact=None, exec_steps=8, first_query=None, coefficients=COEFFICIENTS, rate_hz=RATE_HZ):
    """Eq. 1: the offset d[0 .. n] over the n = len(added) steps before the unpushed closure, starting at rest.

    added        shift commanded at each step on top of the policy's correction (cm): the push or a residual
    gain         k(tau), a function of the time to the closure in seconds
    contact      p(tau); None leaves the contact term out
    exec_steps   e: the policy plans again every e steps, from step `first_query` on (default e, the first
                 re-observation after a push that starts at step 0)
    coefficients (a, b, a', b')

    d[n] is the offset when the gripper closes at the unpushed time."""
    a, b, a1, b1 = coefficients
    n = len(added)
    first_query = exec_steps if first_query is None else first_query
    d = np.zeros(n + 1)
    velocity = correction = 0.0
    for t in range(n):
        tau = (n - t) / rate_hz
        shift = float(added[t])
        if t >= first_query:
            if (t - first_query) % exec_steps == 0:
                correction = -gain(tau) * d[t]
            shift += correction if contact is None else correction * (1.0 - contact(tau))
        d[t + 1] = d[t] + (a * shift + b * velocity)
        velocity = a1 * shift + b1 * velocity
    return d


def push(steps, size=1.0):
    """The commanded shift of a push of size m over `steps` steps: 5 m cm in each of its four steps."""
    added = np.zeros(steps)
    added[:PUSH_STEPS] = ACTION_CM * size
    return added


def share_left(steps_left, gain, contact=None, exec_steps=8, size=1.0, coefficients=COEFFICIENTS):
    """S = d[g] / d[s+e]: the share of the offset at the first re-observation that is left at the unpushed closure,
    `steps_left` = g - (s + e) steps later (tau_0 = steps_left / 20 s).  The model is linear, so S does not depend on
    the push size.  nan if the gripper closes before the policy sees the push (steps_left < 1)."""
    if steps_left < 1:
        return float("nan")
    d = simulate(push(exec_steps + steps_left, size), gain, contact, exec_steps, coefficients=coefficients)
    return float(d[-1] / d[exec_steps])


def residual_shift(units, start, steps, gain, contact=None, exec_steps=8, coefficients=COEFFICIENTS):
    """Shift of the hand at the closure (cm) caused by a residual of `units` action units per step, held in one
    direction through a window that begins `start` steps before the closure and lasts `steps` steps (Fig. 3d,
    Sec. S5.7).  The policy plans from the start of the window on and pulls the shift back with k(tau); the contact
    term holds back that pull but not the residual, so the shift is an upper bound."""
    added = np.zeros(start)
    added[:steps] = ACTION_CM * units
    return float(simulate(added, gain, contact, exec_steps, first_query=0, coefficients=coefficients)[-1])


# ------------------------------------------------------------------------------------------------- Eq. 3
def fit_failure_curve(offset_cm, failed, penalty=1.0, tol=1e-4, max_iter=2000):
    """Fit logit L(d) = b0 + b1 d + b2 d^2 (Eq. 3) to the outcomes of pushed branches; returns (b0, b1, b2).

    offset_cm: misalignment at the closure; failed: 1 if the pushed branch fails.  The fit minimizes the mean negative
    log-likelihood plus penalty (b1^2 + b2^2) / (2 n) with L-BFGS-B, started at zero and stopped at a projected
    gradient below `tol`.  These are the objective and the settings of scikit-learn's LogisticRegression with its
    defaults (L2 penalty with C = 1 / penalty, intercept not penalized), with which the paper's curves were fitted."""
    d = np.asarray(offset_cm, float)
    y = np.asarray(failed, float)
    x = np.column_stack([d, d * d])
    n = len(y)

    def objective(w):
        z = x @ w[:2] + w[2]
        loss = (np.logaddexp(0.0, z) - y * z).sum() / n + 0.5 * penalty * (w[:2] @ w[:2]) / n
        slope = (expit(z) - y) / n
        return loss, np.append(x.T @ slope + penalty * w[:2] / n, slope.sum())

    fit = optimize.minimize(objective, np.zeros(3), method="L-BFGS-B", jac=True,
                            options={"maxiter": max_iter, "maxls": 50, "gtol": tol, "ftol": 64 * np.finfo(float).eps})
    return float(fit.x[2]), float(fit.x[0]), float(fit.x[1])


def failure_curve(beta, offset_cm):
    """L(d) of Eq. 3 for beta = (b0, b1, b2): the probability that a pushed branch fails when its unpushed branch
    succeeds, at a misalignment of d cm at the closure."""
    d = np.asarray(offset_cm, float)
    return expit(beta[1] * d + beta[2] * (d * d) + beta[0])


def predict_failure(beta, offset_cm, share):
    """Eq. 3: P(fail) = L(S d[s+e]) for a branch that measured the offset d[s+e] at its first re-observation and
    keeps the share S of it at the closure."""
    return failure_curve(beta, np.asarray(share, float) * np.asarray(offset_cm, float))
