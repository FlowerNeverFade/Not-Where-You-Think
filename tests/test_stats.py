"""Pooling of cells (paper Sec. 3.4)."""
import math

import numpy as np

from nwyt import stats


def test_equal_cells_pool_to_their_mean_without_heterogeneity():
    mean, low, high, tau2, k, se = stats.dersimonian_laird([(0.2, 0.1)] * 4)
    assert k == 4 and tau2 == 0.0
    assert math.isclose(mean, 0.2) and math.isclose(se, 0.05)
    assert math.isclose(low, 0.2 - 1.96 * 0.05) and math.isclose(high, 0.2 + 1.96 * 0.05)


def test_dersimonian_laird_against_a_worked_example():
    est = [(0.10, 0.05), (0.30, 0.10), (0.50, 0.05)]
    m = np.array([e[0] for e in est])
    v = np.array([e[1] ** 2 for e in est])
    w = 1 / v
    fixed = (w * m).sum() / w.sum()
    q = (w * (m - fixed) ** 2).sum()
    tau2 = (q - 2) / (w.sum() - (w ** 2).sum() / w.sum())
    ws = 1 / (v + tau2)
    mean, _, _, t2, k, se = stats.dersimonian_laird(est)
    assert math.isclose(t2, tau2) and tau2 > 0
    assert math.isclose(mean, (ws * m).sum() / ws.sum()) and math.isclose(se, math.sqrt(1 / ws.sum()))


def test_p_value_and_its_printed_form():
    assert math.isclose(stats.p_value(1.96, 1.0), 0.05, abs_tol=1e-3)
    assert stats.format_p(0.0004) == "<0.001"
    assert stats.format_p(0.0131) == "0.013"
    assert stats.format_p(0.214) == "0.21"


def test_a_cell_without_variation_is_kept_with_a_floor():
    cells = {"a": {"stats": {"x": (0.0, 0.0)}, "n": 50}, "b": {"stats": {"x": (0.2, 0.05)}, "n": 50}}
    assert stats.pooled(cells, "x", floor=0.5)["cells"] == 2
    assert stats.pooled({"a": cells["a"]}, "x", floor=0.5)["se"] == 0.5 / 50
