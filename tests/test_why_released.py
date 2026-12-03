"""The paper's numbers of Secs. S5.1, S5.5, S5.6, S5.8 and S6.2 from the released rows (folder why/ of the data
package) and from results/why/exec_length_cells.json."""
import csv
import os

import numpy as np
import pytest

from nwyt import config
from nwyt.why import common, exec_length, loop, probe, wrist_held

DATA = os.path.join(os.environ.get("NWYT_DATA") or "data", "why")
CELLS = os.path.join(config.REPO, "results", "why", "exec_length_cells.json")
needs_data = pytest.mark.skipif(not os.path.exists(os.path.join(DATA, "loop_branches.csv.gz")),
                                reason="needs the folder why/ of the data package (NWYT_DATA)")
VLAS = {"oft", "pi0", "pi05", "groot"}


def printed(pool):
    return common.interval(pool["mean"], pool["low"], pool["high"])


@needs_data
def test_table_s41_and_the_gains_with_the_wrist_image_held(capsys):
    result, gains, window = wrist_held.table(DATA, policies=VLAS)
    pooled = result["pooled"]
    assert result["n_starts"] == 7467 and len(result["cells"]) == 40
    assert printed(pooled["all|free|cost"]) == "+2.3 [+0.8, +3.7]"
    assert printed(pooled["all|approach|cost"]) == "+2.6 [+1.0, +4.2]"
    assert printed(pooled["all|approach|loss_held"]) == "+33.5 [+28.1, +38.8]"
    assert printed(pooled["all|contact-free|cost"]) == "-2.4 [-4.3, -0.5]"
    assert printed(pooled["pi0|approach|cost"]) == "+3.9 [+0.6, +7.3]"
    six = wrist_held.table(DATA, tasks={0, 1, 4, 5, 6, 7}, policies=VLAS)[0]
    assert six["n_starts"] == 4517 and printed(six["pooled"]["all|free|cost"]) == "+2.8 [+0.9, +4.7]"
    by = {(g["scope"], g["low_s"]): g for g in gains}
    assert ("%.2f %.2f" % (by[("all", 0.8)]["gain"], by[("all", 0.8)]["gain_held"])) == "0.19 0.02"
    assert ("%.3f %.3f" % (by[("oft", 0.4)]["gain"], by[("oft", 0.4)]["gain_held"])) == "0.141 0.008"
    assert ("%.2f %.2f" % (by[("cosmos", 0.4)]["gain"], by[("cosmos", 0.4)]["gain_held"])) == "0.18 0.08"
    assert ("%.2f %.2f" % (by[("rynn", 0.4)]["gain"], by[("rynn", 0.4)]["gain_held"])) == "0.12 0.00"
    assert "%.1f" % (100 * window[0]) == "6.7"


@needs_data
def test_table_s28_measured_values():
    rows = loop.read_rows(os.path.join(DATA, "loop_branches.csv.gz"))
    groups = [["oft", "pi05"], ["rynn"]]
    changes = {(r["policy"], r["start"], r["change"]): r for r in loop.changes_table(rows, groups=groups)}
    r = changes[("oft", "t-24", "correction_x2")]
    assert common.interval(r["difference"], r["low"], r["high"]) == "-10.0 [-12.7, -7.1]"
    assert "%.2f" % r["share_left"] == "0.47"
    r = changes[("pi05", "t-12", "stiffness_600")]
    assert common.interval(r["difference"], r["low"], r["high"]) == "+4.8 [+1.3, +8.3]"
    assert "%.1f" % (100 * changes[("oft", "t-24", "unchanged")]["failure"]) == "34.7"
    r = changes[("rynn", "t-24", "correction_x2")]
    assert common.interval(r["difference"], r["low"], r["high"]) == "-13.4 [-16.6, -10.0]"
    r = changes[("rynn", "t-24", "correction_x4")]
    assert common.interval(r["difference"], r["low"], r["high"]) == "+11.2 [+7.2, +15.4]"
    contact = {(r["policy"], r["start"]): r for r in loop.contact_table(rows)}
    r = contact[("oft", "t-12")]
    assert ("%.3f [%.3f, %.3f]" % (r["drop"], r["low"], r["high"])) == "0.008 [-0.006, 0.022]"
    assert ("%.3f %.3f" % (r["share_no_contact"], r["share_unchanged"])) == "0.954 0.962"
    pooled = loop.pooled_change(rows)
    assert common.interval(*pooled["all"]["t-24"][:3]) == "-9.0 [-10.9, -7.0]"
    assert common.interval(*pooled["all"]["difference"][:3]) == "-8.1 [-10.5, -5.7]"
    assert common.interval(*pooled["policies"]["difference"][:3]) == "-7.7 [-14.9, -0.5]"
    assert "%.3f" % pooled["policies"]["difference"][3] == "0.036"
    deep = [r["penetration_mm"] for r in rows if r["change"] == "no_finger_contact"
            and r["penetration_mm"] is not None]
    assert "%.0f" % (100 * np.mean(np.array(deep) > loop.PENETRATION_MM)) == "36"
    queries = loop.read_queries(os.path.join(DATA, "loop_queries.csv"))
    response = loop.contact_response(queries)
    assert ("%.3f [%.3f, %.3f]" % (response[1]["ratio"], response[1]["low"], response[1]["high"])) \
        == "0.111 [0.045, 0.185]"
    assert "%.3f" % response[0]["ratio"] == "0.011" and "%.3f" % response[-1]["ratio"] == "0.957"
    printed = [" ".join(line.split()) for line in loop.text(rows, queries, groups).splitlines()]
    assert "oft 0.6 s 890 0.962 0.954 0.008 [-0.006, +0.022] 2 with contact, 2 without" in printed
    assert sum(" with contact, " in line for line in printed) == 4          # two policies, two starts
    assert "oft 1.2 s correction_x2 1000 0.47 24.8 -10.0 [-12.7, -7.1] (236 initial states)" in printed
    assert "correction_x4 pi05 all 20.1% (5777 / 28736)" in printed
    assert "Neutral changes that repeat their unchanged branch: 386 of 386" in printed


@needs_data
def test_fig4a_measured_values():
    """The measured column of results/figures/fig4_loop_interventions.csv, from the rows."""
    rows = loop.read_rows(os.path.join(DATA, "loop_branches.csv.gz"))
    changes = {(r["policy"], r["start"], r["change"]): r for r in loop.changes_table(rows, n_boot=10)}
    with open(os.path.join(config.REPO, "results", "figures", "fig4_loop_interventions.csv"), newline="") as f:
        figure = list(csv.DictReader(f))
    assert len(figure) == 12
    for r in figure:
        start = "t-%d" % round(20 * float(r["push_start_s"]))
        measured = changes[(r["policy"], start, r["intervention"])]["difference"]
        assert float("%.1f" % (100 * measured)) == float(r["measured_pp"])


@needs_data
def test_table_s32():
    rows = probe.read_rows(os.path.join(DATA, "probe_queries.csv.gz"))
    gain = {(r["scope"], r["kind"], r["low_s"]): "%.3f" % r["gain"] for r in probe.gain_table(rows)}
    assert [gain[("pooled", "object", lo)] for lo in (1.0, 0.4, 0.1)] == ["0.116", "0.107", "0.090"]
    assert gain[("oft", "object", 1.0)] == "0.128" and gain[("cosmos", "state", 0.4)] == "0.014"
    closure = {(r["scope"], r["change"]): r for r in probe.closure_table(rows)}
    still = lambda scope, change: "%.0f" % (100 * closure[(scope, change)]["still_closes"])  # noqa: E731
    assert [still("pooled", c) for c in ("object sideways 1-2 cm", "object sideways 3-4 cm", "object sideways 6 cm")] \
        == ["83", "68", "46"]
    assert still("pi05", "wrist image 0.4 s older") == "7" and still("rynn", "wrist image 0.4 s older") == "93"
    assert still("pooled", "hand height in the robot state") == "99"
    assert still("pooled", "new noise draw, same state") == "88"
    assert closure[("oft", "object sideways 1-2 cm")]["states"] == 75


@pytest.mark.skipif(not os.path.exists(CELLS), reason="needs results/why/exec_length_cells.json")
def test_table_s29():
    cells = exec_length.read_cells(CELLS)
    table = {"oft": {8: "+23.5 [+8.0, +39.0]", 4: "+24.4 [+16.9, +31.9]", 1: "+20.6 [+9.9, +31.4]"},
             "pi05": {5: "+10.3 [+2.2, +18.5]", 2: "+8.2 [+5.6, +10.8]", 1: "+10.5 [+6.2, +14.8]"},
             "rynn": {10: "+42.6 [+29.2, +56.0]", 5: "+31.5 [+14.5, +48.6]", 1: "+13.4 [+0.6, +26.2]"}}
    for policy, rows in table.items():
        lengths = cells[policy]["lengths"]
        assert list(lengths) == list(rows)
        for e, value in rows.items():
            assert printed(exec_length.pool(lengths[e]["cells"])["A-F"]) == value
    d = exec_length.pool_difference(cells["rynn"]["lengths"][1]["cells"], cells["rynn"]["lengths"][10]["cells"])
    assert common.interval(*d["A-F"][:3]) == "-29.0 [-50.0, -7.9]"
    oft = cells["oft"]["lengths"]
    assert ["%.1f" % (100.0 * oft[e]["base"][0] / oft[e]["base"][1]) for e in oft] == ["94.0", "90.8", "47.6"]
    assert ["%.1f" % oft[e]["lead"]["approach"]["mean"] for e in oft] == ["13.3", "11.5", "10.0"]
