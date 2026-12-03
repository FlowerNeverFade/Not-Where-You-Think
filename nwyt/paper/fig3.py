"""Figure 3: why the approach is fragile.  The closed-loop model (a), the model against the breaking runs of the four
VLAs on LIBERO-Long (b, c), and how far a residual can move the hand through the model (d).

    python -m nwyt.paper.fig3 --out out/        ->  out/fig3_closed_loop_model.pdf and .png

Reads from results/model/, the output of `python -m nwyt model`, which computes these files from the released branch
tables (--data <folder> draws from another run of it):
    fig3_scalars.json           a: share of a commanded step that the controller carries out per step in steady
                                motion; d: the size that the trained residuals learn (gray band), the misalignment of
                                second-object failures at their closure (horizontal band), the bound of the residual
    fig3_offset.csv             b: share of the push offset left at the closure, by the time from the first
                                re-observation to the closure: measured mean (95% interval), median, the model, and
                                the model without its contact term
    fig3_failure_time.csv       c, left: failure of pushed branches whose unpushed branch succeeds, same bins:
                                measured (95% interval) and model
    fig3_failure_policy.csv     c, right: the same for approach starts, per VLA
    fig3_residual_shift.csv     d: shift of the hand at the closure caused by a residual of u action units per step
                                in one window, three windows

a  One line per box: the push leaves the hand with an offset d; the policy commands k(tau) d per step; the
   controller carries out a fixed share of a commanded step per step; near the object a share p(tau) of the shift is
   held back; at the closure the offset that is left decides the failure, L(d).
b  Filled: mean, open: median, line: model, dashed: model without the contact term.  Tint: the bins in which
   approach pushes are first re-observed.
c  Left as b; right: measured (filled, with interval) and model (open) per VLA.
"""
from __future__ import annotations

import os
import sys

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.textpath import TextToPath

from . import style

NAME = "fig3_closed_loop_model"
VLAS = ("oft", "pi0", "pi05", "groot")
W, H = style.FULL, 2.10
FS, FS_TITLE, FS_LETTER = 6.0, 7.0, 8.0
FS_BOX = 6.5                   # text in the boxes of panel a
CAP = 0.716                    # cap height / font size of the paper's font: centers a line in its box
TAU = chr(0x3c4)               # Greek small letter tau
DASH = (0, (2.2, 1.6))
C_APP, C_GRASP, C_FREE = style.PHASE_COLORS["approach"], style.PHASE_COLORS["grasp"], style.PHASE_COLORS["free"]

# ------------------------------------------------------------------------------------------- layout (inches)
Y0, Y1 = 0.30, 1.70            # axes bottom / top of b, c, d
H_Y = 1.745                    # header row just above the axes
TITLE_Y = 1.982                # baseline of panel letters and titles
A_L, A_R = 0.02, 1.40          # panel a
GAP = 0.07                     # ink of one panel to the y-axis label of the next
YLAB = {"b": 0.290, "c": 0.245, "d": 0.200}    # axes left edge to the left edge of the y-axis label
WB, WC, WC2, WD = 1.14, 0.98, 0.93, 1.405      # axes widths
XB0 = A_R + GAP + YLAB["b"]    # b axes
XB1 = XB0 + WB
XC0 = XB1 + GAP + YLAB["c"]    # c (time) axes
XC1 = XC0 + WC
XC20, XC21 = XC1, XC1 + WC2    # c (per VLA) axes: touch the time axes, which share their y scale
XD0 = XC21 + GAP + YLAB["d"]   # d axes
XD1 = XD0 + WD
LETTER_DX = 0.045              # panel letter this far left of its y-axis label

STYLES = {"n": ("normal", "normal"), "i": ("italic", "normal"), "b": ("normal", "bold")}
TEXT_TO_PATH = TextToPath()


def column(rows, name):
    return np.array([float(r[name]) for r in rows])


def axes_in(fig, x0, y0, w, h):
    return fig.add_axes([x0 / W, y0 / H, w / W, h / H])


def advance(s, size, slant="normal", weight="normal"):
    """Advance width of a text in inches."""
    prop = FontProperties(family=style.FONT, size=size, style=slant, weight=weight)
    return TEXT_TO_PATH.get_text_width_height_descent(s, prop, ismath=False)[0] / 72


def rich(ov, x, y, pieces, size=FS, color=style.INK, ha="left"):
    """One line of text pieces [(text, 'n' | 'i' | 'b')] (normal, italic, bold) laid end to end on the baseline y."""
    widths = [advance(t, size, *STYLES[k]) for t, k in pieces]
    xc = {"left": x, "center": x - sum(widths) / 2, "right": x - sum(widths)}[ha]
    for (t, k), w in zip(pieces, widths):
        slant, weight = STYLES[k]
        ov.text(xc, y, t, fontsize=size, color=color, ha="left", va="baseline", style=slant, fontweight=weight)
        xc += w


def text(ov, x, y, s, size=FS, **kw):
    kw.setdefault("color", style.INK)
    kw.setdefault("va", "baseline")
    return ov.text(x, y, s, fontsize=size, **kw)


def letter(ov, x, name, title):
    text(ov, x, TITLE_Y, name, size=FS_LETTER, fontweight="bold", ha="left")
    text(ov, x + 0.125, TITLE_Y, title, size=FS_TITLE, ha="left")


def arrow(ov, p0, p1, color=style.INK2, ls="-"):
    ov.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=5.5, lw=0.7, color=color, linestyle=ls,
                                 shrinkA=0, shrinkB=0, connectionstyle="arc3", zorder=3))


def interval(ax, x, est, lo, hi, color, marker="o"):
    """Estimate with its 95% interval."""
    ax.plot([x, x], [lo, hi], color=color, lw=0.9, solid_capstyle="butt", zorder=4)
    ax.plot(x, est, marker, ms=3.0, color=color, mfc=color, mec=color, mew=0.8, zorder=5)


def to_in(ax, x, y):
    """Data coordinates of an axes -> inches on the overlay."""
    px = ax.transData.transform((x, y))
    return px[0] / ax.figure.dpi, px[1] / ax.figure.dpi


# ============================================================================================ a: the closed loop
def panel_a(ov, steady_share):
    letter(ov, 0.017, "a", "Closed-loop model")
    lines = {
        "hand": [("Hand", "b"), (": offset ", "n"), ("d", "i")],
        "policy": [("Policy", "b"), (": ", "n"), ("k", "i"), ("(", "n"), (TAU, "i"), (")", "n"), ("d", "i"),
                   (" per step", "n")],
        "controller": [("Controller", "b"), (": %.1f%% per step" % (100 * steady_share), "n")],
        "contact": [("Contact", "b"), (": ", "n"), ("p", "i"), ("(", "n"), (TAU, "i"), (")", "n"),
                    (" held back", "n")],
        "closure": [("Closure", "b"), (": failure ", "n"), ("L", "i"), ("(", "n"), ("d", "i"), (")", "n")],
    }
    order = ("hand", "policy", "controller", "contact", "closure")
    wtext = max(sum(advance(t, FS_BOX, *STYLES[k]) for t, k in lines[n]) for n in order)
    bx0 = A_L + 0.015                         # boxes: all as wide as the longest line needs
    bx1 = bx0 + wtext + 2 * 0.07
    xc = (bx0 + bx1) / 2
    xr = bx1 + 0.11                           # return path
    hb = 0.175                                # box height
    ytop, ybot = 1.72, 0.04                   # top of the first box, bottom of the last one
    gap = (ytop - ybot - len(order) * hb) / (len(order) - 1)
    top = {n: ytop - i * (hb + gap) for i, n in enumerate(order)}
    for n in order:
        last = n == "closure"
        ov.add_patch(FancyBboxPatch((bx0, top[n] - hb), bx1 - bx0, hb, boxstyle="round,pad=0,rounding_size=0.03",
                                    ec=style.INK if last else style.INK2, fc="white", lw=0.7 if last else 0.6,
                                    zorder=2))
        rich(ov, xc, top[n] - hb / 2 - CAP * FS_BOX / 72 / 2, lines[n], size=FS_BOX, ha="center")
    # the loop: hand -> policy -> controller -> contact -> back to the hand (return path on the right)
    for n0, n1 in zip(order[:3], order[1:4]):
        arrow(ov, (xc, top[n0] - hb), (xc, top[n1]))
    ym, yh = top["contact"] - hb / 2, top["hand"] - hb / 2
    ov.add_line(Line2D([bx1, xr, xr], [ym, ym, yh], color=style.INK2, lw=0.7, zorder=3))
    arrow(ov, (xr, yh), (bx1, yh))
    # the push enters the hand from above; at the closure the offset that is left decides the failure
    xp = bx0 + 0.17
    arrow(ov, (xp, ytop + 0.17), (xp, ytop), color=style.INK)
    text(ov, xp + 0.045, ytop + 0.065, "push", ha="left")
    arrow(ov, (xc, top["contact"] - hb), (xc, top["closure"]), ls=(0, (2.0, 1.4)))


# ============================================================================================ b: offset left
def panel_b(fig, ov, rows):
    ax = axes_in(fig, XB0, Y0, XB1 - XB0, Y1 - Y0)
    style.hgrid(ax)
    ax.axvspan(0, 0.5, color=style.PHASE_TINTS["approach"], lw=0, zorder=0)
    t = (column(rows, "time_low_s") + column(rows, "time_high_s")) / 2
    ax.plot(t, column(rows, "model"), color=style.INK, lw=1.0, zorder=3)
    ax.plot(t, column(rows, "model_no_contact"), color=style.INK2, lw=0.9, ls=DASH, zorder=3)
    mean, low, high = (column(rows, "measured_" + k) for k in ("mean", "low", "high"))
    for i in range(len(rows)):
        interval(ax, t[i], mean[i], low[i], high[i], style.INK)
    ax.plot(t, column(rows, "measured_median"), "o", ms=3.0, mfc="white", mec=style.INK2, mew=0.7, lw=0, zorder=5)
    ax.set_xlim(0, 3.0)
    ax.set_ylim(0, 1.05)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0", "0.5", "1"])
    ax.set_xlabel("Re-observation to closure (s)")
    ax.set_ylabel("Offset left at the closure")
    letter(ov, XB0 - YLAB["b"] - LETTER_DX, "b", "Offset left at the closure")
    return ax


# ============================================================================================ c: failure
def panel_c(fig, ov, by_time, by_policy):
    ax = axes_in(fig, XC0, Y0, XC1 - XC0, Y1 - Y0)
    style.hgrid(ax)
    ax.axvspan(0, 0.5, color=style.PHASE_TINTS["approach"], lw=0, zorder=0)
    t = (column(by_time, "time_low_s") + column(by_time, "time_high_s")) / 2
    ax.plot(t, 100 * column(by_time, "model"), color=style.INK, lw=1.0, zorder=3)
    est, low, high = (column(by_time, k) for k in ("measured", "measured_low", "measured_high"))
    for i in range(len(by_time)):
        interval(ax, t[i], 100 * est[i], 100 * low[i], 100 * high[i], style.INK)
    ax.set_xlim(0, 3.0)
    ylim = (0, 48)
    ax.set_ylim(*ylim)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_yticks([0, 20, 40])
    ax.set_xlabel("Re-observation to closure (s)")
    ax.set_ylabel("Failure after a push (%)")
    letter(ov, XC0 - YLAB["c"] - LETTER_DX, "c", "Failure after a push")
    # per VLA, approach starts
    a2 = axes_in(fig, XC20, Y0, XC21 - XC20, Y1 - Y0)
    style.hgrid(a2)
    a2.set_ylim(*ylim)
    a2.set_yticks([0, 20, 40])
    a2.set_yticklabels([])
    a2.tick_params(axis="y", length=0)
    for i, m in enumerate(VLAS):
        r = by_policy[m]
        interval(a2, i - 0.13, 100 * r["measured"], 100 * r["measured_low"], 100 * r["measured_high"], C_APP,
                 marker=style.POLICY_MARKERS[m])
        a2.plot(i + 0.15, 100 * r["model"], style.POLICY_MARKERS[m], ms=3.0, mfc="white", mec=C_APP, mew=0.8,
                zorder=5)
    a2.set_xlim(-0.5, len(VLAS) - 0.3)
    a2.set_xticks([])
    return ax, a2


# ============================================================================================ d: fixing bound
def panel_d(fig, ov, shift, residual):
    ax = axes_in(fig, XD0, Y0, XD1 - XD0, Y1 - Y0)
    style.hgrid(ax)
    m0, m1 = residual["failure_misalignment_cm"]
    u0, u1 = residual["learned_units"]
    ax.axhspan(m0, m1, color=style.PHASE_TINTS["grasp"], lw=0, zorder=0)
    ax.axvspan(u0, u1, color=style.INK, alpha=0.16, lw=0, zorder=1)
    for window, color in (("free", C_FREE), ("grasp", C_GRASP), ("approach", C_APP)):
        rows = [r for r in shift if r["window"] == window]
        ax.plot(column(rows, "residual_units"), column(rows, "shift_cm"), color=color, lw=1.1, zorder=3)
    ax.set_xlim(0, residual["bound_units"])
    ax.set_ylim(0, 6.0)
    ax.set_xticks([0, 0.1, 0.2, 0.3])
    ax.set_xticklabels(["0", "0.1", "0.2", "0.3"])
    ax.set_yticks([0, 2, 4, 6])
    ax.set_xlabel("Residual per step (action units)")
    ax.set_ylabel("Hand shift at the closure (cm)")
    letter(ov, XD0 - YLAB["d"] - LETTER_DX, "d", "What a residual can shift")
    return ax


def labels(fig, ov, axb, axc, a2, axd, by_policy):
    """Keys and direct labels, placed in the empty parts of the axes."""
    def marker(x, y, **kw):
        fig.add_artist(Line2D([x / W], [(y + 0.022) / H], marker="o", ms=3.0, ls="none", **kw))

    def stroke(x, y, **kw):
        fig.add_artist(Line2D([x / W, (x + 0.10) / W], [(y + 0.022) / H] * 2, **kw))

    # b: key in the empty upper right
    xk, y0 = to_in(axb, 1.05, 0.97)
    yk = [y0 - 0.002 - i * 0.098 for i in range(4)]
    marker(xk + 0.05, yk[0], mfc=style.INK, mec=style.INK, mew=0.8)
    text(ov, xk + 0.14, yk[0], "mean", color=style.INK2)
    marker(xk + 0.05, yk[1], mfc="white", mec=style.INK2, mew=0.7)
    text(ov, xk + 0.14, yk[1], "median", color=style.INK2)
    stroke(xk, yk[2], color=style.INK, lw=1.0, ls="-")
    text(ov, xk + 0.14, yk[2], "model", color=style.INK2)
    stroke(xk, yk[3], color=style.INK2, lw=0.9, ls=DASH)        # the model without the contact term: p(tau) = 0
    rich(ov, xk + 0.14, yk[3], [("p", "i"), ("(", "n"), (TAU, "i"), (") = 0", "n")], color=style.INK2)
    xa, ya = to_in(axb, 0.03, 0.03)
    text(ov, xa, ya, "Appr.", color=style.INK2, ha="left")
    # c: key
    x0, y0 = to_in(axc, 1.05, 45.0)
    marker(x0 + 0.05, y0, mfc=style.INK, mec=style.INK)
    text(ov, x0 + 0.14, y0, "measured", color=style.INK2)
    stroke(x0, y0 - 0.098, color=style.INK, lw=1.0)
    text(ov, x0 + 0.14, y0 - 0.098, "model", color=style.INK2)
    xa, ya = to_in(axc, 0.03, 1.5)
    text(ov, xa, ya, "Appr.", color=style.INK2, ha="left")
    # c, per VLA: header, names under each pair, key
    text(ov, (XC20 + XC21) / 2, H_Y, "Approach, per VLA", ha="center", color=style.INK)
    for i, m in enumerate(VLAS):
        r = by_policy[m]
        x, y = to_in(a2, i + 0.01, 100 * min(r["measured_low"], r["model"]) - 2.0)
        text(ov, x, y - 0.075, style.POLICY_SHORT[m], color=style.INK2, ha="center")
    x0, y0 = to_in(a2, -0.42, 2.0)
    for j, (filled, lab) in enumerate(((True, "measured"), (False, "model"))):
        yk = y0 + (1 - j) * 0.098
        fig.add_artist(Line2D([(x0 + 0.04) / W], [(yk + 0.022) / H], marker="o", ms=3.0, ls="none",
                              mfc=C_APP if filled else "white", mec=C_APP, mew=0.8))
        text(ov, x0 + 0.10, yk, lab, color=style.INK2)
    # d: direct labels
    for u, cm, lab in ((0.20, 4.35, "Approach"), (0.295, 1.95, "Grasp"), (0.295, 0.55, "Free motion")):
        x, y = to_in(axd, u, cm)
        text(ov, x, y, lab, color=style.INK2, ha="right")
    x, y = to_in(axd, 0.233, 3.03)
    text(ov, x, y, "failures", color=style.INK2, ha="center")
    x, y = to_in(axd, 0.031, 5.45)
    text(ov, x, y, "learned", color=style.INK2)


def draw(out_dir, data_dir=None):
    """Draw the figure from the files in data_dir (default: results/model); returns the written paths."""
    data = data_dir or os.path.join(style.REPO, "results", "model")
    scalars = style.read_json(os.path.join(data, "fig3_scalars.json"))
    offset = style.read_csv(os.path.join(data, "fig3_offset.csv"))
    by_time = style.read_csv(os.path.join(data, "fig3_failure_time.csv"))
    by_policy = {r["policy"]: {k: float(r[k]) for k in ("measured", "measured_low", "measured_high", "model")}
                 for r in style.read_csv(os.path.join(data, "fig3_failure_policy.csv"))}
    shift = style.read_csv(os.path.join(data, "fig3_residual_shift.csv"))
    with style.context():
        fig = style.figure(W, H)
        ov = style.overlay(fig, W, H)
        ov.set_zorder(10)              # labels and keys above the data axes
        panel_a(ov, scalars["controller"]["steady_share"])
        axb = panel_b(fig, ov, offset)
        axc, a2 = panel_c(fig, ov, by_time, by_policy)
        axd = panel_d(fig, ov, shift, scalars["residual"])
        labels(fig, ov, axb, axc, a2, axd, by_policy)
        return style.save(fig, out_dir, NAME)


def cli(argv=None):
    return style.cli(draw, __doc__, argv)


if __name__ == "__main__":
    sys.exit(cli())
