"""Figure 2: breaking and fixing on one OpenVLA-OFT run (LIBERO-Long task 0, initial state 0).

    python -m nwyt.paper.fig2 --out out/        ->  out/fig2_breaking_and_fixing.pdf and .png

Reads from results/figures/ (its README.md describes the columns):
    fig2_episode.csv     the unpushed and the pushed branches of the four starts of the run: start step s, first
                         closure g, release r, actions executed per query, success, length, hand offset
    fig2_frames.json     the frame files of the unpushed and the pushed branch by step, the pushed branch that they
                         show, and the box of the gripper's base plate on the two frames of the first re-observation
    fig2_frame_*.png     the frames (the policy's third-person camera, cut to the gripper and the objects under it)

a  Phases.  Top: the closed gripper command as a bar from g to r, exact at g and r and schematic in between.
   Middle: distance from the hand to the nearest object with the 12 cm rule.  The curve is a sketch through hand-set
   points (panel_a), not a recorded trace.  Tints: gray where the sketch is in free motion, and in the phase colors
   the chunk executed from the approach, grasp and release start (from the start to the next query).  Bottom: the
   query steps (ticks) with the four starts of this run as dots, and their names.
b  Breaking.  Left: the saved state at the approach start s.  Top row: the unpushed branch, bottom row: the pushed
   branch, each 0.4, 0.8 and 1.6 s after s.  Dashed box: the unpushed hand's base plate at the first re-observation;
   the arrow runs from that plate's edge to the pushed plate's edge on the push side, and its label is the
   horizontal offset of the pushed hand at that step.  The outcome labels are the branches' task success.  Time
   axis: to scale from 0 to 0.8 s, broken before 1.6 s; black bar: the pushed steps; g: the closure of the unpushed
   run.
c  Fixing.  The six 16-step windows of the first and the second object on the same run: GRASP1 and REL1 sit on g
   and r, GRASP2 on the closure of the second object (SECOND_OBJECT); FREE1, CARRY1 and FREE2 are placed inside
   their segments (CENTERS).  Rows: a residual that acts in one window (GRASP1 as the example) after training
   (filled) or untrained (open), and one that acts at every step (ALL).
"""
from __future__ import annotations

import os
import sys

import numpy as np
from matplotlib import patheffects
from matplotlib.patches import FancyArrowPatch, Rectangle

from ..phases import DELAY, NEAR, WINDOW
from . import style

NAME = "fig2_breaking_and_fixing"
PHASES = ("free", "approach", "grasp", "release")
INK, INK2, MUTED, AXIS = style.INK, style.INK2, style.MUTED, style.AXIS
PC = style.PHASE_COLORS
FS, FS_SUB, FS_TITLE, FS_LETTER = 7.0, 6.5, 7.0, 8.0
HZ = 20.0                               # control steps per second
NEAR_CM = round(100 * NEAR)             # free motion keeps every object farther from the hand than this
PUSH_STEPS = 4                          # executed actions that a push covers
SECOND_OBJECT = {"g": 258, "r": 303}    # its closure and release in this run, read off the frames (approximate)
CENTERS = {"FREE1": 24, "CARRY1": 123, "FREE2": 222}  # schematic centers of the windows that sit on no event

# ------------------------------------------------------------------------------------------- layout (inches)
W, H = style.FULL, 1.95
XA_L = 0.015                            # the panel letter 'a' has its ink at 0.02 in
GUT = 0.10                              # gutter between panels
XA_R = XA_L + 1.18                      # panel a is 1.18 in wide
XC_R = W - 0.035
XC_L = XC_R - 1.60                      # panel c is 1.60 in wide
XB_L, XB_R = XA_R + GUT, XC_L - GUT
FW = (XB_R - XB_L) / 4                  # frame width: four columns without gaps
LH = 0.099                              # height of a 7 pt label (layout box)
Y_AX = 0.178                            # time axis of (b)
Y_LAB = Y_AX - 0.054                    # top of the lowest label row of (a) and (b): clear of the start dot
Y_P = Y_AX + 0.055                      # bottom of the pushed row
TOP = H - 0.035                         # top of the panel letters
FRAME_W, FRAME_H = 265, 208             # px of a frame file; the frame of the start is twice as high
HF = FW * FRAME_H / FRAME_W             # frame height
Y_N = Y_P + HF                          # bottom of the unpushed row (the rows touch)
Y_TOPF = Y_N + HF                       # top of the frames: the top labels of (a) and (c) end here too


def read_episode(path, pushed_branch):
    """The run of the figure from its branch rows."""
    rows = style.read_csv(path)
    unpushed = {r["phase"]: r for r in rows if r["branch"] == "N"}
    pushed = [r for r in rows if r["phase"] == "approach" and r["branch"] == pushed_branch][0]
    start = unpushed["approach"]
    return {"e": int(start["exec_steps"]), "g": int(start["g"]), "r": int(start["r"]),
            "s": {ph: int(unpushed[ph]["s"]) for ph in PHASES}, "length": int(start["length"]),
            "unpushed_success": bool(int(start["success"])), "pushed_success": bool(int(pushed["success"])),
            "offset_cm": float(pushed["offset_cm"])}


def pchip(xk, yk, t):
    """Shape-preserving piecewise cubic through the points (xk, yk), evaluated at t (PCHIP, Fritsch and Carlson:
    no overshoot between the points; end slopes from the three-point formula, limited so that the shape is kept)."""
    x, y = np.asarray(xk, float), np.asarray(yk, float)
    h = np.diff(x)
    m = np.diff(y) / h
    d = np.zeros_like(y)
    keep = (np.sign(m[1:]) == np.sign(m[:-1])) & (m[1:] != 0) & (m[:-1] != 0)
    w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        whmean = (w1 / m[:-1] + w2 / m[1:]) / (w1 + w2)
    d[1:-1][keep] = 1.0 / whmean[keep]
    for end, (h0, h1, m0, m1) in ((0, (h[0], h[1], m[0], m[1])), (-1, (h[-1], h[-2], m[-1], m[-2]))):
        slope = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
        if np.sign(slope) != np.sign(m0):
            slope = 0.0
        elif np.sign(m0) != np.sign(m1) and abs(slope) > 3 * abs(m0):
            slope = 3 * m0
        d[end] = slope
    i = np.clip(np.searchsorted(x, t, side="right") - 1, 0, len(x) - 2)
    s = t - x[i]
    c = (d[:-1] + d[1:] - 2 * m) / h
    return y[i] + d[i] * s + ((m[i] - d[i]) / h[i] - c[i]) * (s * s) + (c[i] / h[i]) * (s * s * s)


# ----------------------------------------------------------------------------------------------- drawing helpers
def text(ov, x, y, s, size=FS, color=INK, ha="left", va="center", **kw):
    return ov.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, **kw)


def width(t):
    x0, x1, _, _ = style.extent(t)
    return x1 - x0


def line(ov, xs, ys, color=INK2, lw=0.6, z=3, **kw):
    ov.plot(xs, ys, color=color, lw=lw, zorder=z, solid_capstyle="butt", **kw)


def rect(ov, x0, y0, w, h, fc="white", ec="none", lw=0.5, z=2):
    ov.add_patch(Rectangle((x0, y0), w, h, facecolor=fc, edgecolor=ec, lw=lw, zorder=z))


def letter(ov, x, name, title):
    text(ov, x, TOP, name, size=FS_LETTER, fontweight="bold", va="top")
    text(ov, x + 0.125, TOP - 0.006, title, size=FS_TITLE, va="top")


def breaks(ov, xb, ys, color=INK2, half=0.024):
    """Axis-break slashes at xb on each of the lines at ys."""
    for xx in xb:
        for yy in ys:
            line(ov, [xx - 0.013, xx + 0.013], [yy - half, yy + half], color=color, lw=0.7, z=6)


def check(ov, x, y, z, s=0.038):
    """Check mark, drawn as a path."""
    line(ov, [x - s * 0.5, x - s * 0.12, x + s * 0.55], [y + s * 0.02, y - s * 0.38, y + s * 0.5], color=INK, lw=1.2,
         z=z, solid_joinstyle="miter")


def cross(ov, x, y, z, s=0.032):
    """Cross mark, drawn as a path."""
    line(ov, [x - s / 2, x + s / 2], [y - s / 2, y + s / 2], color=INK, lw=1.3, z=z)
    line(ov, [x - s / 2, x + s / 2], [y + s / 2, y - s / 2], color=INK, lw=1.3, z=z)


def badge(ov, x, y, s, ha="left", va="top", mark=None, z=8):
    """Frame label: white rounded box, ink text, optionally a check or a cross in front."""
    t = text(ov, x, y, ("    " if mark else "") + s, ha=ha, va=va, zorder=z,
             bbox=dict(boxstyle="round,pad=0.2,rounding_size=0.1", fc="white", ec="none", alpha=0.93))
    x0, _, y0, y1 = style.extent(t)
    if mark:
        mark(ov, x0 + 0.056, (y0 + y1) / 2 - 0.004, z + 1)
    return t


def sublabel(ov, x, y, base, sub):
    """Italic letter with a subscript digit, centered on x, top at y (the digit is a second, smaller text)."""
    t1 = text(ov, x, y, base, ha="left", va="top", style="italic")
    t2 = text(ov, x, y - 0.028, sub, size=FS_SUB, ha="left", va="top")
    w1, w2 = width(t1), width(t2)
    x0 = x - (w1 + w2) / 2
    t1.set_x(x0)
    t2.set_x(x0 + w1 + 0.002)                   # italic base: its top leans right, keep the subscript clear


def spread(texts, xmin, xmax, gap):
    """Shift centered labels of one row sideways, as little as needed, so that they stay inside [xmin, xmax] and at
    least `gap` apart (left to right, then right to left)."""
    old = [list(style.extent(t)[:2]) for t in texts]
    new = [e[:] for e in old]
    for i in range(len(new)):
        lo = xmin if i == 0 else new[i - 1][1] + gap
        if new[i][0] < lo:
            new[i] = [lo, lo + (old[i][1] - old[i][0])]
    for i in range(len(new) - 1, -1, -1):
        hi = xmax if i == len(new) - 1 else new[i + 1][0] - gap
        if new[i][1] > hi:
            new[i] = [hi - (old[i][1] - old[i][0]), hi]
    for t, n, e in zip(texts, new, old):
        t.set_x(t.get_position()[0] + n[0] - e[0])


def show(ov, img, x0, y0):
    """A frame with its bottom-left corner at (x0, y0), FW wide, at the scale of the frame files."""
    h = HF * img.shape[0] / FRAME_H
    ov.imshow(img, extent=(x0, x0 + FW, y0, y0 + h), aspect="auto", interpolation="antialiased", zorder=1)
    ov.add_patch(Rectangle((x0, y0), FW, h, fill=False, ec=AXIS, lw=0.5, zorder=4))     # hairline between frames


def frame_xy(px, py, x0, y0):
    """Pixel of a frame file -> inches, for a frame drawn by show() at (x0, y0)."""
    sc = FW / FRAME_W
    return x0 + px * sc, y0 + (FRAME_H - py) * sc


# ----------------------------------------------------------------------------------------------- (a) phases
def panel_a(ov, d):
    letter(ov, XA_L, "a", "Phases")
    e, g, r, s = d["e"], d["g"], d["r"], d["s"]
    xa0, gap = XA_L + 0.02, 0.07
    a0, a1, b0, b1 = -2, 72, 181, 205            # the two stretches of the run that are drawn (steps)
    k = (XA_R - xa0 - gap) / ((a1 - a0) + (b1 - b0))
    xb0 = xa0 + (a1 - a0) * k + gap

    def x(t):
        return xa0 + (t - a0) * k if t <= a1 else xb0 + (t - b0) * k

    y2 = Y_LAB                                   # top of the lower row of phase names
    y1 = y2 + 0.130                              # top of the upper row
    ya = y1 + 0.085                              # query axis
    y0 = ya + 0.105                              # distance: 0 cm
    hg = 0.075                                   # height of the closed-gripper bar
    yg = Y_TOPF - LH - 0.028 - hg / 2            # its center: the label above it ends at the top of the frames
    ytop = yg - hg / 2 - 0.055                   # top of the distance lane (17.2 cm)
    yc = (ytop - y0) / 17.2
    # sketch of the distance to the nearest object (step, cm): above 12 cm until shortly before the approach start,
    # a fall through the approach, near zero from just before g until r, and a rise through 12 cm after the release
    sketch_a = [(-2, 15.5), (0, 15.4), (12, 15.1), (24, 14.6), (32, 14.2), (36, 13.9), (40, 12.8), (44, 10.6),
                (s["approach"], 7.7), (52, 4.7), (s["grasp"], 2.0), (g, 1.1), (62, 0.9), (66, 0.9), (80, 0.9)]
    sketch_b = [(178, 0.9), (187, 0.9), (190, 1.8), (193, 4.4), (196, 8.4), (199, 12.0), (202, 14.3), (205, 15.6),
                (208, 16.3)]
    ta, tb = np.linspace(a0, a1, 400), np.linspace(b0, b1, 150)
    da, db = pchip(*zip(*sketch_a), ta), pchip(*zip(*sketch_b), tb)
    ca, cb = ta[np.argmax(da < NEAR_CM)], tb[np.argmax(db > NEAR_CM)]       # where the sketch crosses 12 cm
    segs = ((x(a0), x(a1)), (xb0, x(b1)))
    xbrk = (x(a1) + gap * 0.32, x(a1) + gap * 0.64)
    # phase tints behind the curve: free motion where the sketch is more than 12 cm away with the gripper open, and
    # the chunk executed from the approach, grasp and release start (from the start to the next query)
    for t0, t1 in ((a0, ca), (cb, b1)):
        rect(ov, x(t0), ya, x(t1) - x(t0), ytop - ya, fc=style.tint(PC["free"], 0.16), z=0)
    for ph in ("approach", "grasp", "release"):
        rect(ov, x(s[ph]), ya, x(s[ph] + e) - x(s[ph]), ytop - ya, fc=style.tint(PC[ph], 0.30), z=0)
    # distance and the 12 cm rule
    ov.plot([x(t) for t in ta], y0 + da * yc, color=INK, lw=1.4, zorder=3, solid_capstyle="round")
    ov.plot([x(t) for t in tb], y0 + db * yc, color=INK, lw=1.4, zorder=3, solid_capstyle="round")
    y12 = y0 + NEAR_CM * yc
    for xa, xb in segs:
        line(ov, [xa, xb], [y12, y12], color=INK2, lw=0.7, ls=(0, (2.4, 1.6)), z=2)
    text(ov, x(a0) + 0.02, y12 - 0.068, "%d cm" % NEAR_CM, color=INK2)
    # gripper command: closed from g to r (schematic in between)
    for t0, t1 in ((g, a1), (b0, r)):
        rect(ov, x(t0), yg - hg / 2, x(t1) - x(t0), hg, fc=INK, z=3)
    text(ov, XA_R, Y_TOPF, "gripper closed", ha="right", va="top")
    text(ov, x(g) - 0.035, yg, "g", ha="right", style="italic")
    text(ov, x(r) + 0.035, yg, "r", ha="left", style="italic")
    for t, ph in ((g, "grasp"), (r, "release")):
        line(ov, [x(t), x(t)], [ya + 0.06, yg - hg / 2], color=PC[ph], lw=1.4, z=4)
    # query axis (every e steps) and the four starts of this run
    for xa, xb in segs:
        line(ov, [xa, xb], [ya, ya], color=INK2, lw=0.8, z=3)
    for q in [q for q in range(0, b1 + 1, e) if a0 <= q <= a1 or b0 <= q <= b1]:
        line(ov, [x(q), x(q)], [ya, ya + 0.036], color=INK2, lw=0.8, z=3)
    breaks(ov, xbrk, (ya, y12))
    breaks(ov, xbrk, (yg,), color=INK)
    for ph in PHASES:
        ov.plot(x(s[ph]), ya, "o", ms=6.0, mfc=PC[ph], mec="white", mew=0.8, zorder=7)
    # names in two rows, so that the adjacent approach and grasp starts do not read as one phrase: upper row under
    # the approach and release dots, lower row under the free-motion and grasp dots, each with a leader in its color
    names = style.PHASE_NAMES
    text(ov, x(s["approach"]) + 0.012, y1, names["approach"], ha="right", va="top")
    text(ov, min(x(s["release"]), XA_R - 0.21), y1, names["release"], ha="center", va="top")
    text(ov, XA_L + 0.005, y2, names["free"], ha="left", va="top")
    text(ov, x(s["grasp"]) - 0.02, y2, names["grasp"], ha="left", va="top")
    for ph, yb in (("approach", y1), ("release", y1), ("free", y2), ("grasp", y2)):
        line(ov, [x(s[ph]), x(s[ph])], [ya - 0.052, yb + 0.012], color=PC[ph], lw=0.7, z=2)


# ----------------------------------------------------------------------------------------------- (b) breaking
def panel_b(ov, d, frames, plate):
    letter(ov, XB_L, "b", "Breaking")
    e, s0, g = d["e"], d["s"]["approach"], d["g"]
    cols = [s0, s0 + e, s0 + e + DELAY, s0 + 4 * e]
    times = [(c - s0) / HZ for c in cols]
    xs = [XB_L + i * FW for i in range(4)]
    show(ov, frames["unpushed"][cols[0]], xs[0], Y_P)                   # the saved state, as high as both rows
    for i in range(1, 4):
        show(ov, frames["unpushed"][cols[i]], xs[i], Y_N)
        show(ov, frames["pushed"][cols[i]], xs[i], Y_P)
    # the two rows continue from the saved state: an arrowhead on the seam at each row, a label in its first frame
    for y_row, lab in ((Y_N, "unpushed"), (Y_P, "pushed")):
        ov.plot(xs[1], y_row + HF / 2, marker=">", ms=6.5, mfc="white", mec=INK, mew=0.7, zorder=7)
        badge(ov, xs[1] + 0.032, y_row + HF - 0.032, lab, ha="left", va="top")
    # unpushed hand (dashed, dark halo) on the pushed frame of the first re-observation, and the push as an arrow
    # between the plate edges of the two branches on the push side
    box, moved = plate["unpushed"], plate["pushed"]
    halo = [patheffects.withStroke(linewidth=2.4, foreground=(0.05, 0.05, 0.05, 0.6))]
    p0, p1 = frame_xy(box["x0"], box["y1"], xs[1], Y_P), frame_xy(box["x1"], box["y0"], xs[1], Y_P)
    ov.add_patch(Rectangle(p0, p1[0] - p0[0], p1[1] - p0[1], fill=False, ec="white", lw=1.0, ls=(0, (2.2, 1.4)),
                           zorder=6, path_effects=halo))
    ym = (box["y0"] + box["y1"]) / 2
    qa, qb = frame_xy(box["x1"], ym, xs[1], Y_P), frame_xy(moved["x1"], ym, xs[1], Y_P)
    ov.add_patch(FancyArrowPatch(qa, qb, arrowstyle="-|>,head_length=3.0,head_width=2.0", shrinkA=0, shrinkB=0,
                                 color="white", lw=1.1, zorder=7, path_effects=halo))
    badge(ov, (qa[0] + qb[0]) / 2, p0[1] - 0.042, "%.1f cm" % d["offset_cm"], ha="center", va="top")
    # outcomes
    for y_row, ok in ((Y_N, d["unpushed_success"]), (Y_P, d["pushed_success"])):
        badge(ov, xs[3] + FW - 0.032, y_row + 0.032, "success" if ok else "failure", ha="right", va="bottom",
              mark=check if ok else cross)
    # time axis under the frame columns (to scale for e = 8 from 0 to 0.8 s, broken before 1.6 s)
    xc = [xx + FW / 2 for xx in xs]
    xm = xc[0] + FW * PUSH_STEPS / e
    xg = xc[1] + FW * (g - s0 - e) / e
    xbrk = (xc[2] + xc[3]) / 2
    line(ov, [xc[0], xbrk - 0.03], [Y_AX, Y_AX], color=INK2, lw=0.8)
    line(ov, [xbrk + 0.03, xc[3] + 0.14], [Y_AX, Y_AX], color=INK2, lw=0.8)
    breaks(ov, (xbrk - 0.013, xbrk + 0.013), (Y_AX,))
    rect(ov, xc[0], Y_AX - 0.028, xm - xc[0], 0.056, fc=INK, z=4)               # the pushed steps
    ticks = [(xc[0], "0", INK2, {}), (xc[1], "%g" % times[1], INK2, {}), (xg, "g", PC["grasp"], {"style": "italic"}),
             (xc[2], "%g" % times[2], INK2, {}), (xc[3], "%g s" % times[3], INK2, {})]
    for xx, lab, col, kw in ticks:
        line(ov, [xx, xx], [Y_AX, Y_AX - 0.03], color=col, lw=0.8 if col == INK2 else 1.3)
        text(ov, xx, Y_LAB, lab, ha="center", va="top", **kw)
    text(ov, (xc[0] + xm) / 2 + 0.014, Y_LAB, "push", ha="center", va="top")
    ov.plot(xc[0], Y_AX, "o", ms=6.6, color=PC["approach"], mec="white", mew=0.9, zorder=7)   # the approach start


# ----------------------------------------------------------------------------------------------- (c) fixing
def panel_c(ov, d):
    letter(ov, XC_L, "c", "Fixing")
    end, g, r = d["length"], d["g"], d["r"]
    g2, r2 = SECOND_OBJECT["g"], SECOND_OBJECT["r"]
    x0 = XC_L + 0.03                             # the run starts a little right of the panel letter's ink
    k = (XC_R - x0) / end

    def x(t):
        return x0 + t * k

    hw, ht = 0.14, 0.12                          # height of a window on the run; height of a condition track
    yl = Y_TOPF                                  # top of the names above the run (as the top of the frames)
    ya = yl - LH - 0.04 - hw / 2                 # the run with its six windows
    yev = ya - hw / 2 - 0.05                     # top of the event letters
    yn = yev - LH - 0.035                        # top of the names under the event letters
    line(ov, [x(0), x(end)], [ya, ya], color=INK2, lw=0.9)
    for t in (0, end):
        line(ov, [x(t), x(t)], [ya - 0.035, ya + 0.035], color=INK2, lw=0.9)
    for t, lab, sub, ph in ((g, "g", "", "grasp"), (r, "r", "", "release"), (g2, "g", "2", "grasp"),
                            (r2, "r", "2", "release")):
        line(ov, [x(t), x(t)], [ya - hw / 2 - 0.035, ya + hw / 2 + 0.006], color=PC[ph], lw=1.4, z=6)
        if sub:
            sublabel(ov, x(t), yev, lab, sub)
        else:
            text(ov, x(t), yev, lab, ha="center", va="top", style="italic")
    wins = [("FREE1", CENTERS["FREE1"], "free", 0), ("GRASP1", g, "grasp", 1),
            ("CARRY1", CENTERS["CARRY1"], "carry", 0), ("REL1", r, "release", 1),
            ("FREE2", CENTERS["FREE2"], "free", 0), ("GRASP2", g2, "grasp", 1)]
    rows = {0: [], 1: []}
    for name, c, ph, on_event in wins:
        rect(ov, x(c - WINDOW / 2), ya - hw / 2, x(c + WINDOW / 2) - x(c - WINDOW / 2), hw, fc=PC[ph], z=5)
        rows[on_event].append(text(ov, x(c), yn if on_event else yl, name, ha="center", va="top"))
    for texts in rows.values():                  # names stay inside the panel and apart
        spread(texts, XC_L, XC_R + 0.005, gap=0.065)
    # conditions, with GRASP1 as the example window: label above its track; the tracks are spread evenly between
    # the names under the events and the level of the time axis of (b)
    hb, dl = ht + 0.04, 0.05                     # the window box stands out of its track; label above the track
    y_hi = yn - LH - 0.085                       # top of the first label
    y_lo = Y_LAB - LH + 0.03                     # bottom of the last track (near the bottom of the lowest labels)
    pitch = (y_hi - LH - dl - ht / 2 - (y_lo + ht / 2)) / 2
    for i, (lab, kind) in enumerate((("trained", "filled"), ("untrained", "open"), ("ALL", "all"))):
        yc = y_lo + ht / 2 + (2 - i) * pitch
        text(ov, x0, yc + ht / 2 + dl, lab, va="bottom")
        rect(ov, x(0), yc - ht / 2, x(end) - x(0), ht, fc=INK if kind == "all" else style.tint(MUTED, 0.22), z=2)
        if kind != "all":
            x0w, x1w = x(g - WINDOW / 2), x(g + WINDOW / 2)
            rect(ov, x0w, yc - hb / 2, x1w - x0w, hb, fc=PC["grasp"] if kind == "filled" else "white", ec=PC["grasp"],
                 lw=1.2, z=4)


def draw(out_dir, data_dir=None):
    """Draw the figure from the files in data_dir (default: results/figures); returns the written paths."""
    data = style.data_dir(data_dir)
    index = style.read_json(os.path.join(data, "fig2_frames.json"))
    d = read_episode(os.path.join(data, "fig2_episode.csv"), index["pushed_branch"])
    frames = {branch: {int(step): style.read_png(os.path.join(data, name)) for step, name in files.items()}
              for branch, files in index["frames"].items()}
    with style.context():
        fig = style.figure(W, H)
        ov = style.overlay(fig, W, H)
        panel_a(ov, d)
        panel_b(ov, d, frames, index["plate_px"])
        panel_c(ov, d)
        return style.save(fig, out_dir, NAME)


def cli(argv=None):
    return style.cli(draw, __doc__, argv)


if __name__ == "__main__":
    sys.exit(cli())
