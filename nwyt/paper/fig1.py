"""Figure 1: assumed vs. measured.  Five phases of one LIBERO-Long episode as frames over two rows of bars: what an
error costs at each phase (breaking) and what a correction can learn there (fixing).

    python -m nwyt.paper.fig1 --out out/        ->  out/fig1_assumed_vs_measured.pdf and .png

Reads from results/figures/ (its README.md says where the paper prints each number):
    fig1_values.csv          the bars (scope "pooled") and the dots (one per policy), in percentage points
    fig1_episode.json        the episode of the frames; gives the file of each phase
    fig1_frame_<phase>.png   the five frames, at the pixel size at which the PDF embeds them

Columns: the phases in time order; the columns touch.  Top: one frame per phase under a band in the phase colors.
The names of the contact events (grasp, release), the steps commonly assumed to matter, stand in a black box, the
others in a white one.  Rows: one cell per phase, every cell on the same scale (0 at its left edge, SCALE_MAX pp at
its right edge).  In a cell: a bar from the left edge, its value at the tip of the bar (one decimal; the largest value
of the figure in bold) and under the bar one dot per policy (dots that would cover each other go one level down).  A
dash marks a phase without a value: no push was started while the object was carried.
"""
from __future__ import annotations

import math
import os
import sys
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
from matplotlib.patches import Rectangle

from . import style

NAME = "fig1_assumed_vs_measured"
PHASES = ("free", "approach", "grasp", "carry", "release")     # time order = column order
ASSUMED = ("grasp", "release")                                 # the contact events: names in a black box
ROWS = {"breaking": "Cost of an error", "fixing": "What a correction can learn"}      # row titles, + " (pp)"
KEY_ASSUMED, KEY_DOTS = "assumed critical", "each policy"
NO_VALUE = chr(0x2013)                                         # en dash in the cell of a phase without a value

# ---------------------------------------------------------------- layout (inches; y measured from the top)
W, H = style.FULL, 1.85
EDGE = 0.010                      # text keeps this distance from the canvas edges
STRIP = 0.035                     # band in the phase colors along the top of the frames
TITLE_GAP = 0.030                 # white above the cap top and under the baseline of a row title
PAD_T, PAD_B = 0.018, 0.016       # cell: above the bar, under the dots
BAR_H = 0.112                     # bar thickness
RUG_GAP = 0.016                   # bar bottom to the first level of the per-policy dots
VAL_GAP = 0.030                   # bar tip to its value
PAD = 0.034                       # horizontal padding of the name boxes
BOX_H = 0.128                     # height of the name boxes
OVER = 0.004                      # a filled rectangle runs this far under its right neighbor (no seam in viewers)
FS_TITLE, FS_VAL, FS_TAG, FS_KEY = 7.0, 7.5, 6.5, 6.0
CAP = 0.716                       # cap height / font size of the paper's font: centers a text on a mark

# ---------------------------------------------------------------- marks
SCALE_MAX = 55.0                  # pp at the right edge of every cell (both rows: one scale)
PANEL_TINT = 0.11                 # cell background = this much of the phase color on white
DOT_MS, DOT_MEW = 3.8, 0.6        # per-policy dots, with a white rim so that neighboring dots stay apart
DOT_C = style.INK2
DODGE = 0.60                      # dots closer than this many diameters go to the next level
PITCH = 0.74                      # vertical distance between levels, in dot diameters
FRAME_DPI = 600                   # resolution of the frames in the PDF


def one_decimal(v):
    """One decimal, half up (9.25 -> 9.3), from the shortest text that gives the stored float."""
    return str(Decimal(repr(float(v))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def read_values(path):
    """{row: {"pooled": {phase: pp}, "per": {policy: {phase: pp}}}} for the rows "breaking" and "fixing"."""
    rows = {name: {"pooled": {}, "per": {}} for name in ROWS}
    for r in style.read_csv(path):
        value = float(r["value_pp"])
        if r["scope"] == "pooled":
            rows[r["row"]]["pooled"][r["phase"]] = value
        else:
            rows[r["row"]]["per"].setdefault(r["scope"], {})[r["phase"]] = value
    return rows


def cap_base(yc, size):
    """Baseline that centers the cap band of a text of this size on yc."""
    return yc + CAP * size / 72 / 2


def stack(xs, d):
    """Levels 0, 1, 2, ... that keep dots at least d apart: each dot takes the first level free of every dot
    already placed within d of it."""
    placed, out = [], []
    for x in xs:
        lev = 0
        while any(abs(x - px) < d and lev == pl for px, pl in placed):
            lev += 1
        placed.append((x, lev))
        out.append(lev)
    return out


class Geometry:
    """Positions in inches (y from the top) of the frames and of the two rows."""

    def __init__(self, rows):
        self.d = DOT_MS / 72                                  # dot diameter
        self.fw = W / len(PHASES)                             # the columns touch
        self.x = {ph: k * self.fw for k, ph in enumerate(PHASES)}
        self.wpx = int(round(self.fw * FRAME_DPI))            # a frame in pixels of the embedded image
        self.scale = self.fw / SCALE_MAX                      # inches per pp, the same in both rows
        drawn = [v for r in rows.values() for v in r["pooled"].values()] + \
                [v for r in rows.values() for m in r["per"].values() for v in m.values()]
        if min(drawn) < 0 or max(drawn) * self.scale + self.d / 2 > self.fw:
            raise ValueError("the cells hold values from 0 to %g pp; the data range from %g to %g" % (
                SCALE_MAX - self.d / 2 / self.scale, min(drawn), max(drawn)))
        # stacking levels of the dots of every cell, and the levels that each row needs
        self.levels = {}
        for name, r in rows.items():
            for ph in r["pooled"]:
                vals = sorted((r["per"][m][ph], m) for m in r["per"])
                self.levels[name, ph] = (vals, stack([v * self.scale for v, _ in vals], DODGE * self.d))
        nlev = {name: 1 + max(max(lv) for (nm, _), (_, lv) in self.levels.items() if nm == name) for name in rows}
        cap = CAP * FS_TITLE / 72
        self.rows = {}
        y = 0.0                                               # rows laid out from the frame bottom, then shifted
        for name in rows:
            base = y + TITLE_GAP + cap
            p0 = base + TITLE_GAP
            bar0 = p0 + PAD_T
            rug0 = bar0 + BAR_H + RUG_GAP
            rug1 = rug0 + self.d * (1 + PITCH * (nlev[name] - 1))
            self.rows[name] = dict(title=base, p0=p0, bar0=bar0, bar_c=bar0 + BAR_H / 2, rug0=rug0, rug1=rug1,
                                   p1=rug1 + PAD_B)
            y = rug1 + PAD_B
        # the frames (with the color band on top) take what the rows leave, down to a whole pixel row of the
        # embedded image; the last cell ends at the canvas bottom
        self.hpx = int(math.floor((H - y) * FRAME_DPI + 1e-9))
        self.y_img1 = self.hpx / FRAME_DPI
        for row in self.rows.values():
            for k in row:
                row[k] += H - y

    def dot_y(self, name, lev):
        """Center of a dot of level lev: level 0 right under the bar, the same height in every cell of the row."""
        return self.rows[name]["rug0"] + self.d / 2 + lev * PITCH * self.d


def rect(ax, x, y, w, h, color, z=2, over=0.0):
    """Filled rectangle, drawn `over` inches wider to the right (under its neighbor)."""
    ax.add_patch(Rectangle((x, y), w + over, h, lw=0, facecolor=color, zorder=z))


def dot(ax, x, y):
    ax.plot(x, y, "o", ms=DOT_MS, mfc=DOT_C, mec="white", mew=DOT_MEW, zorder=5, clip_on=False)


def name_box(ax, x, y, phase):
    """Phase name in a box whose top-left corner is (x, y): black with a white bold name for the phases commonly
    assumed critical, white with an ink name for the others."""
    assumed = phase in ASSUMED
    t = ax.text(x + PAD, cap_base(y + BOX_H / 2, FS_TAG), style.PHASE_NAMES[phase], fontsize=FS_TAG,
                color="white" if assumed else style.INK, fontweight="bold" if assumed else "normal", va="baseline",
                zorder=4)
    x0, x1, _, _ = style.extent(t)
    rect(ax, x, y, x1 - x0 + 2 * PAD, BOX_H, style.INK if assumed else "white", z=3)


def draw_frames(ax, g, frames):
    """The five frames side by side as one image from the canvas top to the frame bottom, under the color band."""
    for ph in PHASES:
        if frames[ph].shape != (g.hpx, g.wpx, 3):
            raise ValueError("the %s frame is %d x %d px, the figure needs %d x %d px" % (
                ph, frames[ph].shape[1], frames[ph].shape[0], g.wpx, g.hpx))
    image = ax.imshow(np.hstack([frames[ph] for ph in PHASES]), extent=(0, W, g.y_img1, 0), aspect="auto",
                      interpolation="none", zorder=1)
    for k, ph in enumerate(PHASES):
        rect(ax, g.x[ph], 0, g.fw, STRIP, style.PHASE_COLORS[ph], over=OVER if k < len(PHASES) - 1 else 0.0)
        name_box(ax, g.x[ph], STRIP, ph)
    return image


def draw_row(ax, g, name, r, bold):
    """One row: its title, then per column a tinted cell with a bar from its left edge, the value at the tip of the
    bar and one dot per policy under the bar; a dash where the phase has no value."""
    y = g.rows[name]
    t = ax.text(EDGE, y["title"], ROWS[name], fontsize=FS_TITLE, color=style.INK, fontweight="bold", va="baseline")
    ax.text(style.extent(t)[1], y["title"], " (pp)", fontsize=FS_TITLE, color=style.INK2, va="baseline")
    for k, ph in enumerate(PHASES):
        xz = g.x[ph]
        base = cap_base(y["bar_c"], FS_VAL)
        rect(ax, xz, y["p0"], g.fw, y["p1"] - y["p0"], style.tint(style.PHASE_COLORS[ph], PANEL_TINT), z=1,
             over=OVER if k < len(PHASES) - 1 else 0.0)
        if k > 0:                 # hairline at the zero of this cell = the right end of the cell before it
            ax.plot([xz, xz], [y["p0"], y["p1"]], color=style.AXIS, lw=0.5, zorder=1.5, solid_capstyle="butt")
        if ph not in r["pooled"]:
            ax.text(xz + 0.035, base, NO_VALUE, fontsize=FS_VAL, color=style.MUTED, va="baseline", zorder=4)
            continue
        v = r["pooled"][ph]
        rect(ax, xz, y["bar0"], v * g.scale, BAR_H, style.PHASE_COLORS[ph])
        ax.text(xz + v * g.scale + VAL_GAP, base, one_decimal(v), fontsize=FS_VAL, color=style.INK,
                fontweight="bold" if ph == bold else "normal", va="baseline", zorder=4)
        vals, levels = g.levels[name, ph]
        for (pv, _), lev in zip(vals, levels):
            dot(ax, xz + pv * g.scale, g.dot_y(name, lev))


def draw_keys(ax, g):
    """Right end of the first title line: what the black name boxes are and what the dots are."""
    y = g.rows[next(iter(ROWS))]["title"]
    yc = y - CAP * FS_KEY / 72 / 2
    t = ax.text(W - EDGE, y, KEY_DOTS, fontsize=FS_KEY, color=style.INK2, ha="right", va="baseline")
    xd = style.extent(t)[0] - 0.035 - g.d / 2
    dot(ax, xd, yc)
    t2 = ax.text(xd - g.d / 2 - 0.16, y, KEY_ASSUMED, fontsize=FS_KEY, color=style.INK2, ha="right", va="baseline")
    sw, sh = 0.15, 0.092                                    # a small copy of the black name boxes
    rect(ax, style.extent(t2)[0] - 0.04 - sw, yc - sh / 2, sw, sh, style.INK, z=3)


def draw(out_dir, data_dir=None):
    """Draw the figure from the files in data_dir (default: results/figures); returns the written paths."""
    data = style.data_dir(data_dir)
    rows = read_values(os.path.join(data, "fig1_values.csv"))
    files = style.read_json(os.path.join(data, "fig1_episode.json"))["frames"]
    frames = {ph: style.read_png(os.path.join(data, files[ph]["file"])) for ph in PHASES}
    with style.context():
        g = Geometry(rows)
        fig = style.figure(W, H)
        ax = style.overlay(fig, W, H, y_down=True)
        image = draw_frames(ax, g, frames)
        largest = max(rows, key=lambda name: max(rows[name]["pooled"].values()))
        for name, r in rows.items():
            draw_row(ax, g, name, r, bold=max(r["pooled"], key=r["pooled"].get) if name == largest else None)
        draw_keys(ax, g)
        # PDF: the frames are embedded as they are (they are on the FRAME_DPI grid: no resampling).
        # PNG: resampled to its 300 dpi with a Lanczos filter.
        os.makedirs(out_dir, exist_ok=True)
        pdf, png = os.path.join(out_dir, NAME + ".pdf"), os.path.join(out_dir, NAME + ".png")
        style.save_pdf(fig, pdf, dpi=FRAME_DPI)
        image.set_interpolation("lanczos")
        style.save_png(fig, png)
    return [pdf, png]


def cli(argv=None):
    return style.cli(draw, __doc__, argv)


if __name__ == "__main__":
    sys.exit(cli())
