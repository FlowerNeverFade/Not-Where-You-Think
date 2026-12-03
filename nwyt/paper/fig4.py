"""Figure 4: tests of the closed-loop account.  One column, two panels.

    python -m nwyt.paper.fig4 --out out/        ->  out/fig4_tests.pdf and .png

Reads from results/figures/ (its README.md describes the columns):
    fig4_loop_interventions.csv   a: change of the failure (pp) after one part of the loop is changed, measured and
                                  in the closed-loop model (values of Table S28)
    fig4_retraining.csv           b: OpenVLA-OFT fine-tuned with recovery segments, change (pp) against the same
                                  recipe without segments, per training seed (values of Table S33)

a  Measured change (y) against the model's (x), both axes at the same scale, for OpenVLA-OFT and pi0.5: the
   correction doubled (black) and the controller's stiffness at 2 and 4 times its value (gray), for pushes that
   start 1.2 s (filled) and 0.6 s (open) before the closure.  The two pushes of each policy under the doubled
   correction are joined and named.  Band along the diagonal: measured within BAND pp of the model.
b  Four groups: the failure after an approach push where the unpushed run succeeds, and the success without pushes,
   each for segments in which the gripper waits until the hand is aligned ("wait") and for segments with the same
   pushes in which it closes at once ("no wait").  Circle: training seed 1, square: seed 2.
"""
from __future__ import annotations

import os
import sys

from matplotlib.lines import Line2D

from . import style

NAME = "fig4_tests"
W, H = style.COL, 1.70
FS, FS_TITLE, FS_LETTER = 6.0, 7.0, 8.0
MINUS, DELTA, TIMES, PLUS_MINUS = chr(0x2212), chr(0x394), chr(0xd7), chr(0xb1)
BAND = 5                                  # pp: the band of panel a
C_APP = style.PHASE_COLORS["approach"]
C_CORRECTION, C_STIFFNESS = style.INK, style.MUTED       # panel a: color = what was changed
C_SUCCESS = style.INK2                    # panel b: success without pushes (no phase)

# ------------------------------------------------------------------------------------------- layout (inches)
AX0, AW = 0.325, 1.225           # panel a: axes left edge and width
BX0, BW = 1.865, 1.300           # panel b
Y0, Y1 = 0.315, H - 0.305        # axes bottom / top (both panels)
TY = H - 0.112                   # baseline of the panel letters
LY = H - 0.232                   # baseline of the key line of each panel, between its title and its axes


def text(ov, x, y, s, size=FS, **kw):
    kw.setdefault("color", style.INK)
    kw.setdefault("va", "baseline")
    return ov.text(x, y, s, fontsize=size, **kw)


def letter(ov, x, name, title):
    text(ov, x, TY, name, size=FS_LETTER, fontweight="bold", ha="left")
    text(ov, x + 0.105, TY, title, size=FS_TITLE, ha="left")


def to_in(ax, x, y):
    """Data coordinates of an axes -> inches on the overlay."""
    px = ax.transData.transform((x, y))
    return px[0] / ax.figure.dpi, px[1] / ax.figure.dpi


def point(ax, x, y, marker, color, filled, ms, z=4):
    ax.plot(x, y, marker, ms=ms, mfc=color if filled else "white", mec=color, mew=0.85, zorder=z, clip_on=False)


def key(ov, x, y, marker, color, filled, label, ms=3.2):
    """A marker centered at x and its label 0.06 in to its right, on the baseline y."""
    ov.figure.add_artist(Line2D([x / W], [(y + 0.021) / H], marker=marker, ms=ms, ls="none",
                                mfc=color if filled else "white", mec=color, mew=0.85))
    return text(ov, x + 0.06, y, label, color=style.INK2)


def panel_a(fig, ov, rows):
    """Loop interventions: measured change of the failure against the model's."""
    loop = {(r["intervention"], r["policy"], float(r["push_start_s"])): (float(r["model_pp"]), float(r["measured_pp"]))
            for r in rows}
    ax = fig.add_axes([AX0 / W, Y0 / H, AW / W, (Y1 - Y0) / H])
    xlo, xhi = -16.5, 7.5
    ylo = -13.3
    yhi = ylo + (xhi - xlo) * (Y1 - Y0) / AW               # the same inches per pp on both axes
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    ax.fill_between([xlo - 5, xhi + 5], [xlo - 5 - BAND, xhi + 5 - BAND], [xlo - 5 + BAND, xhi + 5 + BAND],
                    color=style.tint(style.INK2, 0.11), lw=0, zorder=0)
    ax.plot([xlo - 5, xhi + 5], [xlo - 5, xhi + 5], color=style.AXIS, lw=0.7, zorder=1)
    ax.axhline(0, color=style.GRID, lw=0.5, zorder=0.5)
    ax.axvline(0, color=style.GRID, lw=0.5, zorder=0.5)
    doubled = {pol: (loop["correction_x2", pol, 1.2], loop["correction_x2", pol, 0.6]) for pol in ("oft", "pi05")}
    for early, late in doubled.values():                   # the two pushes of a policy under the doubled correction
        ax.plot([early[0], late[0]], [early[1], late[1]], color=C_CORRECTION, lw=0.7, zorder=2)
    for (intervention, _, start), (model, measured) in loop.items():
        correction = intervention.startswith("correction")
        point(ax, model, measured, "o", C_CORRECTION if correction else C_STIFFNESS, start == 1.2, 3.4,
              z=4 if correction else 3)
    ax.set_xticks([-10, -5, 0, 5])
    ax.set_yticks([-10, -5, 0, 5])
    ax.set_xticklabels([MINUS + "10", MINUS + "5", "0", "5"])
    ax.set_yticklabels([MINUS + "10", MINUS + "5", "0", "5"])
    ax.set_xlabel("Model", labelpad=1.0)
    ax.set_ylabel("Measured", labelpad=0.5)
    letter(ov, 0.012, "a", "Loop interventions: %s failure (pp)" % DELTA)
    # names of the two pairs
    x, y = to_in(ax, *doubled["oft"][0])
    text(ov, x + 0.005, y + 0.062, style.POLICY_SHORT["oft"], color=style.INK2, ha="right")
    x, y = to_in(ax, (doubled["pi05"][0][0] + doubled["pi05"][1][0]) / 2, doubled["pi05"][0][1])
    text(ov, x, y - 0.125, style.POLICY_SHORT["pi05"], color=style.INK2, ha="center")
    # keys.  Color = what was changed: on a line of its own above the axes.  Fill = when the push starts: bottom
    # right, where no point lies.
    t1 = key(ov, 0.050, LY, "o", C_CORRECTION, True, "correction %s2" % TIMES)
    key(ov, style.extent(t1)[1] + 0.135, LY, "o", C_STIFFNESS, True, "stiffness %s2, %s4" % (TIMES, TIMES))
    kx, ky = to_in(ax, xhi, ylo)
    key(ov, kx - 0.330, ky + 0.150, "o", style.INK2, True, "1.2 s")
    key(ov, kx - 0.330, ky + 0.055, "o", style.INK2, False, "0.6 s")
    x, y = to_in(ax, -9.0, ylo)                            # in the band, right of the diagonal's lower end
    text(ov, x, y + 0.045, "%s%d pp" % (PLUS_MINUS, BAND), color=style.INK2, ha="center")


def panel_b(fig, ov, rows):
    """Retraining with recovery segments: change against training without segments, per seed."""
    change = {}
    for r in sorted(rows, key=lambda r: int(r["seed"])):
        change.setdefault((r["quantity"], r["segments"]), []).append(float(r["change_pp"]))
    ax = fig.add_axes([BX0 / W, Y0 / H, BW / W, (Y1 - Y0) / H])
    ax.axhline(0, color=style.AXIS, lw=0.7, zorder=1)
    columns = ((("failure_after_approach_push", "wait"), 0.0, C_APP),
               (("failure_after_approach_push", "no_wait"), 1.0, C_APP),
               (("success_without_pushes", "wait"), 2.35, C_SUCCESS),
               (("success_without_pushes", "no_wait"), 3.35, C_SUCCESS))
    ax.set_xlim(-0.50, 3.85)
    ax.set_ylim(-34.5, 2.5)
    for group, xk, color in columns:
        ax.plot([xk, xk], change[group], color=color, lw=0.8, zorder=2)
        for seed, value in enumerate(change[group]):
            point(ax, xk, value, "os"[seed], color, True, 3.6 if seed == 0 else 3.3)
    ax.set_xticks([])
    ax.set_yticks([-30, -20, -10, 0])
    ax.set_yticklabels([MINUS + "30", MINUS + "20", MINUS + "10", "0"])
    ax.spines["bottom"].set_visible(False)
    letter(ov, BX0 - 0.265, "b", "Retrained: %s (pp)" % DELTA)
    yl1, yl2 = Y0 - 0.085, Y0 - 0.215                 # two rows of labels under the columns
    for (_, segments), xk, _ in columns:
        x, _ = to_in(ax, xk, 0)
        text(ov, x, yl1, segments.replace("_", " "), color=style.INK2, ha="center")
    for xa, xb, label, color in ((0.0, 1.0, "failure after push", C_APP), (2.35, 3.35, "success, no push", C_SUCCESS)):
        x0, _ = to_in(ax, xa, 0)
        x1, _ = to_in(ax, xb, 0)
        ov.add_line(Line2D([x0 - 0.13, x1 + 0.13], [yl1 - 0.040] * 2, color=color, lw=0.9))
        text(ov, (x0 + x1) / 2, yl2, label, color=style.INK2, ha="center")
    t1 = key(ov, BX0 - 0.225, LY, "o", style.INK2, True, "seed 1", ms=3.6)        # key line above the axes, as in a
    key(ov, style.extent(t1)[1] + 0.135, LY, "s", style.INK2, True, "seed 2", ms=3.3)


def draw(out_dir, data_dir=None):
    """Draw the figure from the files in data_dir (default: results/figures); returns the written paths."""
    data = style.data_dir(data_dir)
    loop = style.read_csv(os.path.join(data, "fig4_loop_interventions.csv"))
    retraining = style.read_csv(os.path.join(data, "fig4_retraining.csv"))
    with style.context():
        fig = style.figure(W, H)
        ov = style.overlay(fig, W, H)
        ov.set_zorder(10)              # labels and keys above the data axes
        panel_a(fig, ov, loop)
        panel_b(fig, ov, retraining)
        return style.save(fig, out_dir, NAME)


def cli(argv=None):
    return style.cli(draw, __doc__, argv)


if __name__ == "__main__":
    sys.exit(cli())
