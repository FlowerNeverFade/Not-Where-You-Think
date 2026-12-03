"""Draw assets/banner.png: success lost to a push by when the push starts (four VLAs, LIBERO-Long; paper Sec. 4.1,
"Timing").  Reads results/breaking/sweep_libero_10.csv.

    python scripts/make_banner.py
"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from nwyt.paper import style  # noqa: E402

STAGE, BONE, ASH = "#000000", "#f2efe9", "#a39f97"
APPROACH, GRASP = style.PHASE_COLORS["approach"], style.PHASE_COLORS["grasp"]
W, H = 12.0, 3.4  # inches at 200 dpi: 2400 x 680 px


def main():
    with open(os.path.join(REPO, "results", "breaking", "sweep_libero_10.csv"), newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["scope"] == "four_vlas"]
    t = [float(r["time_s"]) for r in rows]
    loss = [100 * float(r["loss"]) for r in rows]
    peak = max(range(len(t)), key=lambda i: loss[i])
    at_closure = t.index(0.0)
    style.register_fonts()
    with plt.rc_context(dict(style.rc(), **{"font.family": style.FONT})):
        fig = plt.figure(figsize=(W, H), facecolor=STAGE)
        ax = fig.add_axes([0.40, 0.20, 0.56, 0.62], facecolor=STAGE)
        ax.set_xlim(-1.56, 0.36)
        ax.set_ylim(0, 37)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_yticks([])
        ax.set_xticks([])
        # step ruler: one tick per control step (50 ms), a taller one every 0.5 s
        for k in range(-30, 7):
            x, tall = k / 20.0, k % 10 == 0
            ax.plot([x, x], [0, 2.2 if tall else 1.1], color=BONE, lw=0.8, alpha=0.40 if tall else 0.16)
        for x, label in ((-1.5, "−1.5 s"), (-1.0, "−1.0 s"), (-0.5, "−0.5 s"), (0.0, "0")):
            ax.text(x, -1.2, label, color=ASH, fontsize=9, ha="center", va="top")
        # where the approach pushes of the breaking measure start, and the closure
        ax.axvspan(-0.85, -0.5, ymin=0, ymax=1, color=APPROACH, alpha=0.22, lw=0)
        ax.plot([-0.85, -0.5], [0, 0], color=APPROACH, lw=4, solid_capstyle="butt")
        ax.text(-0.675, 4.6, "approach", color=BONE, fontsize=9, ha="center", va="center")
        ax.plot([0, 0], [0, 37], color=GRASP, lw=1.6)
        ax.text(0.03, 35.6, "gripper closes", color=BONE, fontsize=9, ha="left", va="center")
        # the measured curve, with a glow
        for lw, alpha in ((9, 0.10), (5, 0.18), (1.8, 1.0)):
            ax.plot(t, loss, color=BONE, lw=lw, alpha=alpha, solid_capstyle="round")
        ax.plot(t, loss, "o", color=BONE, ms=3.2)
        for i, dx, ha in ((0, 0.0, "center"), (peak, 0.0, "center"), (at_closure, 0.045, "left")):
            ax.text(t[i] + dx, loss[i] + (2.6 if ha == "center" else 0.0), "%.1f" % loss[i], color=BONE, fontsize=15,
                    fontweight="bold", ha=ha, va="bottom" if ha == "center" else "center")
        fig.text(0.40, 0.035, "Success lost (pp) to a 4 cm push of the hand, by when the push starts.  "
                 "Four VLAs, LIBERO-Long.", color=ASH, fontsize=9, ha="left", va="bottom")
        fig.text(0.035, 0.60, "Not Where\nYou Think", color=BONE, fontsize=38, fontweight="bold", ha="left",
                 va="center", linespacing=0.98)
        fig.text(0.037, 0.24, "Which steps matter to robot policies", color=ASH, fontsize=13, ha="left",
                 va="center")
        # the five phase colors, in the order of an episode
        band = fig.add_axes([0.037, 0.115, 0.20, 0.022])
        band.set_axis_off()
        for i, phase in enumerate(("free", "approach", "grasp", "carry", "release")):
            band.axvspan(i, i + 1, color=style.PHASE_COLORS[phase], lw=0)
        band.set_xlim(0, 5)
        out = os.path.join(REPO, "assets", "banner.png")
        fig.savefig(out, dpi=200, facecolor=STAGE, metadata={"Software": None})
        plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
