"""Shared by the figure modules of the paper: sizes, colors, the font, reading the figure data and writing the files.

A figure module draws at the printed size (FULL: both columns, COL: one column) inside `with style.context():` and
writes its files with `style.save`.  The data of the four main-text figures are in results/figures/ (see its
README.md); `data_dir()` finds the folder.

Colors.  Color means phase: free motion gray, approach orange, grasp blue, carry plum, release aqua (PHASE_COLORS).
Text is in ink (INK, INK2, MUTED).

Font.  The figures of the paper are set in Arial, which may not be redistributed.  The modules use Arimo, a free
font with the same advance widths (assets/fonts/, SIL Open Font License 1.1, assets/fonts/OFL.txt).  It is loaded
from the repository, and copies of the family that are installed on the machine are ignored, so the output does
not depend on the machine's fonts.  Against the paper's figures the glyph shapes differ slightly, and so do the
widths of some strings, by less than a point: matplotlib takes pair kerning from a font's `kern` table, which
these files do not have, and its hinted text measurements follow the glyph outlines.  What is placed next to a
measured text (a name box, a key, the unit after a row title) therefore moves by up to 0.007 in.

Files.  PDF (fonts embedded as TrueType) and PNG (300 dpi), written without date, creator or software fields: with
the same matplotlib version two runs give the same bytes.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os

import matplotlib as mpl
import numpy as np
from matplotlib import font_manager
from matplotlib import style as mpl_style
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.image import imread

from ..config import REPO

FULL, COL = 6.875, 3.25            # inches: figure across both columns, across one column
PNG_DPI = 300

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
PHASE_COLORS = {"free": "#6f6d68", "approach": "#eb6834", "grasp": "#2a78d6", "carry": "#a65d9a",
                "release": "#1baf7a"}
PHASE_NAMES = {"free": "Free motion", "approach": "Approach", "grasp": "Grasp", "carry": "Carry",
               "release": "Release"}
PI = chr(0x3c0)                    # Greek small letter pi
POLICY_SHORT = {"oft": "OFT", "pi0": PI + "0", "pi05": PI + "0.5", "groot": "GR00T", "cosmos": "Cosmos",
                "rynn": "Rynn"}
POLICY_MARKERS = {"oft": "o", "pi0": "s", "pi05": "D", "groot": "^", "cosmos": "v", "rynn": "P"}

FONT = "Arimo"
FONT_DIR = os.path.join(REPO, "assets", "fonts")
FONT_FILES = ("Arimo-Regular.ttf", "Arimo-Bold.ttf", "Arimo-Italic.ttf", "Arimo-BoldItalic.ttf")
_fonts_registered = False


def tint(color, amount):
    """Blend a color with white: amount 0 gives white, 1 the color."""
    r, g, b = to_rgb(color)
    return (r * amount + (1 - amount), g * amount + (1 - amount), b * amount + (1 - amount))


PHASE_TINTS = {phase: tint(color, 0.14) for phase, color in PHASE_COLORS.items()}


def rc():
    """The rcParams of the figures, on top of matplotlib's built-in defaults."""
    return {
        "font.family": "sans-serif", "font.sans-serif": [FONT], "font.size": 6.5,
        "axes.titlesize": 7, "axes.labelsize": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6,
        "legend.fontsize": 6, "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2,
        "axes.titlecolor": INK, "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 2,
        "ytick.major.size": 2, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.pad": 1.5,
        "ytick.major.pad": 1.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "grid.color": GRID, "grid.linewidth": 0.5, "legend.frameon": False, "lines.linewidth": 1.2,
        "lines.markersize": 3.5, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": PNG_DPI, "figure.dpi": 150,
        "axes.titlepad": 3, "axes.labelpad": 1.5, "mathtext.default": "regular",
    }


def register_fonts():
    """Make matplotlib use the bundled files for their family: entries of that family from anywhere else (a copy
    installed on the machine) are dropped from this process's font list, then the bundled files are added."""
    global _fonts_registered
    if _fonts_registered:
        return
    manager = font_manager.fontManager
    manager.ttflist = [entry for entry in manager.ttflist if entry.name != FONT]
    for name in FONT_FILES:
        manager.addfont(os.path.join(FONT_DIR, name))
    _fonts_registered = True


@contextlib.contextmanager
def context():
    """Draw and save inside this block: matplotlib's defaults (not the user's matplotlibrc) plus rc()."""
    register_fonts()
    with mpl_style.context("default"), mpl.rc_context(rc()):
        yield


def figure(width, height):
    """A figure of this size in inches with an Agg canvas, whose renderer measures the text."""
    fig = Figure(figsize=(width, height))
    FigureCanvasAgg(fig)
    return fig


def overlay(fig, width, height, y_down=False):
    """Axes over the whole figure with inches as data units and no frame; y runs up from the bottom edge, or down
    from the top edge with y_down."""
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim((height, 0) if y_down else (0, height))
    ax.axis("off")
    return ax


def extent(text):
    """Layout box of a text in inches from the bottom left of its figure: (x0, x1, y0, y1)."""
    fig = text.get_figure()
    box = text.get_window_extent(fig.canvas.get_renderer())
    return box.x0 / fig.dpi, box.x1 / fig.dpi, box.y0 / fig.dpi, box.y1 / fig.dpi


def hgrid(ax):
    """Hairlines at the y ticks, behind the data."""
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------------------------------------ files
def data_dir(path=None):
    """The folder with the figure data: `path`, or results/figures of the repository."""
    return path or os.path.join(REPO, "results", "figures")


def read_csv(path):
    """Rows of a CSV file as dicts of text."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_png(path):
    """An 8-bit RGB PNG as a uint8 array [rows, columns, 3]."""
    return np.rint(imread(path)[:, :, :3] * 255).astype(np.uint8)


def save_pdf(fig, path, **kw):
    fig.savefig(path, metadata={"Creator": None, "Producer": None, "CreationDate": None}, **kw)


def save_png(fig, path):
    fig.savefig(path, dpi=PNG_DPI, metadata={"Software": None})


def save(fig, out_dir, name):
    """Write <out_dir>/<name>.pdf and .png; returns the two paths."""
    os.makedirs(out_dir, exist_ok=True)
    pdf, png = os.path.join(out_dir, name + ".pdf"), os.path.join(out_dir, name + ".png")
    save_pdf(fig, pdf)
    save_png(fig, png)
    return [pdf, png]


def cli(draw, doc, argv=None):
    """Command line of a figure module: --out DIR [--data DIR]."""
    ap = argparse.ArgumentParser(description=doc.split("\n\n")[0])
    ap.add_argument("--out", default="out", help="folder for the .pdf and the .png (default: out)")
    ap.add_argument("--data", default=None, help="folder with the figure data (default: results/figures)")
    args = ap.parse_args(argv)
    for path in draw(args.out, args.data):
        print("wrote", path)
    return 0
