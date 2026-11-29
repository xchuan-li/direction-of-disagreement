#!/usr/bin/env python3
"""B18 'What Mary Knows' overview figure (Figure 1 of the preprint), 2026-11-29.

Left to right: colour chips seen by speakers -> naming statements -> a learner that reads only the statements
-> what it acquires (adjacency yes, rough distance, appearance no). Layout follows
Imel & Zaslavsky (2024, Fig. 1): top row of labels, middle row of pictures, bottom row of two bold arrows.
Chip colours: WCS row F (lightness level F), 12 hue columns, CIELAB -> sRGB.
Usage: fig_overview_1129.py OUT_DIR
"""
import os
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, Rectangle, Wedge

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_figs import RC, FULL, VIOLET, GREY
from wcs_strip import lab2rgb

CNUM = Path(os.environ.get("WCS_DATA", HERE.parent.parent / "data" / "wcs")) / "cnum" / "cnum-vhcm-lab-new.txt"
RED = "#b8475a"
INK = "#222222"
LIGHT = "#bdbdbd"
MONO = "DejaVu Sans Mono"
SYM = "DejaVu Sans"


def row_f_colours(n=12):
    lab = {}
    for line in open(CNUM, encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        f = line.rstrip("\r\n").split("\t")
        if f[1] == "F" and int(f[2]) > 0:
            lab[int(f[2])] = (float(f[6]), float(f[7]), float(f[8]))
    hs = [1 + round(i * 40 / n) for i in range(n)]
    return lab2rgb(np.array([lab[h] for h in hs]))


def person(ax, x, y, s, col):
    """Flat silhouette: head and shoulders. (x, y) = bottom centre, s = height."""
    ax.add_patch(Wedge((x, y), 0.42 * s, 0, 180, facecolor=col, edgecolor="none"))
    ax.add_patch(Circle((x, y + 0.62 * s), 0.21 * s, facecolor=col, edgecolor="none"))


def ring(ax, cx, cy, r, n, start=90):
    t = np.deg2rad(start - np.arange(n) * 360 / n)
    return cx + r * np.cos(t), cy + r * np.sin(t)


def cloud(ax, cx, cy, w, h):
    blobs = [(-0.32, 0.05, 0.30), (0.0, 0.22, 0.34), (0.32, 0.07, 0.30), (-0.15, -0.2, 0.30), (0.2, -0.2, 0.30),
             (-0.42, -0.12, 0.22), (0.44, -0.12, 0.22)]
    for lw, fc, ec in ((1.6, "none", LIGHT), (0, "white", "none")):
        for dx, dy, r in blobs:
            ax.add_patch(Ellipse((cx + dx * w, cy + dy * h), 2 * r * w, 2 * r * h, facecolor=fc, edgecolor=ec, lw=lw))


def arrow(ax, x0, x1, y, col, lw=1.2, ms=8):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=ms, color=col, lw=lw))


def fig_overview():
    W, H = FULL, 52 / 25.4
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    ytop, ymid = H - 0.10, 1.08

    # 1. colour chips
    cx = 0.62
    ax.text(cx, ytop, "Color chips", ha="center", va="top", fontsize=8)
    ax.text(cx, ytop - 0.15, "seen by speakers", ha="center", va="top", fontsize=6.5, color=GREY)
    xs, ys = ring(ax, cx, ymid, 0.38, 12)
    for x, y, c in zip(xs, ys, row_f_colours()):
        ax.add_patch(Rectangle((x - 0.068, y - 0.068), 0.136, 0.136, facecolor=c, edgecolor="none"))

    # 2. speakers name the chips
    arrow(ax, 1.20, 1.70, ymid + 0.05, INK)
    ax.text(1.45, ymid + 0.16, "speakers name\neach chip", ha="center", va="bottom", fontsize=6.5, color=INK)
    for i, dx in enumerate((-0.17, 0.0, 0.17)):
        person(ax, 1.45 + dx, ymid - 0.36, 0.24, GREY)

    # 3. naming statements
    tx = 1.84
    ax.text(2.42, ytop, "Naming statements", ha="center", va="top", fontsize=8)
    ax.text(2.42, ytop - 0.15, "what the learner reads", ha="center", va="top", fontsize=6.5, color=GREY)
    lines = [("chip 14 is ", "gu", INK), ("chip 14 is ", "gu", INK), ("chip 14 is ", "du", RED),
             ("chip 15 is ", "du", INK), ("chip 15 is ", "du", INK)]
    y0, dy = ymid + 0.34, 0.165
    for k, (pre, w, col) in enumerate(lines):
        y = y0 - k * dy
        t = ax.text(tx, y, pre, ha="left", va="center", fontsize=7.2, family=MONO, color=INK)
        ax.text(tx + 0.66, y, w, ha="left", va="center", fontsize=7.2, family=MONO, color=col,
                fontweight="bold" if col == RED else "normal")
        ax.text(tx + 0.86, y, ".", ha="left", va="center", fontsize=7.2, family=MONO, color=INK)
    ax.text(tx + 0.42, y0 - 5 * dy + 0.02, "⋮", ha="center", va="center", fontsize=8, family=SYM, color=GREY)
    ax.annotate("minority\nresponse", xy=(tx + 0.98, y0 - 2 * dy), xytext=(tx + 1.16, y0 - 2 * dy),
                ha="left", va="center", fontsize=6.3, color=RED, style="italic",
                arrowprops=dict(arrowstyle="-", color=RED, lw=0.6, shrinkA=1, shrinkB=1))

    # 4. learner
    arrow(ax, 3.42, 3.86, ymid + 0.05, INK)
    ax.text(3.64, ymid + 0.16, "reads only\nthe text", ha="center", va="bottom", fontsize=6.5, color=INK)
    lx = 4.50
    ax.text(lx, ytop, "Learner", ha="center", va="top", fontsize=8)
    ax.text(lx, ytop - 0.15, "never sees a chip", ha="center", va="top", fontsize=6.5, color=GREY)
    cloud(ax, lx, ymid + 0.10, 0.80, 0.72)
    gx, gy = ring(ax, lx, ymid + 0.10, 0.23, 12)
    for i in range(12):
        j = (i + 1) % 12
        ax.plot([gx[i], gx[j]], [gy[i], gy[j]], color=VIOLET, lw=0.8, zorder=3)
    ax.scatter(gx, gy, s=14, color="white", edgecolors=VIOLET, linewidths=0.9, zorder=4)
    for dx, dy, r in ((-0.05, -0.42, 0.045), (-0.1, -0.53, 0.028)):
        ax.add_patch(Circle((lx + dx, ymid + 0.10 + 0.8 * dy), r, facecolor="white", edgecolor=LIGHT, lw=0.8))
    person(ax, lx, 0.04, 0.36, VIOLET)

    # 5. what it acquires
    ox = 5.16
    ax.text(ox, ytop, "Acquired", ha="left", va="top", fontsize=8)
    ax.text(ox, ytop - 0.15, "from naming alone", ha="left", va="top", fontsize=6.5, color=GREY)
    items = [("✓", "which colors are\nneighbors, a hue circle", INK),
             ("≈", "rough distances", INK),
             ("✗", "what each color\nlooks like", GREY)]
    for k, (sym, txt, col) in enumerate(items):
        y = ymid + 0.32 - k * 0.36
        ax.text(ox, y, sym, ha="left", va="center", fontsize=9, family=SYM, color=VIOLET if col == INK else GREY)
        ax.text(ox + 0.17, y, txt, ha="left", va="center", fontsize=6.5, color=col, linespacing=1.15)

    # bottom arrows
    yb = 0.24
    arrow(ax, 0.30, 1.72, yb, GREY, lw=2.6, ms=12)
    ax.text(1.01, yb - 0.13, "naming", ha="center", va="top", fontsize=9, fontweight="bold", style="italic", color=GREY)
    arrow(ax, 2.05, 3.95, yb, VIOLET, lw=2.6, ms=12)
    ax.text(3.00, yb - 0.13, "learning", ha="center", va="top", fontsize=9, fontweight="bold", style="italic",
            color=VIOLET)
    return fig


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(RC)
    fig = fig_overview()
    fig.savefig(out / "mary_fig0_overview.pdf")
    fig.savefig(out / "mary_fig0_overview.png", dpi=300)
    print("ok")
