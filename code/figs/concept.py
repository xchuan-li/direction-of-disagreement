#!/usr/bin/env python3
"""B18 concept figure (draft): the listener's error is the learner's evidence. Style B (see make_figs.py).

a  Speakers draw the average/tall boundary at slightly different points; an object near it is called
   "average" by some and "tall" by others.
b  The same misnaming read by two parties: one misnaming adds listener error that grows only with sigma (the
   object is near the boundary), while the learner, who sees only text, learns a whole adjacency: "average"
   and "tall" are neighbours. Averaged over all namings (panel c) the cost grows with sigma^2.
c  Schematic rates near sigma = 0 (Proposition 1): cost second order, evidence first order.
   Curves are illustrative shapes, not data.
usage: concept.py OUT_DIR
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

VIOLET, VIOLET_L, OLIVE, GREY, INK = "#7b52c2", "#c9b3ef", "#5f8f1a", "#8a8a8a", "#2b2b2b"
RC = {"font.family": "Arial", "font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
      "axes.linewidth": 0.7, "pdf.fonttype": 42, "svg.fonttype": "none"}
CAT = ["short", "average", "tall"]
SHADE = ["#f1f1f1", "#e4e4e4", "#d6d6d6"]

def head(ax, letter, title, x=0.0, y=1.0):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")
    ax.text(x + 0.07, y + 0.003, title, transform=ax.transAxes, fontsize=7.5, va="bottom", ha="left")

def scale(ax, y, h=0.16):
    for k in range(3):
        ax.add_patch(Rectangle((k / 3, y), 1 / 3, h, color=SHADE[k], lw=0))
        ax.text(k / 3 + 1 / 6, y + h / 2, CAT[k], ha="center", va="center", fontsize=6.5, color=INK)
    for b in (1 / 3, 2 / 3):
        ax.plot([b, b], [y, y + h], color="white", lw=1.2)

def panel_a(ax):
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(0, 1); ax.axis("off")
    head(ax, "a", "Speakers disagree near a boundary", y=0.93)
    y0 = 0.28
    scale(ax, y0)
    bnd = 2 / 3
    x_obj = bnd - 0.02
    spk = [(bnd - 0.045, "speaker 1"), (bnd + 0.02, "speaker 2"), (bnd + 0.05, "speaker 3")]
    for i, (b, nm) in enumerate(spk):
        yy = y0 + 0.27 + 0.13 * i
        ax.plot([b, b], [y0 + 0.17, yy], color=GREY, lw=0.6, ls=(0, (2, 1.5)))
        ax.plot([b], [yy], marker="v", ms=3.5, color=INK)
        said = "tall" if x_obj >= b else "average"
        ax.text(b - 0.025, yy, f"{nm}: “o is {said}”", fontsize=6.2, va="center", ha="right",
                color=VIOLET if said == "tall" else INK)
    ax.plot([x_obj], [y0 + 0.08], marker="o", ms=4.5, color=INK, zorder=5)
    ax.text(x_obj, y0 - 0.05, "object o", fontsize=6.2, ha="center", va="top")
    ax.annotate("", xy=(bnd + 0.06, y0 - 0.17), xytext=(bnd - 0.06, y0 - 0.17),
                arrowprops=dict(arrowstyle="<->", color=GREY, lw=0.6))
    ax.text(bnd, y0 - 0.21, "boundary spread σ", fontsize=6.2, ha="center", va="top", color=GREY)

def panel_b(ax):
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(0, 1); ax.axis("off")
    head(ax, "b", "One misnaming, two readers", y=0.93)
    x_obj, m_avg, m_tall = 2 / 3 - 0.02, 0.5, 5 / 6
    # listener: arrows above the scale, explanation below it
    ax.text(0.0, 0.83, "Listener (knows the scale)", fontsize=6.6, color=OLIVE, fontweight="bold", va="center")
    y1 = 0.62
    scale(ax, y1, h=0.11)
    ax.plot([x_obj], [y1 + 0.055], marker="o", ms=4, color=INK, zorder=5)
    ax.annotate("", xy=(m_avg, y1 + 0.15), xytext=(x_obj, y1 + 0.15), arrowprops=dict(arrowstyle="->", color=GREY, lw=0.8))
    ax.annotate("", xy=(m_tall, y1 + 0.15), xytext=(x_obj, y1 + 0.15), arrowprops=dict(arrowstyle="->", color=OLIVE, lw=0.9))
    ax.text(m_avg - 0.015, y1 + 0.15, "heard “average”", fontsize=5.4, ha="right", va="center", color=GREY)
    ax.text(m_tall + 0.015, y1 + 0.15, "heard “tall”", fontsize=5.4, ha="left", va="center", color=OLIVE)
    ax.text(0.0, y1 - 0.05, r"the guess is off only slightly: one misnaming adds error $\propto \sigma$",
            fontsize=5.9, ha="left", va="top", color=OLIVE)
    # learner: text on the left, category graph on the right
    ax.text(0.0, 0.40, "Learner (sees only text)", fontsize=6.6, color=VIOLET, fontweight="bold", va="center")
    yb = 0.22
    ax.text(0.0, yb, "o is average .\no is tall .", fontsize=6.0, family="monospace", va="center", color=INK, linespacing=1.35)
    xs, bw = [0.43, 0.67, 0.91], 0.17
    for x, c in zip(xs, CAT):
        ax.add_patch(FancyBboxPatch((x - bw / 2, yb - 0.06), bw, 0.12, boxstyle="round,pad=0.005,rounding_size=0.025",
                                    fc="white", ec=GREY, lw=0.6))
        ax.text(x, yb, c, fontsize=5.8, ha="center", va="center")
    ax.plot([xs[0] + bw / 2, xs[1] - bw / 2], [yb] * 2, color=GREY, lw=0.8, ls=(0, (2, 1.5)))
    ax.plot([xs[1] + bw / 2, xs[2] - bw / 2], [yb] * 2, color=VIOLET, lw=2.2)
    ax.text(0.79, yb - 0.10, "one misnaming reveals\na whole adjacency", fontsize=5.9, ha="center", va="top", color=VIOLET,
            linespacing=1.15)

def panel_c(ax):
    head(ax, "c", r"Cost $\propto \sigma^2$, evidence $\propto \sigma$", y=1.02)
    s = np.linspace(0, 0.5, 400)
    L = 1 - np.exp(-12 * s)            # illustrative shapes, not data
    C = 3.0 * s ** 2
    ax.plot(s, L, color=VIOLET, lw=1.6)
    ax.plot(s, C, color=OLIVE, lw=1.4)
    ax.text(0.495, 1.04, "learner's evidence $L_n$", color=VIOLET, fontsize=6.2, ha="right", va="bottom")
    ax.text(0.495, 0.80, "listener's cost $C$", color=OLIVE, fontsize=6.2, ha="right", va="bottom")
    ax.text(0.03, 1.36, r"$L_n'(0) > 0,\;\; C'(0) = 0$", fontsize=6.3, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GREY, lw=0.6))
    ax.set_xlim(0, 0.5); ax.set_ylim(0, 1.45)
    ax.set_xticks([0]); ax.set_xticklabels(["0"]); ax.set_yticks([])
    ax.set_xlabel("Boundary disagreement σ", fontsize=7)
    ax.tick_params(labelsize=6.5, length=2.5, width=0.7)

def main(out):
    os.makedirs(out, exist_ok=True)
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(160 / 25.4, 55 / 25.4))
        gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.3, 0.85], left=0.01, right=0.985, bottom=0.15, top=0.86, wspace=0.10)
        panel_a(fig.add_subplot(gs[0])); panel_b(fig.add_subplot(gs[1])); panel_c(fig.add_subplot(gs[2]))
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(out, f"fig0_concept.{ext}"), dpi=600 if ext == "png" else None, facecolor="white")
        plt.close(fig)

if __name__ == "__main__":
    main(sys.argv[1])
