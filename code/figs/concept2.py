#!/usr/bin/env python3
"""B18 concept figure, people version (draft, two styles to choose from): the listener's error is the learner's evidence.

a  A line-up of people by height. Speakers disagree about the person at the average/tall edge.
b  The same remark read by two parties. The listener, told "tall", pictures a typical tall person, who is almost as
   far from the real one as a typical average person: the extra error is small (grows as sigma^2). The learner,
   who sees only text, learns that "average" and "tall" are neighbours (evidence grows as sigma).
c  Schematic rates near sigma = 0 (Proposition 1). Curves are illustrative shapes, not data.
usage: concept2.py OUT_DIR
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

VIOLET, VIOLET_L, OLIVE, GREY, INK, LIGHT = "#7b52c2", "#c9b3ef", "#5f8f1a", "#8a8a8a", "#2b2b2b", "#cfcfcf"
RC = {"font.family": "Arial", "font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
      "axes.linewidth": 0.7, "pdf.fonttype": 42, "svg.fonttype": "none"}

def person(ax, x, h, style, color=LIGHT, edge=None, lw=0.9, z=2):
    """A simple standing figure of height h with feet at y = 0: head + rounded body."""
    r = 0.27                                   # people differ in height only
    body_w, body_h = 0.66, h - 2 * r - 0.08
    fc = color if style == "fill" else "white"
    ec = (edge or color) if style == "line" else (edge or "none")
    ax.add_patch(FancyBboxPatch((x - body_w / 2, 0), body_w, body_h, boxstyle="round,pad=0,rounding_size=0.28",
                                fc=fc, ec=ec, lw=lw if ec != "none" else 0, zorder=z))
    ax.add_patch(Circle((x, body_h + 0.08 + r), r, fc=fc, ec=ec, lw=lw if ec != "none" else 0, zorder=z))

def head(ax, letter, title):
    ax.text(0.0, 1.0, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")
    ax.text(0.07, 1.003, title, transform=ax.transAxes, fontsize=7.5, va="bottom", ha="left")

def bubble(ax, x, y, text, color, target=None):
    ax.annotate(text, xy=target if target else (x, y), xytext=(x, y), fontsize=6.2, color=color, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.6", fc="white", ec=color, lw=0.7),
                arrowprops=dict(arrowstyle="-", color=color, lw=0.6, shrinkA=0, shrinkB=3) if target else None, zorder=6)

def panel_a(ax, style):
    ax.set_xlim(0, 10); ax.set_ylim(-1.3, 6.6); ax.set_aspect("equal"); ax.axis("off")
    head(ax, "a", "Who is tall?")
    xs = np.linspace(0.7, 9.3, 9)
    hs = np.linspace(1.9, 4.3, 9)
    star = 5                                       # the person at the average/tall edge
    for i, (x, h) in enumerate(zip(xs, hs)):
        if i == star:
            person(ax, x, h, style, color=INK, edge=INK, z=3)
        else:
            person(ax, x, h, style, color=LIGHT, edge=GREY)
    ax.plot([0.1, 9.9], [0, 0], color=GREY, lw=0.7)
    for k, (lab, i0, i1) in enumerate((("short", 0, 2), ("average", 3, 5), ("tall", 6, 8))):
        x0, x1 = xs[i0] - 0.42, xs[i1] + 0.42
        ax.plot([x0, x1], [-0.45, -0.45], color=GREY, lw=0.7)
        ax.plot([x0, x0], [-0.45, -0.3], color=GREY, lw=0.7); ax.plot([x1, x1], [-0.45, -0.3], color=GREY, lw=0.7)
        ax.text((x0 + x1) / 2, -0.62, lab, fontsize=6.4, ha="center", va="top", color=INK)
    top = hs[star] + 0.1
    bubble(ax, 2.2, 5.3, "“She's tall.”", VIOLET, target=(xs[star] - 0.2, top))
    bubble(ax, 5.2, 5.85, "“She's average.”", INK, target=(xs[star], top + 0.05))
    bubble(ax, 8.3, 5.3, "“Average.”", INK, target=(xs[star] + 0.2, top))

def panel_b(ax, style):
    ax.set_xlim(0, 10); ax.set_ylim(-1.3, 6.6); ax.set_aspect("equal"); ax.axis("off")
    head(ax, "b", "One remark, two readers")
    # listener: real person between the two pictured typical people
    ax.text(0.0, 5.75, "Listener hears “tall”", fontsize=6.6, color=OLIVE, fontweight="bold", va="center")
    h_real, h_avg, h_tall = 3.4, 3.0, 3.85
    person(ax, 1.0, h_avg, "line", color=GREY, edge=GREY, lw=0.8)
    person(ax, 2.3, h_real, style, color=INK, edge=INK, z=3)
    person(ax, 3.6, h_tall, "line", color=OLIVE, edge=OLIVE, lw=1.0)
    ax.plot([0.2, 4.4], [0, 0], color=GREY, lw=0.7)
    ax.text(1.0, -0.25, "typical\naverage", fontsize=5.4, ha="center", va="top", color=GREY, linespacing=1.0)
    ax.text(2.3, -0.25, "her", fontsize=5.4, ha="center", va="top", color=INK)
    ax.text(3.6, -0.25, "typical\ntall", fontsize=5.4, ha="center", va="top", color=OLIVE, linespacing=1.0)
    ax.text(2.4, 4.75, r"guess is off by about as much" "\n" r"either way: extra error $\propto\sigma^2$",
            fontsize=5.6, ha="center", va="bottom", color=OLIVE, linespacing=1.05)
    # learner: reads text, links two words
    ax.text(5.3, 5.75, "Learner reads only text", fontsize=6.6, color=VIOLET, fontweight="bold", va="center")
    ax.add_patch(FancyBboxPatch((5.4, 3.35), 4.3, 1.75, boxstyle="round,pad=0.05,rounding_size=0.25", fc="#f6f2fd", ec=VIOLET_L, lw=0.7))
    ax.text(5.65, 4.55, "o17 is average .", fontsize=6.0, family="monospace", va="center", color=INK)
    ax.text(5.65, 3.85, "o17 is tall .", fontsize=6.0, family="monospace", va="center", color=INK)
    words = [("short", 5.7), ("average", 7.45), ("tall", 9.35)]
    for w, x in words:
        ax.text(x, 1.8, w, fontsize=6.2, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.3,rounding_size=0.5", fc="white", ec=GREY, lw=0.6))
    ax.plot([6.3, 6.6], [1.8, 1.8], color=GREY, lw=0.8, ls=(0, (2, 1.5)))
    ax.plot([8.3, 8.95], [1.8, 1.8], color=VIOLET, lw=2.2)
    ax.annotate("", xy=(8.62, 2.3), xytext=(7.6, 3.25), arrowprops=dict(arrowstyle="->", color=VIOLET, lw=0.8))
    ax.text(7.5, 0.9, r"neighbours! evidence $\propto\sigma$", fontsize=5.8, ha="center", va="center", color=VIOLET)

def panel_c(ax):
    head(ax, "c", r"Cost $\propto\sigma^2$, evidence $\propto\sigma$")
    s = np.linspace(0, 0.5, 400)
    L = 1 - np.exp(-12 * s); C = 3.0 * s ** 2; W = L - C
    ax.plot(s, L, color=VIOLET, lw=1.6); ax.plot(s, C, color=OLIVE, lw=1.4)
    ax.plot(s, W, color=INK, lw=1.0, ls=(0, (3, 2)))
    i = int(np.argmax(W))
    ax.plot([s[i]], [W[i]], marker="o", ms=4, color=INK, zorder=5)
    ax.annotate("best σ* > 0", xy=(s[i], W[i]), xytext=(s[i] + 0.04, W[i] - 0.33), fontsize=6.2,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.5))
    ax.text(0.495, 1.04, "learner's evidence $L_n$", color=VIOLET, fontsize=6.2, ha="right", va="bottom")
    ax.text(0.495, 0.80, "listener's cost $C$", color=OLIVE, fontsize=6.2, ha="right", va="bottom")
    ax.text(0.495, 0.14, r"$\lambda L_n - C$", color=INK, fontsize=6.2, ha="right", va="bottom")
    ax.text(0.03, 1.36, r"$L_n'(0) > 0,\;\; C'(0) = 0$", fontsize=6.3, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GREY, lw=0.6))
    ax.set_xlim(0, 0.5); ax.set_ylim(0, 1.45)
    ax.set_xticks([0]); ax.set_xticklabels(["0"]); ax.set_yticks([])
    ax.set_xlabel("Boundary disagreement σ", fontsize=7)
    ax.tick_params(labelsize=6.5, length=2.5, width=0.7)

def main(out):
    os.makedirs(out, exist_ok=True)
    for style in ("fill", "line"):
        with plt.rc_context(RC):
            fig = plt.figure(figsize=(160 / 25.4, 58 / 25.4))
            gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.72], left=0.01, right=0.985, bottom=0.14, top=0.86, wspace=0.08)
            panel_a(fig.add_subplot(gs[0]), style); panel_b(fig.add_subplot(gs[1]), style); panel_c(fig.add_subplot(gs[2]))
            fig.savefig(os.path.join(out, f"fig0_people_{style}.png"), dpi=400, facecolor="white")
            fig.savefig(os.path.join(out, f"fig0_people_{style}.pdf"), facecolor="white")
            plt.close(fig)

def final(out):
    """XC 2026-10-18: filled style, exported as the paper's Figure 1 (fig0_concept)."""
    from pathlib import Path
    from make_figs import export_figure
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(160 / 25.4, 58 / 25.4))
        gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.72], left=0.01, right=0.985, bottom=0.14, top=0.86, wspace=0.08)
        panel_a(fig.add_subplot(gs[0]), "fill"); panel_b(fig.add_subplot(gs[1]), "fill"); panel_c(fig.add_subplot(gs[2]))
        export_figure(fig, Path(out) / "fig0_concept", formats=["pdf", "png"], dpi=600, bbox_inches=None,
                      provenance=dict(raw_data="none (schematic)", transformations=["panel c: illustrative curves L = 1 - exp(-12 s), C = 3 s^2; not data"],
                                      uncertainty="not applicable", missing_data="not applicable"),
                      write_manifest=True, overwrite=True)
        plt.close(fig)

if __name__ == "__main__":
    final(sys.argv[2]) if sys.argv[1] == "--final" else main(sys.argv[1])
