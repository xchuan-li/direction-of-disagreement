#!/usr/bin/env python3
"""B18 'What Mary Knows' figures (2026-11-27), CogSci 2027 and EACL SRW versions.

Fig. 1  Bahinemo (WCS 11), row F: real (R), redirected (N, one sample) and modal (M) naming  [design_figs.fig_wcs, relabelled]
Fig. 2  Chip-level results across 92 languages:
        (a) colour-circle score for actual colours, learner on R / N / M, untrained learner; partition-only floor (E35, E36b)
        (b) anchor reconstruction error (20 anchors): anchors only, learner with distances, learner adjacency only,
            actual colours with distances, actual colours adjacency only (E37)
Fig. 3  Category-level R vs N per language (E11 / E12)  [make_figs.fig3, relabelled]
Usage: paper_figs_1127.py OUT_DIR
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figs as MF
import wcs_strip as DF
from make_figs import RC, COL, FULL, VIOLET, VIOLET_L, OLIVE, GREY, export_figure, head
import matplotlib.pyplot as plt

CODE = Path(__file__).resolve().parent.parent
RED = "#b8475a"


def fig1():
    fig, prov = DF.fig_wcs("en")
    rename = {"N misdirected (one draw)": "N redirected\n(one sample)", "M majority": "M modal", "R real naming": "R real"}
    for ax in fig.axes:
        lab = ax.get_ylabel()
        if lab in rename:
            ax.set_ylabel(rename[lab], rotation=0, ha="right", va="center", fontsize=6.5)
    fig.set_size_inches(FULL, 58 / 25.4)
    return fig, prov


def fig2():
    m = json.load(open(CODE / "E35/results/e35_model.json"))["res"]
    b = json.load(open(CODE / "E36/results/e36b_main.json"))["res"]
    e = json.load(open(CODE / "E37/results/e37_main.json"))["res"]
    true_circ = np.median([r["true"]["B_circle_score"] for r in m])
    floor = np.median([r["partition"]["circle"] for r in b])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 58 / 25.4), layout="constrained",
                                 gridspec_kw=dict(width_ratios=[1, 1.15]))
    rng = np.random.default_rng(0)

    def strip(ax, x, v, col, filled=True):
        v = np.asarray(v)
        jit = rng.uniform(-0.17, 0.17, len(v))
        ax.scatter(x + jit, v, s=4, color=col if filled else "white", edgecolors=col, linewidths=0.4,
                   alpha=0.55, zorder=2)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([x - 0.28, x + 0.28], [med, med], color="black", lw=1.2, zorder=4)
        ax.plot([x, x], [q1, q3], color="black", lw=0.6, zorder=3)
        return med

    # (a) circle score
    groups = [("R", "real\nR", VIOLET), ("N", "redirected\nN", VIOLET), ("M", "modal\nM", VIOLET),
              ("untrained", "untrained", GREY)]
    for i, (k, lab, col) in enumerate(groups):
        med = strip(a1, i, [r[k]["B_circle_score"] for r in m], col)
        a1.text(i, 0.375, f"{med:.3f}", ha="center", va="bottom", fontsize=6, color="black")
    a1.axhline(true_circ, color=OLIVE, lw=0.9, zorder=1)
    a1.text(3.45, true_circ + 0.006, f"actual colors {true_circ:.3f}", color=OLIVE, fontsize=6, ha="right", va="bottom")
    a1.axhline(floor, color=GREY, lw=0.8, ls=(0, (3, 2)), zorder=1)
    a1.text(3.45, floor - 0.008, f"category floor {floor:.3f}", color=GREY, fontsize=6, ha="right", va="top")
    a1.axhline(0, color="#cccccc", lw=0.5, zorder=0)
    a1.set_xticks(range(len(groups)), [g[1] for g in groups])
    a1.set_xlim(-0.55, 3.5); a1.set_ylim(-0.12, 0.40)
    a1.set_ylabel("Color-circle score")
    head(a1, "a", "Adjacency: the hue circle", dx=0.08)

    # (b) reconstruction error with 20 anchors
    cols = [("base_lm", None, "anchors\nonly", GREY), ("lm", "weighted", "learner", VIOLET),
            ("lm", "hops", "learner,\nadjacency\nonly", VIOLET), ("true_lm", "weighted", "actual\ncolors", OLIVE),
            ("true_lm", "hops", "actual colors,\nadjacency\nonly", OLIVE)]
    vals = []
    for i, (k, sub, lab, col) in enumerate(cols):
        v = [r[k]["20"] if sub is None else r[k][sub]["20"] for r in e]
        vals.append(np.array(v))
        med = strip(a2, i, v, col, filled=(sub != "hops"))
        a2.text(i, 56, f"{med:.1f}", ha="center", va="bottom", fontsize=6)
    for j in (1, 3):
        for y0, y1 in zip(vals[j], vals[j + 1]):
            a2.plot([j + 0.2, j + 0.8], [y0, y1], color="#bbbbbb", lw=0.25, zorder=1)
    a2.axhline(6.6, color=GREY, lw=0.8, ls=(0, (3, 2)), zorder=1)
    a2.text(4.45, 6.0, "adjacent chips 6.6", color=GREY, fontsize=6, ha="right", va="top")
    a2.set_xticks(range(len(cols)), [c[2] for c in cols])
    a2.set_xlim(-0.55, 4.5); a2.set_ylim(0, 60)
    a2.set_ylabel("Reconstruction error (ΔE, 20 anchors)")
    head(a2, "b", "Distance: placing chips in color space", dx=0.07)
    prov = dict(raw_data=["code/E35/results/e35_model.json", "code/E36/results/e36b_main.json",
                          "code/E37/results/e37_main.json"],
                transformations=["one point per language (92); black bar = median, vertical line = interquartile range",
                                 "a: B_circle_score of the trained learner's state at 'is' (E35, reference implementation)",
                                 "a: olive line = median over languages for actual CIELAB colours; dashed = E36b partition-only median",
                                 "b: E37 reference implementation, 20 anchors; 'adjacency only' = unit-weight 8-NN graph (hops)",
                                 "b: grey lines pair each language's value with and without distances"],
                uncertainty="interquartile range across languages; languages are not independent samples",
                missing_data="none")
    return fig, prov


def fig3():
    fig, prov = MF.fig3()
    for ax in fig.axes:
        if ax.get_xlabel().startswith("Misdirected"):
            ax.set_xlabel("Redirected naming (N)")
        for t in ax.texts:
            if t.get_text() == "Text ideal":
                t.set_text("Direct naming statistics")
    if fig._supxlabel is not None and "isdirected" in fig._supxlabel.get_text():
        fig.supxlabel("Redirected naming (N)", fontsize=7)
    return fig, prov


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    for name, fn in (("mary_fig1_bahinemo", fig1), ("mary_fig2_layers", fig2), ("mary_fig3_RvsN", fig3)):
        with plt.rc_context(RC):
            fig, prov = fn()
            export_figure(fig, out / name, formats=["pdf", "png"], dpi=300, bbox_inches=None,
                          provenance=prov, write_manifest=True, overwrite=True)
            plt.close(fig)
        print(name, "ok")
