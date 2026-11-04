#!/usr/bin/env python3
"""B18 paper figures 1-3 (confirmed results only); export with the K-Dense scientific-visualization skill.

Style (XC 2026-10-18, variant B, after a Nature Human Behaviour reference): Arial, left and bottom spines only,
bold panel letter with a sentence-case title, direct labels instead of legends where possible.
Colour roles, kept across figures: violet = trained learner (and sigma = 0.5 in Fig. 2), olive = text ideal,
grey = floors and sigma = 0. Open markers = independent reimplementation.

Fig. 1  K1: between-category RSA vs boundary disagreement (E06 per seed and range, E07 means).
Fig. 2  K2 and held-out objects (E06 / E08 per seed, E07 / E09 means).
Fig. 3  WCS: real (R) vs misdirected (N) between-category RSA per language (E11; E12 for the learner).

Sizes follow acl.sty (text 16.0 cm; column 7.7 cm).  Usage: make_figs.py OUT_DIR
"""
import glob, json, os, sys
from pathlib import Path
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def export_figure(fig, filename, *, formats=("pdf", "png"), dpi=300, bbox_inches=None, facecolor="white", **kw):
    """Save fig as filename.<fmt> for every format (TrueType fonts in PDF)."""
    import matplotlib
    matplotlib.rcParams["pdf.fonttype"] = 42
    for fmt in formats:
        fig.savefig(f"{filename}.{fmt}", dpi=dpi, bbox_inches=bbox_inches, facecolor=facecolor)

CODE = Path(__file__).resolve().parent.parent
COL, FULL = 77 / 25.4, 160 / 25.4
VIOLET, VIOLET_L, OLIVE, GREY = "#7b52c2", "#c9b3ef", "#5f8f1a", "#8a8a8a"
RC = {"font.family": "Arial", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
      "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7, "xtick.major.width": 0.7,
      "ytick.major.width": 0.7, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "out",
      "ytick.direction": "out", "pdf.fonttype": 42, "svg.fonttype": "none", "axes.facecolor": "white",
      "figure.facecolor": "white", "savefig.facecolor": "white"}

def jl(pattern):
    return [json.loads(l) for f in sorted(glob.glob(str(CODE / pattern))) for l in open(f)]

def seeds_of(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]

def head(ax, letter, title, dx=0.11):
    ax.text(-0.02, 1.07, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")
    ax.text(dx, 1.075, title, transform=ax.transAxes, fontsize=7.5, va="bottom", ha="left")

# ---------- Fig. 1 ----------

def fig1():
    rows = jl("E06/results/K1_4589926/*.jsonl")
    e07 = json.load(open(CODE / "E07/summary.json"))["K1"]["cells"]
    sig = np.array([0.0, 0.1, 0.35, 0.75])
    fig, axs = plt.subplots(1, 2, figsize=(COL, 54 / 25.4), sharey=True, layout="constrained")
    untr = np.mean([r["untrained_rsa_between"] for r in rows])
    for ax, K, letter, title in ((axs[0], 5, "a", "Five terms"), (axs[1], 8, "b", "Eight terms")):
        per = [np.array([r["lm_rsa_between"] for r in seeds_of(rows, K=K, sigma=s)]) for s in sig]
        ideal = [np.mean([r["ideal_rsa_between"] for r in seeds_of(rows, K=K, sigma=s)]) for s in sig]
        ax.fill_between(sig, [v.min() for v in per], [v.max() for v in per], color=VIOLET_L, alpha=0.35, lw=0, zorder=1)
        for s, v in zip(sig, per):
            ax.scatter(np.full(len(v), s), v, s=5, color=VIOLET, alpha=0.45, lw=0, zorder=2)
        ax.axhline(untr, color=GREY, lw=0.7, ls=(0, (3, 2)), zorder=1)
        ax.plot(sig, ideal, color=OLIVE, lw=1.3, marker="o", ms=3.2, zorder=3)
        ax.plot(sig, [v.mean() for v in per], color=VIOLET, lw=1.6, marker="o", ms=4, zorder=4)
        ax.scatter(sig, [e07[f"K{K}_s{s}"]["lm_rsa_mean"] for s in sig], s=16, facecolors="white",
                   edgecolors=VIOLET, linewidths=0.9, zorder=5)
        ax.set_xticks(sig, ["0", "0.1", "0.35", "0.75"])
        ax.set_xlim(-0.05, 0.82); ax.set_ylim(-0.55, 1.05)
        head(ax, letter, title)
        if K == 5:
            ax.annotate("learner", xy=(0.35, np.mean(per[2])), xytext=(0.36, 0.98), color=VIOLET, fontsize=6.5,
                        ha="left", va="center", arrowprops=dict(arrowstyle="-", color=VIOLET, lw=0.6))
            ax.annotate("text ideal", xy=(0.1, ideal[1]), xytext=(0.2, 0.06), color=OLIVE, fontsize=6.5,
                        ha="left", va="center", arrowprops=dict(arrowstyle="-", color=OLIVE, lw=0.6))
            ax.text(0.80, untr - 0.06, "untrained", color=GREY, fontsize=6, ha="right", va="top")
        else:
            ax.scatter([], [], s=16, facecolors="white", edgecolors=VIOLET, linewidths=0.9, label="reimplementation")
            ax.fill_between([], [], [], color=VIOLET_L, alpha=0.35, lw=0, label="range over 10 seeds")
            ax.legend(loc="lower right", fontsize=6, frameon=False, handletextpad=0.4, borderaxespad=0.1)
    axs[0].set_ylabel("Between-category RSA")
    fig.supxlabel("Boundary disagreement σ (category widths)", fontsize=7)
    return fig, dict(raw_data=["code/E06/results/K1_4589926/*.jsonl", "code/E07/summary.json"],
                     transformations=["E06: per-seed values (10 seeds), their mean and min-max range; text ideal = mean over seeds",
                                      "E07: per-cell seed means only"],
                     uncertainty="none summarized; individual seeds and their range shown", missing_data="none")

# ---------- Fig. 2 ----------

def fig2():
    k2 = jl("E06/results/K2_local-E06-K2/*.jsonl")
    e07 = json.load(open(CODE / "E07/summary.json"))["K2"]["cells"]
    e08 = jl("E08/results/local-E08-run2/*.jsonl")
    e09 = json.load(open(CODE / "E09/summary.json"))["cells"]
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 54 / 25.4), layout="constrained",
                            gridspec_kw=dict(width_ratios=[1, 1, 1.35]))
    style = {0.0: (GREY, "^"), 0.5: (VIOLET, "o")}
    def xpos(s, rho, rhos):
        return rhos.index(rho) + (-0.18 if s == 0.0 else 0.18)
    def strip(ax, cells, getter, ref, rhos):
        for s, rho in cells:
            col, mk = style[s]
            v = [getter(r) for r in seeds_of(ref, sigma=s, rho=rho)]
            i = xpos(s, rho, rhos)
            ax.scatter(i + np.linspace(-0.07, 0.07, len(v)), v, s=6, color=col, marker=mk, alpha=0.5, lw=0, zorder=2)
            ax.plot([i - 0.13, i + 0.13], [np.mean(v)] * 2, color=col, lw=1.8, solid_capstyle="butt", zorder=3)
        ax.set_xticks(range(len(rhos)), [f"{r:g}" for r in rhos])
        ax.set_xlim(-0.55, len(rhos) - 0.45)
    def reimpl(ax, cells, vals, rhos):
        for (s, r), v in zip(cells, vals):
            ax.scatter([xpos(s, r, rhos)], [v], s=16, marker=style[s][1], facecolors="white",
                       edgecolors=style[s][0], linewidths=0.9, zorder=4)
    cells = [(0.0, 0.05), (0.5, 0.05), (0.0, 0.2), (0.5, 0.2)]
    xl = [0.05, 0.2]
    a = axs[0]
    strip(a, cells, lambda r: abs(r["layer0"]["cos_adj_cmp"]), k2, xl)
    reimpl(a, cells, [e07[f"s{s}_r{r}"]["abs_cos_mean"] for s, r in cells], xl)
    a.set(ylabel=r"$|\cos(u_{\mathrm{adj}}, u_{\mathrm{cmp}})|$", ylim=(0, 1.05))
    head(a, "a", "Shared direction", dx=0.13)
    a.text(0.98, 0.04, "σ = 0", color=GREY, fontsize=6.5, transform=a.transAxes, ha="right", va="bottom")
    a.text(0.98, 0.13, "σ = 0.5", color=VIOLET, fontsize=6.5, transform=a.transAxes, ha="right", va="bottom")
    b = axs[1]
    strip(b, cells, lambda r: r["layer0"]["u_adj"]["cmp"], k2, xl)
    reimpl(b, cells, [e07[f"s{s}_r{r}"]["t_adj_to_cmp_mean"] for s, r in cells], xl)
    b.axhline(0, color=GREY, lw=0.6, ls=(0, (3, 2)))
    b.set(ylabel=r"Transfer of $u_{\mathrm{adj}}$ to the comparative", ylim=(-0.25, 1.1))
    head(b, "b", "Cross-transfer", dx=0.13)
    c = axs[2]
    cells3 = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.05), (0.5, 0.05), (0.0, 0.2), (0.5, 0.2)]
    xl3 = [0.0, 0.05, 0.2]
    strip(c, cells3, lambda r: r["S_adj"], e08, xl3)
    reimpl(c, cells3, [e09[f"sigma{s}_rho{r}"]["S_form_hold"]["mean"] for s, r in cells3], xl3)
    c.axhline(0, color=GREY, lw=0.6, ls=(0, (3, 2)))
    c.set(ylabel="Spearman (expected term, position)", ylim=(-0.6, 1.05))
    head(c, "c", "Held-out objects", dx=0.1)
    c.scatter([], [], s=16, marker="o", facecolors="white", edgecolors="#555555", linewidths=0.9, label="reimplementation")
    c.legend(loc="lower right", fontsize=6, frameon=False, handletextpad=0.3, borderaxespad=0.1)
    fig.supxlabel("Share of comparative sentences ρ", fontsize=7)
    return fig, dict(raw_data=["code/E06/results/K2_local-E06-K2/*.jsonl", "code/E07/summary.json",
                               "code/E08/results/local-E08-run2/*.jsonl", "code/E09/summary.json"],
                     transformations=["per-seed values (10 seeds, E06 / E08) with the seed mean as a horizontal bar",
                                      "|cos| = absolute cosine at layer 0; transfer clipped to [-1, 2] in E06 (Appendix A)",
                                      "E07 / E09: per-cell seed means only", "points spread within ±0.07 for visibility"],
                     uncertainty="none summarized; individual seeds shown", missing_data="none")

# ---------- Fig. 3 ----------

def fig3():
    e11 = [json.load(open(p)) for p in sorted(glob.glob(str(CODE / "E11/results/4591119/lang*.json")))]
    e12 = {m["lnum"]: m for m in json.load(open(CODE / "E12/results/model.json"))}
    assert len(e11) == 92 and len(e12) == 92
    fig, axs = plt.subplots(1, 2, figsize=(COL, 45 / 25.4), layout="constrained", sharex=True, sharey=True)
    lim = (-0.2, 0.72)
    for ax in axs:
        ax.plot(lim, lim, color=GREY, lw=0.7, ls=(0, (3, 2)), zorder=1)
        ax.set_aspect("equal"); ax.set(xlim=lim, ylim=lim)
        ax.set_xticks([-0.2, 0, 0.2, 0.4, 0.6]); ax.set_yticks([-0.2, 0, 0.2, 0.4, 0.6])
    a = axs[0]
    xN = np.array([r["ideal_N"] for r in e11]); yR = np.array([r["ideal_R"] for r in e11])
    a.scatter(xN, yR, s=8, color=OLIVE, alpha=0.75, lw=0, zorder=2)
    a.set_ylabel("Real naming (R)")
    head(a, "a", "Text ideal", dx=0.16)
    a.text(0.04, 0.96, f"R > N in {int(np.sum(yR > xN))}/92", transform=a.transAxes, ha="left", va="top", fontsize=6.3, color=OLIVE)
    b = axs[1]
    xN1 = np.array([np.mean(r["lm_seed_rsa"]["N"]) for r in e11]); yR1 = np.array([np.mean(r["lm_seed_rsa"]["R"]) for r in e11])
    xN2 = np.array([np.mean(e12[r["lang"]]["pre"]["N"]["rsa_per_seed"]) for r in e11])
    yR2 = np.array([np.mean(e12[r["lang"]]["pre"]["R"]["rsa_per_seed"]) for r in e11])
    b.scatter(xN1, yR1, s=8, color=VIOLET, alpha=0.75, lw=0, zorder=2)
    b.scatter(xN2, yR2, s=10, marker="^", facecolors="none", edgecolors=VIOLET, linewidths=0.5, alpha=0.8, zorder=3)
    head(b, "b", "Trained learner", dx=0.16)
    b.text(0.04, 0.96, f"R > N in {int(np.sum(yR1 > xN1))}/92 and {int(np.sum(yR2 > xN2))}/92", transform=b.transAxes,
           ha="left", va="top", fontsize=6.3, color=VIOLET)
    b.scatter([], [], s=8, color=VIOLET, lw=0, label="reference")
    b.scatter([], [], s=10, marker="^", facecolors="none", edgecolors=VIOLET, linewidths=0.5, label="reimplementation")
    b.legend(loc="lower right", fontsize=5.8, frameon=False, handletextpad=0.2, borderaxespad=0.1)
    fig.supxlabel("Misdirected naming (N)", fontsize=7)
    return fig, dict(raw_data=["code/E11/results/4591119/lang*.json", "code/E12/results/model.json"],
                     transformations=["one point per language (92 WCS languages)",
                                      "learner: mean over 5 seeds of per-seed RSA (the quantity behind the R - N criterion); N = one misdirected corpus per seed",
                                      "text ideal: N = mean of 20 misdirected draws (E11)"],
                     uncertainty="none summarized; individual languages shown", missing_data="none")

if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    for name, fn in (("fig1_k1", fig1), ("fig2_k2_heldout", fig2), ("fig3_wcs", fig3)):
        with plt.rc_context(RC):
            fig, prov = fn()
            export_figure(fig, out / name, formats=["pdf", "png"], dpi=600, bbox_inches=None,
                          provenance=prov, write_manifest=True, overwrite=True)
            plt.close(fig)
        print(name, "ok")
