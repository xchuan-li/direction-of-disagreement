"""Figure 1 of What Mary Knows: naming bars for one WCS language (extracted from the design-figure script)."""
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'E11'))
from make_figs import FULL

def lab2rgb(lab):
    L_, a_, b_ = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L_ + 16) / 116; fx = fy + a_ / 500; fz = fy - b_ / 200
    finv = lambda t: np.where(t > 6 / 29, t ** 3, 3 * (6 / 29) ** 2 * (t - 4 / 29))
    xyz = np.stack([0.95047 * finv(fx), finv(fy), 1.08883 * finv(fz)], -1)
    M = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    rgb = xyz @ M.T
    rgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * np.clip(rgb, 0, None) ** (1 / 2.4) - 0.055)
    return np.clip(rgb, 0, 1)


def fig_wcs(lang, lid=11, row="F"):
    import wcs_common as W
    X = W.load_lab(); terms = W.load_terms(); names = W.load_names()
    grid = {}
    for line in open(W.CNUM, encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        f = line.rstrip("\r\n").split("\t")
        grid[int(f[0])] = (f[1], int(f[2]))
    rows = terms[lid]
    Lg = W.Lang(rows, X)
    tset = sorted({t for _, _, t in rows if t not in ("*", "")})
    named = sorted({c for _, c, t in rows if t in tset})                  # chips kept by Lang, in order
    assert len(named) == Lg.n
    pos = {c: j for j, c in enumerate(named)}
    chips = [c for c in sorted(grid, key=lambda c: grid[c][1]) if grid[c][0] == row and grid[c][1] > 0]
    js = [pos[c] for c in chips if c in pos]
    rng = np.random.default_rng(1000 + lid)
    Y = Lg.Y
    s, c = Lg.deviations(Y)
    corpora = [Y, Lg.misdirect(Y, rng), Lg.restore(Y, s, c)]
    C = Lg.counts(Y)
    w = C / C.sum(1, keepdims=True)
    tlab = (w.T @ Lg.X) / np.maximum(w.sum(0)[:, None], 1e-9)               # usage-weighted mean colour of each term
    tcol = lab2rgb(tlab)
    chipcol = lab2rgb(Lg.X[js])
    L = dict(en=dict(rows=("Chips", "R real naming", "N misdirected (one draw)", "M majority"),
                     x=f"The 40 chips of row {row} (by hue)", title=f"{names.get(lid, lid)} (WCS language {lid})"))[lang]
    fig, axs = plt.subplots(4, 1, figsize=(FULL, 70 / 25.4), layout="constrained", sharex=True,
                            gridspec_kw=dict(height_ratios=[0.35, 1, 1, 1]))
    xs = np.arange(len(js))
    PR = Lg.rep(Y)[js]
    order = np.argsort((PR * xs[:, None]).sum(0) / np.maximum(PR.sum(0), 1e-9) + 1e3 * (PR.sum(0) == 0))
    axs[0].imshow(chipcol[None], aspect="auto", extent=(-0.5, len(js) - 0.5, 0, 1))
    axs[0].set_yticks([]); axs[0].set_ylabel(L["rows"][0], rotation=0, ha="right", va="center", fontsize=6.5)
    axs[0].set_title(L["title"], fontsize=7.2, loc="left")
    for ax, Yc, lab in zip(axs[1:], corpora, L["rows"][1:]):
        Pc = Lg.rep(Yc)[js]
        bottom = np.zeros(len(js))
        for t in order:
            if Pc[:, t].sum() == 0:
                continue
            ax.bar(xs, Pc[:, t], bottom=bottom, width=0.92, color=tcol[t], lw=0)
            bottom += Pc[:, t]
        ax.set_ylim(0, 1); ax.set_yticks([0, 1]); ax.set_ylabel(lab, rotation=0, ha="right", va="center", fontsize=6.5)
        ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0, labelsize=5.5)
    axs[-1].set_xticks(xs[::5], [str(grid[c][1]) for c in chips if c in pos][::5])
    axs[-1].set_xlabel(L["x"])
    prov = dict(raw_data=["data/wcs (WCS-Data-20110316 term.txt; cnum-vhcm-lab-new.txt)", "code/E11/wcs_common.py Lang"],
                transformations=[f"language {lid}, row {row} chips 1-40", "bars: share of speakers naming the chip with each term",
                                 "N: one draw of Lang.misdirect with rng default_rng(1000 + lid)",
                                 "M: Lang.restore of every deviation", "term colours: usage-weighted mean CIELAB, converted to sRGB (D65) for display only"],
                uncertainty="one language, one misdirected draw", missing_data="chips named by no speaker are not shown")
    return fig, prov

