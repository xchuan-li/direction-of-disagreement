#!/usr/bin/env python3
"""E35 (confirmation of E34; spec B18c3 · E35, frozen in E35/frozen.json). Same analyses as E34 with seed base 35000.
E34 (exploration): how far does the relational structure recovered from naming text reach?
Spec: B18c3 · E34 (2026-11-19). Text ideal only, no training.
A  order: Spearman(text distance, CIELAB dE) within near/mid/far terciles; kNN-graph geodesic vs direct.
B  topology: hue circle (chromatic chips) - circular corr of 2D MDS angle with Munsell hue; closure ratio.
C  anchors: 3D MDS of geodesic text distance -> affine map fitted on k anchors -> median dE of other chips.
Corpora: R real, N misdirected (20 draws), M majority, random (20 draws); known answers: true Lab, synthetic speakers.
"""
import os, sys, json, time
import numpy as np
from multiprocessing import Pool
from scipy.stats import spearmanr, wilcoxon
from scipy.sparse.csgraph import shortest_path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "E11"))
import wcs_common as W   # data loading, Lang, synthetic (frozen E11 copy, not modified)
FR = json.load(open(os.path.join(HERE, "frozen.json")))

KNN, KNN_SENS = 8, (5, 12)
KS, NDRAW_ANCH, NDRAW = (4, 6, 10, 20, 40), 50, 20

def load_hue():
    H = {}
    for line in open(W.CNUM, encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        f = line.rstrip("\r\n").split("\t")
        H[int(f[0])] = (f[1], int(f[2]))           # (V letter, H column; 0 = achromatic)
    return [H[c] for c in range(1, 331)]

def geodesic(D, k):
    n = len(D)
    G = np.zeros((n, n))
    Dk = D + np.eye(n) * 1e18
    nb = np.argsort(Dk, 1)[:, :k]
    rows = np.repeat(np.arange(n), k)
    G[rows, nb.ravel()] = D[rows, nb.ravel()] + 1e-9   # +eps: zero-distance edges must survive
    G = np.maximum(G, G.T)
    S = shortest_path(G, method="D", directed=False)
    fin = np.isfinite(S)
    disc = float(1 - fin[np.triu_indices(n, 1)].mean())
    if not fin.all():
        S[~fin] = S[fin].max() * 1.5
    return S, disc

def cmds(D, d):
    n = len(D)
    J = np.eye(n) - 1.0 / n
    B = -0.5 * J @ (D ** 2) @ J
    w, V = np.linalg.eigh(B)
    idx = np.argsort(w)[::-1][:d]
    return V[:, idx] * np.sqrt(np.maximum(w[idx], 0))

def simfit(Z, Y, a):
    """Similarity transform (Procrustes with scale and reflection) fitted on anchor rows a; returns mapped Z."""
    za, ya = Z[a], Y[a]
    mz, my = za.mean(0), ya.mean(0)
    A, B = za - mz, ya - my
    nz = (A ** 2).sum()
    if nz < 1e-12:
        return np.tile(my, (len(Z), 1))
    U, S, Vt = np.linalg.svd(A.T @ B)
    R = U @ Vt
    sc = S.sum() / nz
    return (Z - mz) @ R * sc + my

def circ_corr(a, b):
    a0 = np.angle(np.exp(1j * a).mean()); b0 = np.angle(np.exp(1j * b).mean())
    sa, sb = np.sin(a - a0), np.sin(b - b0)
    den = np.sqrt((sa ** 2).sum() * (sb ** 2).sum())
    return float(abs((sa * sb).sum() / den)) if den > 0 else 0.0

def analyze(Rep, Xlab, hue, rng, k=KNN, anchors=None):
    return analyze_D(W.eucdist(Rep), Xlab, hue, rng, k, anchors)

def analyze_D(DT, Xlab, hue, rng, k=KNN, anchors=None):
    n = len(Xlab)
    DP = W.eucdist(Xlab)
    iu = np.triu_indices(n, 1)
    dt, dp = DT[iu], DP[iu]
    G, disc = geodesic(DT, k)
    g = G[iu]
    q1, q2 = np.quantile(dp, [1 / 3, 2 / 3])
    out = dict(disc=disc)
    sp = lambda x, y: float(spearmanr(x, y).statistic) if np.ptp(x) > 1e-12 else 0.0
    out["A_all_direct"], out["A_all_geo"] = sp(dt, dp), sp(g, dp)
    for name, m in (("near", dp <= q1), ("mid", (dp > q1) & (dp <= q2)), ("far", dp > q2)):
        out[f"A_{name}_direct"], out[f"A_{name}_geo"] = sp(dt[m], dp[m]), sp(g[m], dp[m])
    # B: hue circle on chromatic chips. Mean graph distance between hue columns (same lightness row),
    # then compare with circular vs linear column distance; closure = wrap(40,1) / opposite (h, h+20).
    V = np.array([h[0] for h in hue]); Hc = np.array([h[1] for h in hue])
    ch = Hc > 0
    pos = {(V[i], Hc[i]): i for i in range(n) if ch[i]}
    rowsV = sorted(set(V[ch]))
    Dh = np.full((40, 40), np.nan)
    for a_ in range(40):
        for b_ in range(a_ + 1, 40):
            v_ = [G[pos[(v, a_ + 1)], pos[(v, b_ + 1)]] for v in rowsV if (v, a_ + 1) in pos and (v, b_ + 1) in pos]
            if v_:
                Dh[a_, b_] = Dh[b_, a_] = np.mean(v_)
    ia, ib = np.triu_indices(40, 1)
    dh = Dh[ia, ib]; ok = np.isfinite(dh)
    lin = (ib - ia).astype(float); circ = np.minimum(lin, 40 - lin)
    out["B_circ_rho"] = sp(dh[ok], circ[ok]); out["B_lin_rho"] = sp(dh[ok], lin[ok])
    out["B_circle_score"] = out["B_circ_rho"] - out["B_lin_rho"]
    wrap = Dh[39, 0]
    opp = np.nanmedian([Dh[h, (h + 20) % 40] for h in range(40)])
    out["B_closure"] = float(wrap / opp) if opp > 0 else float("nan")
    # C: anchors. Text shape (3D classical MDS) placed into CIELAB by a similarity transform
    # (rotation/reflection, one scale, translation) fitted on k anchors; geodesic (main) and direct text distance.
    errs, base, errs_d = {}, {}, {}
    Zg, Zd = cmds(G, 3), cmds(DT, 3)
    for kk in KS:
        e, b, ed = [], [], []
        draws = anchors[kk] if anchors is not None else [rng.choice(n, kk, replace=False) for _ in range(NDRAW_ANCH)]
        for a in draws:
            rest = np.setdiff1d(np.arange(n), a)
            e.append(np.median(np.linalg.norm(simfit(Zg, Xlab, a)[rest] - Xlab[rest], axis=1)))
            ed.append(np.median(np.linalg.norm(simfit(Zd, Xlab, a)[rest] - Xlab[rest], axis=1)))
            b.append(np.median(np.linalg.norm(Xlab[a].mean(0) - Xlab[rest], axis=1)))
        errs[kk], base[kk], errs_d[kk] = float(np.median(e)), float(np.median(b)), float(np.median(ed))
    out["C_err_direct"] = errs_d
    out["C_err"], out["C_base"] = errs, base
    return out

def rep_from(Y, T):
    n = Y.shape[1]
    C = np.zeros((n, T))
    s, c = np.nonzero(Y >= 0)
    np.add.at(C, (c, Y[s, c]), 1)
    return C / np.maximum(C.sum(1, keepdims=True), 1)

def syn_misdirect(Y, T, rng):
    C = np.zeros((Y.shape[1], T)); s_, c_ = np.nonzero(Y >= 0); np.add.at(C, (c_, Y[s_, c_]), 1)
    modal = C.argmax(1); freq = C.sum(0); Y = Y.copy()
    ss, cc = np.nonzero(Y != modal[None, :])
    for k in range(len(ss)):
        p = freq.copy(); p[modal[cc[k]]] = 0
        if p.sum() > 0:
            Y[ss[k], cc[k]] = rng.choice(T, p=p / p.sum())
    return Y

def mean_dict(ds):
    out = {}
    for k in ds[0]:
        if isinstance(ds[0][k], dict):
            out[k] = {kk: float(np.mean([d[k][kk] for d in ds])) for kk in ds[0][k]}
        else:
            out[k] = float(np.nanmean([d[k] for d in ds]))
    return out

def run_language(args):
    lid, rows, X, hue_all, name, full = args
    rng = np.random.default_rng(FR['seed_base_text'] + lid)
    L = W.Lang(rows, X)
    valid = np.zeros(330, bool)
    for _, c, t in rows:
        if t not in ("*", ""):
            valid[c - 1] = True
    hue = [hue_all[i] for i in np.nonzero(valid)[0]]
    assert len(hue) == L.n
    n = L.n
    anchors = {kk: [rng.choice(n, kk, replace=False) for _ in range(NDRAW_ANCH)] for kk in KS}  # same anchors for all corpora
    Y = L.Y
    s, c = L.deviations(Y)
    res = dict(lang=lid, name=name, n=n, K=L.K)
    res["R"] = analyze(L.rep(Y), L.X, hue, rng, anchors=anchors)
    res["M"] = analyze(L.rep(L.restore(Y, s, c)), L.X, hue, rng, anchors=anchors)
    res["N"] = mean_dict([analyze(L.rep(L.misdirect(Y, rng)), L.X, hue, rng, anchors=anchors) for _ in range(NDRAW)])
    res["rand"] = mean_dict([analyze(rng.normal(size=(n, 10)), L.X, hue, rng, anchors=anchors) for _ in range(NDRAW)])
    if full:
        res["true"] = analyze(L.X, L.X, hue, rng, anchors=anchors)
        for kk in KNN_SENS:
            res[f"R_k{kk}"] = analyze(L.rep(Y), L.X, hue, rng, k=kk, anchors=anchors)
        syn = {}
        for sg in W.SYN_SIGMA:
            Ys = W.synthetic(L, sg, rng)
            syn[str(sg)] = analyze(rep_from(Ys, L.K), L.X, hue, rng, anchors=anchors)
            syn[str(sg) + "_N"] = analyze(rep_from(syn_misdirect(Ys, L.K, rng), L.K), L.X, hue, rng, anchors=anchors)
        res["syn"] = syn
    return res

def adjacent_dE(X, hue_all):
    pos = {(v, h): i for i, (v, h) in enumerate(hue_all) if h > 0}
    d = []
    for (v, h), i in pos.items():
        j = pos.get((v, h % 40 + 1))
        if j is not None:
            d.append(np.linalg.norm(X[i] - X[j]))
    return float(np.median(d))

def main():
    out_dir, mode = sys.argv[1], sys.argv[2]           # mode: kat (5 languages, full) | main (92)
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.strftime("%Y-%m-%d %H:%M:%S")
    X, data, names = W.load_lab(), W.load_terms(), W.load_names()
    hue_all = load_hue()
    langs = FR["languages"]
    langs = [int(l) for l in langs]
    if mode == "kat":
        langs = langs[:5]
    jobs = [(l, data[l], X, hue_all, names.get(l, ""), True) for l in langs]
    with Pool(min(8, os.cpu_count())) as p:
        res = p.map(run_language, jobs)
    meta = dict(start=t0, end=time.strftime("%Y-%m-%d %H:%M:%S"), mode=mode, n_lang=len(res),
                adjacent_dE_median=adjacent_dE(X, hue_all), knn=KNN, ks=KS)
    json.dump(dict(meta=meta, res=res), open(os.path.join(out_dir, f"e35_{mode}.json"), "w"), indent=1, default=float)
    print(json.dumps(meta))

if __name__ == "__main__":
    main()
