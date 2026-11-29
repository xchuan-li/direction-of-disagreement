#!/usr/bin/env python3
"""Independent implementation of E35b from SPEC.md."""
import json, os, sys
from collections import defaultdict, Counter
from multiprocessing import Pool
import numpy as np
from scipy.stats import spearmanr
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
FROZEN = json.load(open(os.path.join(DATA, "frozen.json")))
KS = FROZEN["ks"]; KNN = FROZEN["knn"]; NDRAW = FROZEN["n_draws"]; NANCH = FROZEN["anchor_draws"]
SEED = 777123  # own seed (not 34000 / 35000)


def load_chips():
    chips = {}
    with open(os.path.join(DATA, "cnum-vhcm-lab-new.txt")) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            p = line.rstrip("\n").split("\t")
            chips[int(p[0])] = dict(V=p[1], H=int(p[2]), lab=np.array([float(p[6]), float(p[7]), float(p[8])]))
    return chips


def load_terms(langs):
    langs = set(langs)
    ans = defaultdict(dict)  # lang -> {(speaker, chip): term}; later lines overwrite (keep last)
    with open(os.path.join(DATA, "term.txt")) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 3:
                continue
            l = int(p[0])
            if l not in langs:
                continue
            t = p[3].strip() if len(p) > 3 else ""
            key = (p[1], int(p[2]))
            if t == "" or t == "*":
                continue  # drop no-answer (does not erase an earlier valid answer)
            ans[l][key] = t
    return ans


def spear(x, y):
    if np.all(x == x[0]) or np.all(y == y[0]):
        return 0.0
    r = spearmanr(x, y).correlation
    return 0.0 if not np.isfinite(r) else float(r)


def pdist(X):
    sq = np.sum(X * X, 1)
    D2 = sq[:, None] + sq[None, :] - 2 * X @ X.T
    np.maximum(D2, 0, out=D2)
    D = np.sqrt(D2)
    np.fill_diagonal(D, 0.0)
    return D


def graph_dist(D, k):
    n = D.shape[0]
    Dm = D.copy(); np.fill_diagonal(Dm, np.inf)
    nb = np.argsort(Dm, axis=1, kind="stable")[:, :k]  # ties broken by chip order
    rows = np.repeat(np.arange(n), k); cols = nb.ravel()
    W = np.zeros((n, n))
    W[rows, cols] = D[rows, cols] + 1e-9
    W = np.maximum(W, W.T)  # undirected (D symmetric so weights agree)
    G = shortest_path(csr_matrix(W), method="D", directed=False)
    fin = np.isfinite(G)
    if not fin.all():
        G[~fin] = 1.5 * G[fin].max()
    return G


def cmds(D, dim=3):
    n = D.shape[0]
    J = np.eye(n) - 1.0 / n
    B = -0.5 * J @ (D * D) @ J
    B = (B + B.T) / 2
    w, V = np.linalg.eigh(B)
    idx = np.argsort(w)[::-1][:dim]
    w = np.maximum(w[idx], 0)
    return V[:, idx] * np.sqrt(w)


def procrustes_err(X, Y, anchor_sets):
    """For each anchor set (index arrays), fit similarity X->Y on anchors, median dE on non-anchors."""
    n = X.shape[0]
    errs = []
    for a in anchor_sets:
        mask = np.zeros(n, bool); mask[a] = True
        Xa, Ya = X[a], Y[a]
        mx, my = Xa.mean(0), Ya.mean(0)
        Xc, Yc = Xa - mx, Ya - my
        nx = np.sum(Xc * Xc)
        if nx <= 1e-18:
            Yhat = np.tile(my, (n, 1))  # degenerate anchors: scale 0
        else:
            U, S, Vt = np.linalg.svd(Xc.T @ Yc)
            R = U @ Vt  # reflection allowed
            s = S.sum() / nx
            Yhat = s * (X - mx) @ R + my
        errs.append(np.median(np.linalg.norm(Yhat[~mask] - Y[~mask], axis=1)))
    return np.array(errs)


def baseline_err(Y, anchor_sets):
    n = Y.shape[0]; out = []
    for a in anchor_sets:
        mask = np.zeros(n, bool); mask[a] = True
        out.append(np.median(np.linalg.norm(Y[~mask] - Y[a].mean(0), axis=1)))
    return np.array(out)


def metrics(rep, ctx):
    """rep: n x d representation of chips. Returns metric dict."""
    LAB, DP, iu, near, Hs, Vs, anchors, base = (ctx[k] for k in
        ("LAB", "DP", "iu", "near", "H", "V", "anchors", "base"))
    DT = pdist(rep)
    G = graph_dist(DT, KNN)
    dt, g, dp = DT[iu], G[iu], DP[iu]
    out = {"A_all_direct": spear(dt, dp), "A_all_geo": spear(g, dp),
           "A_near_direct": spear(dt[near], dp[near])}
    # Analysis B
    Dh = np.full((41, 41), np.nan)
    pos = ctx["pos"]  # dict (V,H)->index
    rows = sorted(set(Vs[Hs >= 1]))
    for a in range(1, 41):
        for b in range(1, 41):
            if a == b:
                continue
            vals = [G[pos[(v, a)], pos[(v, b)]] for v in rows if (v, a) in pos and (v, b) in pos]
            if vals:
                Dh[a, b] = np.mean(vals)
    A, Bc = np.triu_indices(41, 1)
    sel = (A >= 1) & np.isfinite(Dh[A, Bc])
    A, Bc = A[sel], Bc[sel]
    dh = Dh[A, Bc]
    lin = np.abs(A - Bc).astype(float); circ = np.minimum(lin, 40 - lin)
    out["B_circle_score"] = spear(dh, circ) - spear(dh, lin)
    opp = [Dh[h, (h + 20 - 1) % 40 + 1] for h in range(1, 41)]
    opp = np.array(opp); opp = opp[np.isfinite(opp)]
    med = np.median(opp) if len(opp) else np.nan
    out["B_closure"] = float(Dh[40, 1] / med) if np.isfinite(Dh[40, 1]) and med > 0 else float("nan")
    # Analysis C
    EG = cmds(G); ED = cmds(DT)
    out["C_err"] = {str(k): float(np.median(procrustes_err(EG, LAB, anchors[k]))) for k in KS}
    out["C_err_direct"] = {str(k): float(np.median(procrustes_err(ED, LAB, anchors[k]))) for k in KS}
    out["C_base"] = {str(k): base[k] for k in KS}
    return out


def avg(dicts):
    out = {}
    for key in dicts[0]:
        if isinstance(dicts[0][key], dict):
            out[key] = {k: float(np.nanmean([d[key][k] for d in dicts])) for k in dicts[0][key]}
        else:
            out[key] = float(np.nanmean([d[key] for d in dicts]))
    return out


def dist_from_answers(chip_terms, terms):
    """chip_terms: list (per chip) of list of term indices -> n x T distribution matrix."""
    n = len(chip_terms); T = len(terms)
    M = np.zeros((n, T))
    for i, lst in enumerate(chip_terms):
        c = np.bincount(lst, minlength=T)
        M[i] = c / c.sum()
    return M


def run_language(args):
    lang, answers, chipinfo = args
    rng = np.random.default_rng([SEED, lang])
    per_chip = defaultdict(list)
    for (spk, chip), t in sorted(answers.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        per_chip[chip].append(t)
    chips = sorted(per_chip)
    terms = sorted({t for c in chips for t in per_chip[c]})
    tix = {t: i for i, t in enumerate(terms)}
    chip_terms = [np.array([tix[t] for t in per_chip[c]]) for c in chips]
    total = np.zeros(len(terms))
    for ct in chip_terms:
        total += np.bincount(ct, minlength=len(terms))
    # majority term: most answers; tie -> higher language total; then alphabetical (lower index)
    maj = []
    for ct in chip_terms:
        cnt = np.bincount(ct, minlength=len(terms))
        cand = np.flatnonzero(cnt == cnt.max())
        best = max(cand, key=lambda j: (total[j], -j))
        maj.append(best)
    maj = np.array(maj)
    n = len(chips)
    LAB = np.array([chipinfo[c]["lab"] for c in chips])
    Hs = np.array([chipinfo[c]["H"] for c in chips])
    Vs = np.array([chipinfo[c]["V"] for c in chips])
    pos = {(Vs[i], Hs[i]): i for i in range(n) if Hs[i] >= 1}
    DP = pdist(LAB)
    iu = np.triu_indices(n, 1)
    dp = DP[iu]
    q1 = np.quantile(dp, 1 / 3)
    near = dp <= q1
    anchors = {k: [rng.choice(n, size=k, replace=False) for _ in range(NANCH)] for k in KS}
    base = {k: float(np.median(baseline_err(LAB, anchors[k]))) for k in KS}
    ctx = dict(LAB=LAB, DP=DP, iu=iu, near=near, H=Hs, V=Vs, pos=pos, anchors=anchors, base=base)

    res = {"lang": lang, "n_chips": n, "n_terms": len(terms)}
    res["R"] = metrics(dist_from_answers(chip_terms, terms), ctx)
    res["M"] = metrics(dist_from_answers([np.full(len(ct), maj[i]) for i, ct in enumerate(chip_terms)], terms), ctx)
    Nd = []
    for _ in range(NDRAW):
        new = []
        for i, ct in enumerate(chip_terms):
            ct = ct.copy()
            dep = ct != maj[i]
            if dep.any():
                p = total.copy(); p[maj[i]] = 0; p /= p.sum()
                ct[dep] = rng.choice(len(terms), size=int(dep.sum()), p=p)
            new.append(ct)
        Nd.append(metrics(dist_from_answers(new, terms), ctx))
    res["N"] = avg(Nd)
    res["rand"] = avg([metrics(rng.standard_normal((n, 10)), ctx) for _ in range(NDRAW)])
    res["true"] = metrics(LAB, ctx)
    res["n_departures"] = int(sum((ct != maj[i]).sum() for i, ct in enumerate(chip_terms)))
    return res


def main():
    langs = FROZEN["languages"]
    chipinfo = load_chips()
    ans = load_terms(langs)
    jobs = [(l, ans[l], chipinfo) for l in langs]
    with Pool(8) as pool:
        res = pool.map(run_language, jobs)
    json.dump({"res": res}, open(os.path.join(HERE, "results.json"), "w"), indent=1)
    print("done", len(res))


if __name__ == "__main__":
    main()
