#!/usr/bin/env python3
"""E36 A (exploration; spec B18c3 · E36 §2, 2026-11-25): adjacency-only baseline for the anchor reconstruction.

For each distance matrix D the E35 reconstruction builds a k=8 nearest-neighbour graph with edge length = D,
takes graph geodesics, 3D classical MDS, and places the shape into CIELAB with a similarity transform fitted on
k anchors (median dE of non-anchor chips, median over 50 anchor draws). Here the same graph is also used with
every edge length set to 1 (hop counts): only "who is next to whom" survives.

Sources (unchanged E35 files are imported, nothing in E35 is modified):
  text ideal R : rep of real naming, anchors drawn exactly as e35.run_language (seed_base_text + lid)
  learner R    : seed-averaged distance matrix from E35 Kaggle run, anchors as analyze_model.one (seed + 500000)
  true         : CIELAB coordinates (adjacency-only = true kNN graph with unit edges)
Known-answer check (mode kat): weighted errors must equal E35's stored C_err for text R, learner R and true.
"""
import os, sys, json, time
import numpy as np
from multiprocessing import Pool
from scipy.sparse.csgraph import shortest_path

HERE = os.path.dirname(os.path.abspath(__file__))
E35 = os.path.join(HERE, "..", "E35")
sys.path.insert(0, E35)
import e35 as E          # also puts ../E11 on the path for wcs_common
W = E.W
KS_USE = (20, 40)
LM_DIR = os.path.join(E35, "results", "kaggle")


def hop_geodesic(D, k):
    """Same kNN graph as E.geodesic, but every edge has length 1."""
    n = len(D)
    G = np.zeros((n, n))
    Dk = D + np.eye(n) * 1e18
    nb = np.argsort(Dk, 1)[:, :k]
    rows = np.repeat(np.arange(n), k)
    G[rows, nb.ravel()] = 1.0
    G = np.maximum(G, G.T)
    S = shortest_path(G, method="D", directed=False, unweighted=True)
    fin = np.isfinite(S)
    disc = float(1 - fin[np.triu_indices(n, 1)].mean())
    if not fin.all():
        S[~fin] = S[fin].max() * 1.5
    return S, disc


def anchor_err(Z, X, draws):
    n = len(X)
    e = []
    for a in draws:
        rest = np.setdiff1d(np.arange(n), a)
        e.append(np.median(np.linalg.norm(E.simfit(Z, X, a)[rest] - X[rest], axis=1)))
    return float(np.median(e))


def both(D, X, anchors, k=E.KNN):
    Gw, dw = E.geodesic(D, k)
    Gh, dh = hop_geodesic(D, k)
    Zw, Zh = E.cmds(Gw, 3), E.cmds(Gh, 3)
    return dict(weighted={kk: anchor_err(Zw, X, anchors[kk]) for kk in KS_USE},
                hops={kk: anchor_err(Zh, X, anchors[kk]) for kk in KS_USE},
                disc_weighted=dw, disc_hops=dh)


def lang_setup(lid, rows, X):
    L = W.Lang(rows, X)
    return L, L.n


def one(args):
    lid, rows, X = args
    out = dict(lang=lid)
    # text ideal: same rng stream as e35.run_language (anchors are its first draws)
    L = W.Lang(rows, X); n = L.n
    rng = np.random.default_rng(E.FR["seed_base_text"] + lid)
    anc_t = {kk: [rng.choice(n, kk, replace=False) for _ in range(E.NDRAW_ANCH)] for kk in E.KS}
    out["text_R"] = both(W.eucdist(L.rep(L.Y)), L.X, anc_t)
    out["true_text_anchors"] = both(W.eucdist(L.X), L.X, anc_t)
    # learner: same rng stream as analyze_model.one
    npz = os.path.join(LM_DIR, f"lang{lid:03d}.npz")
    if os.path.exists(npz):
        rng2 = np.random.default_rng(E.FR["seed_base_text"] + 500000 + lid)
        anc_m = {kk: [rng2.choice(n, kk, replace=False) for _ in range(E.NDRAW_ANCH)] for kk in E.KS}
        d = np.load(npz)
        out["lm_R"] = both(d["R"], L.X, anc_m)
        out["true_lm_anchors"] = both(W.eucdist(L.X), L.X, anc_m)
    return out


if __name__ == "__main__":
    mode, out_path = sys.argv[1], sys.argv[2]            # mode: kat (first 5 languages) | main (all 92)
    t0 = time.strftime("%Y-%m-%d %H:%M:%S")
    X, data = W.load_lab(), W.load_terms()
    langs = E.FR["languages"][:5] if mode == "kat" else E.FR["languages"]
    with Pool(8) as p:
        res = p.map(one, [(l, data[l], X) for l in langs])
    json.dump(dict(mode=mode, start=t0, end=time.strftime("%Y-%m-%d %H:%M:%S"), knn=E.KNN, res=res),
              open(out_path, "w"), indent=1, default=float)
    print(mode, len(res), "languages", t0, "->", time.strftime("%Y-%m-%d %H:%M:%S"))
