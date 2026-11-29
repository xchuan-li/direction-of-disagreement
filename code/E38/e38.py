#!/usr/bin/env python3
"""E38 (calibration of E37; exploratory, 2026-11-27): is the adjacency-only test still sensitive when the
representation is as poor as the learner's? Actual CIELAB coordinates plus isotropic Gaussian noise (sd s per
axis); for each noise level, reconstruction error with distances (weighted 8-NN graph) and with adjacency only
(unit edges), 20 anchors x 50 draws, exactly as in E37. Compare hops - weighted at the noise level whose weighted
error matches the learner's (~30 dE)."""
import os, sys, json, time
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "E37"))
import e37 as B
W = B.W
SDS = [0, 5, 10, 15, 20, 25, 30, 40]

def one(args):
    lid, rows, X = args
    L = W.Lang(rows, X); n = L.n
    ra = np.random.default_rng(38000 + lid)
    anc = {20: [ra.choice(n, 20, replace=False) for _ in range(50)]}
    out = {}
    for s in SDS:
        rn = np.random.default_rng([38000, lid, s])
        Xn = L.X + rn.normal(0, s, L.X.shape)
        D = W.eucdist(Xn)
        Gw, _ = B.E.geodesic(D, B.K); Gh, _ = B.A.hop_geodesic(D, B.K)
        Zw, Zh = B.E.cmds(Gw, 3), B.E.cmds(Gh, 3)
        out[str(s)] = dict(weighted=B.A.anchor_err(Zw, L.X, anc[20]), hops=B.A.anchor_err(Zh, L.X, anc[20]))
    return dict(lang=lid, res=out)

if __name__ == "__main__":
    mode, outp = sys.argv[1], sys.argv[2]
    t0 = time.strftime("%Y-%m-%d %H:%M:%S")
    X, data = W.load_lab(), W.load_terms()
    langs = B.FR["languages"][:5] if mode == "kat" else B.FR["languages"]
    with Pool(8) as p:
        res = p.map(one, [(l, data[l], X) for l in langs])
    summ = {}
    for s in SDS:
        w = np.array([r["res"][str(s)]["weighted"] for r in res]); h = np.array([r["res"][str(s)]["hops"] for r in res])
        summ[str(s)] = dict(weighted=float(np.median(w)), hops=float(np.median(h)), diff=float(np.median(h - w)),
                            frac_hops_worse=float(np.mean(h > w)))
    json.dump(dict(mode=mode, start=t0, end=time.strftime("%Y-%m-%d %H:%M:%S"), summary=summ, res=res),
              open(outp, "w"), indent=1, default=float)
    print(mode, t0, "->", time.strftime("%Y-%m-%d %H:%M:%S"))
    print(json.dumps(summ, indent=1))
