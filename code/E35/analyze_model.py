#!/usr/bin/env python3
"""E35: run the E34/E35 analyses on seed-averaged trained-learner distance matrices (lm/results/<job>/langXXX.npz).
Corpora R, N, M, untrained from the learner; rand and true computed here exactly as in e35.py (same seeds)."""
import os, sys, json, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import e35 as E
W = E.W
def one(args):
    lid, rows, X, hue_all, npz = args
    rng = np.random.default_rng(E.FR["seed_base_text"] + 500000 + lid)
    L = W.Lang(rows, X)
    valid = np.zeros(330, bool)
    for _, c, t in rows:
        if t not in ("*", ""): valid[c - 1] = True
    hue = [hue_all[i] for i in np.nonzero(valid)[0]]
    n = L.n
    anchors = {kk: [rng.choice(n, kk, replace=False) for _ in range(E.NDRAW_ANCH)] for kk in E.KS}
    d = np.load(npz)
    res = dict(lang=lid, n=n)
    for k in ("R", "N", "M", "untrained"):
        res[k] = E.analyze_D(d[k], L.X, hue, rng, anchors=anchors)
    res["rand"] = E.mean_dict([E.analyze(rng.normal(size=(n, 10)), L.X, hue, rng, anchors=anchors) for _ in range(E.NDRAW)])
    res["true"] = E.analyze(L.X, L.X, hue, rng, anchors=anchors)
    return res
if __name__ == "__main__":
    d_in, out = sys.argv[1], sys.argv[2]
    X, data = W.load_lab(), W.load_terms(); hue_all = E.load_hue()
    jobs = [(l, data[l], X, hue_all, os.path.join(d_in, f"lang{l:03d}.npz")) for l in E.FR["languages"] if os.path.exists(os.path.join(d_in, f"lang{l:03d}.npz"))]
    with Pool(8) as p:
        res = p.map(one, jobs)
    json.dump(dict(res=res, n_lang=len(res)), open(out, "w"), indent=1, default=float)
    print(len(res), "languages")
