#!/usr/bin/env python3
"""E36 B (exploration; spec B18c1 · E36 §3, 2026-11-25): where does the learner's residual hue circle under
majority-only naming (corpus M, circle score 0.148) come from?
partition : each chip placed at a random 10-d standard-normal centre of its majority category (+ N(0, 0.01) noise);
            the representation contains only which chips share a majority term, nothing about which categories are adjacent.
shuffled  : the same, with category labels permuted across chips (category sizes kept), so same-category chips are no
            longer contiguous on the hue circle.
Both analysed with the unchanged E35 analysis (circle score, closure); 20 draws per language, averaged."""
import os, sys, json, time
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "E35"))
import e35 as E
W = E.W
NDRAW, SEED = 20, 36200

def rep(cat, rng):
    K = cat.max() + 1
    C = rng.normal(size=(K, 10))
    return C[cat] + rng.normal(scale=0.01, size=(len(cat), 10))

def one(args):
    lid, rows, X, hue_all = args
    L = W.Lang(rows, X)
    valid = np.zeros(330, bool)
    for _, c, t in rows:
        if t not in ("*", ""): valid[c - 1] = True
    hue = [hue_all[i] for i in np.nonzero(valid)[0]]
    rng = np.random.default_rng(SEED + lid)
    out = {}
    for name in ("partition", "shuffled"):
        res = []
        for _ in range(NDRAW):
            cat = L.cat.copy()
            if name == "shuffled": cat = rng.permutation(cat)
            r = E.analyze(rep(cat, rng), L.X, hue, rng, anchors={k: [rng.choice(L.n, k, replace=False)] for k in E.KS})
            res.append((r["B_circle_score"], r["B_closure"], r["disc"]))
        a = np.array(res, float)
        out[name] = dict(circle=float(np.nanmean(a[:, 0])), closure=float(np.nanmean(a[:, 1])), disc=float(np.nanmean(a[:, 2])))
    out["lang"] = lid; out["K"] = int(L.K)
    return out

if __name__ == "__main__":
    mode, outp = sys.argv[1], sys.argv[2]
    t0 = time.strftime("%Y-%m-%d %H:%M:%S")
    X, data = W.load_lab(), W.load_terms(); hue_all = E.load_hue()
    langs = E.FR["languages"][:5] if mode == "kat" else E.FR["languages"]
    with Pool(8) as p:
        res = p.map(one, [(l, data[l], X, hue_all) for l in langs])
    json.dump(dict(mode=mode, start=t0, end=time.strftime("%Y-%m-%d %H:%M:%S"), res=res), open(outp, "w"), indent=1)
    med = lambda k, f: float(np.median([r[k][f] for r in res]))
    print(mode, len(res), t0, "->", time.strftime("%Y-%m-%d %H:%M:%S"))
    for k in ("partition", "shuffled"):
        print(k, "circle %.3f closure %.2f disc %.2f" % (med(k, "circle"), med(k, "closure"), med(k, "disc")))
