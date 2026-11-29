#!/usr/bin/env python3
"""E35b applied to the trained-learner distance matrices (E35/results/kaggle/langXXX.npz).
Reuses this folder's independent metrics(); the only change is that the text distance D_T is the
learner's seed-averaged distance matrix instead of pdist(representation). rand and true as in analysis.py."""
import json, os, sys, numpy as np
from multiprocessing import Pool
import analysis as A
_pd = A.pdist
class Dist:
    def __init__(self, D): self.D = D
A.pdist = lambda X: X.D if isinstance(X, Dist) else _pd(X)
NPZ = sys.argv[1]
def one(args):
    lang, answers, chipinfo = args
    rng = np.random.default_rng([A.SEED, lang, 2])
    chips = sorted({c for (_, c) in answers})
    n = len(chips)
    d = np.load(os.path.join(NPZ, f"lang{lang:03d}.npz"))
    assert d["R"].shape == (n, n), (lang, d["R"].shape, n)
    LAB = np.array([chipinfo[c]["lab"] for c in chips])
    Hs = np.array([chipinfo[c]["H"] for c in chips]); Vs = np.array([chipinfo[c]["V"] for c in chips])
    pos = {(Vs[i], Hs[i]): i for i in range(n) if Hs[i] >= 1}
    DP = _pd(LAB); iu = np.triu_indices(n, 1); dp = DP[iu]
    near = dp <= np.quantile(dp, 1 / 3)
    anchors = {k: [rng.choice(n, size=k, replace=False) for _ in range(A.NANCH)] for k in A.KS}
    base = {k: float(np.median(A.baseline_err(LAB, anchors[k]))) for k in A.KS}
    ctx = dict(LAB=LAB, DP=DP, iu=iu, near=near, H=Hs, V=Vs, pos=pos, anchors=anchors, base=base)
    res = {"lang": lang, "n_chips": n}
    for k in ("R", "N", "M", "untrained"):
        res[k] = A.metrics(Dist(np.asarray(d[k], float)), ctx)
    res["rand"] = A.avg([A.metrics(rng.standard_normal((n, 10)), ctx) for _ in range(A.NDRAW)])
    res["true"] = A.metrics(LAB, ctx)
    return res
if __name__ == "__main__":
    langs = A.FROZEN["languages"]; chipinfo = A.load_chips(); ans = A.load_terms(langs)
    with Pool(8) as p:
        res = p.map(one, [(l, ans[l], chipinfo) for l in langs])
    json.dump({"res": res}, open(sys.argv[2], "w"), indent=1)
    print("done", len(res))
