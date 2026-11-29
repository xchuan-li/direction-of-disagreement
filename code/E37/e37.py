#!/usr/bin/env python3
"""E37 (confirmation of E36; spec B18c3 · E37, frozen in E37/frozen.json).
Same comparison as E36 (kNN graph with distance edges vs unit edges, 3D MDS, similarity transform on anchors)
with new anchor draws (seed 37000 + lang for text and true; 37000 + 500000 + lang for learner and true)."""
import os, sys, json, time
import numpy as np
from multiprocessing import Pool
from scipy.stats import wilcoxon
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "E36"))
import e36 as A          # hop_geodesic, anchor_err; imports E35 (unchanged)
E, W = A.E, A.W
FR = json.load(open(os.path.join(HERE, "frozen.json")))
KS = tuple(FR["ks"]); K = FR["knn"]

def recon(D, X, anc):
    Gw, _ = E.geodesic(D, K); Gh, _ = A.hop_geodesic(D, K)
    Zw, Zh = E.cmds(Gw, 3), E.cmds(Gh, 3)
    return {"weighted": {str(k): A.anchor_err(Zw, X, anc[k]) for k in KS},
            "hops": {str(k): A.anchor_err(Zh, X, anc[k]) for k in KS}}

def base(X, anc):
    n = len(X); out = {}
    for k in KS:
        b = [np.median(np.linalg.norm(X[a].mean(0) - X[np.setdiff1d(np.arange(n), a)], axis=1)) for a in anc[k]]
        out[str(k)] = float(np.median(b))
    return out

def one(args):
    lid, rows, X = args
    L = W.Lang(rows, X); n = L.n
    r1 = np.random.default_rng(FR["seed_base"] + lid)
    a1 = {k: [r1.choice(n, k, replace=False) for _ in range(FR["anchor_draws"])] for k in KS}
    r2 = np.random.default_rng(FR["seed_base"] + FR["lm_seed_offset"] + lid)
    a2 = {k: [r2.choice(n, k, replace=False) for _ in range(FR["anchor_draws"])] for k in KS}
    d = np.load(os.path.join(HERE, "..", "E35", "results", "kaggle", f"lang{lid:03d}.npz"))
    assert d["R"].shape == (n, n)
    Dt = W.eucdist(L.X)
    return dict(lang=lid, text=recon(W.eucdist(L.rep(L.Y)), L.X, a1), true_text=recon(Dt, L.X, a1), base_text=base(L.X, a1),
                lm=recon(d["R"], L.X, a2), true_lm=recon(Dt, L.X, a2), base_lm=base(L.X, a2))

def judge(res):
    med = lambda v: float(np.median(v)); frac = lambda b: float(np.mean(b))
    g = lambda src, m, k: np.array([r[src][m][k] for r in res])
    tw, th = g("true_lm", "weighted", "20"), g("true_lm", "hops", "20")
    true_gap = med(th - tw)
    q1 = dict(true_weighted=med(tw), true_hops=med(th), frac_hops_worse=frac(th > tw))
    q1["pass"] = q1["true_weighted"] < 10 and q1["true_hops"] < 15 and q1["frac_hops_worse"] >= .90
    lh20 = g("lm", "hops", "20"); b20 = np.array([r["base_lm"]["20"] for r in res])
    q2 = dict(frac_below_base=frac(lh20 < b20)); q2["pass"] = q2["frac_below_base"] >= .90
    d20 = g("lm", "hops", "20") - g("lm", "weighted", "20"); d40 = g("lm", "hops", "40") - g("lm", "weighted", "40")
    q3 = dict(med20=med(d20), med40=med(d40), true_gap=true_gap, ratio=med(d20) / true_gap,
              frac_weighted_better20=frac(d20 > 0), wilcoxon_p20=float(wilcoxon(d20).pvalue))
    q3["pass"] = q3["med20"] <= 1.0 and q3["med40"] <= 1.0 and q3["ratio"] < .25
    dt = g("text", "hops", "20") - g("text", "weighted", "20")
    tg_text = med(g("true_text", "hops", "20") - g("true_text", "weighted", "20"))
    q4 = dict(med20=med(dt), true_gap=tg_text, ratio=med(dt) / tg_text); q4["pass"] = q4["med20"] <= 1.5 and q4["ratio"] < .5
    q5 = dict(frac=frac(lh20 > th)); q5["pass"] = q5["frac"] >= .95
    return dict(Q1=q1, Q2=q2, Q3=q3, Q4=q4, Q5=q5, K7=q1["pass"] and q2["pass"] and q3["pass"] and q5["pass"],
                K7_text=q1["pass"] and q4["pass"])

if __name__ == "__main__":
    mode, out = sys.argv[1], sys.argv[2]
    t0 = time.strftime("%Y-%m-%d %H:%M:%S")
    X, data = W.load_lab(), W.load_terms()
    langs = FR["languages"][:5] if mode == "kat" else FR["languages"]
    with Pool(8) as p:
        res = p.map(one, [(l, data[l], X) for l in langs])
    j = judge(res) if mode == "main" else None
    json.dump(dict(mode=mode, start=t0, end=time.strftime("%Y-%m-%d %H:%M:%S"), res=res, judgement=j),
              open(out, "w"), indent=1, default=float)
    print(mode, len(res), t0, "->", time.strftime("%Y-%m-%d %H:%M:%S"))
    if j: print(json.dumps(j, indent=1, default=float))
