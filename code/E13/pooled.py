#!/usr/bin/env python3
"""E13 (descriptive; added after the B18d6 freeze, XC 2026-10-16 14:14:31): cross-language pooled references.

P      mean over the 92 E11 languages of the text-ideal (R) distance matrices (Beekhuizen & Stevenson-style pooling)
P_loo  the same without the language being scored
PM     mean over languages of the majority-partition (M) distance matrices: between-language variation only
PM_loo the same without the language being scored
Each is scored on every language's own between-category pairs (RSA with CIELAB distance, block p as in E10),
next to that language's own R. Text ideal only; no criteria.
"""
import json, os, sys
import numpy as np
from multiprocessing import Pool
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
E11 = os.path.join(HERE, "..", "E11")
sys.path.insert(0, E11)
import wcs_common as W

FZ = json.load(open(os.path.join(E11, "frozen.json")))

def valid_chips(rows):
    return np.array(sorted({c - 1 for _, c, t in rows if t not in ("*", "")}))

def score(args):
    lid, Xl, cat, mats = args
    g = W.Geo(Xl, cat)
    rng = np.random.default_rng(7000 + lid)
    out = dict(lang=lid)
    for k, D in mats.items():
        if k in ("P", "PM", "R"):
            out[k], out[k + "_p"] = g.pval(D, rng)
        else:
            out[k] = g.rsa(D)
    return out

def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    X, data = W.load_lab(), W.load_terms()
    langs = FZ["languages"]
    sumR, sumM, cnt = np.zeros((330, 330)), np.zeros((330, 330)), np.zeros((330, 330))
    keep = {}
    for lid in langs:
        L = W.Lang(data[lid], X)
        idx = valid_chips(data[lid])
        assert len(idx) == L.n
        s, c, _ = L.types(L.Y)
        Dr, Dm = W.eucdist(L.rep(L.Y)), W.eucdist(L.rep(L.restore(L.Y, s, c)))
        sub = np.ix_(idx, idx)
        sumR[sub] += Dr; sumM[sub] += Dm; cnt[sub] += 1
        keep[lid] = (L.X, L.cat, idx, Dr, Dm)
    jobs = []
    for lid, (Xl, cat, idx, Dr, Dm) in keep.items():
        sub = np.ix_(idx, idx)
        n = cnt[sub]
        mats = dict(R=Dr, P=sumR[sub] / n, PM=sumM[sub] / n,
                    P_loo=(sumR[sub] - Dr) / (n - 1), PM_loo=(sumM[sub] - Dm) / (n - 1))
        jobs.append((lid, Xl, cat, mats))
    with Pool(8) as pool:
        res = pool.map(score, jobs)
    a = lambda k: np.array([r[k] for r in res])
    def cmp(x, y):
        d = a(x) - a(y)
        nz = d[np.abs(d) > 1e-12]
        return dict(median_diff=float(np.median(d)), pos=int(np.sum(d > 0)),
                    wilcoxon_two_sided_p=float(wilcoxon(nz).pvalue) if len(nz) else 1.0)
    s = dict(n=len(res), note="descriptive only; no criteria (B18d6 §5, added after freeze)")
    for k in ("R", "P", "P_loo", "PM", "PM_loo"):
        s[k + "_median"] = float(np.median(a(k)))
    for k in ("R", "P", "PM"):
        s[k + "_sig"] = int(np.sum(a(k + "_p") < .05))
    s["R_vs_PM"] = cmp("R", "PM")
    s["P_loo_vs_PM_loo"] = cmp("P_loo", "PM_loo")
    s["P_vs_R"] = cmp("P", "R")
    s["P_vs_P_loo"] = cmp("P", "P_loo")
    json.dump(res, open(os.path.join(out_dir, "per_lang.json"), "w"), indent=1)
    json.dump(s, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    print(json.dumps(s, indent=1))

if __name__ == "__main__":
    main(sys.argv[1])
