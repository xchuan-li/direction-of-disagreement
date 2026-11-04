#!/usr/bin/env python3
"""E17: numerical check of the B18c proposition (rates near sigma -> 0).

Setting (as B18 toy): objects uniform on [0,1]; K equal categories, w = 1/K; each speaker's K-1 boundaries are
the nominal cut points plus N(0, (sigma w)^2); an utterance uses a random speaker.
Claims checked:
  e(sigma)  = P(utterance names a non-nominal category)        = 2 (K-1) w sigma / sqrt(2 pi) + o(sigma)
  C(sigma)  = MSE(sigma)/MSE(0) - 1 (posterior-mean decoding)  = 12 (K-1) sigma^2 / K + o(sigma^2)
  F(sigma)  = P(|decoded - x| > w/2)                            = e(sigma) + o(sigma)
  L_n       = expected fraction of the K-1 adjacencies revealed (some object named both j and j+1) in a corpus
              of n utterances over m objects; slope at 0 is positive (first order)
"""
import json, os, sys
import numpy as np
from scipy.stats import norm

GRID = 200_001          # fine grid over x for the deterministic integrals

def p_terms(x, K, sigma):
    """Population-average p(term | x): boundaries independently perturbed (many-speaker limit)."""
    w = 1.0 / K
    b = np.arange(1, K) * w
    s = max(sigma * w, 1e-12)
    up = norm.cdf((x[:, None] - b[None, :]) / s)            # P(boundary j below x)
    # P(term = k) = P(#boundaries below x = k) ~ product-free approximation is not exact when two boundaries
    # are close; boundaries are independent, so compute the distribution of the count exactly by convolution.
    P = np.zeros((len(x), K)); P[:, 0] = 1.0
    for j in range(K - 1):
        q = up[:, j:j + 1]
        P = P * (1 - q) + np.concatenate([np.zeros((len(x), 1)), P[:, :-1]], 1) * q
    return P

def rates(K, sigma):
    x = (np.arange(GRID) + 0.5) / GRID
    w = 1.0 / K
    nominal = np.minimum((x * K).astype(int), K - 1)
    P = p_terms(x, K, sigma)
    e = 1.0 - P[np.arange(len(x)), nominal].mean()
    dec = (P * x[:, None]).sum(0) / P.sum(0)                 # posterior mean per term (uniform prior)
    err2 = (P * (x[:, None] - dec[None, :]) ** 2).sum(1).mean()
    fail = (P * (np.abs(x[:, None] - dec[None, :]) > w / 2)).sum(1).mean()
    mse0 = w ** 2 / 12
    return e, err2 / mse0 - 1, fail

def learn_pred(K, sigma, n=20000, m=100):
    """Small-sigma prediction: each of the K-1 boundaries is revealed by some object within O(sigma w) of it;
    E[fraction revealed] ~ 1 - exp(-2 m sigma w c(n/m)), c(r) = int_0^inf [1 - (1 - Phi(-u))^r] du."""
    u = np.linspace(0, 12, 120001)
    c = np.trapezoid(1 - (1 - norm.cdf(-u)) ** (n / m), u)
    return float(1 - np.exp(-2 * m * sigma * (1.0 / K) * c)), float(c)

def learn(K, sigma, n=20000, m=100, reps=200, seed=0):
    rng = np.random.default_rng(seed)
    w = 1.0 / K
    got = []
    for _ in range(reps):
        X = rng.uniform(0, 1, m)                              # object positions drawn uniformly (no grid artefacts)
        o = rng.integers(m, size=n)
        b = np.arange(1, K) * w + rng.normal(0, sigma * w, (n, K - 1))
        t = (X[o][:, None] >= np.sort(b, 1)).sum(1)
        named = np.zeros((m, K), bool); named[o, t] = True
        rev = [(named[:, j] & named[:, j + 1]).any() for j in range(K - 1)]
        got.append(np.mean(rev))
    return float(np.mean(got))

def main(out):
    os.makedirs(out, exist_ok=True)
    res = {}
    sig = [0.005, 0.01, 0.02, 0.04, 0.08, 0.16]
    for K in (5, 8):
        rows = []
        for s in sig:
            e, C, F = rates(K, s)
            rows.append(dict(sigma=s, e=e, e_pred=2 * (K - 1) * s / (K * np.sqrt(2 * np.pi)),
                             C=C, C_pred=12 * (K - 1) * s ** 2 / K, F=F))
        lg = lambda a, b: float(np.polyfit(np.log(sig[:3]), np.log([r[a] for r in rows[:3]]), 1)[0])
        res[f"K{K}"] = dict(rows=rows, slope_e=lg("e", None), slope_C=lg("C", None), slope_F=lg("F", None),
                            ratio_e=[r["e"] / r["e_pred"] for r in rows], ratio_C=[r["C"] / r["C_pred"] for r in rows])
        Ls = [0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
        res[f"K{K}"]["learn_n20000_m100"] = [dict(sigma=s, L=learn(K, s), L_pred=learn_pred(K, s)[0]) for s in Ls]
        print(K, "slopes e %.3f C %.3f F %.3f" % (res[f"K{K}"]["slope_e"], res[f"K{K}"]["slope_C"], res[f"K{K}"]["slope_F"]), flush=True)
        print("  ratio e", [round(v, 3) for v in res[f"K{K}"]["ratio_e"]], " ratio C", [round(v, 3) for v in res[f"K{K}"]["ratio_C"]], flush=True)
        print("  L sim/pred", [(d["sigma"], round(d["L"], 3), round(d["L_pred"], 3)) for d in res[f"K{K}"]["learn_n20000_m100"]], flush=True)
    json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=1)

if __name__ == "__main__":
    main(sys.argv[1])
