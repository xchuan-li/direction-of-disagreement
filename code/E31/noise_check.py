#!/usr/bin/env python3
"""E31 (self-review 2, T1): Proposition 1 with perceptual noise. Numerical check, no learner training.

Setting as E17 (objects uniform on [0,1], K equal categories of width w = 1/K, each utterance from a fresh speaker whose
K-1 boundaries are the nominal cut points plus N(0, (sigma w)^2)), plus perceptual noise: the speaker names the
perceived position x + tau w eta, eta ~ N(0,1), drawn per utterance.
Claims checked:
  A  Near the boundaries, cost C, misdescription rate e and learnability L_n depend on (sigma, tau) only through
     s = sqrt(sigma^2 + tau^2): compare points on circles of equal s (C, e exact by quadrature; L_n by simulation).
  B  For tau > 0 the objective W(sigma) = lambda L_n - C has zero slope at sigma = 0, and its maximiser is
     sigma* = sqrt(max(s*^2 - tau^2, 0)), where s* maximises the tau = 0 objective (Proposition 1's sigma*).
usage: noise_check.py OUT_DIR [--quick]
"""
import json, os, sys, time
import numpy as np
from scipy.stats import norm, binom

GH_X, GH_W = np.polynomial.hermite_e.hermegauss(41)          # probabilists' Gauss-Hermite: E[f(eta)], eta ~ N(0,1)
GH_W = GH_W / GH_W.sum()

def p_terms(x, K, sigma):
    """E17: population-average p(term | x) for boundary spread sigma (many-speaker limit)."""
    w = 1.0 / K
    b = np.arange(1, K) * w
    s = max(sigma * w, 1e-12)
    up = norm.cdf((x[:, None] - b[None, :]) / s)
    P = np.zeros((len(x), K)); P[:, 0] = 1.0
    for j in range(K - 1):
        q = up[:, j:j + 1]
        P = P * (1 - q) + np.concatenate([np.zeros((len(x), 1)), P[:, :-1]], 1) * q
    return P

def p_terms_noise(x, K, sigma, tau):
    if tau == 0:
        return p_terms(x, K, sigma)
    w = 1.0 / K
    return sum(wt * p_terms(x + tau * w * z, K, sigma) for z, wt in zip(GH_X, GH_W))

def rates(K, sigma, tau, grid):
    x = (np.arange(grid) + 0.5) / grid
    w = 1.0 / K
    nominal = np.minimum((x * K).astype(int), K - 1)
    P = p_terms_noise(x, K, sigma, tau)
    e = 1.0 - P[np.arange(len(x)), nominal].mean()
    dec = (P * x[:, None]).sum(0) / P.sum(0)
    err2 = (P * (x[:, None] - dec[None, :]) ** 2).sum(1).mean()
    return float(e), float(err2 / (w ** 2 / 12) - 1)

def learn(K, sigma, tau, n, m, reps, seed):
    rng = np.random.default_rng(seed)
    w = 1.0 / K
    got = []
    for _ in range(reps):
        X = rng.uniform(0, 1, m)
        o = rng.integers(m, size=n)
        xp = X[o] + tau * w * rng.normal(size=n)                  # perceived position, per utterance
        b = np.arange(1, K) * w + rng.normal(0, sigma * w, (n, K - 1))
        t = (xp[:, None] >= np.sort(b, 1)).sum(1)
        named = np.zeros((m, K), bool); named[o, t] = True
        got.append(np.mean([(named[:, j] & named[:, j + 1]).any() for j in range(K - 1)]))
    return float(np.mean(got)), float(np.std(got) / np.sqrt(reps))

def Ec(n, m):
    """E[c(R)], R ~ Bin(n, 1/m), c(r) = int_0^inf [1 - Phi(u)^r - Phi(-u)^r] du, c(0) = 0."""
    u = np.linspace(0, 12, 24001)
    r = np.arange(0, n + 1)
    pr = binom.pmf(r, n, 1.0 / m)
    keep = pr > 1e-14
    cs = np.array([np.trapezoid(1 - norm.cdf(u) ** k - norm.cdf(-u) ** k, u) if k > 0 else 0.0 for k in r[keep]])
    return float((pr[keep] * cs).sum())

def main(out, quick=False):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    n, m, lam = 20000, 100, 1.0
    res = dict(setting=dict(n=n, m=m, lam=lam))
    # ---------- A: equal-s circles ----------
    reps = 40 if quick else 200
    A = []
    for K in (5, 8):
        for s in (0.02, 0.044, 0.08):
            for ang, (sg, ta) in (("disagreement only", (s, 0.0)), ("half and half", (s / np.sqrt(2), s / np.sqrt(2))), ("noise only", (0.0, s))):
                e, C = rates(K, sg, ta, 20001 if quick else 200001)
                L, Lse = learn(K, sg, ta, n, m, reps, seed=31000 + int(1000 * s) + K)
                A.append(dict(K=K, s=s, kind=ang, sigma=float(sg), tau=float(ta), e=e, C=C, L=L, L_se=Lse))
                print("A", K, s, ang, "e %.5f C %.6f L %.4f±%.4f" % (e, C, L, Lse), flush=True)
    res["A"] = A
    # ---------- B: optimum over sigma for given tau ----------
    B = {}
    for K in (5, 8):
        w = 1.0 / K
        a = 2 * m * w * Ec(n, m)
        Ln = lambda s: 1 - np.exp(-a * s)                          # Proposition 1's closed form (matches simulation, E17/E26)
        sig = np.round(np.arange(0, 0.1501, 0.0005 if not quick else 0.002), 6)
        grid = 20001
        W0 = np.array([lam * Ln(sg) - rates(K, sg, 0.0, grid)[1] for sg in sig])
        s_star = float(sig[int(np.argmax(W0))])
        rows = []
        for tau in (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08):
            Wt = np.array([lam * Ln(np.hypot(sg, tau)) - rates(K, sg, tau, grid)[1] for sg in sig])
            i = int(np.argmax(Wt))
            slope0 = float((Wt[1] - Wt[0]) / (sig[1] - sig[0]))
            pred = float(np.sqrt(max(s_star ** 2 - tau ** 2, 0.0)))
            rows.append(dict(tau=tau, sigma_star=float(sig[i]), sigma_star_pred=pred, slope_at_0=slope0, W_at_opt=float(Wt[i]), W_at_0=float(Wt[0])))
            print("B", K, "tau", tau, "sigma* %.4f pred %.4f slope0 %.3f" % (sig[i], pred, slope0), flush=True)
        B[f"K{K}"] = dict(a=a, Ec=a / (2 * m * w), s_star=s_star, rows=rows)
    res["B"] = B
    res["secs"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=1)

if __name__ == "__main__":
    main(sys.argv[1], quick="--quick" in sys.argv)
