"""E18 · Independent check of Lemmas 1-4 (communication side).

Setup: x ~ U[0,1], K equal-width segments w = 1/K, nominal boundaries b_j = j w. Speaker boundaries b_j + eps_j,
eps_j ~ N(0, (sigma w)^2) independent; the word a speaker says = how many of their own boundaries lie below x
(equivalent to sorting their own boundaries and then seeing which segment x falls in). With an infinite population
pbar(k | x) = P(N(x) = k), where N(x) is a sum of K-1 independent Bernoullis (Poisson binomial).

Two independent routes:
  A. Deterministic: piecewise Gauss-Legendre integration (breakpoints on a fine grid within +-14 s of each boundary,
     s = sigma w; for the failure rate mu_k +- w/2 are added as breakpoints), integrating "the difference from sigma=0" directly
     to avoid subtracting large numbers.
  B. Monte Carlo: sorted boundaries of a large population (S = 2e6 speakers) give exact P_k, mu_k, MSE;
     separately, (x, speaker) pairs are drawn to estimate the crossing rate and failure rate. B calls no function from A.

Output: results/theory_grid.csv, results/theory_mc.json (summarized by run_all.py).
"""
import json
import math
import os
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import ndtr

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
SQ2PI = math.sqrt(2 * math.pi)
GL_X, GL_W = leggauss(16)


# ---------- A. Deterministic integration ----------

def nodes(breaks):
    """Piecewise 16-point Gauss-Legendre nodes and weights. breaks are sorted breakpoints inside [0,1]."""
    a, b = breaks[:-1], breaks[1:]
    keep = b - a > 1e-15
    a, b = a[keep], b[keep]
    half = (b - a) / 2
    mid = (a + b) / 2
    x = (mid[:, None] + half[:, None] * GL_X[None, :]).ravel()
    wt = (half[:, None] * GL_W[None, :]).ravel()
    return x, wt


def base_breaks(K, sigma, extra=()):
    w = 1.0 / K
    s = sigma * w
    b = np.arange(1, K) * w
    u = np.linspace(-14, 14, 113)  # step 0.25 s, includes 0 (the nominal boundary itself)
    pts = [np.array([0.0, 1.0]), np.linspace(0, 1, 40 * K + 1), (b[:, None] + s * u[None, :]).ravel()]
    pts.append(np.asarray(extra, dtype=float))
    br = np.unique(np.clip(np.concatenate(pts), 0, 1))
    return br


def word_dist(x, K, sigma):
    """Return pbar[n_x, K] (Poisson binomial) and the nominal segment nom[n_x]. p and q are computed separately to avoid cancellation in 1-p."""
    w = 1.0 / K
    s = sigma * w
    b = np.arange(1, K) * w
    z = (x[:, None] - b[None, :]) / s
    p = ndtr(z)    # probability that boundary j lies below x
    q = ndtr(-z)   # lies above x
    d = np.zeros((x.size, K))
    d[:, 0] = 1.0
    for j in range(K - 1):
        new = d * q[:, j:j + 1]
        new[:, 1:] += d[:, :-1] * p[:, j:j + 1]
        d = new
    nom = np.minimum((x // w).astype(int), K - 1)
    return d, nom, p, q


def flip_ge2(x, K, sigma):
    """P(at least two boundaries flip to the other side of x), by recursion over flip counts 0/1/>=2 (sums of positive terms only, no cancellation)."""
    w = 1.0 / K
    s = sigma * w
    b = np.arange(1, K) * w
    f = ndtr(-np.abs(x[:, None] - b[None, :]) / s)
    d0 = np.ones(x.size)
    d1 = np.zeros(x.size)
    d2 = np.zeros(x.size)
    for j in range(K - 1):
        fj = f[:, j]
        d2 = d2 + d1 * fj
        d1 = d1 * (1 - fj) + d0 * fj
        d0 = d0 * (1 - fj)
    return d2


def exact_quantities(K, sigma):
    w = 1.0 / K
    m = (np.arange(K) + 0.5) * w
    x, wt = nodes(base_breaks(K, sigma))
    d, nom, _, _ = word_dist(x, K, sigma)
    onehot = np.zeros_like(d)
    onehot[np.arange(x.size), nom] = 1.0
    off = d * (1 - onehot)                       # probabilities of non-nominal words (all small, exact)
    miss = off.sum(1)                            # = 1 - pbar(nominal word | x)
    diff = off.copy()
    diff[np.arange(x.size), nom] = -miss         # pbar - 1[nominal]; the nominal cell uses -sum(others)

    e = float(wt @ miss)
    kk = np.arange(K)[None, :]
    far = (np.abs(kk - nom[:, None]) >= 2)
    e_far = float(wt @ (d * far).sum(1))         # |word - nominal| >= 2
    p_flip2 = float(wt @ flip_ge2(x, K, sigma))  # at least two boundaries flip

    P = wt @ d                                   # total probability of each word
    dev1 = wt @ (d * (x[:, None] - m[None, :]))  # ∫ (x − m_k) pbar_k
    mu = m + dev1 / P
    dA = float(wt @ (diff * (x[:, None] - m[None, :]) ** 2).sum(1))
    corr = float(np.sum(dev1 ** 2 / P))          # Σ P_k (mu_k − m_k)^2
    dMSE = dA - corr
    mse_direct = float(wt @ (d * (x[:, None] - mu[None, :]) ** 2).sum(1))

    # failure rate: reintegrate with mu_k +- w/2 as breakpoints
    x2, wt2 = nodes(base_breaks(K, sigma, extra=np.concatenate([mu - w / 2, mu + w / 2])))
    d2, nom2, _, _ = word_dist(x2, K, sigma)
    fail = np.abs(x2[:, None] - mu[None, :]) > w / 2
    onehot2 = np.zeros_like(d2)
    onehot2[np.arange(x2.size), nom2] = 1.0
    missmask = 1 - onehot2
    F = float(wt2 @ (d2 * fail).sum(1))
    F_minus_e = float(wt2 @ (d2 * (fail.astype(float) - missmask)).sum(1))

    return dict(K=K, sigma=sigma, e=e, e_far=e_far, p_flip2=p_flip2,
                dA=dA, corr_edge=corr, dMSE=dMSE, mse_direct=mse_direct,
                mse0=w * w / 12, C=dMSE / (w * w / 12), F=F, F_minus_e=F_minus_e,
                mu=mu.tolist(), P=P.tolist())


def predictions(K, sigma):
    w = 1.0 / K
    return dict(
        e_stated=2 * (K - 1) * w * sigma / SQ2PI,
        dMSE_stated=(K - 1) * w ** 3 * sigma ** 2,
        dMSE_mine=(K - 1) * w ** 3 * sigma ** 2 - w ** 3 * sigma ** 4 / 2,
        C_stated=12 * (K - 1) * sigma ** 2 / K,
        C_mine=(12 * (K - 1) * sigma ** 2 - 6 * sigma ** 4) / K,
        F_minus_e_mine=w * sigma ** 2 / 2,
    )


# ---------- B. Monte Carlo (uses no function from A) ----------

def mc_population(K, sigma, S, rng, chunk=500_000):
    """Finite population of S speakers: after sorting each speaker's boundaries, word k maps to the interval [c_(k), c_(k+1)) (clipped to [0,1]).
    Returns P_k, mu_k, MSE under the population-average word meaning (exact for uniform x, no sampling error in x)."""
    w = 1.0 / K
    b = np.arange(1, K) * w
    Psum = np.zeros(K)
    M1sum = np.zeros(K)
    done = 0
    while done < S:
        n = min(chunk, S - done)
        c = np.sort(b[None, :] + sigma * w * rng.standard_normal((n, K - 1)), axis=1)
        c = np.clip(c, 0, 1)
        lo = np.concatenate([np.zeros((n, 1)), c], 1)
        hi = np.concatenate([c, np.ones((n, 1))], 1)
        Psum += (hi - lo).sum(0)
        M1sum += ((hi ** 2 - lo ** 2) / 2).sum(0)
        done += n
    P = Psum / S
    mu = M1sum / Psum
    mse = 1.0 / 3 - float(np.sum(P * mu ** 2))
    return P, mu, mse


def mc_pairs(K, sigma, mu, N, rng, chunk=2_000_000):
    """Draw (x, new speaker): crossing rate, share with |word - nominal| >= 2, failure rate (decoded with the given mu)."""
    w = 1.0 / K
    b = np.arange(1, K) * w
    miss = far = fail = 0
    done = 0
    while done < N:
        n = min(chunk, N - done)
        x = rng.random(n)
        eps = sigma * w * rng.standard_normal((n, K - 1))
        word = (b[None, :] + eps < x[:, None]).sum(1)
        nom = np.minimum((x // w).astype(int), K - 1)
        miss += int(np.sum(word != nom))
        far += int(np.sum(np.abs(word - nom) >= 2))
        fail += int(np.sum(np.abs(mu[word] - x) > w / 2))
        done += n
    return miss / N, far / N, fail / N


def finite_S_dMSE(K, sigma, S, reps, rng):
    """A population of S speakers (e.g. the paper's 50): compare E[dMSE_S] with (K-1) w^3 sigma^2 (1 - 1/(2S))."""
    w = 1.0 / K
    b = np.arange(1, K) * w
    c = np.sort(b[None, None, :] + sigma * w * rng.standard_normal((reps, S, K - 1)), axis=2)
    c = np.clip(c, 0, 1)
    lo = np.concatenate([np.zeros((reps, S, 1)), c], 2)
    hi = np.concatenate([c, np.ones((reps, S, 1))], 2)
    P = (hi - lo).mean(1)
    M1 = ((hi ** 2 - lo ** 2) / 2).mean(1)
    mse = 1.0 / 3 - np.sum(M1 ** 2 / P, 1)
    d = mse - w * w / 12
    return float(d.mean()), float(d.std(ddof=1) / math.sqrt(reps))


def main():
    os.makedirs(OUT, exist_ok=True)
    sig_grid = 0.005 * 2 ** (np.arange(0, 21) / 4)          # 0.005 ... 0.16, 21 points
    sig_tail = np.array([0.2, 0.25, 0.3])                     # only for the exponential law of Lemma 2
    rows = []
    for K in (5, 8):
        for sg in np.concatenate([sig_grid, sig_tail]):
            r = exact_quantities(K, float(sg))
            r.update(predictions(K, float(sg)))
            rows.append(r)
            print(f"K={K} σ={sg:.5f} e/e*={r['e']/r['e_stated']:.6f} "
                  f"C/C*={r['C']/r['C_stated']:.6f} F/e={r['F']/r['e']:.5f} "
                  f"(F−e)/(wσ²/2)={r['F_minus_e']/r['F_minus_e_mine']:.4f} "
                  f"far={r['e_far']:.2e} flip2={r['p_flip2']:.2e}", flush=True)
    cols = ["K", "sigma", "e", "e_stated", "e_far", "p_flip2", "dA", "corr_edge", "dMSE",
            "dMSE_stated", "dMSE_mine", "mse_direct", "mse0", "C", "C_stated", "C_mine",
            "F", "F_minus_e", "F_minus_e_mine"]
    with open(os.path.join(OUT, "theory_grid.csv"), "w") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(repr(r[c]) for c in cols) + "\n")

    # Monte Carlo cross-check
    rng = np.random.default_rng(18_2026_10_17)
    mc = []
    for K in (5, 8):
        for sg in (0.02, 0.05, 0.1, 0.16):
            P, mu, mse = mc_population(K, sg, 2_000_000, rng)
            w = 1.0 / K
            emc, farmc, fmc = mc_pairs(K, sg, mu, 20_000_000, rng)
            ex = exact_quantities(K, sg)
            mc.append(dict(K=K, sigma=sg, dMSE_mc=mse - w * w / 12, dMSE_exact=ex["dMSE"],
                           e_mc=emc, e_exact=ex["e"], far_mc=farmc, F_mc=fmc, F_exact=ex["F"],
                           mu_mc=mu.tolist(), mu_exact=ex["mu"]))
            print(f"MC K={K} σ={sg}: ΔMSE mc/exact={(mse - w*w/12)/ex['dMSE']:.4f} "
                  f"e mc/exact={emc/ex['e']:.4f} F mc/exact={fmc/ex['F']:.4f} far={farmc}", flush=True)
    fs = []
    for K in (5, 8):
        for sg in (0.05, 0.16):
            mean, se = finite_S_dMSE(K, sg, 50, 20_000, rng)
            w = 1.0 / K
            fs.append(dict(K=K, sigma=sg, S=50, dMSE_mean=mean, se=se,
                           pred_inf=(K - 1) * w ** 3 * sg ** 2,
                           pred_finite=(K - 1) * w ** 3 * sg ** 2 * (1 - 1 / 100)))
            print(f"S=50 K={K} σ={sg}: E[ΔMSE]/(K−1)w³σ² = {mean/((K-1)*w**3*sg**2):.4f} ± "
                  f"{se/((K-1)*w**3*sg**2):.4f} (predicted 0.99)", flush=True)
    with open(os.path.join(OUT, "theory_mc.json"), "w") as f:
        json.dump(dict(mc=mc, finite_S=fs), f, indent=1)


if __name__ == "__main__":
    main()
