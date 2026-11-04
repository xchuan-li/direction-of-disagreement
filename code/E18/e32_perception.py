"""E32 · Independent check of Proposition 1 with speaker perceptual error added.

Model: a speaker names by perceived position y = x + tau w eta (eta ~ N(0,1), independent per sentence), with own boundaries b_j + eps_j,
eps_j ~ N(0, (sigma w)^2) independent. Word = number of boundaries below y (plus 1). Equivalently, the effective perturbation
eps'_j = eps_j - tau w eta: the marginal of each boundary is N(0, (s w)^2), s = sqrt(sigma^2+tau^2), but different boundaries are correlated
(correlation tau^2/s^2). So events involving a single boundary depend only on s; only events involving two boundaries separate (sigma, tau).

Deterministic computation (not using (b)): pbar_tau(k|x) = E_eta[f_sigma(k | x + tau w eta)], where f_sigma is the word distribution of the
independent-boundary model (Poisson binomial).
  sigma = 0: perceptual error only; pbar is a difference of normal CDFs (closed form);
  sigma >= tau: piecewise Gauss-Legendre over eta (interval 0.3, range +-9);
  0 < sigma < tau: windows in perceived position y: within +-9 sigma w of each boundary use piecewise GL integration (f_sigma Poisson binomial);
           outside the windows f_sigma is constant, so each piece uses a difference of normal CDFs.
  tau = 0: identical to word_dist in E18.
From pbar compute e, skip-segment rate, C (same decomposition as E18 section 4), L_n (sentence counts per object as independent Bin(n,1/m); E18
already verified this differs from the multinomial by <= 1e-6).

Simulation (no integrals): draw x, eps, eta per sentence and count words; estimate e, skip-segment rate, C (paired estimator); a separate corpus simulation estimates L_n.
"""
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import ndtr
from scipy.stats import binom

from theory_check import base_breaks, nodes, word_dist

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
SQ2PI = math.sqrt(2 * math.pi)
GX, GW = leggauss(8)
N_SENT, M_OBJ, LAM = 20_000, 100, 1.0
U = 9.0


# ---------- Word distribution ----------

def comp_gl(a, b, h):
    n = max(1, int(math.ceil((b - a) / h)))
    e = np.linspace(a, b, n + 1)
    half = (e[1:] - e[:-1]) / 2
    mid = (e[1:] + e[:-1]) / 2
    return (mid[:, None] + half[:, None] * GX).ravel(), (half[:, None] * GW).ravel()


def phi_diff(a, b):
    """Phi(a) - Phi(b) (a >= b); when both ends are in the right tail, use the left tail to avoid cancellation."""
    return np.where(b > 0, ndtr(-b) - ndtr(-a), ndtr(a) - ndtr(b))


def pbar_sigma0(x, K, tau):
    w = 1.0 / K
    tw = tau * w
    edges = np.concatenate([[-np.inf], np.arange(1, K) * w, [np.inf]])
    d = np.empty((x.size, K))
    with np.errstate(invalid="ignore"):
        for k in range(K):
            d[:, k] = phi_diff((edges[k + 1] - x) / tw, (edges[k] - x) / tw)
    return d


def pbar_eta(x, K, sigma, tau, chunk=1200):
    w = 1.0 / K
    eta, we = comp_gl(-U, U, 0.3)
    wt_eta = we * np.exp(-eta ** 2 / 2) / SQ2PI
    out = np.empty((x.size, K))
    for i in range(0, x.size, chunk):
        xx = x[i:i + chunk]
        y = (xx[:, None] + tau * w * eta[None, :]).ravel()
        d = word_dist(y, K, sigma)[0]
        out[i:i + chunk] = np.einsum("ijk,j->ik", d.reshape(xx.size, eta.size, K), wt_eta)
    return out


def pbar_window(x, K, sigma, tau, chunk=1500):
    w = 1.0 / K
    sw, tw = sigma * w, tau * w
    b = np.arange(1, K) * w
    merged = []
    for lo, hi in sorted([[bj - U * sw, bj + U * sw] for bj in b]):
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    pieces, prev = [], -np.inf
    for lo, hi in merged:
        pieces.append((prev, lo))
        prev = hi
    pieces.append((prev, np.inf))
    yg, wg = [], []
    for lo, hi in merged:
        yy, ww = comp_gl(lo, hi, 0.3 * sw)
        yg.append(yy)
        wg.append(ww)
    yg, wg = np.concatenate(yg), np.concatenate(wg)
    fg = word_dist(yg, K, sigma)[0]
    out = np.zeros((x.size, K))
    with np.errstate(invalid="ignore"):
        for lo, hi in pieces:
            mid = hi - 1 if lo == -np.inf else (lo + 1 if hi == np.inf else (lo + hi) / 2)
            c = int(np.sum(b < mid))
            out[:, c] += phi_diff((hi - x) / tw, (lo - x) / tw)
    for i in range(0, x.size, chunk):
        xx = x[i:i + chunk]
        M = wg[None, :] * np.exp(-((yg[None, :] - xx[:, None]) / tw) ** 2 / 2) / (SQ2PI * tw)
        out[i:i + chunk] += M @ fg
    return out


def pbar(x, K, sigma, tau, force=None):
    if tau == 0:
        return word_dist(x, K, sigma)[0]
    if sigma == 0:
        return pbar_sigma0(x, K, tau)
    if force == "eta" or (force is None and sigma >= tau):
        return pbar_eta(x, K, sigma, tau)
    return pbar_window(x, K, sigma, tau)


# ---------- e, C, L from the word distribution ----------

R_S = np.arange(binom.ppf(1e-14, N_SENT, 1 / M_OBJ), binom.isf(1e-14, N_SENT, 1 / M_OBJ) + 1).astype(int)
R_P = binom.pmf(R_S, N_SENT, 1 / M_OBJ)
R_P = R_P / R_P.sum()


def quantities(K, x, wt, d, want_L=True):
    w = 1.0 / K
    mk = (np.arange(K) + 0.5) * w
    idx = np.arange(x.size)
    nom = np.minimum((x // w).astype(int), K - 1)
    oh = np.zeros_like(d)
    oh[idx, nom] = 1.0
    off = d * (1 - oh)
    miss = off.sum(1)
    diff = off.copy()
    diff[idx, nom] = -miss
    e = float(wt @ miss)
    far = np.abs(np.arange(K)[None, :] - nom[:, None]) >= 2
    e_far = float(wt @ (d * far).sum(1))
    P = wt @ d
    dev1 = wt @ (d * (x[:, None] - mk[None, :]))
    dA = float(wt @ (diff * (x[:, None] - mk[None, :]) ** 2).sum(1))
    dMSE = dA - float(np.sum(dev1 ** 2 / P))
    res = dict(e=e, e_far=e_far, dMSE=dMSE, C=dMSE / (w * w / 12), sumP=float(P.sum()))
    if want_L:
        Rf = R_S[None, :].astype(float)
        unrev = []
        for j in range(K - 1):
            A = d[:, [k for k in range(K) if k != j]].sum(1)
            B = d[:, [k for k in range(K) if k != j + 1]].sum(1)
            Cc = d[:, [k for k in range(K) if k not in (j, j + 1)]].sum(1)
            dj, dj1 = d[:, j], d[:, j + 1]
            with np.errstate(divide="ignore", invalid="ignore"):
                lA = np.where(dj < 0.5, np.log1p(-np.minimum(dj, 0.5)), np.log(np.maximum(A, 1e-300)))
                lB = np.where(dj1 < 0.5, np.log1p(-np.minimum(dj1, 0.5)), np.log(np.maximum(B, 1e-300)))
                dd = dj + dj1
                lC = np.where(dd < 0.5, np.log1p(-np.minimum(dd, 0.5)), np.log(np.maximum(Cc, 1e-300)))
            Pm = -np.expm1(lB[:, None] * Rf) + np.exp(lA[:, None] * Rf) * np.expm1((lC - lA)[:, None] * Rf)
            pi = wt @ np.clip(Pm, 0, 1)
            unrev.append(float((R_P @ (1 - pi)) ** M_OBJ))
        res["L"] = 1 - float(np.mean(unrev))
        res["W"] = LAM * res["L"] - res["C"]
    return res


def exact(K, sigma, tau, want_L=True, force=None):
    s = math.hypot(sigma, tau)
    x, wt = nodes(base_breaks(K, s))
    d = pbar(x, K, sigma, tau, force=force)
    r = quantities(K, x, wt, d, want_L)
    r.update(K=K, sigma=sigma, tau=tau, s=s, rowsum_maxdev=float(np.abs(d.sum(1) - 1).max()))
    return r


# ---------- Simulation ----------

def mc_eC(args):
    K, sigma, tau, N, seed = args
    rng = np.random.default_rng(seed)
    w = 1.0 / K
    b = np.arange(1, K) * w
    mk = (np.arange(K) + 0.5) * w
    nb = 20
    per = N // nb
    Cs, es, fs = [], [], []
    for _ in range(nb):
        S1 = np.zeros(K)
        Nk = np.zeros(K)
        dsum = 0.0
        miss = far = 0
        done = 0
        while done < per:
            n = min(2_000_000, per - done)
            x = rng.random(n)
            y = x + tau * w * rng.standard_normal(n)
            word = (b[None, :] + sigma * w * rng.standard_normal((n, K - 1)) < y[:, None]).sum(1)
            nom = np.minimum((x // w).astype(int), K - 1)
            u = x - mk[word]
            dsum += float(np.sum(u ** 2 - (x - mk[nom]) ** 2))
            S1 += np.bincount(word, weights=u, minlength=K)
            Nk += np.bincount(word, minlength=K)
            miss += int(np.sum(word != nom))
            far += int(np.sum(np.abs(word - nom) >= 2))
            done += n
        dMSE = (dsum - float(np.sum(S1 ** 2 / np.maximum(Nk, 1)))) / per
        Cs.append(dMSE / (w * w / 12))
        es.append(miss / per)
        fs.append(far / per)
    Cs, es, fs = map(np.array, (Cs, es, fs))
    se = lambda v: float(v.std(ddof=1) / math.sqrt(nb))
    return dict(K=K, sigma=sigma, tau=tau, N=N, C=float(Cs.mean()), C_se=se(Cs), e=float(es.mean()), e_se=se(es),
                e_far=float(fs.mean()), e_far_se=se(fs))


def mc_L(args):
    K, sigma, tau, reps, seed = args
    rng = np.random.default_rng(seed)
    w = 1.0 / K
    b = np.arange(1, K) * w
    n, m, B = N_SENT, M_OBJ, 50
    vals = []
    done = 0
    while done < reps:
        bb = min(B, reps - done)
        x = rng.random((bb, m))
        obj = rng.integers(m, size=(bb, n))
        y = np.take_along_axis(x, obj, 1) + tau * w * rng.standard_normal((bb, n))
        word = (b[None, None, :] + sigma * w * rng.standard_normal((bb, n, K - 1)) < y[..., None]).sum(-1)
        used = np.zeros((bb, m, K), bool)
        used[np.arange(bb)[:, None], obj, word] = True
        vals.append((used[:, :, :-1] & used[:, :, 1:]).any(1).mean(1))
        done += bb
    v = np.concatenate(vals)
    return dict(K=K, sigma=sigma, tau=tau, reps=reps, L=float(v.mean()), L_se=float(v.std(ddof=1) / math.sqrt(v.size)))


# ---------- Tasks ----------

def circle(s):
    return [(s, 0.0), (0.8 * s, 0.6 * s), (0.6 * s, 0.8 * s), (0.0, s)]


def task_exact(args):
    K, sg, tau, want_L = args
    return exact(K, sg, tau, want_L)


def golden_max(f, a, b, tol=2e-6):
    g = (math.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tol:
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    x = (a + b) / 2
    return x, f(x)


def task_sstar(K):
    Wt = lambda s: exact(K, s, 0.0)["W"]
    grid = np.concatenate([np.linspace(0.002, 0.3, 150), np.linspace(0.32, 1.0, 35), np.linspace(1.1, 3.0, 20)])
    Wg = np.array([Wt(float(s)) for s in grid])
    i = int(np.argmax(Wg))
    s_star, W_star = golden_max(Wt, float(grid[max(i - 1, 0)]), float(grid[i + 1]))
    d1 = np.diff(Wg)
    sign_changes = int(np.sum(np.diff(np.sign(d1)) != 0))
    return dict(K=K, s_star=s_star, W_star=W_star, W0=0.0, grid_s=grid.tolist(), grid_W=Wg.tolist(),
                diff_sign_changes=sign_changes, increasing_before=bool(np.all(d1[:i] > 0)),
                decreasing_after=bool(np.all(d1[i:] < 0)))


def task_sigma_star(args):
    K, tau, s_star = args
    Wf = lambda sg: exact(K, sg, tau)["W"]
    grid = np.linspace(0.0, 0.1, 41)
    Wg = np.array([Wf(float(sg)) for sg in grid])
    Wtil = np.array([exact(K, math.hypot(float(sg), tau), 0.0)["W"] for sg in grid])
    i = int(np.argmax(Wg))
    if i == 0:
        fine = np.array([1e-4, 3e-4, 1e-3, 2e-3])
        Wfine = np.array([Wf(float(v)) for v in fine])
        sig_star, W_star = 0.0, float(Wg[0])
        extra = dict(fine_sigma=fine.tolist(), fine_W_minus_W0=(Wfine - Wg[0]).tolist())
    else:
        sig_star, W_star = golden_max(Wf, float(grid[i - 1]), float(grid[min(i + 1, grid.size - 1)]))
        extra = {}
    pred = math.sqrt(max(s_star ** 2 - tau ** 2, 0.0))
    return dict(K=K, tau=tau, sigma_star=sig_star, W_star=W_star, W_at_0=float(Wg[0]), pred=pred,
                grid_sigma=grid.tolist(), grid_W=Wg.tolist(),
                max_abs_W_minus_Wtilde=float(np.abs(Wg - Wtil).max()), **extra)


def task_a(args):
    K, tau = args
    W0 = exact(K, 0.0, tau)["W"] if tau > 0 else 0.0
    out = []
    for h in (1e-3, 1e-4, 1e-5):
        out.append(dict(h=h, slope=(exact(K, h, tau)["W"] - W0) / h))
    return dict(K=K, tau=tau, W0=W0, fd=out)


def validate():
    res = {}
    x = np.linspace(0.001, 0.999, 4001)
    # K=2 has one boundary: pbar(upper|x) should be exactly Phi((x-0.5)/(s w))
    for sg, tau in ((0.03, 0.05), (0.05, 0.03), (0.0, 0.05), (0.05, 0.05)):
        s = math.hypot(sg, tau)
        d = pbar(x, 2, sg, tau)
        res[f"K2_{sg}_{tau}"] = float(np.abs(d[:, 1] - ndtr((x - 0.5) / (s * 0.5))).max())
    # sigma = tau: the two algorithms agree
    for K in (5, 8):
        xx, _ = nodes(base_breaks(K, 0.05 * math.sqrt(2)))
        a = pbar(xx, K, 0.05, 0.05, force="eta")
        bwin = pbar_window(xx, K, 0.05, 0.05)
        res[f"eta_vs_window_K{K}"] = float(np.abs(a - bwin).max())
        # windowed algorithm at very small sigma vs closed form at sigma=0
        c = pbar_window(xx, K, 1e-7, 0.05)
        e0 = pbar_sigma0(xx, K, 0.05)
        res[f"window_tiny_sigma_vs_closed_K{K}"] = float(np.abs(c - e0).max())
        # eta algorithm at very small tau vs independent boundaries
        f = pbar_eta(xx, K, 0.05, 1e-7)
        g = word_dist(xx, K, 0.05)[0]
        res[f"eta_tiny_tau_vs_indep_K{K}"] = float(np.abs(f - g).max())
        res[f"rowsum_K{K}"] = float(max(np.abs(a.sum(1) - 1).max(), np.abs(bwin.sum(1) - 1).max()))
    return res


def main():
    os.makedirs(OUT, exist_ok=True)
    out = {}
    t0 = time.time()
    out["validate"] = validate()
    print("validate", out["validate"], f"{time.time()-t0:.0f}s", flush=True)

    with Pool(8) as pool:
        # (b) deterministic: four points on the circle with the same s
        jobs = [(K, sg, tau, s <= 0.1) for K in (5, 8) for s in (0.005, 0.01, 0.05, 0.1, 0.2, 0.3) for sg, tau in circle(s)]
        out["b_exact"] = pool.map(task_exact, jobs)
        print("b_exact done", f"{time.time()-t0:.0f}s", flush=True)
        for r in out["b_exact"]:
            print(f"  K={r['K']} s={r['s']:.3f} σ={r['sigma']:.4f} τ={r['tau']:.4f} e={r['e']:.12f} far={r['e_far']:.3e} "
                  f"C={r['C']:.12f} L={r.get('L', float('nan')):.12f}", flush=True)
        # (b) simulation
        mjobs = [(K, sg, tau, 200_000_000, 1000 + i) for i, (K, s, (sg, tau)) in
                 enumerate([(K, s, p) for K in (5, 8) for s in (0.05, 0.1) for p in circle(s)])]
        out["b_mc_eC"] = pool.map(mc_eC, mjobs)
        print("b_mc_eC done", f"{time.time()-t0:.0f}s", flush=True)
        ljobs = [(K, sg, tau, 4000, 2000 + i) for i, (K, s, (sg, tau)) in
                 enumerate([(K, s, p) for K in (5, 8) for s in (0.005, 0.01) for p in circle(s)])]
        out["b_mc_L"] = pool.map(mc_L, ljobs)
        print("b_mc_L done", f"{time.time()-t0:.0f}s", flush=True)
        # s*
        out["s_star"] = pool.map(task_sstar, [5, 8])
        for r in out["s_star"]:
            print(f"  s* K={r['K']}: {r['s_star']:.6f} W*={r['W_star']:.6f} unimodal {r['increasing_before']} {r['decreasing_after']} "
                  f"sign changes {r['diff_sign_changes']}", flush=True)
        sst = {r["K"]: r["s_star"] for r in out["s_star"]}
        # (c)
        cj = [(K, tau, sst[K]) for K in (5, 8) for tau in (0.01, 0.02, 0.03, 0.04, 0.05, 0.06)]
        out["c"] = pool.map(task_sigma_star, cj)
        for r in out["c"]:
            print(f"  K={r['K']} τ={r['tau']}: σ*={r['sigma_star']:.5f} formula {r['pred']:.5f} "
                  f"max|W−W̃|={r['max_abs_W_minus_Wtilde']:.2e}", flush=True)
        # (a)
        out["a"] = pool.map(task_a, [(K, tau) for K in (5, 8) for tau in (0.0, 0.01, 0.02, 0.04)])
        for r in out["a"]:
            print("  a", r, flush=True)
    print(f"total {time.time()-t0:.0f}s", flush=True)
    with open(os.path.join(OUT, "e32.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
