"""E18 · Independent check of Lemma 5, the Proposition and the Corollary (learnability side).

L_n: share of the K-1 adjacent relations (j, j+1) that are revealed; revealed = some object in the corpus has been named both j
and j+1. Corpus of n sentences, m objects (positions iid U[0,1]), each sentence picks an object at random; speakers
are by default an infinite population (boundaries redrawn per sentence), with a finite S=50 population as a control.

Four algorithms side by side:
  sim      simulate the corpus directly (no integrals, random numbers only);
  multi    semi-exact: per object, the probability of "revealing relation j" given r sentences, integrated over position, gives pi_j(r);
           unrevealed probability = E[prod_i (1 - pi_j(R_i))], R multinomial (Monte Carlo, 4,000 draws);
  indep    as above but with sentence counts per object treated as independent Binomial(n, 1/m), giving (E[1 - pi_j(R)])^m;
           smooth in sigma, used to scan the Proposition and Corollary;
  stated   1 - exp(-2 m w c(n/m) sigma) from the statement.
"""
import json
import math
import os

import numpy as np
from scipy import integrate
from scipy.special import ndtr
from scipy.stats import binom

from theory_check import base_breaks, exact_quantities, nodes, word_dist

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
SQ2PI = math.sqrt(2 * math.pi)
N_SENT, M_OBJ = 20_000, 100


# ---------- c(r) ----------

def c_stated(r):
    """c(r) = int_0^inf [1 - (1 - Phi(-u))^r] du as stated = E[(max of r standard normals)^+]."""
    return integrate.quad(lambda u: 1 - ndtr(u) ** r, 0, 14, limit=200)[0]


def c_exact(r):
    """Counts both "minority word appears" and "majority word appears": int_0^inf [1 - Phi(u)^r - Phi(-u)^r] du. Equals 0 for r=1."""
    return c_stated(r) - integrate.quad(lambda u: ndtr(-u) ** r, 0, 14, limit=200)[0]


# ---------- Semi-exact ----------

def pi_matrix(K, sigma, rs):
    """pi[j, r_idx]: probability that a single object with uniform position and exactly r sentences reveals relation j."""
    x, wt = nodes(base_breaks(K, sigma))
    d, _, _, _ = word_dist(x, K, sigma)
    tot = d.sum(1, keepdims=True)
    out = np.zeros((K - 1, rs.size))
    with np.errstate(divide="ignore"):
        for j in range(K - 1):
            A = tot[:, 0] - d[:, j]                    # not word j
            B = tot[:, 0] - d[:, j + 1]                # not word j+1
            C = A - d[:, j + 1]                        # neither
            C = np.maximum(C, 0)
            lA, lB, lC = np.log(A), np.log(B), np.log(C)
            P = 1 - np.exp(np.outer(lB, rs)) - np.exp(np.outer(lA, rs)) + np.exp(np.outer(lC, rs))
            out[j] = wt @ np.clip(P, 0, 1)
    return out


def L_semi(K, sigma, n=N_SENT, m=M_OBJ, multi_draws=0, rng=None):
    rs = np.arange(binom.ppf(1e-13, n, 1 / m), binom.isf(1e-13, n, 1 / m) + 1).astype(int)
    pmf = binom.pmf(rs, n, 1 / m)
    pmf /= pmf.sum()
    pi = pi_matrix(K, sigma, rs)
    unrev_indep = ((1 - pi) @ pmf) ** m
    res = dict(indep=float(1 - unrev_indep.mean()))
    if multi_draws:
        counts = rng.multinomial(n, np.full(m, 1 / m), size=multi_draws)   # (draws, m)
        need = np.unique(counts)                       # sentence counts that actually occur (including a few outside the support)
        pi_need = pi_matrix(K, sigma, need)
        idx = np.searchsorted(need, counts)
        logs = np.log1p(-np.clip(pi_need, 0, 1 - 1e-16))                   # (K-1, len(need))
        unrev = np.exp(logs[:, idx].sum(2)).mean(1)                          # (K-1,)
        res["multi"] = float(1 - unrev.mean())
    return res


def L_stated(K, sigma, n=N_SENT, m=M_OBJ):
    w = 1.0 / K
    return 1 - math.exp(-2 * m * w * c_stated(n / m) * sigma)


# ---------- Simulation ----------

def L_sim(K, sigma, reps, rng, n=N_SENT, m=M_OBJ, S=None, grid=False):
    w = 1.0 / K
    b = np.arange(1, K) * w
    vals = np.empty(reps)
    for t in range(reps):
        x = (np.arange(m) + 0.5) / m if grid else rng.random(m)
        obj = rng.integers(m, size=n)
        if S is None:
            eps = sigma * w * rng.standard_normal((n, K - 1))
        else:
            spk_eps = sigma * w * rng.standard_normal((S, K - 1))
            eps = spk_eps[rng.integers(S, size=n)]
        word = (b[None, :] + eps < x[obj, None]).sum(1)
        used = np.zeros((m, K), bool)
        used[obj, word] = True
        vals[t] = (used[:, :-1] & used[:, 1:]).any(0).mean()
    return float(vals.mean()), float(vals.std(ddof=1) / math.sqrt(reps))


def L_grid_semi(K, sigma, n=N_SENT, m=M_OBJ):
    """Fixed grid of paper section 3.1, x_i = (i+0.5)/m: sentence counts per object approximately independent Binomial."""
    x = (np.arange(m) + 0.5) / m
    d, _, _, _ = word_dist(x, K, sigma)
    rs = np.arange(binom.ppf(1e-13, n, 1 / m), binom.isf(1e-13, n, 1 / m) + 1).astype(int)
    pmf = binom.pmf(rs, n, 1 / m)
    pmf /= pmf.sum()
    tot = d.sum(1)
    unrev = []
    with np.errstate(divide="ignore"):
        for j in range(K - 1):
            A = tot - d[:, j]
            B = tot - d[:, j + 1]
            C = np.maximum(A - d[:, j + 1], 0)
            P = 1 - np.exp(np.outer(np.log(B), rs)) - np.exp(np.outer(np.log(A), rs)) + np.exp(np.outer(np.log(C), rs))
            P = np.clip(P, 0, 1) @ pmf                     # per object
            unrev.append(np.prod(1 - P))
    return float(1 - np.mean(unrev))


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(18_5)
    out = {}

    # c(r) and c~(r)
    r0 = N_SENT / M_OBJ
    rs = np.arange(binom.ppf(1e-13, N_SENT, 1 / M_OBJ), binom.isf(1e-13, N_SENT, 1 / M_OBJ) + 1).astype(int)
    pmf = binom.pmf(rs, N_SENT, 1 / M_OBJ)
    pmf /= pmf.sum()
    c200 = c_stated(r0)
    Ec_exact = float(sum(p * c_exact(int(r)) for r, p in zip(rs, pmf)))
    mx = rng.standard_normal((200_000, 200)).max(1)
    out["c"] = dict(c_stated_200=c200, c_exact_200=c_exact(200), E_c_exact_binomR=Ec_exact,
                    E_max200_plus_mc=float(np.maximum(mx, 0).mean()),
                    c_stated_1=c_stated(1), c_exact_1=c_exact(1), phi0=1 / SQ2PI,
                    c_stated_50=c_stated(50))
    # finite S=50: number D of distinct speakers actually used per object
    Rdraw = rng.binomial(N_SENT, 1 / M_OBJ, size=100_000)
    D = np.array([np.unique(rng.integers(50, size=r)).size for r in Rdraw[:20_000]])
    cD = {int(dd): c_exact(int(dd)) for dd in np.unique(D)}
    out["c"]["E_c_exact_D_S50"] = float(np.mean([cD[int(dd)] for dd in D]))
    out["c"]["E_D_S50"] = float(D.mean())
    print("c:", out["c"], flush=True)

    # Lemma 5: simulation vs semi-exact vs statement
    sig5 = [0.0005, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05, 0.08, 0.16]
    rows = []
    for K in (5, 8):
        w = 1.0 / K
        for sg in sig5:
            sim, se = L_sim(K, sg, 1000, rng)
            simS, seS = L_sim(K, sg, 1000, rng, S=50)
            semi = L_semi(K, sg, multi_draws=4000, rng=rng)
            row = dict(K=K, sigma=sg, sim=sim, sim_se=se, simS50=simS, simS50_se=seS,
                       multi=semi["multi"], indep=semi["indep"], stated=L_stated(K, sg),
                       first_order_exact=2 * M_OBJ * w * Ec_exact * sg,
                       S50_pred=1 - math.exp(-2 * M_OBJ * w * out["c"]["E_c_exact_D_S50"] * sg))
            rows.append(row)
            print(f"K={K} σ={sg}: sim {sim:.4f}±{se:.4f}  multi {row['multi']:.4f}  indep {row['indep']:.4f}  "
                  f"stated {row['stated']:.4f} | S=50 sim {simS:.4f}±{seS:.4f} pred {row['S50_pred']:.4f}", flush=True)
    out["lemma5"] = rows

    # fixed-grid world (object positions of paper section 3.1)
    grid_rows = []
    for K in (5, 8):
        for sg in (0.001, 0.003, 0.005, 0.01, 0.02, 0.03, 0.05):
            g = L_grid_semi(K, sg)
            gs, gse = L_sim(K, sg, 300, rng, grid=True)
            grid_rows.append(dict(K=K, sigma=sg, grid_semi=g, grid_sim=gs, grid_sim_se=gse,
                                  random_indep=L_semi(K, sg)["indep"]))
            print(f"grid K={K} σ={sg}: semi {g:.4f} sim {gs:.4f}±{gse:.4f}", flush=True)
    out["grid"] = grid_rows

    # Proposition and Corollary: find argmax on a fine sigma grid
    fine = np.unique(np.concatenate([[0.0], np.geomspace(1e-5, 0.16, 260), np.linspace(0.16, 1.0, 43)]))
    prop = {}
    for K in (5, 8):
        w = 1.0 / K
        L = np.array([0.0] + [L_semi(K, float(s))["indep"] for s in fine[1:]])
        CF = [exact_quantities(K, float(s)) if s > 0 else dict(C=0.0, F=0.0) for s in fine]
        C = np.array([q["C"] for q in CF])
        F = np.array([q["F"] for q in CF])
        dL0 = 2 * M_OBJ * w * Ec_exact
        dF0 = 2 * (K - 1) * w / SQ2PI
        lam0_mine = dF0 / dL0
        lam_stated = (K - 1) / (M_OBJ * c200)
        inrange = fine <= 0.16 + 1e-12
        resC = []
        for lam in (1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0):
            W = lam * L - C
            i = int(np.argmax(W[inrange]))
            resC.append(dict(lam=lam, sigma_star=float(fine[i]), W_star=float(W[i])))
        resF = []
        for ratio in (0.5, 0.9, 0.97, 1.03, 1.1, 1.5, 2.0, 2.3, 2.6, 3.0):
            lam = ratio * lam0_mine
            W = lam * L - F
            i = int(np.argmax(W[inrange]))
            j = int(np.argmax(W))
            resF.append(dict(ratio_to_mine=ratio, ratio_to_stated=lam / lam_stated, lam=lam,
                             sigma_star_0_016=float(fine[i]), W_star=float(W[i]),
                             sigma_star_0_1=float(fine[j]),
                             stated_predicts_positive=bool(lam * M_OBJ * c200 > K - 1),
                             mine_predicts_positive=bool(lam > lam0_mine)))
        # second difference of W_F on the [0,1] grid (concavity, needed for the "only if" direction)
        lam = 0.97 * lam0_mine
        W = lam * L - F
        h1, h2 = np.diff(fine)[:-1], np.diff(fine)[1:]
        sec = (W[2:] - W[1:-1]) / h2 - (W[1:-1] - W[:-2]) / h1
        prop[K] = dict(dL0_exact=dL0, dL0_stated=2 * M_OBJ * w * c200, dF0=dF0,
                       lam0_mine=lam0_mine, lam0_stated=lam_stated,
                       ratio_stated_over_mine=lam_stated / lam0_mine,
                       W_C=resC, W_F=resF, W_F_concave_on_0_1=bool(np.all(sec <= 1e-12)),
                       W_F_max_second_diff=float(sec.max()))
        print(f"K={K}: λ₀(this check)={lam0_mine:.5f} λ₀(stated)={lam_stated:.5f} ratio {lam_stated/lam0_mine:.4f}", flush=True)
        for r in resC:
            print("  W_C", r, flush=True)
        for r in resF:
            print("  W_F", r, flush=True)
        print("  W_F concave:", prop[K]["W_F_concave_on_0_1"], prop[K]["W_F_max_second_diff"], flush=True)
    out["proposition"] = prop
    with open(os.path.join(OUT, "learnability.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
