"""E26 · Independent check of the strict learnability form of Proposition 1 (K=5).

Statement: L_n'(0) = 2 m w E[c(R)], R ~ Bin(n, 1/m), c(r) = int_0^inf [1 - Phi(u)^r - (1 - Phi(u))^r] du;
positive for n >= 2; all-or-nothing threshold lambda m E[c(R)] > (K-1)/sqrt(2 pi).

Check routes:
  1. Numerical integration of c(r), compared with the closed forms c(2) = 1/sqrt(pi), c(3) = 3/(2 sqrt(pi)); E[c(R)] shown next to two candidates
     (plugging in c(n/m); the old definition int[1 - Phi^r] used in E18).
  2. Slope simulation (no c, no integrals):
     brute  draw boundaries and count words per sentence, compute L and reveal counts directly;
     fast   exact fast sampler: at small sigma only the lower and upper boundaries of the object's segment can flip (skipping a segment needs a shift >= w,
            probability Phi-bar(1/sigma), which is 0 in double precision for sigma <= 0.01); per object, the counts of sentences "named lower segment / upper segment / own segment"
            are drawn from a binomial distribution. The two cross-validate on overlapping sigma.
     Slope: weighted fit of L(sigma)/sigma on sigma with a - b sigma + c sigma^2, take the intercept; also report the reveal count C(sigma)/sigma (expected to be
     exactly constant at small sigma, unaffected by saturation).
  3. Threshold: L from the semi-exact form (integrated over position; reveal probability is 0 for r=0, 1), F from the deterministic integral of E18;
     find the maximum of W_F = lambda L - F on a fine sigma grid.
"""
import json
import math
import os
import time

import numpy as np
from scipy import integrate
from scipy.special import ndtr
from scipy.stats import binom

from theory_check import base_breaks, exact_quantities, nodes, word_dist

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
SQ2PI = math.sqrt(2 * math.pi)
K = 5
W = 1.0 / K
B_CUT = np.arange(1, K) * W
CASES = [dict(name="A", n=20_000, m=100), dict(name="B", n=300, m=100)]


# ---------- 1. c(r) ----------

def c_new(r):
    """c(r) as stated. For r=0 the integrand is -1 and the integral diverges; set to 0 since no sentence cannot reveal anything."""
    if r <= 1:
        return 0.0
    return integrate.quad(lambda u: 1 - ndtr(u) ** r - ndtr(-u) ** r, 0, 14, limit=400)[0]


def c_old(r):
    """c(r) = int_0^inf [1 - Phi(u)^r] du as in the E18 statement."""
    return integrate.quad(lambda u: 1 - ndtr(u) ** r, 0, 14, limit=400)[0]


def r_support(n, m, tail=1e-16):
    rs = np.arange(0, n + 1)
    pmf = binom.pmf(rs, n, 1 / m)
    keep = pmf > tail
    return rs[keep], pmf[keep] / pmf[keep].sum()


def c_stats(n, m, rng):
    rs, pmf = r_support(n, m)
    cv = np.array([c_new(int(r)) for r in rs])
    Ec = float(pmf @ cv)
    # second-order coefficient: L/sigma ~ a - b sigma, b = 4 w^2 E[sum_{i<k} c(R_i) c(R_k)] (multinomial, Monte Carlo)
    cnt = rng.multinomial(n, np.full(m, 1 / m), size=20_000)
    seen = np.unique(cnt)
    cm = np.array([c_new(int(r)) for r in seen])[np.searchsorted(seen, cnt)]
    s1, s2 = cm.sum(1), (cm ** 2).sum(1)
    pair = float(np.mean((s1 ** 2 - s2) / 2))
    return dict(n=n, m=m, P_R0=float(binom.pmf(0, n, 1 / m)), P_R1=float(binom.pmf(1, n, 1 / m)),
                P_R_ge2=float(binom.sf(1, n, 1 / m)),
                E_c_R=Ec, c_plugin=c_new(n / m) if n / m >= 2 else float("nan"), c_old_plugin=c_old(n / m),
                a_claim=2 * m * W * Ec, a_plugin=2 * m * W * c_new(n / m), a_old=2 * m * W * c_old(n / m),
                b_pred=4 * W * W * pair)


# ---------- 2. Simulation ----------

def sim_brute(n, m, sigma, reps, rng, batch):
    s = sigma * W
    Ls, Cs = [], []
    done = 0
    while done < reps:
        B = min(batch, reps - done)
        x = rng.random((B, m))
        obj = rng.integers(m, size=(B, n))
        xs = np.take_along_axis(x, obj, 1)
        word = (B_CUT[None, None, :] + s * rng.standard_normal((B, n, K - 1)) < xs[..., None]).sum(-1)
        used = np.zeros((B, m, K), bool)
        used[np.arange(B)[:, None], obj, word] = True
        rev = used[:, :, :-1] & used[:, :, 1:]
        Ls.append(rev.any(1).mean(1))
        Cs.append(rev.sum((1, 2)) / (K - 1))
        done += B
    return np.concatenate(Ls), np.concatenate(Cs)


def sim_fast(n, m, sigma, reps, rng, batch):
    s = sigma * W
    Ls, Cs = [], []
    done = 0
    while done < reps:
        B = min(batch, reps - done)
        x = rng.random((B, m))
        R = rng.multinomial(n, np.full(m, 1 / m), size=B)
        k = np.minimum((x // W).astype(int), K - 1)          # nominal segment (0-based)
        q_lo = np.where(k > 0, ndtr(-(x - k * W) / s), 0.0)   # lower boundary moves above x -> named lower segment
        q_hi = np.where(k < K - 1, ndtr(-((k + 1) * W - x) / s), 0.0)  # upper boundary moves below x -> named upper segment
        p_minus = q_lo * (1 - q_hi)
        p_plus = (1 - q_lo) * q_hi
        n_minus = rng.binomial(R, p_minus)
        cond = np.where(p_minus < 1, p_plus / np.maximum(1 - p_minus, 1e-300), 0.0)
        n_plus = rng.binomial(R - n_minus, np.clip(cond, 0, 1))
        n_nom = R - n_minus - n_plus
        rev_lo = (n_minus > 0) & (n_nom > 0)                 # reveals relation (k-1, k)
        rev_hi = (n_plus > 0) & (n_nom > 0)                  # reveals relation (k, k+1)
        L = np.zeros(B)
        for j in range(K - 1):
            L += ((rev_lo & (k - 1 == j)) | (rev_hi & (k == j))).any(1)
        Ls.append(L / (K - 1))
        Cs.append((rev_lo.sum(1) + rev_hi.sum(1)) / (K - 1))
        done += B
    return np.concatenate(Ls), np.concatenate(Cs)


def wls_intercept(sig, y, se, deg=2):
    X = np.vander(sig, deg + 1, increasing=True)
    Wt = 1 / se ** 2
    A = X.T @ (X * Wt[:, None])
    beta = np.linalg.solve(A, X.T @ (Wt * y))
    cov = np.linalg.inv(A)
    resid = (y - X @ beta) / se
    return float(beta[0]), float(math.sqrt(cov[0, 0])), beta.tolist(), float(np.sum(resid ** 2)), len(y) - deg - 1


# ---------- 3. Semi-exact L and threshold ----------

def L_semi(n, m, sigma):
    rs, pmf = r_support(n, m, tail=1e-14)
    x, wt = nodes(base_breaks(K, sigma))
    d, _, _, _ = word_dist(x, K, sigma)
    tot = d.sum(1)
    unrev = []
    for j in range(K - 1):
        A = tot - d[:, j]
        Bv = tot - d[:, j + 1]
        C = np.maximum(A - d[:, j + 1], 0.0)
        P = (1 - np.power(Bv[:, None], rs[None, :]) - np.power(A[:, None], rs[None, :])
             + np.power(C[:, None], rs[None, :]))               # for r=0: 1-1-1+1=0
        pi = wt @ np.clip(P, 0, 1)
        unrev.append(float((pmf @ (1 - pi)) ** m))          # sentence counts per object treated as approximately independent
    return 1 - float(np.mean(unrev))


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(26_2026_10_18)
    res = dict(K=K)
    res["c_closed_form"] = dict(c2=c_new(2), c2_closed=1 / math.sqrt(math.pi),
                                c3=c_new(3), c3_closed=3 / (2 * math.sqrt(math.pi)),
                                c1=c_new(1))
    print(res["c_closed_form"], flush=True)

    plan = {"A": dict(target=[0.003, 0.006, 0.012, 0.024, 0.048, 0.096], reps=[2_000_000, 1_000_000, 500_000, 250_000, 250_000, 250_000],
                      brute_sig=[0.0005, 0.002], brute_reps=20_000, brute_batch=40),
            "B": dict(target=[0.003, 0.006, 0.012, 0.024, 0.048, 0.096], reps=[2_000_000, 1_000_000, 500_000, 250_000, 250_000, 250_000],
                      brute_sig=[0.001, 0.004, 0.01], brute_reps=400_000, brute_batch=4_000)}
    cases = []
    for cs in CASES:
        n, m = cs["n"], cs["m"]
        st = c_stats(n, m, rng)
        print(cs["name"], st, flush=True)
        pl = plan[cs["name"]]
        rows = []
        t0 = time.time()
        for tgt, reps in zip(pl["target"], pl["reps"]):
            sg = tgt / st["a_claim"]
            L, C = sim_fast(n, m, sg, reps, rng, batch=50_000 if n <= 1000 else 20_000)
            rows.append(dict(method="fast", sigma=sg, reps=reps, L=float(L.mean()), L_se=float(L.std(ddof=1) / math.sqrt(reps)),
                             C=float(C.mean()), C_se=float(C.std(ddof=1) / math.sqrt(reps)), L_semi=L_semi(n, m, sg)))
            r = rows[-1]
            print(f"  fast σ={sg:.3e} L/σ={r['L']/sg:.3f}±{r['L_se']/sg:.3f} C/σ={r['C']/sg:.3f}±{r['C_se']/sg:.3f} "
                  f"semi L/σ={r['L_semi']/sg:.3f} ({time.time()-t0:.0f}s)", flush=True)
        for sg in pl["brute_sig"]:
            L, C = sim_brute(n, m, sg, pl["brute_reps"], rng, pl["brute_batch"])
            Lf, Cf = sim_fast(n, m, sg, pl["brute_reps"], rng, batch=20_000)
            rows.append(dict(method="brute_vs_fast", sigma=sg, reps=pl["brute_reps"],
                             L=float(L.mean()), L_se=float(L.std(ddof=1) / math.sqrt(L.size)),
                             C=float(C.mean()), C_se=float(C.std(ddof=1) / math.sqrt(C.size)),
                             L_fast=float(Lf.mean()), L_fast_se=float(Lf.std(ddof=1) / math.sqrt(Lf.size)),
                             C_fast=float(Cf.mean()), C_fast_se=float(Cf.std(ddof=1) / math.sqrt(Cf.size)),
                             L_semi=L_semi(n, m, sg)))
            r = rows[-1]
            print(f"  brute σ={sg}: L {r['L']:.4f}±{r['L_se']:.4f} fast {r['L_fast']:.4f}±{r['L_fast_se']:.4f} semi {r['L_semi']:.4f} | "
                  f"C {r['C']:.4f}±{r['C_se']:.4f} fast {r['C_fast']:.4f}±{r['C_fast_se']:.4f} ({time.time()-t0:.0f}s)", flush=True)
        fr = [r for r in rows if r["method"] == "fast"]
        sig = np.array([r["sigma"] for r in fr])
        yL = np.array([r["L"] for r in fr]) / sig
        seL = np.array([r["L_se"] for r in fr]) / sig
        a, a_se, beta, chi2, dof = wls_intercept(sig, yL, seL, deg=2)
        a1, a1_se, beta1, chi21, dof1 = wls_intercept(sig[:4], yL[:4], seL[:4], deg=1)
        yC = np.array([r["C"] for r in fr]) / sig
        seC = np.array([r["C_se"] for r in fr]) / sig
        aC, aC_se, betaC, chi2C, dofC = wls_intercept(sig, yC, seC, deg=1)
        fit = dict(L_quadratic=dict(a=a, se=a_se, beta=beta, chi2=chi2, dof=dof),
                   L_linear_first4=dict(a=a1, se=a1_se, beta=beta1, chi2=chi21, dof=dof1),
                   C_linear=dict(a=aC, se=aC_se, beta=betaC, chi2=chi2C, dof=dofC),
                   z_claim=(a - st["a_claim"]) / a_se, z_plugin=(a - st["a_plugin"]) / a_se,
                   z_old=(a - st["a_old"]) / a_se,
                   zC_claim=(aC - st["a_claim"]) / aC_se, zC_plugin=(aC - st["a_plugin"]) / aC_se,
                   b_fit=-beta[1], b_pred=st["b_pred"])
        print(" fit", fit, flush=True)
        cases.append(dict(name=cs["name"], stats=st, rows=rows, fit=fit))
    res["cases"] = cases

    # threshold scan
    fine = np.unique(np.concatenate([[0.0], np.geomspace(1e-6, 0.16, 300), np.linspace(0.16, 1.0, 43)]))
    Fv = np.array([0.0] + [exact_quantities(K, float(s))["F"] for s in fine[1:]])
    thr = []
    for cs, cc in zip(CASES, cases):
        n, m = cs["n"], cs["m"]
        st = cc["stats"]
        Lv = np.array([0.0] + [L_semi(n, m, float(s)) for s in fine[1:]])
        lam0 = (K - 1) / (SQ2PI * m * st["E_c_R"])
        lam_plug = (K - 1) / (SQ2PI * m * st["c_plugin"])
        lam_old = (K - 1) / (m * st["c_old_plugin"])
        lams = sorted(set([0.9 * lam0, 0.97 * lam0, 0.995 * lam0, 1.005 * lam0, 1.03 * lam0, 1.1 * lam0,
                           lam_plug, 0.5 * (lam0 + lam_plug)]))
        out = []
        for lam in lams:
            Wv = lam * Lv - Fv
            i = int(np.argmax(Wv))
            out.append(dict(lam=lam, ratio=lam / lam0, sigma_star=float(fine[i]), W_star=float(Wv[i]),
                            claim_positive=bool(lam * m * st["E_c_R"] > (K - 1) / SQ2PI),
                            plugin_positive=bool(lam * m * st["c_plugin"] > (K - 1) / SQ2PI)))
        # numerical right derivative, confirms L_semi'(0) matches a_claim
        h = np.array([1e-6, 2e-6, 4e-6])
        Lh = np.array([L_semi(n, m, float(x)) for x in h])
        thr.append(dict(name=cs["name"], lam0=lam0, lam_plugin=lam_plug, lam_old=lam_old,
                        scan=out, L_semi_slope_at_1e6=(Lh / h).tolist()))
        print(cs["name"], "λ0", lam0, "λ_plug", lam_plug, "λ_old", lam_old, flush=True)
        for o in out:
            print("   ", o, flush=True)
        print("   L_semi/σ at σ=1e-6,2e-6,4e-6:", (Lh / h).tolist(), "a_claim", st["a_claim"], flush=True)
    res["threshold"] = thr
    with open(os.path.join(OUT, "e26.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
