"""K3: recompute the communication cost C (K 5/8 × 8 σ levels) and its order in small σ, following E03 report §1. Writes out/k3.json."""
import json
import os

import numpy as np

from e07lib import *

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
res = dict(checks={}, C={}, slopes={})
x = positions()


def check(name, ok, **info):
    res["checks"][name] = dict(pass_=bool(ok), **info)
    print(("PASS " if ok else "FAIL ") + name, info)


# 1. Main table: main listener, per-utterance jitter (analytic, no sampling) and between speakers (this implementation draws its own 50 speakers, seeds 0–4)
for K in (5, 8):
    mse0 = comm_cost(pbar_jitter(x, K, 0.0), x, K)[0]
    for sigma in SIGMAS_ALL:
        mse_j, succ_j, _ = comm_cost(pbar_jitter(x, K, sigma), x, K)
        cb = []
        for seed in range(5):
            cb.append(comm_cost(pbar_between(speaker_boundaries(seed, K, sigma), x, K), x, K)[0] / mse0 - 1)
        res["C"][f"K{K}_s{sigma}"] = dict(
            K=K, sigma=sigma, mse_jitter=mse_j, C_jitter=mse_j / mse0 - 1,
            succ_jitter={str(t): v for t, v in succ_j.items()},
            C_between_mean=float(np.mean(cb)), C_between_sd=float(np.std(cb, ddof=1)), C_between_seeds=cb)

# 2. Verification
check("V1 σ=0 MSE K=5", abs(comm_cost(pbar_jitter(x, 5, 0), x, 5)[0] - 0.003325) < 1e-9,
      mse=comm_cost(pbar_jitter(x, 5, 0), x, 5)[0])
check("V1 σ=0 MSE K=8", abs(comm_cost(pbar_jitter(x, 8, 0), x, 8)[0] - 0.0013) < 1e-9,
      mse=comm_cost(pbar_jitter(x, 8, 0), x, 8)[0])
for K in (5, 8):
    s = comm_cost(pbar_jitter(x, K, 0), x, K)[1][0.5]
    check(f"V1 σ=0 success rate at tolerance 0.5w = 1 K={K}", s == 1.0, succ=s)
    m = comm_cost(pbar_jitter(x, K, 100.0), x, K)[0]
    check(f"V4 σ=100 MSE≈1/12 K={K}", abs(m - np.var(x)) < 2e-4, mse=m, var_x=float(np.var(x)), one_twelfth=1 / 12)

rng = np.random.default_rng(12345)
n_sim = 200_000
for K, sigma, kind in [(5, 0.1, "jitter"), (5, 0.35, "jitter"), (8, 0.2, "jitter"), (8, 0.75, "jitter"),
                       (5, 0.2, "between"), (5, 0.5, "between"), (8, 0.1, "between"), (8, 1.0, "between")]:
    if kind == "jitter":
        pbar = pbar_jitter(x, K, sigma)
        i = rng.integers(0, N_OBJ, n_sim)
        b = nominal_bounds(K)[None, :] + sigma / K * rng.standard_normal((n_sim, K - 1))
        k = (b <= x[i, None]).sum(1)
    else:
        bounds = speaker_boundaries(0, K, sigma)
        pbar = pbar_between(bounds, x, K)
        i = rng.integers(0, N_OBJ, n_sim)
        sp = rng.integers(0, N_SPK, n_sim)
        k = words_for(bounds, x)[sp, i]
    mse, _, xhat = comm_cost(pbar, x, K)
    e2 = (xhat[k] - x[i]) ** 2
    z = (e2.mean() - mse) / (e2.std() / np.sqrt(n_sim))
    check(f"V2 exact expectation ≈ simulation {kind} K={K} σ={sigma}", abs(z) < 4, analytic=mse, sim=float(e2.mean()), z=float(z))

# Per-utterance jitter: analytic Poisson-binomial distribution vs frequencies from drawing boundaries each time
for K, sigma in [(5, 0.35), (8, 0.75)]:
    pb = pbar_jitter(x, K, sigma)
    worst = 0.0
    for i in (3, 19, 20, 41, 62, 87):
        b = nominal_bounds(K)[None, :] + sigma / K * rng.standard_normal((100_000, K - 1))
        freq = np.bincount((b <= x[i]).sum(1), minlength=K) / 100_000
        se = np.sqrt(np.maximum(pb[i] * (1 - pb[i]), 1e-12) / 100_000)
        worst = max(worst, float(np.max(np.abs(freq - pb[i]) / se)))
    check(f"V3 Poisson-binomial = sampled frequencies K={K} σ={sigma}", worst < 5, max_abs_z=worst)

# 3. Order in small σ: continuous grid of 10,000 points, σ at 9 geometrically spaced values in 0.01–0.05, log-log least-squares slope
xg = positions(10_000)
sig = np.geomspace(0.01, 0.05, 9)
sig_alt = np.geomspace(0.005, 0.02, 9)
for K in (5, 8):
    mse0 = comm_cost(pbar_jitter(xg, K, 0.0), xg, K)[0]

    def curves(ss):
        d, f = [], []
        for s in ss:
            m, succ, _ = comm_cost(pbar_jitter(xg, K, s), xg, K)
            d.append(m - mse0)
            f.append(1 - succ[0.5])
        return np.array(d), np.array(f)

    d, f = curves(sig)
    da, fa = curves(sig_alt)
    res["slopes"][f"K{K}"] = dict(
        sigma=sig.tolist(), dmse=d.tolist(), fail_05w=f.tolist(),
        slope_dmse=float(np.polyfit(np.log(sig), np.log(d), 1)[0]),
        slope_fail=float(np.polyfit(np.log(sig), np.log(f), 1)[0]),
        local_slope_dmse=np.diff(np.log(d)).__truediv__(np.diff(np.log(sig))).tolist(),
        local_slope_fail=np.diff(np.log(f)).__truediv__(np.diff(np.log(sig))).tolist(),
        alt_range=[0.005, 0.02],
        alt_slope_dmse=float(np.polyfit(np.log(sig_alt), np.log(da), 1)[0]),
        alt_slope_fail=float(np.polyfit(np.log(sig_alt), np.log(fa), 1)[0]),
        approx_dmse_coef=float(np.mean(d / sig ** 2)) / ((K - 1) / K ** 3),
    )
    print(f"K={K} slope ΔMSE={res['slopes'][f'K{K}']['slope_dmse']:.4f} "
          f"slope fail={res['slopes'][f'K{K}']['slope_fail']:.4f} "
          f"(alt {res['slopes'][f'K{K}']['alt_slope_dmse']:.4f}, {res['slopes'][f'K{K}']['alt_slope_fail']:.4f})")

for k, v in res["C"].items():
    print(k, f"C_jitter={v['C_jitter']:.4f} C_between={v['C_between_mean']:.4f}±{v['C_between_sd']:.4f}")
json.dump(res, open(os.path.join(OUT, "k3.json"), "w"), ensure_ascii=False, indent=1)
print("ALL CHECKS PASS" if all(c["pass_"] for c in res["checks"].values()) else "SOME CHECK FAIL")
