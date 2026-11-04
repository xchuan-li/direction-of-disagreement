"""E22 · E20 re-check judgement: E15 REPORT section 5 (V0-V3, P1-P3, W1, W2).

Usage: python e20_analyze.py --res DIR --out e20_summary.json [--procs 16]
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
from scipy.stats import wilcoxon

from common import FROZEN_LANGS, SegTest, ToyTest, edist, load_langs
from plm import SIGMAS

TOY_SEEDS = list(range(10, 20))
WCS_SEEDS = [10, 11, 12]
G_LANGS = None


def _probs(logp):
    p = np.exp(logp - logp.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def toy_task(a):
    res, K, s, seed, nperm = a
    T = ToyTest(K)
    z = np.load(os.path.join(res, f"toy_K{K}_s{int(s * 100):03d}_seed{seed}.npz"))
    reps = {"pre": z["pre"], "post": z["post"], "out": _probs(z["logp"].astype(float))}
    if s == 0.0:
        for k in ("v1_pre", "v2_pre", "v1_post", "v2_post"):
            reps[k] = z[k]
    row = dict(K=K, sigma=s, seed=seed, excess=float(z["excess"]), seconds=float(z["seconds"]))
    for k, X in reps.items():
        row[f"rsa_{k}"], row[f"p_{k}"] = T.test(edist(X), nperm=nperm, seed=seed)
    return row


def wcs_task(a):
    res, l, nperm = a
    L = G_LANGS[l]
    S = SegTest(L.lab, L.maj)
    D, per_seed, exc = {}, {}, {}
    for c in ("R", "M", "N"):
        for seed in WCS_SEEDS:
            z = np.load(os.path.join(res, f"wcs_L{l:03d}_{c}_seed{seed}.npz"))
            for k in ("pre", "post"):
                D.setdefault(f"{c}_{k}", []).append(edist(z[k]))
            D.setdefault(f"{c}_out", []).append(edist(_probs(z["logp"].astype(float))))
            exc.setdefault(c, []).append(float(z["excess"]))
            if c == "R":
                for k in ("v1_pre", "v2_pre", "v1_post", "v2_post"):
                    D.setdefault(k, []).append(edist(z[k]))
    for k in ("R_pre", "N_pre", "M_pre", "R_post", "N_post"):
        per_seed[k] = [S.rsa_dist(x) for x in D[k]]
    names = sorted(D)
    tested = S.test_many([np.mean(D[k], axis=0) for k in names], nperm=nperm, seed=l)
    row = dict(lang=l, K=L.K, excess_R=exc["R"], excess_M=exc["M"], excess_N=exc["N"])
    for k, (r, p) in zip(names, tested):
        row[f"rsa_{k}"], row[f"p_{k}"] = r, p
    row["rsa_seed"] = per_seed
    row["RmN"] = float(np.mean(np.array(per_seed["R_pre"]) - np.array(per_seed["N_pre"])))
    row["RmN_post"] = float(np.mean(np.array(per_seed["R_post"]) - np.array(per_seed["N_post"])))
    return row


def init_pool(langs):
    global G_LANGS
    G_LANGS = langs


def judge(toy, wcs, read="pre"):
    out = {"toy": {}, "wcs": {}}
    main_ok, valid_ok = True, True
    for K in (5, 8):
        sub = {s: [r for r in toy if r["K"] == K and r["sigma"] == s] for s in SIGMAS}
        n_sig = {s: sum(r[f"p_{read}"] < .05 for r in sub[s]) for s in SIGMAS}
        mean = {s: float(np.mean([r[f"rsa_{read}"] for r in sub[s]])) for s in SIGMAS}
        v1 = sum(r[f"p_v1_{read}"] < .05 for r in sub[0.0])
        v2 = sum(r[f"p_v2_{read}"] < .05 for r in sub[0.0])
        P1, P2 = n_sig[0.0] <= 2, n_sig[0.35] >= 8 and n_sig[0.75] >= 8
        P3 = mean[0.0] < mean[0.35] < mean[0.75]
        out["toy"][f"K{K}"] = dict(n_sig={str(s): n_sig[s] for s in SIGMAS}, mean_rsa={str(s): mean[s] for s in SIGMAS},
                                   V1_sig=v1, V2_sig=v2, P1=P1, P2=bool(P2), P3=P3,
                                   excess_median={str(s): float(np.median([r["excess"] for r in sub[s]]))
                                                  for s in SIGMAS})
        main_ok = main_ok and P1 and P2 and P3
        valid_ok = valid_ok and v1 <= 2 and v2 <= 2
    v0_toy = float(np.median([r["excess"] for r in toy if r["sigma"] >= 0.35]))
    n = len(wcs)
    f = lambda k: sum(r[f"p_{k}"] < .05 for r in wcs)
    d = np.array([r["RmN" if read == "pre" else "RmN_post"] for r in wcs])
    wp = float(wilcoxon(d, alternative="greater").pvalue)
    W1 = f(f"R_{read}") >= 2 * n / 3
    W2 = bool(np.median(d) > 0 and np.mean(d > 0) >= .75 and wp < .01)
    v0_wcs = float(np.median([e for r in wcs for e in r["excess_R"]]))
    V = dict(V0_toy_excess_median=v0_toy, V0_wcs_R_excess_median=v0_wcs,
             V0=bool(v0_toy <= 0.01 and v0_wcs <= 0.04),
             V1_wcs_sig=f(f"v1_{read}"), V2_wcs_sig=f(f"v2_{read}"), V3_M_sig=f(f"M_{read}"))
    V["V1V2V3"] = bool(valid_ok and V["V1_wcs_sig"] <= .15 * n and V["V2_wcs_sig"] <= .15 * n
                       and V["V3_M_sig"] <= .15 * n)
    out["wcs"] = dict(n=n, R_sig=f(f"R_{read}"), N_sig=f(f"N_{read}"),
                      R_median_rsa=float(np.median([r[f"rsa_R_{read}"] for r in wcs])),
                      N_median_rsa=float(np.median([r[f"rsa_N_{read}"] for r in wcs])),
                      RmN_median=float(np.median(d)), RmN_pos=float(np.mean(d > 0)), RmN_wilcoxon_p=wp,
                      W1=bool(W1), W2=W2)
    out["validity"] = V
    out["pass_main"] = bool(main_ok and W1 and W2)
    out["valid"] = bool(V["V0"] and V["V1V2V3"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--nperm", type=int, default=1000)
    ap.add_argument("--langs", type=int, default=92)
    args = ap.parse_args()
    lang_ids = FROZEN_LANGS[:args.langs]
    langs = load_langs(lang_ids)
    with Pool(args.procs, initializer=init_pool, initargs=(langs,)) as pool:
        toy = pool.map(toy_task, [(args.res, K, s, seed, args.nperm) for K in (5, 8) for s in SIGMAS
                                  for seed in TOY_SEEDS])
        wcs = sorted(pool.map(wcs_task, [(args.res, l, args.nperm) for l in lang_ids]), key=lambda r: r["lang"])
    summary = {"main_readout_pre_LN": judge(toy, wcs, "pre"), "descriptive_post_LN": judge(toy, wcs, "post")}
    m = summary["main_readout_pre_LN"]
    summary["confirmed"] = bool(m["pass_main"] and m["valid"])
    # descriptive: toy output distribution (renormalized over the K words)
    summary["descriptive_output_toy"] = {
        f"K{K}": {str(s): dict(n_sig=sum(r["p_out"] < .05 for r in toy if r["K"] == K and r["sigma"] == s),
                               mean=float(np.mean([r["rsa_out"] for r in toy if r["K"] == K and r["sigma"] == s])))
                  for s in SIGMAS} for K in (5, 8)}
    summary["toy_rows"], summary["wcs_rows"] = toy, wcs
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=1, default=float)
    print(json.dumps({k: summary[k] for k in ("main_readout_pre_LN", "confirmed")}, indent=1, default=float))


if __name__ == "__main__":
    main()
