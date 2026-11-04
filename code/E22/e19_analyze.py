"""E22 · E19 re-check judgement: by the frozen criteria of B18d9 section 2.

Usage: python e19_analyze.py --res DIR --out e19_summary.json [--procs 16] [--nperm 1000]
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
from scipy.stats import wilcoxon

from common import FROZEN_LANGS, SegTest, ToyTest, edist, load_langs

LEARNERS = ["tf4-128", "tf6-256", "lstm2-256"]
SIGMAS = (0.0, 0.1, 0.35, 0.75)
SEEDS = [10, 11]
G_LANGS = None


def toy_task(args):
    learner, res, nperm = args
    z = np.load(os.path.join(res, f"{learner}_toy.npz"))
    keys, tr, un, ex = z["keys"], z["trained"], z["untrained"], z["excess"]
    rows = []
    tests = {K: ToyTest(K) for K in (5, 8)}
    for i, (K, s, seed) in enumerate(keys):
        K, seed = int(K), int(seed)
        r, p = tests[K].test(edist(tr[i]), nperm=nperm, seed=seed)
        ru, pu = tests[K].test(edist(un[i]), nperm=nperm, seed=seed) if s == 0 else (None, None)
        rows.append(dict(K=K, sigma=float(s), seed=seed, rsa=r, p=p, rsa_untrained=ru, p_untrained=pu,
                         excess=float(ex[i])))
    # the untrained networks for all sigma of the same (K, seed) share one initialization
    for K in (5, 8):
        for seed in range(10, 20):
            idx = [i for i, k in enumerate(keys) if int(k[0]) == K and int(k[2]) == seed]
            assert all(np.array_equal(un[idx[0]], un[j]) for j in idx[1:])
    return learner, rows


def wcs_task(args):
    learner, res, l, nperm = args
    L = G_LANGS[l]
    S = SegTest(L.lab, L.maj)
    D = {}
    per_seed = {}
    for c in ("R", "M", "N"):
        Ds = []
        for seed in SEEDS:
            z = np.load(os.path.join(res, f"{learner}_wcs_{c}_s{seed}.npz"))
            Ds.append(edist(z[f"tr_{l}"]))
            if c == "R":
                D.setdefault("U", []).append(edist(z[f"un_{l}"]))
        D[c] = Ds
        per_seed[c] = [S.rsa_dist(x) for x in Ds]
    avg = {c: np.mean(D[c], axis=0) for c in ("R", "M", "N", "U")}
    names = ["R", "M", "N", "U"]
    tested = S.test_many([avg[c] for c in names], nperm=nperm, seed=l)
    out = dict(lang=l, K=L.K)
    for c, (r, p) in zip(names, tested):
        out[f"rsa_{c}"], out[f"p_{c}"] = r, p
    out["rsa_seed_R"], out["rsa_seed_N"], out["rsa_seed_M"] = per_seed["R"], per_seed["N"], per_seed["M"]
    out["RmN"] = float(np.mean(np.array(per_seed["R"]) - np.array(per_seed["N"])))
    return learner, out


def init_pool(langs):
    global G_LANGS
    G_LANGS = langs


def judge_toy(rows):
    out, ok = {}, True
    for K in (5, 8):
        sub = {s: [r for r in rows if r["K"] == K and r["sigma"] == s] for s in SIGMAS}
        n_sig = {s: sum(r["p"] < .05 for r in sub[s]) for s in SIGMAS}
        mean = {s: float(np.mean([r["rsa"] for r in sub[s]])) for s in SIGMAS}
        n_un = sum(r["p_untrained"] < .05 for r in sub[0.0])
        P1 = n_sig[0.0] <= 2
        P2 = n_sig[0.35] >= 8 and n_sig[0.75] >= 8
        P3 = mean[0.0] < mean[0.35] < mean[0.75]
        V = n_un <= 2
        out[f"K{K}"] = dict(n_sig={str(s): n_sig[s] for s in SIGMAS}, mean_rsa={str(s): mean[s] for s in SIGMAS},
                            untrained_sig=n_un,
                            untrained_mean=float(np.mean([r["rsa_untrained"] for r in sub[0.0]])),
                            excess_median={str(s): float(np.median([r["excess"] for r in sub[s]])) for s in SIGMAS},
                            P1=P1, P2=P2, P3=P3, valid=V)
        ok = ok and P1 and P2 and P3
    return out, ok


def judge_wcs(rows):
    n = len(rows)
    f = lambda c: sum(r[f"p_{c}"] < .05 for r in rows)
    d = np.array([r["RmN"] for r in rows])
    W1 = f("R") >= 2 * n / 3
    wp = float(wilcoxon(d, alternative="greater").pvalue)
    W2 = bool(np.median(d) > 0 and np.mean(d > 0) >= .75 and wp < .01)
    valid = f("U") <= 0.10 * n and f("M") <= 0.10 * n
    return dict(n=n, R_sig=f("R"), N_sig=f("N"), M_sig=f("M"), U_sig=f("U"),
                R_median_rsa=float(np.median([r["rsa_R"] for r in rows])),
                N_median_rsa=float(np.median([r["rsa_N"] for r in rows])),
                RmN_median=float(np.median(d)), RmN_pos=float(np.mean(d > 0)), RmN_wilcoxon_p=wp,
                RmN_avgmat_median=float(np.median([r["rsa_R"] - r["rsa_N"] for r in rows])),
                W1=bool(W1), W2=W2, valid=bool(valid)), bool(W1 and W2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--nperm", type=int, default=1000)
    ap.add_argument("--learners", default=",".join(LEARNERS))
    ap.add_argument("--langs", type=int, default=92)
    args = ap.parse_args()
    learners = args.learners.split(",")
    lang_ids = FROZEN_LANGS[:args.langs]
    langs = load_langs(lang_ids)
    with Pool(args.procs, initializer=init_pool, initargs=(langs,)) as pool:
        toy = dict(pool.map(toy_task, [(l, args.res, args.nperm) for l in learners]))
        wrows = {l: [] for l in learners}
        for learner, row in pool.imap_unordered(wcs_task, [(le, args.res, l, args.nperm)
                                                           for le in learners for l in lang_ids]):
            wrows[learner].append(row)
    summary = {}
    for le in learners:
        tj, tok = judge_toy(toy[le])
        wj, wok = judge_wcs(sorted(wrows[le], key=lambda r: r["lang"]))
        valid = all(tj[k]["valid"] for k in tj) and wj["valid"]
        summary[le] = dict(toy=tj, wcs=wj, pass_main=tok and wok, valid=valid, toy_rows=toy[le],
                           wcs_rows=sorted(wrows[le], key=lambda r: r["lang"]))
    summary["confirmed"] = all(summary[le]["pass_main"] and summary[le]["valid"] for le in learners)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=1, default=float)
    for le in learners:
        s = summary[le]
        print(le, "toy", {k: {kk: s["toy"][k][kk] for kk in ("n_sig", "P1", "P2", "P3", "valid", "untrained_sig")}
                          for k in s["toy"]})
        print(le, "wcs", {k: v for k, v in s["wcs"].items()})
    print("confirmed", summary["confirmed"])


if __name__ == "__main__":
    main()
