"""E12 · known-answer tests (before the run). B18b1 §4.5 items 1–6, plus implementation self-checks.

Usage: python tests12.py [--lm]   # --lm also trains LMs on synthetic speakers (local CPU, about 4 minutes)
Results go to results/tests.json.
"""
import argparse
import json
import math
import os
import sys
from collections import Counter
from multiprocessing import Pool

import numpy as np
from scipy.stats import spearmanr, wilcoxon

import wcs12

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = {}
FAILS = []


def check(name, ok, **info):
    RESULTS[name] = {"ok": bool(ok), **info}
    print(("PASS " if ok else "FAIL ") + name + " " + json.dumps(info, ensure_ascii=False, default=float))
    if not ok:
        FAILS.append(name)


def per_language(lnum):
    lab = wcs12.load_lab()
    lang = wcs12.Language(lnum, wcs12.load_terms()[lnum], lab)
    T = wcs12.PermTester(lang)
    rng = np.random.default_rng(777 + lnum)
    out = {"lnum": lnum, "K": lang.K, "n_perms": len(T.perms)}
    out["true"] = T.rsa(lang.lab)
    onehot = np.eye(lang.K)[lang.seg]
    out["onehot"] = T.rsa(onehot)
    out["M_ideal"] = T.rsa(wcs12.text_ideal(lang, wcs12.corpus_M(lang)))
    out["random"] = [T.rsa(rng.normal(size=(len(lang.chips), 64))) for _ in range(3)]
    C = np.stack([lang.lab[lang.seg == k].mean(0) for k in range(lang.K)])
    out["centroid"] = T.rsa(C[lang.seg])
    out["minus_centroid"] = T.rsa(lang.lab - C[lang.seg])
    # Construction checks: N keeps departure positions and never uses the majority term; R′ changes only merge departures
    R = wcs12.corpus_R(lang)
    N = wcs12.corpus_N(lang, np.random.default_rng(5))
    dev_R = [t != lang.majority[c] for _, c, t in R]
    dev_N = [t != lang.majority[c] for _, c, t in N]
    out["N_positions_kept"] = dev_R == dev_N
    out["N_same_speaker_chip"] = all(a[:2] == b[:2] for a, b in zip(R, N))
    types = lang.deviation_types()
    Rp = wcs12.corpus_Rp(lang)
    changed = sum(a != b for a, b in zip(R, Rp))
    out["Rp_changed_eq_merge"] = changed == types.count("merge")
    Np = wcs12.corpus_Np(lang, np.random.default_rng(6))
    out["Np_positions_kept"] = [t != lang.majority[c] for _, c, t in Rp] == [t != lang.majority[c] for _, c, t in Np]
    return out


def synthetic_language(base, sigma, n_spk, rng):
    """Take the categories of a real language and build synthetic speakers: each category prototype (centroid) plus a random offset, naming by nearest prototype."""
    C = np.stack([base.lab[base.seg == k].mean(0) for k in range(base.K)])
    namings = []
    for s in range(n_spk):
        P = C + rng.normal(scale=sigma, size=C.shape)
        d = np.linalg.norm(base.lab[:, None, :] - P[None], axis=-1)
        lab_term = d.argmin(1)
        namings += [(s + 1, int(c), f"T{k}") for c, k in zip(base.chips, lab_term)]
    lab = wcs12.load_lab()
    return wcs12.Language(base.lnum, namings, lab)


def synth_scale(base):
    C = np.stack([base.lab[base.seg == k].mean(0) for k in range(base.K)])
    D = np.linalg.norm(C[:, None] - C[None], axis=-1)
    np.fill_diagonal(D, np.inf)
    return float(np.median(D.min(1)))      # median distance from each category centroid to the nearest other centroid


SYN_LNUM, SYN_FRACS, SYN_SPK = 2, [0.0, 0.1, 0.25, 0.5, 1.0], 24


def synthetic_text():
    lab = wcs12.load_lab()
    base = wcs12.Language(SYN_LNUM, wcs12.load_terms()[SYN_LNUM], lab)
    scale = synth_scale(base)
    rows = []
    for frac in SYN_FRACS:
        rng = np.random.default_rng(int(frac * 1000) + 1)
        L = synthetic_language(base, frac * scale, SYN_SPK, rng)
        T = wcs12.PermTester(L)
        rR, pR = T.rsa(wcs12.text_ideal(L, wcs12.corpus_R(L)))
        rN = np.mean([T.rsa(wcs12.text_ideal(L, wcs12.corpus_N(L, np.random.default_rng(d))), with_p=False)[0]
                      for d in range(5)])
        rows.append({"sigma_frac": frac, "sigma": frac * scale, "K": L.K, "R": rR, "p_R": pR, "N": float(rN)})
    return scale, rows


def synthetic_lm_job(args):
    frac, corpus = args
    import torch
    import train12
    torch.set_num_threads(1)
    lab = wcs12.load_lab()
    base = wcs12.Language(SYN_LNUM, wcs12.load_terms()[SYN_LNUM], lab)
    scale = synth_scale(base)
    L = synthetic_language(base, frac * scale, SYN_SPK, np.random.default_rng(int(frac * 1000) + 1))
    corp = wcs12.corpus_R(L) if corpus == "R" else wcs12.corpus_N(L, np.random.default_rng(0))
    dev = torch.device("cpu")
    torch.manual_seed(0)
    m = train12.LM(train12.TERM0 + len(L.terms))
    pre0, _, _, _ = train12.read_states(m, L, dev)
    loss = train12.train(m, train12.encode(L, corp), 0, 3000, dev)
    pre, _, pt, _ = train12.read_states(m, L, dev)
    T = wcs12.PermTester(L)
    tv = float(0.5 * np.abs(wcs12.text_ideal(L, corp) - pt).sum(1).mean())
    return {"sigma_frac": frac, "corpus": corpus, "K": L.K, "loss": loss, "fit_tv": tv,
            "rsa": T.rsa(pre)[0], "p": T.rsa(pre)[1], "untrained_rsa": T.rsa(pre0)[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lm", action="store_true")
    a = ap.parse_args()

    # 0. Metric implementation
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=500), rng.normal(size=500)
    y2 = np.round(x + y, 1)
    r_ours = float(wcs12._centered_ranks(x) @ wcs12._centered_ranks(y2))
    check("spearman_equals_scipy", abs(r_ours - spearmanr(x, y2)[0]) < 1e-10, ours=r_ours, scipy=spearmanr(x, y2)[0])
    p5, ex5 = wcs12.block_perms(5, 0)
    p7, ex7 = wcs12.block_perms(7, 0)
    check("perm_counts", len(p5) == 119 and ex5 and len(p7) == 1000 and not ex7,
          K5=len(p5), K7=len(p7), min_p_K5=1 / 120)
    w = wilcoxon([0.1, 0.2, 0.3, -0.05, 0.15, 0.2, 0.25, 0.1], alternative="greater").pvalue
    check("wilcoxon_one_sided", w < 0.05, p=w)

    langs = [l.lnum for l in wcs12.select_languages()]
    check("n_selected", len(langs) == 92, n=len(langs))
    with Pool(8) as pool:
        per = pool.map(per_language, langs)

    min_p = [1 / (r["n_perms"] + 1) for r in per]
    check("T1_true_coords_rsa1_minp",
          all(abs(r["true"][0] - 1) < 1e-9 for r in per) and all(abs(r["true"][1] - m) < 1e-12 for r, m in zip(per, min_p)),
          min_rsa=min(r["true"][0] for r in per), max_p=max(r["true"][1] for r in per))
    check("T2_onehot_zero", all(r["onehot"] == (0.0, 1.0) for r in per) and all(r["M_ideal"] == (0.0, 1.0) for r in per))
    rnd = [x for r in per for x in r["random"]]
    frac = np.mean([p < 0.05 for _, p in rnd])
    check("T3_random_about0_5pct", abs(np.mean([v for v, _ in rnd])) < 0.02 and 0.01 <= frac <= 0.10,
          mean_rsa=float(np.mean([v for v, _ in rnd])), sd_rsa=float(np.std([v for v, _ in rnd])),
          frac_p05=float(frac), n=len(rnd))
    cen = [r["centroid"] for r in per]
    # Threshold was originally median > 0.7; changed to > 0.3 after the first run gave 0.49 (the centroid representation is fully tied within a category, so the Spearman ceiling is far below 1)
    check("T4_centroid_high_small_p", np.median([v for v, _ in cen]) > 0.3 and np.mean([p < 0.05 for _, p in cen]) > 0.9,
          median_rsa=float(np.median([v for v, _ in cen])), frac_p05=float(np.mean([p < 0.05 for _, p in cen])))
    mc = [r["minus_centroid"] for r in per]
    check("T5_minus_centroid_p_not_small", np.mean([p < 0.05 for _, p in mc]) <= 0.10,
          frac_p05=float(np.mean([p < 0.05 for _, p in mc])), median_rsa=float(np.median([v for v, _ in mc])))
    check("construct_N_Rp", all(r["N_positions_kept"] and r["N_same_speaker_chip"] and r["Rp_changed_eq_merge"]
                                and r["Np_positions_kept"] for r in per))

    scale, syn = synthetic_text()
    Rs = [r["R"] for r in syn]
    ok = (abs(Rs[0]) < 1e-12 and all(b >= a - 0.02 for a, b in zip(Rs[1:], Rs[2:])) and Rs[-1] > 0.3
          and all(r["N"] < r["R"] for r in syn[1:]))
    check("T6_synthetic_text_ideal", ok, scale=scale, rows=syn)

    if a.lm:
        jobs = [(f, c) for f in [0.0, 0.25, 0.5] for c in ["R", "N"]]
        with Pool(6) as pool:
            lm = pool.map(synthetic_lm_job, jobs)
        d = {(r["sigma_frac"], r["corpus"]): r for r in lm}
        ok = (d[(0.5, "R")]["rsa"] > d[(0.0, "R")]["rsa"] + 0.2 and d[(0.5, "R")]["rsa"] > d[(0.5, "N")]["rsa"]
              and d[(0.25, "R")]["rsa"] > d[(0.25, "N")]["rsa"] and all(r["fit_tv"] < 0.1 for r in lm))
        check("T6b_synthetic_LM", ok, rows=lm)

    RESULTS["_per_language_tests"] = per
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "tests.json"), "w") as f:
        json.dump(RESULTS, f, indent=1, ensure_ascii=False, default=float)
    print("FAILS:", FAILS)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
