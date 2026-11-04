#!/usr/bin/env python3
"""E20 judgement by frozen.json criteria (written before any E20 run; trial-run on E15 results).
Usage: python3 judge.py <results dir> [<out.json>] [--trial]
--trial: seed/language counts are compared as fractions of what is present (E15 has 3 seeds, 20 languages);
otherwise the run must be complete (10 toy seeds per cell, 92 languages)."""
import glob, json, os, sys
import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
FZ = json.load(open(os.path.join(HERE, "frozen.json")))
C, A = FZ["criteria"], FZ["criteria"]["alpha"]

def load(d):
    return [json.loads(l) for f in sorted(glob.glob(os.path.join(d, "slot*.jsonl"))) for l in open(f)]

def judge(rs, trial=False):
    toy = [r for r in rs if r["unit"] == "toy" and r.get("words", "new") == "new"]
    wcs = sorted([r for r in rs if r["unit"] == "wcs"], key=lambda r: r["lang"])
    out, checks = {}, []
    def check(name, value, ok, note=""):
        checks.append(dict(criterion=name, value=value, passed=bool(ok), note=note))
    n_target = C["n_toy_seeds"]
    def max_ok(count, n, lim):        # "at most lim of n_target"
        return count / n <= lim / n_target if trial else (n == n_target and count <= lim)
    def min_ok(count, n, lim):
        return count / n >= lim / n_target if trial else (n == n_target and count >= lim)
    # ---------- toy ----------
    cell = lambda K, s: sorted([r for r in toy if r["K"] == K and abs(r["sigma"] - s) < 1e-9], key=lambda r: r["seed"])
    exc = [r["excess"] for r in toy if any(abs(r["sigma"] - s) < 1e-9 for s in C["V0_toy_excess_sigmas"])]
    v = float(np.median(exc)) if exc else float("nan")
    check("V0 toy excess median (sigma 0.35, 0.75)", v, v <= C["V0_toy_excess_median_max"], f"<= {C['V0_toy_excess_median_max']}")
    for K in (5, 8):
        base = {r["seed"]: r for r in toy if r["K"] == K}          # floors do not depend on sigma: one per seed
        for tag, key in (("V1 random init", "rand0_p"), ("V2 pretrained, not fine-tuned", "pre0_p")):
            n = len(base); k = int(sum(r[key] < A for r in base.values()))
            check(f"{tag}, toy K={K}", f"{k}/{n}", max_ok(k, n, C["V1_V2_toy_max_sig_per_K"]), f"<= {C['V1_V2_toy_max_sig_per_K']}/10")
        c0 = cell(K, 0.0); k = int(sum(r["lm_p"] < A for r in c0))
        check(f"P1 sigma=0, K={K}", f"{k}/{len(c0)}", max_ok(k, len(c0), C["P1_sigma0_max_sig_per_K"]), f"<= {C['P1_sigma0_max_sig_per_K']}/10")
        for s in C["P2_sigmas"]:
            cs = cell(K, s); k = int(sum(r["lm_p"] < A for r in cs))
            check(f"P2 sigma={s}, K={K}", f"{k}/{len(cs)}", min_ok(k, len(cs), C["P2_min_sig_per_K"]), f">= {C['P2_min_sig_per_K']}/10")
        means = {s: float(np.mean([r["lm_rsa_between"] for r in cell(K, s)])) for s in (0.0, 0.1, 0.35, 0.75) if cell(K, s)}
        out[f"toy_means_K{K}"] = means
        ok = all(s in means for s in (0.0, 0.35, 0.75)) and means[0.0] < means[0.35] < means[0.75]
        check(f"P3 monotone, K={K}", {str(s): round(m, 4) for s, m in means.items()}, ok, "sigma0 < 0.35 < 0.75")
    # ---------- WCS ----------
    if wcs:
        n = len(wcs)
        frac = lambda k: k / n
        full = trial or n == C["n_wcs_langs"]
        ex = float(np.median([np.mean([t["excess"] for t in r["train"]["R"]]) for r in wcs]))
        check("V0 WCS R excess median", ex, ex <= C["V0_wcs_R_excess_median_max"], f"<= {C['V0_wcs_R_excess_median_max']}")
        for tag, key, lim in (("V1 random init, WCS", "lm_rand0_p", C["V1_V2_wcs_max_sig_frac"]),
                              ("V2 pretrained, not fine-tuned, WCS", "lm_pre0_p", C["V1_V2_wcs_max_sig_frac"]),
                              ("V3 M corpus, WCS", "lm_M_p", C["V3_wcs_M_max_sig_frac"])):
            if not all(key in r for r in wcs):
                check(tag, "n/a", False, "not in results"); continue
            k = int(sum(r[key] < A for r in wcs))
            check(tag, f"{k}/{n}", full and frac(k) <= lim, f"<= {lim:.0%} of languages")
        k = int(sum(r["lm_R_p"] < A for r in wcs))
        check("W1 R significant", f"{k}/{n}", full and frac(k) >= C["W1_R_min_sig_frac"], ">= 2/3 of languages")
        d = np.array([r["lm_RminusN"] for r in wcs])
        dz = d[np.abs(d) > 1e-12]
        wp = float(wilcoxon(dz, alternative="greater").pvalue) if len(dz) else float("nan")
        w2 = C["W2_RminusN"]
        pos = int(np.sum(d > 0))
        check("W2 R-N median", float(np.median(d)), full and np.median(d) > w2["median_gt"], "> 0")
        check("W2 R-N positive", f"{pos}/{n}", full and pos / n >= w2["min_pos_frac"], ">= 75% of languages")
        check("W2 R-N Wilcoxon one-sided", wp, full and wp < w2["wilcoxon_one_sided_max"], "< .01")
        out["wcs_medians"] = {k: float(np.median([r[k] for r in wcs])) for k in ("lm_R", "lm_N", "lm_M", "lm_pre0", "lm_rand0", "lm_Rpost", "lm_RminusN") if k in wcs[0]}
        out["n_wcs_langs"] = n
    validity = all(c["passed"] for c in checks if c["criterion"].startswith("V"))
    main = [c for c in checks if c["criterion"][:2] in ("P1", "P2", "P3", "W1", "W2")]
    out.update(checks=checks, validity_passed=validity, main_passed=all(c["passed"] for c in main),
               confirmed=bool(validity and main and all(c["passed"] for c in main)), trial=trial)
    return out

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    trial = "--trial" in sys.argv
    res = judge(load(args[0]), trial)
    for c in res["checks"]:
        print(f"{'PASS' if c['passed'] else 'FAIL'}  {c['criterion']:<40} {c['value']}  ({c['note']})")
    print(f"validity {res['validity_passed']}  main {res['main_passed']}  confirmed {res['confirmed']}  trial {trial}")
    if len(args) > 1:
        json.dump(res, open(args[1], "w"), indent=1)
