"""E18 · Summary: read the three outputs in results/, add slopes, z-scores, the convexity range of F and the fixed-grid threshold,
write summary.json (verdict per item and key numbers)."""
import csv
import json
import math
import os

import numpy as np

from learnability_check import L_grid_semi
from theory_check import exact_quantities

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
SQ2PI = math.sqrt(2 * math.pi)


def main():
    rows = list(csv.DictReader(open(os.path.join(RES, "theory_grid.csv"))))
    mc = json.load(open(os.path.join(RES, "theory_mc.json")))
    lr = json.load(open(os.path.join(RES, "learnability.json")))
    S = dict(task="E18", job="local-E18", independence=(
        "Did not read B18a (motivation and question), code/E17/, code/E03/, the conversation archive, or E03-tradeoff.md in the shared notes; "
        "read paper sections 3.1 and 3.6 and the experiment list (the summary of the E17 row was visible at registration)"))
    comm = {}
    for K in ("5", "8"):
        R = [r for r in rows if r["K"] == K]
        s = np.array([float(r["sigma"]) for r in R])
        g = lambda q: np.array([float(r[q]) for r in R])
        main_ = s <= 0.16 + 1e-12
        fit = lambda v, lo=0.01, hi=0.05: float(np.polyfit(np.log(s[(s >= lo - 1e-12) & (s <= hi + 1e-12)]),
                                                       np.log(v[(s >= lo - 1e-12) & (s <= hi + 1e-12)]), 1)[0])
        e, C, F, dM, fme = g("e"), g("C"), g("F"), g("dMSE"), g("F_minus_e")
        flip2, far = g("p_flip2"), g("e_far")
        # Lemma 2: slope of ln P against 1/sigma^2 (the adjacent pair with the smallest sigma among points with values > 1e-300)
        def exp_rate(v):
            ok = np.where(v > 1e-300)[0]
            i, j = ok[0], ok[1]
            return float((math.log(v[j]) - math.log(v[i])) / (1 / s[j] ** 2 - 1 / s[i] ** 2))
        comm[K] = dict(
            sigma_range=[float(s[main_].min()), float(s[main_].max())],
            e_ratio_stated_minmax=[float((e / g("e_stated"))[main_].min()), float((e / g("e_stated"))[main_].max())],
            e_loglog_slope_0p01_0p05=fit(e),
            C_ratio_stated_minmax=[float((C / g("C_stated"))[main_].min()), float((C / g("C_stated"))[main_].max())],
            C_ratio_mine_maxdev=float(np.abs(C / g("C_mine") - 1)[main_].max()),
            dMSE_loglog_slope_0p01_0p05=fit(dM),
            F_over_e_at_0p005=float(F[0] / e[0]), F_over_e_at_0p16=float(F[main_][-1] / e[main_][-1]),
            F_loglog_slope_0p01_0p05=fit(F),
            F_minus_e_over_wsig2_half_at_0p005=float(fme[0] / g("F_minus_e_mine")[0]),
            F_minus_e_over_wsig2_half_at_0p16=float(fme[main_][-1] / g("F_minus_e_mine")[main_][-1]),
            F_minus_e_loglog_slope_0p01_0p05=fit(fme),
            p_flip2_at_0p16=float(flip2[main_][-1]), p_far_at_0p16=float(far[main_][-1]),
            p_flip2_rate_vs_inv_sigma2=exp_rate(flip2), p_far_rate_vs_inv_sigma2=exp_rate(far),
        )
    S["communication"] = comm
    S["monte_carlo"] = mc

    # convexity of F: where the second difference first turns negative on sigma in (0,1]
    conv = {}
    for K in (5, 8):
        sg = np.linspace(0.005, 1.0, 200)
        F = np.array([exact_quantities(K, float(x))["F"] for x in sg])
        sec = np.diff(F, 2)
        neg = np.where(sec < 0)[0]
        conv[K] = dict(F_convex_until_sigma=float(sg[neg[0] + 1]) if neg.size else None,
                       F_at_that_sigma=float(F[neg[0] + 1]) if neg.size else None)
    S["F_convexity"] = conv

    # Lemma 5: z-scores of simulation vs semi-exact
    z = []
    for r in lr["lemma5"]:
        if r["sim_se"] > 0:
            z.append((r["sim"] - r["multi"]) / r["sim_se"])
    z = np.array(z)
    S["lemma5"] = dict(c=lr["c"], rows=lr["lemma5"], z_sim_vs_multi=dict(
        n=int(z.size), max_abs=float(np.abs(z).max()), chi2=float(np.sum(z ** 2)),
        n_abs_gt2=int(np.sum(np.abs(z) > 2))),
        max_abs_multi_minus_stated=float(max(abs(r["multi"] - r["stated"]) for r in lr["lemma5"])),
        grid=lr["grid"])

    # Proposition in the fixed-grid world: threshold of W = lambda L_grid - C is lambda_grid = min_sigma C/L_grid (K=5)
    gw = {}
    for K in (5, 8):
        sg = np.concatenate([np.geomspace(1e-4, 0.005, 30), np.linspace(0.0055, 0.05, 90)])
        Lg = np.array([L_grid_semi(K, float(x)) for x in sg])
        Cg = np.array([exact_quantities(K, float(x))["C"] for x in sg])
        ok = Lg > 1e-12
        ratio = Cg[ok] / Lg[ok]
        i = int(np.argmin(ratio))
        gw[K] = dict(lambda_threshold=float(ratio[i]), at_sigma=float(sg[ok][i]),
                     L_grid_at_1e_4=float(Lg[0]), note=("below this lambda, sigma*=0" if Lg[0] < 1e-6 else
                                                        "as sigma->0+, L jumps to a positive value, so sigma*>0 for any lambda>0"))
    S["grid_world_proposition"] = gw
    S["proposition"] = lr["proposition"]

    S["verdicts"] = {
        "lemma1": "Holds. The error term is in fact exponentially small (relative difference <= 3e-6 for sigma <= 0.16).",
        "lemma2": "Holds. P(>=2 boundaries flip) ~ exp(-1/(4 sigma^2)), P(word differs from nominal by >=2) ~ exp(-1/(2 sigma^2)); two flips in opposite directions cancel, so the wording should be \"named with a word two or more segments away\".",
        "lemma3": "Holds; must state that the population is infinite. Next term -w^3 sigma^4/2, i.e. C=[12(K-1)sigma^2-6sigma^4]/K; with a finite population of S speakers E[dMSE] ~ (K-1)w^3 sigma^2 (1-1/(2S)).",
        "lemma4": "Holds. F-e = w sigma^2/2 + w sigma^3/(4 sqrt(2 pi)) + ..., coming from the decoding points of the two end words moving inward.",
        "lemma5": "Holds with added conditions: object positions have a density (fails on a fixed grid), infinitely many speakers (for S=50 replace c by E[c(D)] ~ c(50)), L_n is an expectation; exact slope 2mwE[c~(R)].",
        "proposition": "Holds under the conditions of Lemma 5; sigma* is small (about 0.04 at lambda=1); fails for small lambda in the fixed-grid world.",
        "corollary": "Does not hold (constant). Should be lambda*m*c(n/m) > (K-1)/sqrt(2 pi); the stated threshold is sqrt(2 pi) ~ 2.51 times too high. The \"only if\" direction needs F convex on the range F <= lambda, which holds numerically.",
    }
    with open(os.path.join(HERE, "summary.json"), "w") as f:
        json.dump(S, f, indent=1, ensure_ascii=False)
    print(json.dumps(dict(communication=comm, F_convexity=conv, grid=gw,
                          z=S["lemma5"]["z_sim_vs_multi"],
                          maxdiff=S["lemma5"]["max_abs_multi_minus_stated"]), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
