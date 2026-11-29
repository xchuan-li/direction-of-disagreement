#!/usr/bin/env python3
import json, os
import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
FZ = json.load(open(os.path.join(HERE, "data", "frozen.json")))
CR = FZ["criteria"]
res = json.load(open(os.path.join(HERE, "results.json")))["res"]
KS = [str(k) for k in FZ["ks"]]


def col(corpus, key, k=None):
    return np.array([(r[corpus][key][k] if k else r[corpus][key]) for r in res], float)


def paired(diff, frac_thr, need_median=True, p_thr=CR["T1"]["wilcoxon_p"]):
    d = diff[np.isfinite(diff)]
    med = float(np.median(d)); frac = float(np.mean(d > 0))
    p = float(wilcoxon(d, alternative="greater").pvalue)  # zero_method='wilcox'
    ok = (med > 0 or not need_median) and frac >= frac_thr and p < p_thr
    return dict(n=int(len(d)), median=med, frac_pos=frac, frac_thr=frac_thr, wilcoxon_p_greater=p,
                median_required=need_median, p_thr=p_thr, pass_=bool(ok))


J = {}
# ---- V1 (true CIELAB)
c1 = CR["V1"]
true_direct = {k: float(np.median(col("true", "C_err_direct", k))) for k in KS}
tc = float(np.median(col("true", "B_circle_score"))); tcl = float(np.nanmedian(col("true", "B_closure")))
J["V1"] = dict(true_C_err_direct_median_by_k=true_direct,
               true_C_err_direct_max_over_k=max(true_direct.values()),
               true_C_err_direct_max_any_language=float(max(col("true", "C_err_direct", k).max() for k in KS)),
               true_circle_median=tc, true_circle_frac_ge_min=float(np.mean(col("true", "B_circle_score") >= c1["true_circle_min"])),
               true_closure_median=tcl, true_closure_frac_le_max=float(np.mean(col("true", "B_closure") <= c1["true_closure_max"])),
               pass_=bool(max(true_direct.values()) <= c1["true_direct_err_max"] and tc >= c1["true_circle_min"]
                          and tcl <= c1["true_closure_max"]))
# ---- V2 (random)
c2 = CR["V2"]
base20 = float(np.median(col("R", "C_base", "20")))
rc = float(np.median(col("rand", "B_circle_score"))); rcl = float(np.nanmedian(col("rand", "B_closure")))
re20 = float(np.median(col("rand", "C_err", "20")))
J["V2"] = dict(rand_circle_median=rc, rand_closure_median=rcl, rand_C_err20_median=re20, base20=base20,
               rand_C_err20_frac_ge_own_base=float(np.mean(col("rand", "C_err", "20") >= col("R", "C_base", "20"))),
               pass_=bool(abs(rc) <= c2["random_circle_absmax"] and c2["random_closure_range"][0] <= rcl <= c2["random_closure_range"][1]
                          and re20 >= base20))
# ---- known-answer: M worse than R on C
J["known_M_vs_R"] = {k: dict(median_MminusR_C_err=float(np.median(col("M", "C_err", k) - col("R", "C_err", k))),
                             frac_M_worse=float(np.mean(col("M", "C_err", k) > col("R", "C_err", k)))) for k in KS}
# ---- T1
t1 = CR["T1"]
J["T1"] = dict(circle_RminusN=paired(col("R", "B_circle_score") - col("N", "B_circle_score"), t1["text"]["circle_pos_frac"]),
               closure_NminusR=paired(col("N", "B_closure") - col("R", "B_closure"), t1["text"]["closure_pos_frac"]))
J["T1"]["pass_"] = J["T1"]["circle_RminusN"]["pass_"] and J["T1"]["closure_NminusR"]["pass_"]
# ---- T2
t2 = CR["T2"]
J["T2"] = dict(near_RminusN=paired(col("R", "A_near_direct") - col("N", "A_near_direct"), t2["text"]["near_pos_frac"],
                                   p_thr=t2["wilcoxon_p"]))
J["T2"]["pass_"] = J["T2"]["near_RminusN"]["pass_"]
# ---- M1
m1 = CR["M1"]; k = str(m1["k"])
below = float(np.mean(col("R", "C_err", k) < col("R", "C_base", k)))
nm = paired(col("N", "C_err", k) - col("R", "C_err", k), m1["text"]["NminusR_pos_frac"], need_median=False, p_thr=m1["wilcoxon_p"])
J["M1"] = dict(R_below_base_frac=below, below_base_thr=m1["text"]["below_base_frac"], NminusR_C_err=nm,
               pass_=bool(below >= m1["text"]["below_base_frac"] and nm["pass_"]))
# ---- M2
m2 = CR["M2"]; thr = FZ["adjacent_dE_threshold"]
above = float(np.mean(col("R", "C_err", "40") > thr))
ratio = (col("R", "C_err", "10") - col("R", "C_err", "40")) / (col("R", "C_err", "40") - col("true", "C_err", "40"))
rmed = float(np.median(ratio))
J["M2"] = dict(R_C_err40_above_adj_frac=above, above_thr=m2["above_adj_frac_k40"], adjacent_dE=thr,
               R_C_err40_median=float(np.median(col("R", "C_err", "40"))), true_C_err40_median=float(np.median(col("true", "C_err", "40"))),
               improvement_ratio_median=rmed, ratio_max=m2["improvement_ratio_median_max"],
               pass_=bool(above >= m2["above_adj_frac_k40"] and rmed <= m2["improvement_ratio_median_max"]))
J["K5"] = bool(J["V1"]["pass_"] and J["V2"]["pass_"] and J["T1"]["pass_"] and J["T2"]["pass_"])
J["K6"] = bool(J["V1"]["pass_"] and J["V2"]["pass_"] and J["M1"]["pass_"] and J["M2"]["pass_"])
# descriptive medians
J["medians"] = {c: {key: (float(np.nanmedian(col(c, key))) if not key.startswith("C_") else
                          {kk: float(np.median(col(c, key, kk))) for kk in KS})
                    for key in ["A_all_direct", "A_all_geo", "A_near_direct", "B_circle_score", "B_closure", "C_err", "C_err_direct", "C_base"]}
                for c in ["R", "N", "M", "rand", "true"]}
J["n_languages"] = len(res)
J["n_nan_closure"] = {c: int(np.isnan(col(c, "B_closure")).sum()) for c in ["R", "N", "M", "rand", "true"]}
json.dump(J, open(os.path.join(HERE, "judgement.json"), "w"), indent=1)

def show(name, d):
    print(f"{name}: pass={d['pass_']}")
    for kk, v in d.items():
        if kk != "pass_":
            print(f"   {kk}: {v}")
for nme in ["V1", "V2", "T1", "T2", "M1", "M2"]:
    show(nme, J[nme])
print("known M vs R:", J["known_M_vs_R"])
print("K5 =", J["K5"], " K6 =", J["K6"])
print("NaN closures:", J["n_nan_closure"])
for c, d in J["medians"].items():
    print(c, d)
