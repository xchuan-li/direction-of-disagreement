#!/usr/bin/env python3
"""E35 mechanical judgement against frozen.json. Usage: judge.py results.json {text|model} [label]
results.json: {"res":[{lang, R:{...}, N:{...}, M:{...}, rand:{...}, true:{...}, untrained:{...}?}]} with E34/E35 metric keys:
B_circle_score, B_closure, A_near_direct, C_err{k}, C_base{k}, C_err_direct{k}."""
import json, sys, numpy as np
from scipy.stats import wilcoxon
FR = json.load(open(__file__.replace("judge.py", "frozen.json")))
C = FR["criteria"]
def wx(x):
    x = np.asarray(x, float); x = x[np.abs(x) > 1e-12]
    return float(wilcoxon(x, alternative="greater").pvalue) if len(x) else 1.0
def g(r, c, key, k=None):
    v = r[c][key]
    return float(v[str(k)] if k is not None else v)
def judge(path, kind):
    res = json.load(open(path))["res"]; med = lambda v: float(np.median(v))
    out, ok = {}, {}
    col = lambda c, key, k=None: np.array([g(r, c, key, k) for r in res])
    # validity
    t = [col("true", "C_err_direct", k) for k in FR["ks"]]
    out["V1"] = dict(true_direct_err_max_median=max(med(x) for x in t), true_circle=med(col("true", "B_circle_score")), true_closure=med(col("true", "B_closure")))
    ok["V1"] = out["V1"]["true_direct_err_max_median"] < C["V1"]["true_direct_err_max"] and out["V1"]["true_circle"] >= C["V1"]["true_circle_min"] and out["V1"]["true_closure"] <= C["V1"]["true_closure_max"]
    out["V2"] = dict(random_circle=med(col("rand", "B_circle_score")), random_closure=med(col("rand", "B_closure")), random_err20=med(col("rand", "C_err", 20)), base20=med(col("R", "C_base", 20)))
    lo, hi = C["V2"]["random_closure_range"]
    ok["V2"] = abs(out["V2"]["random_circle"]) <= C["V2"]["random_circle_absmax"] and lo <= out["V2"]["random_closure"] <= hi and out["V2"]["random_err20"] >= out["V2"]["base20"]
    if kind == "model":
        out["V3"] = dict(untrained_circle=med(col("untrained", "B_circle_score")), untrained_err20=med(col("untrained", "C_err", 20)))
        ok["V3"] = out["V3"]["untrained_circle"] <= C["V3"]["untrained_circle_max"] and out["V3"]["untrained_err20"] >= C["V3"]["untrained_err_k20_ge_base_factor"] * out["V2"]["base20"]
    th = lambda key: C[key][kind]
    # T1
    dc = col("R", "B_circle_score") - col("N", "B_circle_score"); dcl = col("N", "B_closure") - col("R", "B_closure")
    out["T1"] = dict(circle_med=med(dc), circle_pos=float(np.mean(dc > 0)), circle_p=wx(dc), closure_med=float(np.nanmedian(dcl)), closure_pos=float(np.nanmean(dcl > 0)), closure_p=wx(dcl[np.isfinite(dcl)]))
    ok["T1"] = out["T1"]["circle_med"] > 0 and out["T1"]["circle_pos"] >= th("T1")["circle_pos_frac"] and out["T1"]["circle_p"] < C["T1"]["wilcoxon_p"] and out["T1"]["closure_med"] > 0 and out["T1"]["closure_pos"] >= th("T1")["closure_pos_frac"] and out["T1"]["closure_p"] < C["T1"]["wilcoxon_p"]
    dn = col("R", "A_near_direct") - col("N", "A_near_direct")
    out["T2"] = dict(near_med=med(dn), near_pos=float(np.mean(dn > 0)), near_p=wx(dn))
    ok["T2"] = out["T2"]["near_med"] > 0 and out["T2"]["near_pos"] >= th("T2")["near_pos_frac"] and out["T2"]["near_p"] < C["T2"]["wilcoxon_p"]
    r20, b20, n20 = col("R", "C_err", 20), col("R", "C_base", 20), col("N", "C_err", 20)
    out["M1"] = dict(below_base=float(np.mean(r20 < b20)), NminusR_med=med(n20 - r20), NminusR_pos=float(np.mean(n20 - r20 > 0)), NminusR_p=wx(n20 - r20))
    ok["M1"] = out["M1"]["below_base"] >= th("M1")["below_base_frac"] and out["M1"]["NminusR_med"] > 0 and out["M1"]["NminusR_pos"] >= th("M1")["NminusR_pos_frac"] and out["M1"]["NminusR_p"] < C["M1"]["wilcoxon_p"]
    r10, r40, fl40 = col("R", "C_err", 10), col("R", "C_err", 40), col("true", "C_err", 40)
    ratio = (r10 - r40) / (r40 - fl40)
    out["M2"] = dict(above_adj=float(np.mean(r40 > FR["adjacent_dE_threshold"])), improvement_ratio_median=med(ratio), R40=med(r40), floor40=med(fl40))
    ok["M2"] = out["M2"]["above_adj"] >= C["M2"]["above_adj_frac_k40"] and out["M2"]["improvement_ratio_median"] < C["M2"]["improvement_ratio_median_max"]
    v = ok["V1"] and ok["V2"] and (ok.get("V3", True))
    claims = dict(K5=bool(v and ok["T1"] and ok["T2"]), K6=bool(v and ok["M1"] and ok["M2"]))
    return dict(kind=kind, n_lang=len(res), values=out, pass_=ok, claims=claims)
if __name__ == "__main__":
    r = judge(sys.argv[1], sys.argv[2])
    if len(sys.argv) > 3:
        json.dump(r, open(sys.argv[3], "w"), indent=1, default=bool)
    print(json.dumps(r, indent=1, default=bool))
