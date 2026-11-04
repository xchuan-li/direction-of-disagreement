#!/usr/bin/env python3
"""E19 judgement against B18d9 §2 (thresholds in frozen.json). usage: judge.py RESULTS.jsonl [--archs a,b,c]"""
import json, os, sys, collections
import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
FZ = json.load(open(os.path.join(HERE, "frozen.json"))); C = FZ["criteria"]

def judge(rows, archs):
    out = {}
    for a in archs:
        toy = [r for r in rows if r["task"] == "toy" and r["arch"] == a]
        wcs = [r for r in rows if r["task"] == "wcs" and r["arch"] == a]
        J = {}
        for K in (5, 8):
            cell = collections.defaultdict(list)
            for r in toy:
                if r["K"] == K:
                    cell[r["sigma"]].append(r)
            sig = {s: float(np.mean([r["lm_p"] < .05 for r in v])) for s, v in cell.items()}
            mean = {s: float(np.mean([r["lm_rsa"] for r in v])) for s, v in cell.items()}
            untr = float(np.mean([r["untrained_p"] < .05 for r in toy if r["K"] == K]))
            J[f"K{K}"] = dict(n_seeds={s: len(v) for s, v in cell.items()}, sig_frac=sig, mean=mean, untrained_sig_frac=untr,
                              P1=sig[0.0] <= C["P1_sigma0_sig_max_frac"],
                              P2=sig[0.35] >= C["P2_sigma_high_sig_min_frac"] and sig[0.75] >= C["P2_sigma_high_sig_min_frac"],
                              P3=mean[0.0] < mean[0.35] < mean[0.75],
                              V=untr <= C["V_toy_untrained_sig_max_frac"])
        d = np.array([r["RminusN"] for r in wcs])
        nz = d[np.abs(d) > 1e-12]
        wp = float(wilcoxon(nz, alternative="greater").pvalue) if len(nz) else 1.0
        W = dict(n_lang=len(wcs), R_sig_frac=float(np.mean([r["R_p"] < .05 for r in wcs])),
                 RminusN_median=float(np.median(d)), RminusN_pos_frac=float(np.mean(d > 0)), wilcoxon_p=wp,
                 M_sig_frac=float(np.mean([r["M_p"] < .05 for r in wcs])),
                 untrained_sig_frac=float(np.mean([r["untrained_p"] < .05 for r in wcs])),
                 R_median=float(np.median([r["R_rsa"] for r in wcs])), N_median=float(np.median([r["N_rsa"] for r in wcs])))
        W["W1"] = W["R_sig_frac"] >= C["W1_R_sig_min_frac"]
        W["W2"] = W["RminusN_median"] > 0 and W["RminusN_pos_frac"] >= C["W2_RminusN"]["pos_min_frac"] and wp < C["W2_RminusN"]["wilcoxon_one_sided_max"]
        W["V"] = W["untrained_sig_frac"] <= C["V_wcs_untrained_sig_max_frac"] and W["M_sig_frac"] <= C["V_wcs_M_sig_max_frac"]
        J["wcs"] = W
        J["valid"] = J["K5"]["V"] and J["K8"]["V"] and W["V"]
        J["pass"] = all(J[k][c] for k in ("K5", "K8") for c in ("P1", "P2", "P3")) and W["W1"] and W["W2"]
        out[a] = J
    out["confirmed"] = all(out[a]["valid"] and out[a]["pass"] for a in archs)
    return out

if __name__ == "__main__":
    rows = [json.loads(l) for l in open(sys.argv[1])]
    archs = sys.argv[3].split(",") if len(sys.argv) > 3 and sys.argv[2] == "--archs" else FZ["archs"]
    J = judge(rows, archs)
    print(json.dumps(J, indent=1, default=str))
    if not sys.argv[1].endswith("all.jsonl") or "E19" in os.path.abspath(sys.argv[1]):
        json.dump(J, open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), "judgement.json"), "w"), indent=1, default=str)
