#!/usr/bin/env python3
"""E11 judgement against the frozen criteria of B18d6 §4 (thresholds in frozen.json).

usage: judge.py RESULTS_DIR            # E11 output: one lang###.json per language
       judge.py --e10 PER_LANG.json     # dry run of W1 on the E10 exploration output
"""
import glob, json, os, sys
import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
FZ = json.load(open(os.path.join(HERE, "frozen.json")))
C = FZ["criteria"]

def load(argv):
    if argv[0] == "--e10":
        rows = [r for r in json.load(open(argv[1])) if r["included"]]
        return [dict(lang=r["lang"], ideal_R=r["R"], ideal_R_p=r["R_p"], ideal_N=r["N_mean"],
                     ideal_Rp=r["Rp"], ideal_Rp_p=r["Rp_p"], ideal_Np=r["Np_mean"]) for r in rows], True
    return [json.load(open(p)) for p in sorted(glob.glob(os.path.join(argv[0], "lang*.json")))], False

def block(rows, pre, sig_min, pos_min, wx_max, diff_key=None):
    out = {}
    for a, b in (("R", "N"), ("Rp", "Np")):
        sig = float(np.mean([r[f"{pre}_{a}_p"] < .05 for r in rows]))
        d = np.array([r[diff_key[a]] if diff_key else r[f"{pre}_{a}"] - r[f"{pre}_{b}"] for r in rows])
        nz = d[np.abs(d) > 1e-12]
        wp = float(wilcoxon(nz, alternative="greater").pvalue) if len(nz) else 1.0
        pos = float(np.mean(d > 0))
        out[a] = dict(sig_frac=sig, sig_pass=sig >= sig_min,
                      diff_median=float(np.median(d)), diff_pos_frac=pos, wilcoxon_p=wp,
                      diff_pass=bool(np.median(d) > 0 and pos >= pos_min and wp < wx_max),
                      median=float(np.median([r[f"{pre}_{a}"] for r in rows])),
                      median_ctrl=float(np.median([r[f"{pre}_{b}"] for r in rows])))
    out["pass"] = all(out[a]["sig_pass"] and out[a]["diff_pass"] for a in ("R", "Rp"))
    return out

def main(argv):
    rows, e10 = load(argv)
    got = sorted(r["lang"] for r in rows)
    J = dict(n_lang=len(rows), languages_match=got == sorted(FZ["languages"]))
    J["W1"] = block(rows, "ideal", C["W1_sig_min"], C["W1_pos_min"], C["W1_wilcoxon_max"])
    if not e10:
        J["V1"] = dict(sig_frac=float(np.mean([r["lm_untrained_p"] < .05 for r in rows])))
        J["V1"]["pass"] = J["V1"]["sig_frac"] <= C["V1_untrained_sig_max"]
        J["V2"] = dict(sig_frac=float(np.mean([r["lm_M_p"] < .05 for r in rows])))
        J["V2"]["pass"] = J["V2"]["sig_frac"] <= C["V2_M_sig_max"]
        J["W2"] = block(rows, "lm", C["W2_sig_min"], C["W2_pos_min"], C["W2_wilcoxon_max"],
                        diff_key=dict(R="lm_RminusN", Rp="lm_RpminusNp"))
        J["valid"] = J["V1"]["pass"] and J["V2"]["pass"] and J["languages_match"]
        J["confirmed"] = J["valid"] and J["W1"]["pass"] and J["W2"]["pass"]
    return J

if __name__ == "__main__":
    J = main(sys.argv[1:])
    print(json.dumps(J, indent=1))
    if sys.argv[1] != "--e10":
        json.dump(J, open(os.path.join(sys.argv[1], "judgement.json"), "w"), indent=1)
