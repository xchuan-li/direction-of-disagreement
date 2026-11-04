#!/usr/bin/env python3
"""E21 judgement against the frozen criteria of B18d9 §4 (thresholds in frozen.json). Both datasets must pass.

T1  text ideal R, block p < T1_p_max
T2  text ideal R - N > 0 and speaker-swap one-sided p < T2_p_max
L1  trained learner R significant (block p < alpha) in >= L1_sig_min of the seeds
L2  trained learner R - N > 0 in >= L2_pos_min of the seeds
V   validity: M corpus and untrained network significant in <= V_sig_max of the seeds
usage: judge.py RESULTS_DIR      (reads summary.json, writes judgement.json)
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
C = json.load(open(os.path.join(HERE, "frozen.json")))["criteria"]

def judge(r):
    I, lm = r["ideal"], r["lm"]
    sig = lambda k: float(np.mean([o[f"{k}_p"] < C["alpha"] for o in lm]))
    diff = np.array([o["R"] - o["N"] for o in lm])
    J = dict(n_seeds=len(lm),
             T1=dict(R=I["R"], p=I["R_p"], pass_=I["R_p"] < C["T1_p_max"]),
             T2=dict(RminusN=I["RminusN"], p=I["T2_p"], pass_=I["RminusN"] > 0 and I["T2_p"] < C["T2_p_max"]),
             L1=dict(sig_frac=sig("R"), R_range=[float(min(o["R"] for o in lm)), float(max(o["R"] for o in lm))]),
             L2=dict(pos_frac=float(np.mean(diff > 0)), diff_range=[float(diff.min()), float(diff.max())],
                     diff_mean=float(diff.mean())),
             V=dict(M_sig_frac=sig("M"), untrained_sig_frac=sig("untrained")))
    J["L1"]["pass_"] = J["L1"]["sig_frac"] >= C["L1_sig_min"]
    J["L2"]["pass_"] = J["L2"]["pos_frac"] >= C["L2_pos_min"]
    J["V"]["pass_"] = J["V"]["M_sig_frac"] <= C["V_sig_max"] and J["V"]["untrained_sig_frac"] <= C["V_sig_max"]
    J["valid"] = J["V"]["pass_"]
    J["pass_"] = all(J[k]["pass_"] for k in ("T1", "T2", "L1", "L2", "V"))
    return J

def main(d):
    S = json.load(open(os.path.join(d, "summary.json")))
    J = {k: judge(S[k]) for k in ("prob2022", "quant2021")}
    J["meta"] = S["meta"]
    J["confirmed"] = all(J[k]["pass_"] for k in ("prob2022", "quant2021"))
    return J

if __name__ == "__main__":
    J = main(sys.argv[1])
    print(json.dumps(J, indent=1))
    json.dump(J, open(os.path.join(sys.argv[1], "judgement.json"), "w"), indent=1)
