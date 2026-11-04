"""E12 · judge the results with the frozen criteria of B18d6 §4, write summary.json.

Usage: python judge12.py [--text results/text_ideal.json] [--model results/model.json]
"""
import argparse
import json
import os

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
ALPHA = 0.05
FLOOR_MAX = 0.10                 # V1, V2: languages with p<.05 ≤ 10%
SIG_MIN = 2 / 3                  # W1, W2: R has p<.05 in ≥ 2/3 of languages
POS_MIN = {"W1": 0.80, "W2": 0.75}
WILCOXON_MAX = 0.01


def desc(x):
    x = np.asarray(x, float)
    return {"median": float(np.median(x)), "mean": float(np.mean(x)),
            "q25": float(np.percentile(x, 25)), "q75": float(np.percentile(x, 75)),
            "min": float(np.min(x)), "max": float(np.max(x))}


def sig_block(ps, rsas):
    n = len(ps)
    k = int(sum(p < ALPHA for p in ps))
    return {"n_sig": k, "n": n, "frac_sig": k / n, "rsa": desc(rsas)}


def diff_block(d, pos_min):
    d = np.asarray(d, float)
    n_pos = int((d > 0).sum())
    w = wilcoxon(d, alternative="greater")
    out = {"n_pos": n_pos, "n": len(d), "frac_pos": n_pos / len(d), "wilcoxon_p": float(w.pvalue),
           "wilcoxon_stat": float(w.statistic), **desc(d)}
    out["pass"] = bool(out["median"] > 0 and out["frac_pos"] >= pos_min and out["wilcoxon_p"] < WILCOXON_MAX)
    return out


def main_criterion(name, R_p, R_rsa, d_RN, Rp_p, Rp_rsa, d_RpNp):
    pos_min = POS_MIN[name]
    r = sig_block(R_p, R_rsa)
    r["pass"] = r["frac_sig"] >= SIG_MIN
    rp = sig_block(Rp_p, Rp_rsa)
    rp["pass"] = rp["frac_sig"] >= SIG_MIN
    rn = diff_block(d_RN, pos_min)
    rpnp = diff_block(d_RpNp, pos_min)
    return {"R": r, "R_minus_N": rn, "Rp": rp, "Rp_minus_Np": rpnp,
            "pass": bool(r["pass"] and rn["pass"] and rp["pass"] and rpnp["pass"])}


def floor_criterion(ps, rsas):
    b = sig_block(ps, rsas)
    b["pass"] = b["frac_sig"] <= FLOOR_MAX
    return b


def judge_model(model, ro):
    m = [x[ro] for x in model]
    V1 = floor_criterion([x["untrained"]["p"] for x in m], [x["untrained"]["rsa"] for x in m])
    V2 = floor_criterion([x["M"]["p"] for x in m], [x["M"]["rsa"] for x in m])
    W2 = main_criterion("W2", [x["R"]["p"] for x in m], [x["R"]["rsa"] for x in m],
                        [x["R_minus_N_paired"] for x in m],
                        [x["Rp"]["p"] for x in m], [x["Rp"]["rsa"] for x in m],
                        [x["Rp_minus_Np_paired"] for x in m])
    alt = {"R_minus_N_avgmat": diff_block([x["R_minus_N_avgmat"] for x in m], POS_MIN["W2"]),
           "Rp_minus_Np_avgmat": diff_block([x["Rp_minus_Np_avgmat"] for x in m], POS_MIN["W2"]),
           "N": sig_block([x["N"]["p"] for x in m], [x["N"]["rsa"] for x in m]),
           "Np": sig_block([x["Np"]["p"] for x in m], [x["Np"]["rsa"] for x in m])}
    seeds_sd = [float(np.std(x["R"]["rsa_per_seed"])) for x in m]
    alt["R_per_seed_sd"] = desc(seeds_sd)
    return V1, V2, W2, alt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default=os.path.join(HERE, "results", "text_ideal.json"))
    ap.add_argument("--model", default=os.path.join(HERE, "results", "model.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "summary.json"))
    a = ap.parse_args()
    text = json.load(open(a.text))
    S = {"experiment": "E12", "n_languages": len(text), "languages": [x["lnum"] for x in text],
         "thresholds": {"alpha": ALPHA, "floor_max_frac": FLOOR_MAX, "sig_min_frac": SIG_MIN,
                        "pos_min_frac": POS_MIN, "wilcoxon_max": WILCOXON_MAX}}
    W1 = main_criterion("W1", [x["R"]["p"] for x in text], [x["R"]["rsa"] for x in text],
                        [x["R_minus_N"] for x in text],
                        [x["Rp"]["p"] for x in text], [x["Rp"]["rsa"] for x in text],
                        [x["Rp_minus_Np"] for x in text])
    W1["M"] = sig_block([x["M"]["p"] for x in text], [x["M"]["rsa"] for x in text])
    W1["N_rsa"] = desc([x["N"]["rsa"] for x in text])
    W1["Np_rsa"] = desc([x["Np"]["rsa"] for x in text])
    S["W1"] = W1
    S["descriptive_text"] = {
        "ablation_drop_from_R": {k: desc([x["R"]["rsa"] - x["ablation"][k] for x in text])
                                 for k in ["shift", "merge", "jump"]},
        "deviation_share": {k: desc([x["deviation_counts"].get(k, 0) / x["n_namings"] for x in text])
                            for k in ["shift", "merge", "jump"]},
    }
    if os.path.exists(a.model):
        model = json.load(open(a.model))
        assert [x["lnum"] for x in model] == S["languages"]
        V1, V2, W2, alt = judge_model(model, "pre")
        S["V1"], S["V2"], S["W2"] = V1, V2, W2
        S["descriptive_model"] = alt
        tl = {x["lnum"]: x for x in text}
        S["descriptive_model"]["model_minus_ideal"] = {
            "R": desc([x["pre"]["R"]["rsa"] - tl[x["lnum"]]["R"]["rsa"] for x in model]),
            "Rp": desc([x["pre"]["Rp"]["rsa"] - tl[x["lnum"]]["Rp"]["rsa"] for x in model]),
            "R_minus_N": desc([x["pre"]["R_minus_N_paired"] - tl[x["lnum"]]["R_minus_N"] for x in model]),
        }
        S["descriptive_model"]["fit_tv"] = {k: desc([x["fit_tv"][k] for x in model]) for k in ["R", "M", "N", "Rp", "Np"]}
        V1b, V2b, W2b, _ = judge_model(model, "post")
        S["robustness_post_ln_readout"] = {"V1": V1b, "V2": V2b, "W2": W2b}
        S["valid"] = bool(V1["pass"] and V2["pass"])
        S["confirmed"] = bool(S["valid"] and W1["pass"] and W2["pass"])
    with open(a.out, "w") as f:
        json.dump(S, f, indent=1, ensure_ascii=False)
    for k in ["V1", "V2", "W1", "W2"]:
        if k in S:
            print(k, "PASS" if S[k]["pass"] else "FAIL")
    print("confirmed:", S.get("confirmed"))


if __name__ == "__main__":
    main()
