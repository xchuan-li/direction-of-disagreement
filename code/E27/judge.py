#!/usr/bin/env python3
"""E27 judgement by frozen.json (B18d13). usage: judge.py RESULTS (all.jsonl or a folder of slot*.jsonl) [--trial]
--trial: counts are compared as fractions of the seeds present (E25 exploration has 3 seeds)."""
import glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
C = json.load(open(os.path.join(HERE, "frozen.json")))["criteria"]

def load(p):
    files = [p] if p.endswith(".jsonl") else sorted(glob.glob(os.path.join(p, "slot*.jsonl")))
    return [json.loads(l) for f in files for l in open(f)]

def judge(rows, trial=False):
    N = C["n_seeds"]
    def le(count, n, lim):
        return count / n <= lim / N if trial else (n == N and count <= lim)
    def ge(count, n, lim):
        return count / n >= lim / N if trial else (n == N and count >= lim)
    out, ok_all = {}, True
    for w in ("real", "scram"):
        cell = lambda s: sorted([r for r in rows if r["words"] == w and abs(r["sigma"] - s) < 1e-9], key=lambda r: r["seed"])
        sig = lambda rs, key="lm": int(sum(r[f"{key}_p"] < .05 for r in rs))
        mean = lambda rs: float(np.mean([r["lm_rsa_between"] for r in rs]))
        c0, c1, c35, c75 = cell(0.0), cell(0.1), cell(0.35), cell(0.75)
        xs = float(np.median([r["excess"] for r in c35 + c75]))
        rand = {r["seed"]: r["rand0_p"] for r in c0}
        pre_p = sorted({round(r["pre0_p"], 12) for r in rows if r["words"] == w})
        J = dict(n={"0": len(c0), "0.1": len(c1), "0.35": len(c35), "0.75": len(c75)},
                 means={"0": mean(c0), "0.1": mean(c1), "0.35": mean(c35), "0.75": mean(c75)},
                 sig={"0": sig(c0), "0.1": sig(c1), "0.35": sig(c35), "0.75": sig(c75)},
                 V0_excess_median=xs, V1_rand0_sig=int(sum(p < .05 for p in rand.values())), V2_pre0_p=pre_p)
        J["V0"] = xs <= C["V0_excess_median_sigma_ge_035_max"]
        J["V1"] = le(J["V1_rand0_sig"], len(rand), C["V1_rand0_sig_max"])
        J["V2"] = all(p >= C["V2_pre0_p_min"] for p in pre_p)
        J["P1"] = le(J["sig"]["0"], len(c0), C["P1_sigma0_sig_max"])
        J["P2"] = ge(J["sig"]["0.35"], len(c35), C["P2_sigma035_075_sig_min"]) and ge(J["sig"]["0.75"], len(c75), C["P2_sigma035_075_sig_min"])
        J["P3"] = J["means"]["0"] < J["means"]["0.35"] < J["means"]["0.75"]
        J["valid"] = J["V0"] and J["V1"] and J["V2"]
        J["pass"] = J["P1"] and J["P2"] and J["P3"]
        ok_all = ok_all and J["valid"] and J["pass"]
        out[w] = J
    out["confirmed"] = ok_all
    out["trial"] = trial
    return out

if __name__ == "__main__":
    J = judge(load(sys.argv[1]), trial="--trial" in sys.argv)
    print(json.dumps(J, indent=1))
