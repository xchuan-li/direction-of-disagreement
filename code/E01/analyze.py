import glob, json, sys, numpy as np
R = [json.loads(l) for f in sorted(glob.glob(sys.argv[1] + "/task*.jsonl")) for l in open(f)]
print(f"runs: {len(R)} / 640")
sig = sorted({r["sigma"] for r in R})
cols = [("inter", 0), ("intra", 0), ("inter", 1), ("intra", 1)]
name = {("inter", 0): "between speakers, unmarked", ("intra", 0): "jitter, unmarked", ("inter", 1): "between speakers, marked", ("intra", 1): "jitter, marked"}

def cell(rs, key):
    v = [r[key] for r in rs]
    sig_n = sum(r[key.replace("rsa_between", "p")] < 0.05 for r in rs)
    return f"{np.mean(v):.2f}±{np.std(v):.2f} ({sig_n}/{len(rs)})" if rs else "—"

for key, title in (("lm_rsa_between", "LM internal state"), ("lmout_rsa_between", "LM output distribution"),
                   ("ideal_rsa_between", "text ideal p(word|object)"), ("untrained_rsa_between", "untrained model")):
    for K in (5, 8):
        for n in (4000, 20000):
            print(f"\n{title} · K={K} · {n} sentences (mean±SD; in parentheses, seeds with p<.05)")
            print("| σ | " + " | ".join(name[c] for c in cols) + " |")
            print("|---|" + "---|" * len(cols))
            for s in sig:
                print(f"| {s} | " + " | ".join(cell([r for r in R if r["K"] == K and r["n_sent"] == n and r["sigma"] == s
                                                   and r["vtype"] == c[0] and r["spk"] == c[1]], key) for c in cols) + " |")
