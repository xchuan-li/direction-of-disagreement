"""Compare E06 with E07 (B18d3 §7); K3 C against the original E03 values (results/local-E03-3/comm.jsonl). Writes compare.json."""
import json
import os

import numpy as np

D = os.path.dirname(os.path.abspath(__file__))
C = os.path.dirname(D)
e6 = json.load(open(os.path.join(C, "E06", "summary.json")))
e7 = json.load(open(os.path.join(D, "summary.json")))
e3 = [json.loads(l) for l in open(os.path.join(C, "E03", "results", "local-E03-3", "comm.jsonl"))]
k3 = json.load(open(os.path.join(D, "out", "k3.json")))
out = dict(criteria={}, effects=[], K3={})


def eff(name, a, b):
    out["effects"].append(dict(name=name, E06=round(a, 4), E07=round(b, 4), diff=round(b - a, 4),
                               within_01=bool(abs(b - a) <= 0.1)))


# Criterion pass/fail (E06 checks are [description, pass, value], in the same order as E07)
e7k1 = [e7["K1"]["criteria"][f"K{K}"][k] for K in (5, 8) for k in
        ("sigma0_at_most_1_sig", "sigma035_at_least_9_sig", "sigma075_at_least_9_sig", "monotone_means")]
e7k2 = [v for k, v in e7["K2"]["criteria"].items() if k != "all"]
for name, chk, mine in (("K1", e6["K1"]["checks"], e7k1), ("K2", e6["K2"]["checks"], e7k2)):
    out["criteria"][name] = [dict(item=c[0], E06=bool(c[1]), E07=bool(m), same=bool(c[1]) == bool(m))
                             for c, m in zip(chk, mine)]
    out["criteria"][name + "_all_same"] = all(x["same"] for x in out["criteria"][name]) and len(chk) == len(mine)

# K1 effect sizes
for K in (5, 8):
    for s in ("0.0", "0.1", "0.35", "0.75"):
        a, b = e6["K1"]["cells"][f"K{K}_s{s}"], e7["K1"]["cells"][f"K{K}_s{float(s)}"]
        eff(f"K1 K{K} σ{s} LM RSA", a["lm_mean"], b["lm_rsa_mean"])
        eff(f"K1 K{K} σ{s} text ideal", a["ideal_mean"], b["ideal_rsa_mean"])
        out["effects"][-2]["n_sig"] = [a["n_p05"], b["n_p_lt_05"]]

# K2 effect sizes
M = {"u_adj.adj": "t_adj_to_adj", "u_adj.cmp": "t_adj_to_cmp", "u_cmp.adj": "t_cmp_to_adj",
     "u_cmp.cmp": "t_cmp_to_cmp", "random.adj": "t_random_adj", "random.cmp": "t_random_cmp",
     "full.adj": "t_whole_adj", "full.cmp": "t_whole_cmp", "cos_adj_cmp": "abs_cos"}
for s in ("0.0", "0.5"):
    for r in ("0.05", "0.2"):
        a, b = e6["K2"]["cells"][f"s{s}_rho{r}"], e7["K2"]["cells"][f"s{float(s)}_r{float(r)}"]
        for k6, k7 in M.items():
            eff(f"K2 σ{s} ρ{r} {k7}", a[k6], b[k7 + "_mean"])
for r in ("0.05", "0.2"):
    for k6, k7 in (("u_adj.adj", "t_adj_to_adj"), ("cos_adj_cmp", "abs_cos")):
        a, b = e6["K2"]["paired"][f"rho{r}_{k6}"], e7["K2"]["paired"][f"r{float(r)}"][k7]
        eff(f"K2 paired diff ρ{r} {k7}", a["mean"], b["mean_diff"])
        out["effects"][-1]["n_pos"] = [a["n_pos"], b["n_pos"]]

# K3: C against the original E03 values
rows = []
for K in (5, 8):
    for s in [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]:
        intra = [r for r in e3 if r["K"] == K and r["sigma"] == s and r["vtype"] == "intra"][0]["pop_C"]
        inter = np.mean([r["pop_C"] for r in e3 if r["K"] == K and r["sigma"] == s and r["vtype"] == "inter"])
        v = k3["C"][f"K{K}_s{s}"]
        rows.append(dict(K=K, sigma=s, E03_jitter=intra, E07_jitter=v["C_jitter"], d_jitter=v["C_jitter"] - intra,
                         E03_between=float(inter), E07_between=v["C_between_mean"],
                         d_between=v["C_between_mean"] - float(inter)))
out["K3"]["C"] = rows
out["K3"]["max_abs_d_jitter"] = float(max(abs(r["d_jitter"]) for r in rows))
out["K3"]["max_abs_d_between"] = float(max(abs(r["d_between"]) for r in rows))
out["K3"]["slopes"] = dict(E03="K5 2.000/1.004, K8 1.999/1.002 (checks.txt)",
                           E07={K: [k3["slopes"][K]["slope_dmse"], k3["slopes"][K]["slope_fail"]] for K in ("K5", "K8")})

out["n_effects_over_01"] = sum(not e["within_01"] for e in out["effects"])
json.dump(out, open(os.path.join(D, "compare.json"), "w"), ensure_ascii=False, indent=1)
print("Criteria agree:", out["criteria"]["K1_all_same"], out["criteria"]["K2_all_same"])
for x in out["criteria"]["K1"] + out["criteria"]["K2"]: print("  ", x["item"], x["E06"], x["E07"])
for e in out["effects"]:
    print(("   " if e["within_01"] else ">>>"), e["name"], e["E06"], e["E07"], e["diff"], e.get("n_sig", ""), e.get("n_pos", ""))
for r in rows:
    print(f"K{r['K']} σ{r['sigma']}: jitter E03 {r['E03_jitter']:.4f} E07 {r['E07_jitter']:.4f} d {r['d_jitter']:+.2e} | "
          f"between E03 {r['E03_between']:.4f} E07 {r['E07_between']:.4f} d {r['d_between']:+.4f}")
print("max|d| jitter", out["K3"]["max_abs_d_jitter"], "between", out["K3"]["max_abs_d_between"])
