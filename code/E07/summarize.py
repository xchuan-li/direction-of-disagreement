"""Summarize K1/K2/K3, judge pass/fail with the B18d3 criteria, write summary.json."""
import glob
import json
import os

import numpy as np

D = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(D, "out")
r3 = lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 4)

# ---------------- K1
k1 = [json.load(open(p)) for p in glob.glob(os.path.join(OUT, "k1", "*.json"))]
K1 = dict(cells={}, criteria={})
for K in (5, 8):
    means = {}
    for s in (0.0, 0.1, 0.35, 0.75):
        rs = sorted([r for r in k1 if r["K"] == K and r["sigma"] == s], key=lambda r: r["seed"])
        a = lambda key: np.array([r[key] for r in rs])
        means[s] = a("lm_rsa").mean()
        K1["cells"][f"K{K}_s{s}"] = dict(
            n_seeds=len(rs), lm_rsa_mean=r3(a("lm_rsa").mean()), lm_rsa_sd=r3(a("lm_rsa").std(ddof=1)),
            n_p_lt_05=int((a("lm_p") < .05).sum()), lm_rsa_by_seed=[r3(v) for v in a("lm_rsa")],
            lm_p_by_seed=[r3(v) for v in a("lm_p")],
            lm_pword_rsa_mean=r3(a("lm_pword_rsa").mean()), ideal_rsa_mean=r3(a("ideal_rsa").mean()),
            untrained_rsa_mean=r3(a("untrained_rsa").mean()), untrained_n_p_lt_05=int((a("untrained_p") < .05).sum()),
            final_loss_mean=r3(a("final_loss").mean()), tv_model_vs_text_mean=r3(a("tv_model_vs_text").mean()))
    c = K1["cells"]
    crit = dict(
        sigma0_at_most_1_sig=c[f"K{K}_s0.0"]["n_p_lt_05"] <= 1,
        sigma035_at_least_9_sig=c[f"K{K}_s0.35"]["n_p_lt_05"] >= 9,
        sigma075_at_least_9_sig=c[f"K{K}_s0.75"]["n_p_lt_05"] >= 9,
        monotone_means=bool(means[0.0] < means[0.1] < means[0.35] < means[0.75]))
    crit["all"] = all(crit.values())
    K1["criteria"][f"K{K}"] = crit
K1["pass"] = all(K1["criteria"][f"K{K}"]["all"] for K in (5, 8))

# ---------------- K2
k2 = [json.load(open(p)) for p in glob.glob(os.path.join(OUT, "k2", "*.json"))]
KEYS = ["abs_cos", "t_adj_to_adj", "t_adj_to_cmp", "t_cmp_to_adj", "t_cmp_to_cmp",
        "t_random_adj", "t_random_cmp", "t_whole_adj", "t_whole_cmp", "n_pairs_adj", "n_pairs_cmp",
        "spearman_adj_x", "spearman_cmp_x"]
K2 = dict(cells={}, paired={}, criteria={})


def cell(s, r):
    return sorted([x for x in k2 if x["sigma"] == s and x["rho"] == r], key=lambda x: x["seed"])


for s in (0.0, 0.5):
    for r in (0.05, 0.2):
        rs = cell(s, r)
        d = dict(n_seeds=len(rs))
        for k in KEYS:
            v = np.array([x["main"][k] for x in rs], float)
            d[k + "_mean"] = r3(np.nanmean(v))
            d[k + "_by_seed"] = [r3(u) for u in v]
        for k in ("abs_cos", "t_adj_to_adj", "t_adj_to_cmp", "t_cmp_to_adj", "t_cmp_to_cmp",
                  "t_random_adj", "t_random_cmp"):
            v = np.array([x["untrained"][k] for x in rs], float)
            d["untrained_" + k + "_mean"] = r3(np.nanmean(v))
        d["is_rsa_mean"] = r3(np.mean([x["is_rsa"] for x in rs]))
        d["final_loss_mean"] = r3(np.mean([x["final_loss"] for x in rs]))
        K2["cells"][f"s{s}_r{r}"] = d

for r in (0.05, 0.2):
    a0, a5 = cell(0.0, r), cell(0.5, r)
    assert [x["seed"] for x in a0] == [x["seed"] for x in a5]
    p = {}
    for k in ("t_adj_to_adj", "abs_cos", "t_cmp_to_cmp", "t_adj_to_cmp", "t_cmp_to_adj"):
        diff = np.array([y["main"][k] - x["main"][k] for x, y in zip(a0, a5)])
        p[k] = dict(mean_diff=r3(diff.mean()), n_pos=int((diff > 0).sum()), by_seed=[r3(v) for v in diff])
    K2["paired"][f"r{r}"] = p

c = K2["cells"]["s0.5_r0.2"]
crit = dict(
    abs_cos_ge_07=c["abs_cos_mean"] >= 0.7,
    t_adj_to_cmp_ge_03=c["t_adj_to_cmp_mean"] >= 0.3,
    t_cmp_to_adj_ge_03=c["t_cmp_to_adj_mean"] >= 0.3,
    random_le_005=c["t_random_adj_mean"] <= 0.05 and c["t_random_cmp_mean"] <= 0.05,
    whole_ge_095=c["t_whole_adj_mean"] >= 0.95 and c["t_whole_cmp_mean"] >= 0.95)
for r in (0.05, 0.2):
    p = K2["paired"][f"r{r}"]
    crit[f"r{r}_adj_diff_ge_01_and_8pos"] = p["t_adj_to_adj"]["mean_diff"] >= 0.1 and p["t_adj_to_adj"]["n_pos"] >= 8
    crit[f"r{r}_cos_diff_ge_015_and_8pos"] = p["abs_cos"]["mean_diff"] >= 0.15 and p["abs_cos"]["n_pos"] >= 8
crit["all"] = all(crit.values())
K2["criteria"] = crit
K2["pass"] = crit["all"]

# ---------------- K3
k3 = json.load(open(os.path.join(OUT, "k3.json")))
K3 = dict(C_jitter={}, C_between_mean={}, slopes={}, checks_all_pass=all(v["pass_"] for v in k3["checks"].values()))
for k, v in k3["C"].items():
    K3["C_jitter"][k] = r3(v["C_jitter"])
    K3["C_between_mean"][k] = r3(v["C_between_mean"])
crit = {}
for K in (5, 8):
    s = k3["slopes"][f"K{K}"]
    K3["slopes"][f"K{K}"] = dict(slope_dmse=r3(s["slope_dmse"]), slope_fail=r3(s["slope_fail"]),
                                 alt_slope_dmse=r3(s["alt_slope_dmse"]), alt_slope_fail=r3(s["alt_slope_fail"]))
    crit[f"K{K}_slope_dmse_2pm005"] = abs(s["slope_dmse"] - 2) <= 0.05
    crit[f"K{K}_slope_fail_1pm005"] = abs(s["slope_fail"] - 1) <= 0.05
crit["C_vs_original_le_0005"] = "not judged here: the reference values were not available to this implementation; compared separately against the reference"
K3["criteria"] = crit
K3["pass_slopes"] = all(v for k, v in crit.items() if k != "C_vs_original_le_0005")

tests = json.load(open(os.path.join(OUT, "tests.json")))
calib = json.load(open(os.path.join(OUT, "calib.json")))
summary = dict(experiment="B18 E07", note="independent implementation, from the computation notes only; seeds 10–19; local CPU",
               tests={k: v["pass_"] for k, v in tests.items()}, calibration=calib,
               K1=K1, K2=K2, K3=K3,
               verdict=dict(K1=K1["pass"], K2=K2["pass"], K3_slopes=K3["pass_slopes"]))
json.dump(summary, open(os.path.join(D, "summary.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(summary["verdict"], ensure_ascii=False))
print(json.dumps(K1["criteria"], ensure_ascii=False))
print(json.dumps(K2["criteria"], ensure_ascii=False))
print(json.dumps(K3["criteria"], ensure_ascii=False))
