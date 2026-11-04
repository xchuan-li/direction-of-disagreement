"""B18 E06: apply the frozen criteria of B18d3 §4 (K1) and §5 (K2) to the E06 results.
Written before the runs; reads frozen.json for the thresholds.  Usage:
  python3 -I judge.py <K1 result dir> <K2 result dir>
Writes summary.json and summary.md next to this file."""
import glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
F = json.load(open(os.path.join(HERE, "frozen.json"), encoding="utf-8"))
load = lambda d: [json.loads(l) for f in sorted(glob.glob(os.path.join(d, "task*.jsonl"))) for l in open(f)]

def k1(rows):
    c = F["K1"]; out = {"cells": {}, "checks": []}
    for K in c["K"]:
        means = []
        for s in c["sigma"]:
            rs = [r for r in rows if r["K"] == K and r["sigma"] == s and r["vtype"] == "inter" and r["spk"] == 0 and r["n_sent"] == 20000]
            v = [r["lm_rsa_between"] for r in rs]
            nsig = sum(r["lm_p"] < 0.05 for r in rs)
            out["cells"][f"K{K}_s{s}"] = dict(n=len(rs), lm_mean=float(np.mean(v)), lm_sd=float(np.std(v)), n_p05=int(nsig),
                                             untrained_mean=float(np.mean([r["untrained_rsa_between"] for r in rs])),
                                             ideal_mean=float(np.mean([r["ideal_rsa_between"] for r in rs])))
            means.append(float(np.mean(v)))
            if s == 0.0:
                out["checks"].append((f"K={K} σ=0: seeds with p<.05 ≤ {c['sigma0_max_sig']}", nsig <= c["sigma0_max_sig"] and len(rs) == c["n_seeds"], f"{nsig}/{len(rs)}"))
            if s in c["high_sigmas"]:
                out["checks"].append((f"K={K} σ={s}: seeds with p<.05 ≥ {c['high_min_sig']}", nsig >= c["high_min_sig"] and len(rs) == c["n_seeds"], f"{nsig}/{len(rs)}"))
        mono = all(a < b for a, b in zip(means, means[1:]))
        out["checks"].append((f"K={K}: seed mean strictly increasing in σ", mono, " < ".join(f"{m:.3f}" for m in means)))
    out["pass"] = all(ok for _, ok, _ in out["checks"])
    return out

def k2(rows):
    c = F["K2"]; out = {"cells": {}, "checks": []}
    L = lambda r: r["layer0"]
    def get(r, key):
        a, b = key.split(".") if "." in key else (key, None)
        v = L(r)[a]
        return v[b] if b else v
    keys = ["u_adj.adj", "u_adj.cmp", "u_cmp.adj", "u_cmp.cmp", "u_probe.adj", "u_probe.cmp", "random.adj", "random.cmp", "full.adj", "full.cmp", "cos_adj_cmp"]
    by = {}
    for s in (0.0, 0.5):
        for rho in (0.05, 0.2):
            rs = sorted([r for r in rows if r["sigma"] == s and r["rho"] == rho and r["steps"] == 3000 and r["pairing"] == "global"], key=lambda r: r["seed"])
            by[(s, rho)] = rs
            out["cells"][f"s{s}_rho{rho}"] = {k: float(np.nanmean([get(r, k) for r in rs])) for k in keys} | {"n": len(rs)}
    m = out["cells"][f"s0.5_rho0.2"]; n = len(by[(0.5, 0.2)])
    out["checks"] += [
        ("σ=0.5 ρ=0.2: mean |cos(u_adj,u_cmp)| ≥ %.2f" % c["cos_min"], m["cos_adj_cmp"] >= c["cos_min"] and n == c["n_seeds"], f"{m['cos_adj_cmp']:.3f}"),
        ("σ=0.5 ρ=0.2: mean u_adj→cmp ≥ %.2f" % c["cross_min"], m["u_adj.cmp"] >= c["cross_min"], f"{m['u_adj.cmp']:.3f}"),
        ("σ=0.5 ρ=0.2: mean u_cmp→adj ≥ %.2f" % c["cross_min"], m["u_cmp.adj"] >= c["cross_min"], f"{m['u_cmp.adj']:.3f}"),
        ("σ=0.5 ρ=0.2: mean random direction (adj, cmp) ≤ %.2f" % c["random_max"], max(m["random.adj"], m["random.cmp"]) <= c["random_max"], f"{m['random.adj']:.3f}/{m['random.cmp']:.3f}"),
        ("σ=0.5 ρ=0.2: mean full interchange (adj, cmp) ≥ %.2f" % c["full_min"], min(m["full.adj"], m["full.cmp"]) >= c["full_min"], f"{m['full.adj']:.3f}/{m['full.cmp']:.3f}"),
    ]
    out["paired"] = {}
    for rho in (0.05, 0.2):
        a, b = by[(0.0, rho)], by[(0.5, rho)]
        assert [r["seed"] for r in a] == [r["seed"] for r in b]
        for key, lab, thr in (("u_adj.adj", "u_adj→adj", c["delta_adj_min"]), ("cos_adj_cmp", "|cos|", c["delta_cos_min"])):
            d = np.array([get(y, key) - get(x, key) for x, y in zip(a, b)])
            npos = int((d > 0).sum())
            out["paired"][f"rho{rho}_{key}"] = dict(mean=float(np.nanmean(d)), n_pos=npos, n=len(d), diffs=[float(z) for z in d])
            out["checks"].append((f"ρ={rho}: {lab} paired difference (σ0.5−σ0) mean ≥ {thr} and positive in ≥ {c['delta_min_pos']}/{c['n_seeds']}",
                                  float(np.nanmean(d)) >= thr and npos >= c["delta_min_pos"] and len(d) == c["n_seeds"], f"{np.nanmean(d):.3f}, {npos}/{len(d)}"))
    out["pass"] = all(ok for _, ok, _ in out["checks"])
    return out

if __name__ == "__main__":
    r1, r2 = k1(load(sys.argv[1])), k2(load(sys.argv[2]))
    res = {"K1": r1, "K2": r2, "dirs": sys.argv[1:3]}
    json.dump(res, open(os.path.join(HERE, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    lines = ["# E06 judgement (per frozen.json)", ""]
    for nm, r in (("K1", r1), ("K2", r2)):
        lines += [f"## {nm}: {'PASS' if r['pass'] else 'FAIL'}", "", "| Criterion | Result | Value |", "|---|---|---|"]
        lines += [f"| {t} | {'✅' if ok else '❌'} | {v} |" for t, ok, v in r["checks"]] + [""]
    lines += ["## K1 cells", "", "| Cell | n | LM mean±SD | p<.05 | Text ideal | Untrained |", "|---|---|---|---|---|---|"]
    lines += [f"| {k} | {v['n']} | {v['lm_mean']:.3f}±{v['lm_sd']:.3f} | {v['n_p05']} | {v['ideal_mean']:.3f} | {v['untrained_mean']:.3f} |" for k, v in r1["cells"].items()]
    lines += ["", "## K2 cells (layer 0, seed means)", "", "| Cell | n | u_adj→adj | u_adj→cmp | u_cmp→adj | u_cmp→cmp | probe→adj/cmp | random adj/cmp | full adj/cmp | \\|cos\\| |", "|---|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {k} | {v['n']} | {v['u_adj.adj']:.2f} | {v['u_adj.cmp']:.2f} | {v['u_cmp.adj']:.2f} | {v['u_cmp.cmp']:.2f} | {v['u_probe.adj']:.2f}/{v['u_probe.cmp']:.2f} | {v['random.adj']:.2f}/{v['random.cmp']:.2f} | {v['full.adj']:.2f}/{v['full.cmp']:.2f} | {v['cos_adj_cmp']:.2f} |" for k, v in r2["cells"].items()]
    open(os.path.join(HERE, "summary.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
