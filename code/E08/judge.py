"""B18 E08: apply the frozen criteria of B18d4 §6 (thresholds in frozen.json). Written before the run.
Usage: python3 -I judge.py <result dir>.  Writes summary.json and summary.md next to this file."""
import glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
F = json.load(open(os.path.join(HERE, "frozen.json"), encoding="utf-8"))["criteria"]
rows = [json.loads(l) for f in sorted(glob.glob(os.path.join(sys.argv[1], "task*.jsonl"))) for l in open(f)]
cell = lambda s, r: sorted([x for x in rows if x["sigma"] == s and x["rho"] == r], key=lambda x: x["seed"])
nsig = lambda rs, k: int(sum(x[k] < 0.05 for x in rs))
mean = lambda rs, k: float(np.mean([x[k] for x in rs]))
checks, cells = [], {}
for s in (0.0, 0.5):
    for r in (0.0, 0.05, 0.2):
        rs = cell(s, r)
        cells[f"s{s}_rho{r}"] = dict(n=len(rs), **{k: mean(rs, k) for k in ("S_adj", "A", "S_cmp", "S_adj_seen", "A_seen", "text_S_adj_seen", "untr_S_adj", "emb_held_maxchange", "n_cmp_held_mean")},
                                    n_p_adj=nsig(rs, "p_adj"), n_p_cmp=nsig(rs, "p_cmp"), n_p_untr=nsig(rs, "untr_p_adj"))
n = F["n_seeds"]
# 1. measurement validity
valid = []
for s in (0.0, 0.5):
    c = cells[f"s{s}_rho0.2"]
    valid.append((f"σ={s} ρ=0.2: positive control S_cmp mean ≥ {F['cmp_min']} and p<.05 in ≥ {F['cmp_min_sig']}/{n}", c["S_cmp"] >= F["cmp_min"] and c["n_p_cmp"] >= F["cmp_min_sig"] and c["n"] == n, f"{c['S_cmp']:.3f}, {c['n_p_cmp']}/{c['n']}"))
untr = cell(0.0, 0.0)
valid.append((f"Untrained model: seeds with S_adj p<.05 ≤ {F['floor_max_sig']}/{n}", nsig(untr, "untr_p_adj") <= F["floor_max_sig"] and len(untr) == n, f"{nsig(untr, 'untr_p_adj')}/{len(untr)}"))
for s in (0.0, 0.5):
    c = cells[f"s{s}_rho0.0"]
    valid.append((f"σ={s} ρ=0: seeds with S_adj p<.05 ≤ {F['floor_max_sig']}/{n}", c["n_p_adj"] <= F["floor_max_sig"] and c["n"] == n, f"{c['n_p_adj']}/{c['n']}"))
is_valid = all(ok for _, ok, _ in valid)
# 2. main criterion per sigma
main = {}
for s in (0.0, 0.5):
    c = cells[f"s{s}_rho0.2"]
    ok = c["S_adj"] >= F["adj_min"] and c["n_p_adj"] >= F["adj_min_sig"] and c["n"] == n
    main[s] = ok
    checks.append((f"σ={s} ρ=0.2: S_adj mean ≥ {F['adj_min']} and p<.05 in ≥ {F['adj_min_sig']}/{n}", ok, f"{c['S_adj']:.3f}, {c['n_p_adj']}/{c['n']}"))
# 3. reading
if not is_valid:
    reading = "Measurement invalid: claim not judged"
elif main[0.0] and main[0.5]:
    reading = "Merging holds; does not depend on boundary disagreement"
elif main[0.5]:
    reading = "Merging holds; requires boundary disagreement"
elif main[0.0]:
    reading = "Holds only at σ=0 (case not listed in advance; reported as is)"
else:
    reading = "Measurement valid but main criterion fails: behaviorally stored separately"
# 4. secondary: paired sigma difference
paired = {}
for r in (0.05, 0.2):
    a, b = cell(0.0, r), cell(0.5, r)
    assert [x["seed"] for x in a] == [x["seed"] for x in b]
    d = np.array([y["S_adj"] - x["S_adj"] for x, y in zip(a, b)])
    paired[f"rho{r}"] = dict(mean=float(d.mean()), n_pos=int((d > 0).sum()), n=len(d), diffs=[float(z) for z in d])
res = dict(valid=valid, is_valid=is_valid, main=checks, reading=reading, paired=paired, cells=cells, dir=sys.argv[1])
json.dump(res, open(os.path.join(HERE, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
L = ["# E08 judgement (per frozen.json)", "", f"**Reading: {reading}**", "", "## 1. Measurement validity", "", "| Criterion | Result | Value |", "|---|---|---|"]
L += [f"| {t} | {'✅' if ok else '❌'} | {v} |" for t, ok, v in valid]
L += ["", "## 2. Main criterion", "", "| Criterion | Result | Value |", "|---|---|---|"] + [f"| {t} | {'✅' if ok else '❌'} | {v} |" for t, ok, v in checks]
L += ["", "## 3. Secondary: S_adj paired difference (σ0.5 − σ0)", ""] + [f"- ρ={k[3:]}: mean {v['mean']:+.3f}, positive {v['n_pos']}/{v['n']}" for k, v in paired.items()]
L += ["", "## 4. Cells (seed means; in parentheses, seeds with p<.05)", "", "| Cell | S_adj held-out | A held-out | S_cmp held-out | S_adj seen | text seen | untrained S_adj | embedding change |", "|---|---|---|---|---|---|---|---|"]
L += [f"| {k} | {c['S_adj']:.3f} ({c['n_p_adj']}) | {c['A']:.2f} | {c['S_cmp']:.3f} ({c['n_p_cmp']}) | {c['S_adj_seen']:.3f} | {c['text_S_adj_seen']:.3f} | {c['untr_S_adj']:.3f} ({c['n_p_untr']}) | {c['emb_held_maxchange']:.1e} |" for k, c in cells.items()]
open(os.path.join(HERE, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
