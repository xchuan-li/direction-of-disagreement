"""E32 summary: z-scores of the simulation against the deterministic values, relative differences at points on the circle, sigma* minus the formula; writes results/e32_summary.json."""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "results", "e32.json")))

ex = {(r["K"], round(r["s"], 6), round(r["sigma"], 6), round(r["tau"], 6)): r for r in d["b_exact"]}
ref = {(r["K"], round(r["s"], 6)): r for r in d["b_exact"] if r["tau"] == 0}

circ = []
for r in d["b_exact"]:
    if r["tau"] == 0:
        continue
    r0 = ref[(r["K"], round(r["s"], 6))]
    row = dict(K=r["K"], s=r["s"], sigma=r["sigma"], tau=r["tau"],
               rel_e=r["e"] / r0["e"] - 1, rel_C=r["C"] / r0["C"] - 1)
    if "L" in r:
        row["abs_L"] = r["L"] - r0["L"]
    circ.append(row)
mx = {}
for s in sorted({round(c["s"], 6) for c in circ}):
    cs = [c for c in circ if round(c["s"], 6) == s]
    mx[s] = dict(max_rel_e=max(abs(c["rel_e"]) for c in cs), max_rel_C=max(abs(c["rel_C"]) for c in cs),
                 max_abs_L=max((abs(c["abs_L"]) for c in cs if "abs_L" in c), default=None))

def zrows(mcs, keys):
    out = []
    for r in mcs:
        s = round(math.hypot(r["sigma"], r["tau"]), 6)
        e0 = ref[(r["K"], s)]
        row = dict(K=r["K"], s=s, sigma=r["sigma"], tau=r["tau"])
        for k in keys:
            row[k] = r[k]
            row[k + "_exact"] = e0[k]
            row["z_" + k] = (r[k] - e0[k]) / r[k + "_se"] if r[k + "_se"] > 0 else None
        out.append(row)
    return out

zeC = zrows(d["b_mc_eC"], ["e", "C"])
zL = zrows(d["b_mc_L"], ["L"])
zs = [v for r in zeC for v in (r["z_e"], r["z_C"]) if v is not None] + [r["z_L"] for r in zL if r["z_L"] is not None]
c_rows = [dict(K=r["K"], tau=r["tau"], sigma_star=r["sigma_star"], pred=r["pred"], diff=r["sigma_star"] - r["pred"],
               max_abs_W_minus_Wtilde=r["max_abs_W_minus_Wtilde"], W_star=r["W_star"], W_at_0=r["W_at_0"],
               fine_W_minus_W0=r.get("fine_W_minus_W0")) for r in d["c"]]
summ = dict(validate=d["validate"], circle_maxdev=mx, mc_eC=zeC, mc_L=zL,
            z_all=dict(n=len(zs), max_abs=max(abs(z) for z in zs), chi2=sum(z * z for z in zs)),
            s_star={r["K"]: dict(s_star=r["s_star"], W_star=r["W_star"], unimodal=r["increasing_before"] and r["decreasing_after"],
                                 sign_changes=r["diff_sign_changes"], s_range=[r["grid_s"][0], r["grid_s"][-1]]) for r in d["s_star"]},
            c=c_rows, a=d["a"])
json.dump(summ, open(os.path.join(HERE, "results", "e32_summary.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(dict(circle_maxdev=mx, z_all=summ["z_all"], s_star=summ["s_star"]), indent=1))
for r in zeC:
    print(f"MC K={r['K']} s={r['s']} σ={r['sigma']:.3f} τ={r['tau']:.3f}: e {r['e']:.5f} (exact {r['e_exact']:.5f}, z {r['z_e']:+.2f})  "
          f"C {r['C']:.5f} (exact {r['C_exact']:.5f}, z {r['z_C']:+.2f})")
for r in zL:
    print(f"MC L K={r['K']} s={r['s']} σ={r['sigma']:.4f} τ={r['tau']:.4f}: {r['L']:.4f} (exact {r['L_exact']:.4f}, z {r['z_L']:+.2f})")
for r in c_rows:
    print(f"c K={r['K']} τ={r['tau']}: σ*={r['sigma_star']:.5f} pred {r['pred']:.5f} diff {r['diff']:+.1e} max|W−W̃| {r['max_abs_W_minus_Wtilde']:.1e}"
          + (f" fine ΔW {['%.2e' % v for v in r['fine_W_minus_W0']]}" if r['fine_W_minus_W0'] else ""))
for r in d["a"]:
    print("a", r["K"], r["tau"], [(f["h"], round(f["slope"], 6)) for f in r["fd"]])
