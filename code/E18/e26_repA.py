"""E26 supplement: rerun the fast sampler for case A (n=20,000, m=100) with new seeds and pool it with the first run, to test whether
the chi^2 (12.5/6) of the first run's L/sigma against the semi-exact value is just sampling noise."""
import json, math, os
import numpy as np
import e26_slope as e

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "results", "e26.json")))
first = [r for r in d["cases"][0]["rows"] if r["method"] == "fast"]
rng = np.random.default_rng(26_2026_10_18_2)
out = []
for r in first:
    sg, reps = r["sigma"], r["reps"]
    L, C = e.sim_fast(20_000, 100, sg, reps, rng, batch=20_000)
    out.append(dict(sigma=sg, reps=reps, L=float(L.mean()), L_se=float(L.std(ddof=1) / math.sqrt(reps)),
                    C=float(C.mean()), C_se=float(C.std(ddof=1) / math.sqrt(reps)), L_semi=r["L_semi"],
                    L_first=r["L"], L_first_se=r["L_se"]))
    o = out[-1]
    print(f"σ={sg:.3e} rep2 L/σ={o['L']/sg:.3f}±{o['L_se']/sg:.3f} first {o['L_first']/sg:.3f} semi {o['L_semi']/sg:.3f}", flush=True)
z1 = np.array([(o["L_first"] - o["L_semi"]) / o["L_first_se"] for o in out])
z2 = np.array([(o["L"] - o["L_semi"]) / o["L_se"] for o in out])
Lc = np.array([(o["L"] / o["L_se"] ** 2 + o["L_first"] / o["L_first_se"] ** 2) / (1 / o["L_se"] ** 2 + 1 / o["L_first_se"] ** 2) for o in out])
sec = np.array([1 / math.sqrt(1 / o["L_se"] ** 2 + 1 / o["L_first_se"] ** 2) for o in out])
sig = np.array([o["sigma"] for o in out])
zc = (Lc - np.array([o["L_semi"] for o in out])) / sec
a, a_se, beta, chi2, dof = e.wls_intercept(sig, Lc / sig, sec / sig, deg=2)
res = dict(rows=out, chi2_first_vs_semi=float(np.sum(z1 ** 2)), chi2_rep2_vs_semi=float(np.sum(z2 ** 2)),
           chi2_combined_vs_semi=float(np.sum(zc ** 2)), dof=len(out), z_combined=zc.tolist(),
           fit_combined=dict(a=a, se=a_se, beta=beta, chi2=chi2, dof=dof),
           z_claim_combined=(a - d["cases"][0]["stats"]["a_claim"]) / a_se)
print({k: v for k, v in res.items() if k != "rows"}, flush=True)
json.dump(res, open(os.path.join(HERE, "results", "e26_repA.json"), "w"), indent=1)
