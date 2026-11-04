#!/usr/bin/env python3
"""E15 summary: toy (Pythia vs E01's small transformer on the same corpora) and WCS (vs E11, seeds 0-2).
Usage: python3 analyze.py <results dir> [<out summary.json>]"""
import glob, json, os, sys
import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
E01 = os.path.join(HERE, "..", "E01", "results", "4584413")
E11 = os.path.join(HERE, "..", "E11", "results", "4591119")

def load(d):
    return [json.loads(l) for f in sorted(glob.glob(os.path.join(d, "slot*.jsonl"))) for l in open(f)]

def e01_lookup():
    out = {}
    for f in glob.glob(os.path.join(E01, "task*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            if r["vtype"] == "inter" and r["spk"] == 0 and r["n_sent"] == 20000:
                out[(r["K"], r["sigma"], r["seed"])] = r
    return out

def toy_table(rs):
    e01 = e01_lookup()
    cells = {}
    for r in rs:
        cells.setdefault((r.get("words", "new"), r["K"], r["sigma"]), []).append(r)
    tab = []
    for (w, K, sg), v in sorted(cells.items()):
        v = sorted(v, key=lambda r: r["seed"])
        row = dict(words=w, K=K, sigma=sg, n=len(v), seeds=[r["seed"] for r in v])
        for nm in ("lm", "lmpost", "lmout", "pre0", "rand0", "ideal"):
            x = np.array([r[f"{nm}_rsa_between"] for r in v])
            row[nm] = float(x.mean()); row[f"{nm}_sd"] = float(x.std(ddof=1)) if len(x) > 1 else 0.0
            row[f"{nm}_sig"] = int(sum(r[f"{nm}_p"] < .05 for r in v))
            row[f"{nm}_seeds"] = [float(a) for a in x]
        row["excess"] = float(np.mean([r["excess"] for r in v]))
        row["term_mass"] = float(np.mean([r["term_mass"] for r in v]))
        row["lm_layers"] = np.mean([r["lm_layers"] for r in v], 0).round(3).tolist()
        row["secs"] = float(np.mean([r["secs"] for r in v]))
        ref = [e01.get((K, sg, r["seed"])) for r in v]
        if w == "new" and all(ref):
            x = np.array([e["lm_rsa_between"] for e in ref])
            row["e01_lm"] = float(x.mean()); row["e01_lm_sig"] = int(sum(e["lm_p"] < .05 for e in ref))
            row["e01_ideal_match"] = float(max(abs(e["ideal_rsa_between"] - r["ideal_rsa_between"]) for e, r in zip(ref, v)))
        tab.append(row)
    return tab

def wcs_table(rs):
    per = []
    for r in sorted(rs, key=lambda r: r["lang"]):
        row = {k: r[k] for k in ("lang", "name", "S", "T", "n", "K", "ideal_R", "ideal_R_p", "ideal_N", "ideal_M")}
        for k in ("R", "M", "N", "pre0", "rand0", "Rpost"):
            if f"lm_{k}" in r:
                row[f"lm_{k}"], row[f"lm_{k}_p"] = r[f"lm_{k}"], r[f"lm_{k}_p"]
        if "lm_RminusN" in r:
            row["lm_RminusN"] = r["lm_RminusN"]
        row["seed_R"], row["seed_N"] = r["lm_seed_rsa"]["R"], r["lm_seed_rsa"].get("N")
        for k, t in r["train"].items():
            row[f"excess_{k}"] = float(np.mean([x["excess"] for x in t]))
        for k, v in r["lm_layers"].items():
            row[f"lm_layers_{k}"] = np.round(v, 3).tolist()
        f = os.path.join(E11, f"lang{r['lang']:03d}.json")
        if os.path.exists(f):
            e = json.load(open(f))
            ns = len(r["seeds"])
            row["e11_ideal_R_match"] = abs(e["ideal_R"] - r["ideal_R"])
            row["e11_lm_R_s"] = float(np.mean(e["lm_seed_rsa"]["R"][:ns]))
            row["e11_lm_N_s"] = float(np.mean(e["lm_seed_rsa"]["N"][:ns]))
            row["e11_lm_M_s"] = float(np.mean(e["lm_seed_rsa"]["M"][:ns]))
            row["e11_RminusN_s"] = row["e11_lm_R_s"] - row["e11_lm_N_s"]
            row["e11_lm_R_5seed"], row["e11_lm_R_5seed_p"] = e["lm_R"], e["lm_R_p"]
        per.append(row)
    a = lambda k: np.array([p[k] for p in per])
    def wx(x):
        x = x[np.abs(x) > 1e-12]
        return float(wilcoxon(x, alternative="greater").pvalue) if len(x) else float("nan")
    s = dict(n_lang=len(per))
    for k in ("R", "M", "N", "pre0", "rand0", "Rpost"):
        if f"lm_{k}" in per[0]:
            s[f"lm_{k}_median"] = float(np.median(a(f"lm_{k}"))); s[f"lm_{k}_sig"] = int(np.sum(a(f"lm_{k}_p") < .05))
    d = a("lm_RminusN") if "lm_RminusN" in per[0] else np.zeros(0)
    if len(d):
        s.update(lm_RminusN_median=float(np.median(d)), lm_RminusN_pos=int(np.sum(d > 0)), lm_RminusN_wilcoxon_p=wx(d))
    di = a("ideal_R") - a("ideal_N")
    s.update(ideal_R_median=float(np.median(a("ideal_R"))), ideal_R_sig=int(np.sum(a("ideal_R_p") < .05)),
             ideal_N_median=float(np.median(a("ideal_N"))), ideal_RminusN_median=float(np.median(di)), ideal_RminusN_pos=int(np.sum(di > 0)))
    if all("e11_lm_R_s" in p for p in per):
        s.update(e11_R_median=float(np.median(a("e11_lm_R_s"))), e11_N_median=float(np.median(a("e11_lm_N_s"))),
                 e11_M_median=float(np.median(a("e11_lm_M_s"))),
                 e11_RminusN_median=float(np.median(a("e11_RminusN_s"))), e11_RminusN_pos=int(np.sum(a("e11_RminusN_s") > 0)),
                 e11_ideal_R_maxdiff=float(np.max(a("e11_ideal_R_match"))))
        if len(d):
            s["pythia_minus_e11_RminusN_median"] = float(np.median(d - a("e11_RminusN_s")))
            s["pythia_gt_e11_RminusN"] = int(np.sum(d > a("e11_RminusN_s")))
    for k in [k for k in per[0] if k.startswith("excess_")]:
        s[f"{k}_median"] = float(np.median(a(k)))
    for k in [k for k in per[0] if k.startswith("lm_layers_")]:
        s[f"{k}_median"] = np.median(np.array([p[k] for p in per]), 0).round(3).tolist()
    return s, per

if __name__ == "__main__":
    rs = load(sys.argv[1])
    toy = toy_table([r for r in rs if r["unit"] == "toy"])
    w = [r for r in rs if r["unit"] == "wcs"]
    out = dict(results_dir=os.path.abspath(sys.argv[1]), n_units=len(rs), toy=toy)
    if w:
        out["wcs_summary"], out["wcs_per_lang"] = wcs_table(w)
    for t in toy:
        e = f" | E01 {t['e01_lm']:.2f} ({t['e01_lm_sig']})" if "e01_lm" in t else ""
        print(f"{t['words']:5s} K={t['K']} s={t['sigma']:<4} lr? n={t['n']}: lm {t['lm']:.2f}±{t['lm_sd']:.2f} ({t['lm_sig']}/{t['n']}) "
              f"post {t['lmpost']:.2f} out {t['lmout']:.2f} | pre0 {t['pre0']:.2f} ({t['pre0_sig']}) rand0 {t['rand0']:.2f} ({t['rand0_sig']}) "
              f"ideal {t['ideal']:.2f} | excess {t['excess']:.3f}{e}")
    if w:
        print(json.dumps(out["wcs_summary"], indent=1))
    if len(sys.argv) > 2:
        json.dump(out, open(sys.argv[2], "w"), indent=1)
