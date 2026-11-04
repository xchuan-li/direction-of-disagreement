"""E09 judgement: read results/*.json, judge by B18d4 section 6, write summary.json. Written before the run."""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIGMAS, RHOS, SEEDS = [0.0, 0.5], [0.0, 0.05, 0.2], list(range(20, 30))
KEYS = ["S_form_hold", "A_hold", "S_cmp_hold", "S_form_seen"]


def load():
    R = {}
    for f in glob.glob(os.path.join(HERE, "results", "*.json")):
        r = json.load(open(f))
        R[(r["sigma"], r["rho"], r["seed"])] = r
    missing = [(s, r, k) for s in SIGMAS for r in RHOS for k in SEEDS if (s, r, k) not in R]
    assert not missing, f"missing {len(missing)} models: {missing[:5]}"
    return R


def stat(vals, ps=None):
    v = np.array(vals, float)
    out = dict(mean=round(float(v.mean()), 4), sd=round(float(v.std(ddof=1)), 4),
               min=round(float(v.min()), 4), max=round(float(v.max()), 4), per_seed=[round(float(x), 4) for x in v])
    if ps is not None:
        out["n_p05"] = int((np.array(ps) < 0.05).sum())
    return out


def cell(R, s, r, which="trained"):
    rs = [R[(s, r, k)][which] for k in SEEDS]
    out = {}
    for key in KEYS:
        pk = "p_" + key
        out[key] = stat([x[key] for x in rs], [x[pk] for x in rs] if pk in rs[0] else None)
    out["A_seen"] = stat([x["A_seen"] for x in rs])
    out["mass_w_hold"] = stat([x["mass_w_hold"] for x in rs])
    out["mass_o_hold"] = stat([x["mass_o_hold"] for x in rs])
    return out


def main():
    R = load()
    cells = {f"sigma{s}_rho{r}": cell(R, s, r) for s in SIGMAS for r in RHOS}
    for s in SIGMAS:
        for r in RHOS:
            c = cells[f"sigma{s}_rho{r}"]
            c["text_S_form_seen"] = stat([R[(s, r, k)]["text_ref"]["S_form_seen"] for k in SEEDS])
            if r > 0:
                c["text_S_cmp_hold_lsq"] = stat([R[(s, r, k)]["text_ref"]["S_cmp_hold_lsq"] for k in SEEDS])

    # Untrained: one initialization per seed; check that readouts at init agree across conditions for the same seed
    for k in SEEDS:
        ref = R[(0.0, 0.0, k)]["untrained"]
        for s in SIGMAS:
            for r in RHOS:
                assert R[(s, r, k)]["untrained"] == ref, f"untrained readouts differ for seed {k}"
    untrained = {key: stat([R[(0.0, 0.0, k)]["untrained"][key] for k in SEEDS],
                           [R[(0.0, 0.0, k)]["untrained"]["p_" + key] for k in SEEDS]) for key in KEYS}

    emb = dict(rho0_all_unchanged=all(R[(s, 0.0, k)]["hold_emb_unchanged"] for s in SIGMAS for k in SEEDS),
               rho_pos_all_changed=all(not R[(s, r, k)]["hold_emb_unchanged"] for s in SIGMAS for r in RHOS if r > 0 for k in SEEDS),
               hold_in_adj_total=sum(R[(s, r, k)]["corpus"]["hold_in_adj"] for s in SIGMAS for r in RHOS for k in SEEDS))

    # Section 6
    c = lambda s, r: cells[f"sigma{s}_rho{r}"]
    v_cmp = {str(s): dict(mean=c(s, 0.2)["S_cmp_hold"]["mean"], n_p05=c(s, 0.2)["S_cmp_hold"]["n_p05"],
                          ok=c(s, 0.2)["S_cmp_hold"]["mean"] >= 0.5 and c(s, 0.2)["S_cmp_hold"]["n_p05"] >= 8) for s in SIGMAS}
    v_untr = dict(n_p05=untrained["S_form_hold"]["n_p05"], ok=untrained["S_form_hold"]["n_p05"] <= 2)
    v_rho0 = {str(s): dict(n_p05=c(s, 0.0)["S_form_hold"]["n_p05"], ok=c(s, 0.0)["S_form_hold"]["n_p05"] <= 2) for s in SIGMAS}
    valid = all(x["ok"] for x in v_cmp.values()) and v_untr["ok"] and all(x["ok"] for x in v_rho0.values())

    main_ = {str(s): dict(mean=c(s, 0.2)["S_form_hold"]["mean"], n_p05=c(s, 0.2)["S_form_hold"]["n_p05"],
                          holds=c(s, 0.2)["S_form_hold"]["mean"] >= 0.3 and c(s, 0.2)["S_form_hold"]["n_p05"] >= 8) for s in SIGMAS}
    m0, m5 = main_["0.0"]["holds"], main_["0.5"]["holds"]
    if not valid:
        reading = "Measurement invalid, claim not judged"
    elif m0 and m5:
        reading = "Holds at both σ: merging does not depend on boundary disagreement"
    elif m5 and not m0:
        reading = "Holds only at σ=0.5: merging requires boundary disagreement"
    elif m0 and not m5:
        reading = "Holds only at σ=0: case not listed in section 6, item 3"
    else:
        reading = "Neither holds and measurement valid: behaviorally stored separately"

    paired = {}
    for r in RHOS:
        d = [R[(0.5, r, k)]["trained"]["S_form_hold"] - R[(0.0, r, k)]["trained"]["S_form_hold"] for k in SEEDS]
        dA = [R[(0.5, r, k)]["trained"]["A_hold"] - R[(0.0, r, k)]["trained"]["A_hold"] for k in SEEDS]
        paired[f"rho{r}"] = dict(S_form_hold=dict(mean=round(float(np.mean(d)), 4), n_pos=int((np.array(d) > 0).sum()),
                                                  per_seed=[round(x, 4) for x in d]),
                                 A_hold=dict(mean=round(float(np.mean(dA)), 4), n_pos=int((np.array(dA) > 0).sum())))

    out = dict(cells=cells, untrained=untrained, embedding_and_corpus_checks=emb,
               judgement=dict(valid=valid, valid_parts=dict(S_cmp_rho02=v_cmp, untrained_S_form=v_untr, rho0_S_form=v_rho0),
                              main=main_, reading=reading),
               secondary_paired_sigma05_minus_sigma0=paired,
               kat=json.load(open(os.path.join(HERE, "kat.json"))))
    json.dump(out, open(os.path.join(HERE, "summary.json"), "w"), ensure_ascii=False, indent=1)

    print("cell\t\tS_adj(held-out) mean p<.05\tA mean p<.05\tS_cmp(held-out) mean p<.05\tS_adj(seen) mean p<.05")
    for s in SIGMAS:
        for r in RHOS:
            x = c(s, r)
            print(f"σ{s} ρ{r}\t" + "\t".join(f"{x[k]['mean']:.3f} {x[k].get('n_p05', '-')}/10" for k in KEYS))
    print("untrained\t\t" + "\t".join(f"{untrained[k]['mean']:.3f} {untrained[k]['n_p05']}/10" for k in KEYS))
    print("measurement valid:", valid, json.dumps(out["judgement"]["valid_parts"], ensure_ascii=False))
    print("main criterion:", json.dumps(main_, ensure_ascii=False))
    print("reading:", reading)
    print("secondary (σ0.5−σ0):", json.dumps({k: v["S_form_hold"] for k, v in paired.items()}, ensure_ascii=False))
    print("embedding and corpus:", emb)


if __name__ == "__main__":
    main()
