"""E22 · E28 judgement: B18d13 section 3 (V0, V1, V2, P1-P3 for each of the two word assignments).

Usage: python e28_analyze.py --res DIR --out out/e28_summary.json
"""
import argparse
import json
import os

import numpy as np

from common import ToyTest, edist, text_ideal
from e28_natural import ASSIGN, K, N_OBJ, SIGMAS, corpus, task_name

SEEDS = range(10, 20)


def probs(lp):
    p = np.exp(lp - lp.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    T = ToyTest(K)
    rows = []
    for a in ASSIGN:
        for s in SIGMAS:
            for seed in SEEDS:
                z = np.load(os.path.join(args.res, task_name((a, s, seed)) + ".npz"))
                row = dict(assign=a, sigma=s, seed=seed, excess=float(z["excess"]), cmp_acc=float(z["cmp_acc"]),
                           cmp_spearman=float(z["cmp_winrate_spearman"]))
                for k, X in (("pre", z["pre"]), ("post", z["post"]), ("out", probs(z["logp_words"])),
                             ("frames", z["frames_pre"])):
                    row[f"rsa_{k}"], row[f"p_{k}"] = T.test(edist(X), seed=seed)
                rows.append(row)
    # floor: V1 is one randomly initialized network per seed; V2 (pretrained, not fine-tuned) has a single value
    v1, v2 = [], None
    for seed in SEEDS:
        z = np.load(os.path.join(args.res, task_name(("consistent", 0.0, seed)) + ".npz"))
        r, p = T.test(edist(z["v1_pre"]), seed=seed)
        rp, pp = T.test(edist(z["v1_post"]), seed=seed)
        v1.append(dict(seed=seed, rsa=r, p=p, rsa_post=rp, p_post=pp))
        if v2 is None:
            v2_pre, v2_post = z["v2_pre"], z["v2_post"]
        else:
            assert np.allclose(z["v2_pre"], v2_pre, rtol=1e-3, atol=1e-2)  # same pretrained network; differs across GPUs only by floating-point error
        v2 = True
    v2r, v2p = T.test(edist(v2_pre), seed=0)
    v2rp, v2pp = T.test(edist(v2_post), seed=0)
    # text ideal (independent of the word assignment: only the word names change)
    ideal = {}
    for s in SIGMAS:
        vals = []
        for seed in SEEDS:
            o, g, _ = corpus(s, seed)
            vals.append(T.test(edist(text_ideal(o, g, N_OBJ, K)), seed=seed))
        ideal[str(s)] = dict(mean=float(np.mean([v[0] for v in vals])), n_sig=int(sum(v[1] < .05 for v in vals)))
    out = dict(V1=dict(n_sig=int(sum(r["p"] < .05 for r in v1)), mean=float(np.mean([r["rsa"] for r in v1])),
                       n_sig_post=int(sum(r["p_post"] < .05 for r in v1)), rows=v1),
               V2=dict(rsa=v2r, p=v2p, rsa_post=v2rp, p_post=v2pp, pass_=bool(v2p >= .05)),
               text_ideal=ideal, assign={})
    confirmed = True
    for a in ASSIGN:
        sub = {s: [r for r in rows if r["assign"] == a and r["sigma"] == s] for s in SIGMAS}
        n_sig = {s: int(sum(r["p_pre"] < .05 for r in sub[s])) for s in SIGMAS}
        mean = {s: float(np.mean([r["rsa_pre"] for r in sub[s]])) for s in SIGMAS}
        v0 = float(np.median([r["excess"] for s in (0.35, 0.75) for r in sub[s]]))
        J = dict(V0=dict(median=v0, max=float(max(r["excess"] for s in (0.35, 0.75) for r in sub[s])),
                         pass_=bool(v0 <= 0.25)),
                 V1=dict(n_sig=out["V1"]["n_sig"], pass_=bool(out["V1"]["n_sig"] <= 2)),
                 V2=dict(p=v2p, pass_=bool(v2p >= .05)),
                 P1=dict(n_sig=n_sig[0.0], pass_=bool(n_sig[0.0] <= 2)),
                 P2=dict(n_sig_035=n_sig[0.35], n_sig_075=n_sig[0.75],
                         pass_=bool(n_sig[0.35] >= 8 and n_sig[0.75] >= 8)),
                 P3=dict(means=[mean[0.0], mean[0.35], mean[0.75]], pass_=bool(mean[0.0] < mean[0.35] < mean[0.75])))
        J["valid"] = all(J[k]["pass_"] for k in ("V0", "V1", "V2"))
        J["pass_main"] = all(J[k]["pass_"] for k in ("P1", "P2", "P3"))
        desc = {}
        for k in ("pre", "post", "out", "frames"):
            desc[k] = {str(s): dict(mean=float(np.mean([r[f"rsa_{k}"] for r in sub[s]])),
                                    n_sig=int(sum(r[f"p_{k}"] < .05 for r in sub[s]))) for s in SIGMAS}
        desc["excess_median"] = {str(s): float(np.median([r["excess"] for r in sub[s]])) for s in SIGMAS}
        desc["cmp_acc_mean"] = {str(s): float(np.mean([r["cmp_acc"] for r in sub[s]])) for s in SIGMAS}
        desc["cmp_spearman_mean"] = {str(s): float(np.mean([r["cmp_spearman"] for r in sub[s]])) for s in SIGMAS}
        J["descriptive"] = desc
        out["assign"][a] = J
        confirmed = confirmed and J["valid"] and J["pass_main"]
    out["confirmed"] = bool(confirmed)
    out["rows"] = rows
    json.dump(out, open(args.out, "w"), indent=1, default=float)
    for a, J in out["assign"].items():
        print(a, {k: J[k] for k in ("V0", "V1", "V2", "P1", "P2", "P3", "valid", "pass_main")})
    print("text ideal", ideal)
    print("confirmed", out["confirmed"])


if __name__ == "__main__":
    main()
