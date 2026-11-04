"""E12 · between-category RSA and block-permutation p for the text ideal and the trained states.

Usage:
  python analyze12.py text  --out results/text_ideal.json      # local, text ideal
  python analyze12.py model --states DIR --out results/model.json  # collect training results
"""
import argparse
import json
import os
from collections import Counter
from multiprocessing import Pool

import numpy as np

import wcs12

READOUTS = ["pre", "post"]
KINDS = ["untrained", "R", "M", "N", "Rp", "Np"]


def lang_info(lang, tester):
    return {"lnum": lang.lnum, "n_speakers": lang.n_speakers, "K": lang.K,
            "n_chips": int(len(lang.chips)), "n_missing_chips": lang.n_missing_chips,
            "n_tied_chips": lang.n_tied, "n_terms": len(lang.terms),
            "n_namings": len(lang.namings), "n_between_pairs": int(len(lang.pi)),
            "n_perms": int(len(tester.perms)), "exhaustive": bool(tester.exhaustive)}


def analyze_text(lnum):
    lab = wcs12.load_lab()
    lang = wcs12.Language(lnum, wcs12.load_terms()[lnum], lab)
    T = wcs12.PermTester(lang)
    out = lang_info(lang, T)
    out["deviation_counts"] = dict(Counter(lang.deviation_types()))
    for name, corp in [("R", wcs12.corpus_R(lang)), ("M", wcs12.corpus_M(lang)),
                       ("Rp", wcs12.corpus_Rp(lang))]:
        r, p = T.rsa(wcs12.text_ideal(lang, corp))
        out[name] = {"rsa": r, "p": p}
    for name, build, tag in [("N", wcs12.corpus_N, 1), ("Np", wcs12.corpus_Np, 2)]:
        vals = []
        for d in range(wcs12.N_TEXT_DRAWS):
            corp = build(lang, np.random.default_rng([lang.lnum, 100 + d, tag]))
            vals.append(T.rsa(wcs12.text_ideal(lang, corp), with_p=False)[0])
        out[name] = {"rsa": float(np.mean(vals)), "rsa_draws": vals}
    out["R_minus_N"] = out["R"]["rsa"] - out["N"]["rsa"]
    out["Rp_minus_Np"] = out["Rp"]["rsa"] - out["Np"]["rsa"]
    # Descriptive: type ablation (revert only one departure type to the majority term)
    out["ablation"] = {}
    for kind in ["shift", "merge", "jump"]:
        r, _ = T.rsa(wcs12.text_ideal(lang, wcs12.corpus_without(lang, kind)), with_p=False)
        out["ablation"][kind] = r
    return out


def analyze_trained(lang, arrays, seeds, tester=None):
    T = wcs12.PermTester(lang) if tester is None else tester
    out = lang_info(lang, T)
    for ro in READOUTS:
        res = {}
        for kind in KINDS:
            Ds = [wcs12.distmat(arrays[f"{kind}_{ro}_s{s}"]) for s in seeds]
            r, p = T.rsa_from_distmat(np.mean(Ds, 0))
            per_seed = [T.rsa_from_distmat(D, with_p=False)[0] for D in Ds]
            res[kind] = {"rsa": r, "p": p, "rsa_per_seed": per_seed}
        res["R_minus_N_paired"] = float(np.mean(np.subtract(res["R"]["rsa_per_seed"], res["N"]["rsa_per_seed"])))
        res["Rp_minus_Np_paired"] = float(np.mean(np.subtract(res["Rp"]["rsa_per_seed"], res["Np"]["rsa_per_seed"])))
        res["R_minus_N_avgmat"] = res["R"]["rsa"] - res["N"]["rsa"]
        res["Rp_minus_Np_avgmat"] = res["Rp"]["rsa"] - res["Np"]["rsa"]
        out[ro] = res
    # Descriptive: mean total variation of the model output p(term|chip) from the training-corpus ideal; ideal RSA of the N, N′ used in training
    fit, tn = {}, {}
    corpora_fixed = {"R": wcs12.corpus_R(lang), "M": wcs12.corpus_M(lang), "Rp": wcs12.corpus_Rp(lang)}
    for kind in ["R", "M", "N", "Rp", "Np"]:
        tvs = []
        for s in seeds:
            if kind in corpora_fixed:
                P = wcs12.text_ideal(lang, corpora_fixed[kind])
            else:
                idx = arrays[f"corpus_{kind}_s{s}"].astype(int) - (wcs12.N_CHIPS + 2)
                corp = [(sp, c, lang.terms[i]) for (sp, c, _), i in zip(lang.namings, idx)]
                P = wcs12.text_ideal(lang, corp)
                tn.setdefault(kind, []).append(T.rsa(P, with_p=False)[0])
            Q = arrays[f"{kind}_pterm_s{s}"]
            tvs.append(float(0.5 * np.abs(P - Q).sum(1).mean()))
        fit[kind] = float(np.mean(tvs))
    out["fit_tv"] = fit
    out["text_ideal_of_training_draws"] = tn
    return out


def analyze_states_file(path_and_seeds):
    path, seeds = path_and_seeds
    lnum = int(os.path.basename(path)[len("states_L"):-len(".npz")])
    lab = wcs12.load_lab()
    lang = wcs12.Language(lnum, wcs12.load_terms()[lnum], lab)
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    return analyze_trained(lang, arrays, seeds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["text", "model"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--states")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    langs = [l.lnum for l in wcs12.select_languages()]
    with Pool(a.procs) as pool:
        if a.what == "text":
            res = pool.map(analyze_text, langs)
        else:
            files = [(os.path.join(a.states, f"states_L{L}.npz"), [0, 1, 2, 3, 4]) for L in langs]
            missing = [f for f, _ in files if not os.path.exists(f)]
            if missing:
                raise SystemExit(f"missing {len(missing)} state files: {missing[:5]}")
            res = pool.map(analyze_states_file, files)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print(f"{len(res)} languages → {a.out}")


if __name__ == "__main__":
    main()
