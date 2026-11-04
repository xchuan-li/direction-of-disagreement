#!/usr/bin/env python3
"""E30 (exploration, self-review 1 T4): a misdirected control for WCS that keeps the concentration of disagreement.

Both reviewers of self-review 1 noted that the misdirected corpus N (deviant terms redrawn by overall term frequency)
changes two things at once: where the deviations point, and how concentrated they are (N spreads them over many terms).
Here a second control, Nc, keeps every chip's deviation profile and relabels it consistently:
  draw a derangement pi of the language's terms (pi(k) != k); every deviant naming with term k becomes pi(k);
  if pi(k) is the chip's own majority term (or k itself), follow pi until it is neither (fallback: a random term,
  excluding both). Per chip, the number of deviant namings and the shape of their distribution over terms are kept;
  across chips, chips that shared a deviant term still share one. Only what the deviations point to changes.
Text ideal only (no training): between-category RSA of p(term | chip) as in E11 (CIELAB, block permutation).
Reported per language: R, N (mean of 20 draws, as E11), Nc (mean of 20 derangements); R - Nc; concentration of
deviations per chip (entropy of the deviant-term distribution, chips with >= 2 deviant namings); share of deviant
namings that go to a neighbouring category (majority term of one of the 6 nearest chips in CIELAB).
"""
import json, os, sys
import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "E11"))
import wcs_common as W

N_DRAWS = 20

def derangement(T, rng):
    while True:
        p = rng.permutation(T)
        if not np.any(p == np.arange(T)):
            return p

def misdirect_consistent(L, Y, rng):
    pi = derangement(L.T, rng)
    Y2 = Y.copy()
    s, c = L.deviations(Y)
    fallback = 0
    for k in range(len(s)):
        orig, m = Y[s[k], c[k]], L.modal[c[k]]
        cand, steps = pi[orig], 0
        while (cand == m or cand == orig) and steps < L.T:
            cand, steps = pi[cand], steps + 1
        if cand == m or cand == orig:
            choices = [t for t in range(L.T) if t != m and t != orig]
            cand = rng.choice(choices); fallback += 1
        Y2[s[k], c[k]] = cand
    return Y2, fallback / max(len(s), 1)

def concentration(L, Y):
    """Mean entropy (bits) of the deviant-term distribution over chips with >= 2 deviant namings."""
    s, c = L.deviations(Y)
    H = []
    for chip in np.unique(c):
        terms = Y[s[c == chip], chip]
        if len(terms) < 2:
            continue
        _, n = np.unique(terms, return_counts=True)
        p = n / n.sum(); H.append(float(-(p * np.log2(p)).sum()))
    return float(np.mean(H)) if H else float("nan")

def neighbour_share(L, Y):
    s, c = L.deviations(Y)
    if len(s) == 0:
        return float("nan")
    nbr = L.modal[L.nn[c]]
    return float(np.mean((nbr == Y[s, c][:, None]).any(1)))

def kat():
    """Known answers: a derangement has no fixed point; consistent misdirection keeps the number of deviations."""
    rng = np.random.default_rng(0)
    p = derangement(7, rng)
    assert not np.any(p == np.arange(7))
    return "passed"

def main(out):
    os.makedirs(out, exist_ok=True)
    X, data = W.load_lab(), W.load_terms()
    langs = json.load(open(os.path.join(HERE, "..", "E11", "frozen.json")))["languages"]
    res = []
    for lid in langs:
        L = W.Lang(data[lid], X)
        g = W.Geo(L.X, L.cat)
        rng = np.random.default_rng(29000 + lid)
        rep = lambda Y: W.eucdist(L.rep(Y))
        R = g.rsa(rep(L.Y))
        Ns, Ncs, fb, HN, HNc, nbN, nbNc = [], [], [], [], [], [], []
        for _ in range(N_DRAWS):
            Yn = L.misdirect(L.Y, rng); Ns.append(g.rsa(rep(Yn))); HN.append(concentration(L, Yn)); nbN.append(neighbour_share(L, Yn))
            Yc, f = misdirect_consistent(L, L.Y, rng); Ncs.append(g.rsa(rep(Yc))); fb.append(f); HNc.append(concentration(L, Yc)); nbNc.append(neighbour_share(L, Yc))
        nd_R = len(L.deviations(L.Y)[0]); nd_c = len(L.deviations(Yc)[0])
        res.append(dict(lang=lid, K=int(L.K), R=R, N=float(np.mean(Ns)), Nc=float(np.mean(Ncs)), Nc_sd=float(np.std(Ncs)),
                        H_R=concentration(L, L.Y), H_N=float(np.nanmean(HN)), H_Nc=float(np.nanmean(HNc)),
                        nbr_R=neighbour_share(L, L.Y), nbr_N=float(np.nanmean(nbN)), nbr_Nc=float(np.nanmean(nbNc)),
                        fallback=float(np.mean(fb)), n_dev_R=nd_R, n_dev_Nc=nd_c))
        print(lid, round(R, 3), round(res[-1]["N"], 3), round(res[-1]["Nc"], 3), flush=True)
    arr = lambda k: np.array([r[k] for r in res])
    d_N, d_Nc = arr("R") - arr("N"), arr("R") - arr("Nc")
    summ = dict(kat=kat(), n_lang=len(res),
                median=dict(R=float(np.median(arr("R"))), N=float(np.median(arr("N"))), Nc=float(np.median(arr("Nc")))),
                R_minus_N=dict(median=float(np.median(d_N)), pos=int((d_N > 0).sum()), wilcoxon_p=float(wilcoxon(d_N, alternative="greater").pvalue)),
                R_minus_Nc=dict(median=float(np.median(d_Nc)), pos=int((d_Nc > 0).sum()), wilcoxon_p=float(wilcoxon(d_Nc, alternative="greater").pvalue),
                                min=float(d_Nc.min()), max=float(d_Nc.max())),
                Nc_minus_N=dict(median=float(np.median(arr("Nc") - arr("N"))), pos=int(((arr("Nc") - arr("N")) > 0).sum())),
                entropy_bits=dict(R=float(np.nanmedian(arr("H_R"))), N=float(np.nanmedian(arr("H_N"))), Nc=float(np.nanmedian(arr("H_Nc")))),
                neighbour_share=dict(R=float(np.nanmedian(arr("nbr_R"))), N=float(np.nanmedian(arr("nbr_N"))), Nc=float(np.nanmedian(arr("nbr_Nc")))),
                fallback_mean=float(np.mean(arr("fallback"))), deviations_kept=bool(np.all(arr("n_dev_R") == arr("n_dev_Nc"))))
    json.dump(res, open(os.path.join(out, "per_lang.json"), "w"), indent=1)
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))

if __name__ == "__main__":
    main(sys.argv[1])
