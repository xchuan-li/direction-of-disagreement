"""E22 · E21 re-check: text ideal (T1, T2) and the estimation-error reference (descriptive only).

Usage: python -I e21_text.py [--out out/e21_text.json] (give the full path when calling from outside code/E22)
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SegTest, edist  # noqa: E402
from e21_data import exp2_errors, load_2021, load_2022  # noqa: E402

N_DRAWS = 20
N_PERM_T2 = 1000


class Rsa:
    """Between-category RSA: category = majority term; true distance = absolute difference of stimulus positions (1-D); block permutation as in E11."""

    def __init__(self, d):
        self.d = d
        self.S = SegTest(d.pos[:, None], d.maj)

    def r(self, term):
        return self.S.rsa_dist(edist(self.d.ideal(term)))

    def test(self, term, seed):
        return self.S.test(edist(self.d.ideal(term)), nperm=1000, seed=seed)


def t2(d, R, Nd, rng):
    """Swap by speaker: each speaker flips one coin; A uses the misdirected answers of speakers with coin 1 and the real answers of the rest, B the reverse;
    statistic = mean of rsa(A) - rsa(B) over 20 misdirected corpora (the 20 misdirected corpora are drawn once and shared across permutations)."""
    obs = R.r(d.term) - np.mean([R.r(n) for n in Nd])
    null = []
    for _ in range(N_PERM_T2):
        coin = rng.integers(0, 2, d.n_spk).astype(bool)
        m = coin[d.spk]
        null.append(np.mean([R.r(np.where(m, n, d.term)) - R.r(np.where(m, d.term, n)) for n in Nd]))
    null = np.array(null)
    return float(obs), float((np.sum(null >= obs - 1e-12) + 1) / (N_PERM_T2 + 1)), null


def estimation_reference(d, R, rng, n_rep=20):
    """Estimation-error reference: synthetic speakers with identical boundaries and only estimation error (probability words only)."""
    p2, e2 = exp2_errors()
    stims = np.array(d.stims)
    lo, hi = stims.min(), stims.max()
    true_maj = d.maj
    out = []
    for _ in range(n_rep):
        v = stims[d.obj]
        e = np.empty(len(v))
        for val in np.unique(v):
            pool = e2[np.abs(p2 - val) <= 5]
            idx = np.where(v == val)[0]
            e[idx] = rng.choice(pool, size=len(idx))
        vp = np.clip(v + e, lo, hi)
        near = np.abs(stims[None, :] - vp[:, None]).argmin(1)  # stimulus nearest to v' (ties go to the smaller one)
        syn = true_maj[near]
        r = R.r(syn)
        nn = np.mean([R.r(d.misdirect(rng, term=syn)) for _ in range(N_DRAWS)])
        out.append(dict(R=r, N=nn, RmN=r - nn, inconsistency=float(np.mean(syn != d.majority()))))
    agg = {k: dict(mean=float(np.mean([o[k] for o in out])), min=float(min(o[k] for o in out)),
                   max=float(max(o[k] for o in out))) for k in out[0]}
    return agg


def run(d, seed):
    rng = np.random.default_rng([22, 21, seed])
    R = Rsa(d)
    r_obs, p_r = R.test(d.term, seed=seed)
    Nd = [d.misdirect(rng) for _ in range(N_DRAWS)]
    n_rsa = [R.r(n) for n in Nd]
    m_rsa, m_p = R.test(d.majority(), seed=seed + 1)
    obs, p_t2, null = t2(d, R, Nd, rng)
    res = dict(info=d.info, K=d.K, R=r_obs, p_R=p_r, N_mean=float(np.mean(n_rsa)), N_min=float(min(n_rsa)),
               N_max=float(max(n_rsa)), RmN=float(r_obs - np.mean(n_rsa)), M=m_rsa, p_M=m_p,
               T2_stat=obs, T2_p=p_t2, T2_null_mean=float(null.mean()), T2_null_q99=float(np.quantile(null, .99)),
               inconsistency=float(np.mean(d.term != d.majority())))
    res["T1"] = bool(p_r < .05)
    res["T2"] = bool(obs > 0 and p_t2 < .01)
    if d.name == "prob2022":
        res["estimation_reference"] = estimation_reference(d, R, rng)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "e21_text.json"))
    args = ap.parse_args()
    out = {}
    for d, seed in ((load_2022(), 2022), (load_2021(), 2021)):
        out[d.name] = run(d, seed)
        r = out[d.name]
        print(d.name, {k: r[k] for k in ("K", "R", "p_R", "N_mean", "RmN", "M", "T2_stat", "T2_p", "T1", "T2",
                                          "inconsistency")})
        if "estimation_reference" in r:
            print("  estimation reference", r["estimation_reference"])
        print("  info", {k: v for k, v in d.info.items() if k not in ("vocab", "quantifiers")})
    json.dump(out, open(args.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
