"""Known-answer tests: metrics, permutations and corpora (CPU, before the run)."""
import json
import sys

import numpy as np

from common import (FROZEN_LANGS, SegTest, ToyTest, edist, inclusion, load_langs, text_ideal, toy_corpus,
                    toy_nominal, toy_positions)

out = {}
# 1. Toy: true positions give 1; shared one-hot gives 0; random representation about 0, p<.05 in about 5%
for K in (5, 8):
    T = ToyTest(K)
    x = toy_positions()[:, None]
    r, p = T.test(edist(x))
    oh = np.eye(K)[toy_nominal(K)]
    r0, p0 = T.test(edist(oh))
    rng = np.random.default_rng(K)
    rs, ps = [], []
    for i in range(200):
        rr, pp = T.test(edist(rng.standard_normal((100, 64))), seed=i)
        rs.append(rr)
        ps.append(pp)
    out[f"toy_K{K}"] = dict(true_rsa=r, true_p=p, onehot_rsa=r0, random_mean=float(np.mean(rs)),
                            random_sig=float(np.mean(np.array(ps) < .05)))
    # text ideal: should be 0 at sigma=0 (one-hot), high at sigma=0.75
    for s in (0.0, 0.1, 0.35, 0.75):
        o, t = toy_corpus(K, s, 10)
        ti = text_ideal(o, t, 100, K)
        out[f"toy_K{K}"][f"ideal_s{s}"] = T.test(edist(ti), seed=0)
print(json.dumps(out, indent=1))

# 2. WCS: selection rule reproduces the frozen list; coordinates as representation give 1; majority one-hot gives 0; random about 0
inc = inclusion()
print("inclusion n =", len(inc), "same as frozen:", inc == FROZEN_LANGS,
      "only mine:", sorted(set(inc) - set(FROZEN_LANGS)), "only frozen:", sorted(set(FROZEN_LANGS) - set(inc)))
langs = load_langs(FROZEN_LANGS[:6])
for l, L in langs.items():
    S = SegTest(L.lab, L.maj)
    r1 = S.test(edist(L.lab), nperm=200)
    r0 = S.test(edist(np.eye(L.n_term)[L.maj]), nperm=200)
    rr = S.test(edist(np.random.default_rng(l).standard_normal((L.n_obj, 32))), nperm=200)
    tr = S.test(edist(text_ideal(*L.corpus("R"), L.n_obj, L.n_term)), nperm=200)
    tn = np.mean([S.rsa_dist(edist(text_ideal(*L.corpus("N", seed=d), L.n_obj, L.n_term))) for d in range(5)])
    print(l, "K", L.K, "chips", L.n_obj, "terms", L.n_term, "spk", L.n_spk, "| lab", np.round(r1, 3), "| onehot",
          np.round(r0, 3), "| random", np.round(rr, 3), "| ideal R", np.round(tr, 3), "N mean RSA", round(tn, 3))
    # misdirected corpus N: departure positions and speaker counts unchanged, majority terms unchanged
    o, tN = L.corpus("N", seed=1)
    dev = L.term != L.maj[L.obj]
    assert np.all(tN[~dev] == L.term[~dev]) and np.all(tN[dev] != L.maj[L.obj[dev]])
print("ok")
