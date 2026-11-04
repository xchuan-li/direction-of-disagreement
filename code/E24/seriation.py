#!/usr/bin/env python3
"""E24 (exploration, B18d11): a classical, non-neural baseline for the artificial language.

Question a reviewer may ask: why train a network, when a seriation algorithm could read the order off the
co-naming table? Here: the same corpora as E06 (seeds 10-19, 50 speakers who disagree between them, speaker
not in the text, 20,000 sentences), and spectral seriation (Atkins, Boman & Hendrickson 1998) of the terms.
  P      object x term distribution (rows normalised)
  S      term x term co-naming strength, S = P^T P, diagonal set to 0
  edges  pairs with S_jk > 0; "adjacencies revealed" = fraction of the K-1 true neighbours (j, j+1) joined
  order  terms sorted by the Fiedler vector of the Laplacian of S, only when the co-naming graph is connected
  score  exact = recovered order equals the true one up to reversal; |Spearman| with the true order
At sigma = 0 no object receives two terms, the graph has no edges, and no order is identified.
"""
import json, os, sys
import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "E01"))
import vague as V   # corpus() and constants of the reference language (E01 = E06 corpora)

SIGMAS = [0.0, 0.02, 0.05, 0.1, 0.35, 0.75]
SEEDS = range(10, 20)

def seriate(o, word, K):
    C = np.zeros((V.N_OBJ, K)); np.add.at(C, (o, word), 1)
    P = C[C.sum(1) > 0]; P = P / P.sum(1, keepdims=True)
    S = P.T @ P; np.fill_diagonal(S, 0)
    rev = float(np.mean([S[j, j + 1] > 0 for j in range(K - 1)]))
    A = S > 0
    seen, stack = {0}, [0]                       # connectivity of the co-naming graph
    while stack:
        u = stack.pop()
        for v in np.nonzero(A[u])[0]:
            if v not in seen:
                seen.add(int(v)); stack.append(int(v))
    if len(seen) < K:
        return dict(revealed=rev, connected=False, exact=False, abs_rho=None, n_edges=int(A.sum() // 2))
    L = np.diag(S.sum(1)) - S
    vals, vecs = np.linalg.eigh(L)
    order = np.argsort(vecs[:, 1])
    exact = bool(np.array_equal(order, np.arange(K)) or np.array_equal(order, np.arange(K)[::-1]))
    rho = abs(spearmanr(np.argsort(order), np.arange(K)).statistic)
    return dict(revealed=rev, connected=True, exact=exact, abs_rho=float(rho), n_edges=int(A.sum() // 2))

def kat():
    """Known answers: a chain of overlaps is recovered exactly; disjoint terms are not connected."""
    K = 5
    o = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4]); w = np.array([0, 1, 1, 2, 2, 3, 3, 4, 4])
    perm = np.array([3, 0, 4, 1, 2])                 # relabelled chain: connected, but not in label order
    r = seriate(o, perm[w], K)
    assert r["connected"] and not r["exact"], r
    r0 = seriate(np.arange(5), np.arange(5), K)
    assert not r0["connected"] and r0["n_edges"] == 0, r0
    r1 = seriate(o, w, K)
    assert r1["exact"] and abs(r1["abs_rho"] - 1) < 1e-9 and r1["revealed"] == 1.0, r1
    return "passed"

def main(out):
    os.makedirs(out, exist_ok=True)
    res = dict(kat=kat(), rows=[])
    for K in (5, 8):
        for s in SIGMAS:
            for seed in SEEDS:
                rng = np.random.default_rng(10_000 * seed + 7)       # as vague.run(): same corpus as E06
                _, o, word = V.corpus(K, s, "inter", 20000, rng)
                res["rows"].append(dict(K=K, sigma=s, seed=seed, **seriate(o, word, K)))
    summ = {}
    for K in (5, 8):
        for s in SIGMAS:
            rs = [r for r in res["rows"] if r["K"] == K and r["sigma"] == s]
            summ[f"K{K}_s{s}"] = dict(connected=sum(r["connected"] for r in rs), exact=sum(r["exact"] for r in rs),
                                      revealed_mean=float(np.mean([r["revealed"] for r in rs])),
                                      abs_rho_mean=(float(np.mean([r["abs_rho"] for r in rs if r["abs_rho"] is not None]))
                                                    if any(r["abs_rho"] is not None for r in rs) else None), n=len(rs))
    res["summary"] = summ
    json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=1)
    for k, v in summ.items():
        print(k, v)

if __name__ == "__main__":
    main(sys.argv[1])
