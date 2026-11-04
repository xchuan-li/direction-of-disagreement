"""E22 · E24 independent recomputation: classic spectral seriation baseline on the co-naming graph (only from B18d11 section 2).

Usage: python e24_seriation.py [--out out/e24_summary.json]
"""
import argparse
import json

import numpy as np
from scipy.stats import spearmanr

N_OBJ, N_SPK, N_SENT = 100, 50, 20000
KS = (5, 8)
SIGMAS = (0.0, 0.02, 0.05, 0.1, 0.35, 0.75)
SEEDS = range(10, 20)


def corpus(K, sigma, seed):
    """Reproduce E06 sentence by sentence: rng = default_rng(10000*seed + 7), drawing in order boundaries (50x(K-1) standard normals), objects, speakers."""
    rng = np.random.default_rng(10000 * seed + 7)
    w = 1.0 / K
    z = rng.standard_normal((N_SPK, K - 1))
    obj = rng.integers(0, N_OBJ, N_SENT)
    spk = rng.integers(0, N_SPK, N_SENT)
    bounds = np.sort(np.arange(1, K) * w + sigma * w * z, axis=1)
    x = (np.arange(N_OBJ) + 0.5) / N_OBJ
    term_of = np.stack([np.searchsorted(bounds[s], x, side="right") for s in range(N_SPK)])
    return obj, term_of[spk, obj]


def conaming(obj, term, K):
    c = np.zeros((N_OBJ, K))
    np.add.at(c, (obj, term), 1)
    P = c / np.maximum(c.sum(1, keepdims=True), 1)
    S = P.T @ P
    np.fill_diagonal(S, 0)
    return S


def connected(S):
    K = len(S)
    seen, stack = {0}, [0]
    while stack:
        i = stack.pop()
        for j in np.nonzero(S[i] > 0)[0]:
            if j not in seen:
                seen.add(int(j))
                stack.append(int(j))
    return len(seen) == K


def seriate(S):
    """Return the Fiedler vector if connected; None if not connected (not identified)."""
    if not connected(S):
        return None
    L = np.diag(S.sum(1)) - S
    vals, vecs = np.linalg.eigh(L)
    return vecs[:, 1]


def score(S):
    K = len(S)
    adj = float(np.mean([S[j, j + 1] > 0 for j in range(K - 1)]))
    f = seriate(S)
    if f is None:
        return dict(connected=False, exact=False, adj=adj, abs_spearman=None)
    order = np.argsort(f, kind="stable")
    exact = bool(np.array_equal(order, np.arange(K)) or np.array_equal(order, np.arange(K)[::-1]))
    rho = spearmanr(f, np.arange(K)).correlation
    return dict(connected=True, exact=exact, adj=adj, abs_spearman=float(abs(rho)))


def known_answer():
    out = {}
    K = 6
    # 1. Overlapping chain joined end to end: words j and j+1 are co-named
    S = np.zeros((K, K))
    for j in range(K - 1):
        S[j, j + 1] = S[j + 1, j] = 1.0
    r = score(S)
    assert r["connected"] and r["exact"] and abs(r["abs_spearman"] - 1) < 1e-12 and r["adj"] == 1.0
    out["chain"] = r
    # 1b. A weighted chain (adjacent strong, one apart weak) is also ordered correctly
    S2 = S.copy()
    for j in range(K - 2):
        S2[j, j + 2] = S2[j + 2, j] = 0.2
    assert score(S2)["exact"]
    # 2. Words do not overlap: no edges, not identified
    r = score(np.zeros((K, K)))
    assert not r["connected"] and r["adj"] == 0.0
    out["disjoint"] = r
    # 3. Renumber the words of the chain: still connected, but not ordered by number
    perm = np.array([2, 0, 4, 1, 5, 3])
    Sp = S[np.ix_(perm, perm)]
    r = score(Sp)
    assert r["connected"] and not r["exact"]
    out["relabelled_chain"] = r
    # 4. True corpus at sigma=0: each object has only one word, graph has no edges
    o, t = corpus(5, 0.0, 10)
    assert score(conaming(o, t, 5))["connected"] is False
    # 5. Sampling order of the corpus reproduction: sigma only scales the same z; object and speaker sequences do not depend on sigma
    o1, _ = corpus(8, 0.1, 13)
    o2, _ = corpus(8, 0.75, 13)
    assert np.array_equal(o1, o2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/e24_summary.json")
    args = ap.parse_args()
    ka = known_answer()
    rows, table = [], {}
    for K in KS:
        for s in SIGMAS:
            rs = []
            for seed in SEEDS:
                o, t = corpus(K, s, seed)
                r = score(conaming(o, t, K))
                r.update(K=K, sigma=s, seed=seed)
                rs.append(r)
            rows += rs
            sp = [r["abs_spearman"] for r in rs if r["abs_spearman"] is not None]
            table[f"K{K}_s{s}"] = dict(
                K=K, sigma=s,
                n_connected=sum(r["connected"] for r in rs),
                n_exact=sum(r["exact"] for r in rs),
                adj_mean=float(np.mean([r["adj"] for r in rs])),
                abs_spearman_mean_identified=float(np.mean(sp)) if sp else None,
                abs_spearman_mean_unidentified_as_0=float(np.sum(sp) / len(rs)))
    json.dump(dict(known_answer=ka, table=table, rows=rows), open(args.out, "w"), indent=1)
    print(f"{'K':>2} {'sigma':>5} {'conn':>4} {'exact':>5} {'adj':>6} {'|rho|id':>8} {'|rho|0':>7}")
    for v in table.values():
        a = v["abs_spearman_mean_identified"]
        print(f"{v['K']:>2} {v['sigma']:>5} {v['n_connected']:>4} {v['n_exact']:>5} {v['adj_mean']:>6.3f} "
              f"{'—' if a is None else f'{a:8.3f}':>8} {v['abs_spearman_mean_unidentified_as_0']:>7.3f}")


if __name__ == "__main__":
    main()
