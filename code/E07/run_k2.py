"""K2: E02 language (K=5, global pairwise), 3,000 steps; σ 0/0.5 × ρ 0.05/0.2 × seeds 10–19.
One-dimensional interchange intervention at layer 0 of the object position: DAS finds u_adj and u_cmp; cross transfer, random direction, whole-vector swap.
Each run writes out/k2/s{σ}_r{ρ}_seed{seed}.json."""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch

from e07lib import *

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "k2")
SEEDS = range(10, 20)
CONFIGS = [(s, r, seed) for s in (0.0, 0.5) for r in (0.05, 0.2) for seed in SEEDS]
K = 5
THR = dict(adj=0.5, cmp=0.05)  # "original difference large enough": expected word-index difference >= 0.5; comparative expected-position difference >= 0.05
N_RAND = 20


def readout_suite(model, train_ids, test_ids, seed, thr):
    x = positions()
    H0 = layer0_obj(model, K)
    dist = {k: make_dist_fn(model, K, k) for k in ("adj", "cmp")}
    scal = {k: make_scalar_fn(dist[k], k, K, x) for k in ("adj", "cmp")}
    if thr is None:  # floor control uses a relative threshold: 1/4 of the readout range on the test objects
        with torch.no_grad():
            thr = {k: 0.25 * float(np.ptp(scal[k](H0[test_ids]).numpy())) for k in ("adj", "cmp")}
    u, das_loss = {}, {}
    for i, k in enumerate(("adj", "cmp")):
        u[k], das_loss[k] = das(dist[k], H0, train_ids, seed=seed * 10 + i)
    out = dict(abs_cos=abs(float(u["adj"] @ u["cmp"])), das_loss=das_loss, thr=thr)
    for src in ("adj", "cmp"):
        for tgt in ("adj", "cmp"):
            t, n = transfer(scal[tgt], H0, test_ids, u[src], thr[tgt])
            out[f"t_{src}_to_{tgt}"] = t
            out[f"n_pairs_{tgt}"] = n
    g = torch.Generator().manual_seed(seed * 10 + 7)
    for tgt in ("adj", "cmp"):
        rs = []
        for _ in range(N_RAND):
            r = torch.randn(H0.shape[1], generator=g)
            rs.append(transfer(scal[tgt], H0, test_ids, r / r.norm(), thr[tgt])[0])
        out[f"t_random_{tgt}"] = float(np.mean(rs))
        out[f"t_whole_{tgt}"] = transfer(scal[tgt], H0, test_ids, None, thr[tgt])[0]
    with torch.no_grad():
        fa = scal["adj"](H0).numpy()
        fc = scal["cmp"](H0).numpy()
    from scipy.stats import spearmanr
    out["spearman_adj_x"] = float(spearmanr(fa, x)[0]) if np.ptp(fa) > 0 else 0.0
    out["spearman_cmp_x"] = float(spearmanr(fc, x)[0]) if np.ptp(fc) > 0 else 0.0
    return out


def run(cfg):
    sigma, rho, seed = cfg
    torch.set_num_threads(1)
    path = os.path.join(OUT, f"s{sigma}_r{rho}_seed{seed}.json")
    if os.path.exists(path):
        return path
    t0 = time.time()
    seqs, is_cmp = corpus_cmp(seed, K, sigma, rho)
    split = np.random.default_rng([seed, 606]).permutation(N_OBJ)
    train_ids, test_ids = sorted(split[:70].tolist()), sorted(split[70:].tolist())
    torch.manual_seed(seed * 100 + K)  # same initialization for all σ and ρ under the same seed
    model = LM(vocab_size(K))
    floor = readout_suite(model, train_ids, test_ids, seed, thr=None)
    loss = train(model, seqs, seed)
    main = readout_suite(model, train_ids, test_ids, seed, thr=THR)
    R, _ = is_readout(model, K)
    out = dict(sigma=sigma, rho=rho, seed=seed, final_loss=loss, main=main, untrained=floor,
               is_rsa=seg_rsa(R, positions(), K, perm_seed=seed)[0], seconds=time.time() - t0)
    json.dump(out, open(path, "w"), indent=1)
    print(time.strftime("%H:%M:%S"), f"σ={sigma} ρ={rho} seed={seed} |cos|={main['abs_cos']:.3f} "
          f"adj→adj={main['t_adj_to_adj']:.3f} adj→cmp={main['t_adj_to_cmp']:.3f} "
          f"cmp→adj={main['t_cmp_to_adj']:.3f} cmp→cmp={main['t_cmp_to_cmp']:.3f}", flush=True)
    return path


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    with Pool(n) as P:
        list(P.imap_unordered(run, CONFIGS))
