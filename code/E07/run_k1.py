"""K1: K 5/8 × σ 0/0.1/0.35/0.75 × seeds 10–19; disagreement between speakers, speaker not marked in the sentence, 20,000 sentences, 3,000 steps.
Each run writes out/k1/K{K}_s{σ}_seed{seed}.json."""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch

from e07lib import *

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "k1")
SEEDS = range(10, 20)
CONFIGS = [(K, s, seed) for K in (5, 8) for s in (0.0, 0.1, 0.35, 0.75) for seed in SEEDS]


def run(cfg):
    K, sigma, seed = cfg
    torch.set_num_threads(1)
    path = os.path.join(OUT, f"K{K}_s{sigma}_seed{seed}.json")
    if os.path.exists(path):
        return path
    t0 = time.time()
    x = positions()
    seqs, obj, w, W = corpus_adj(seed, K, sigma)
    torch.manual_seed(seed * 100 + K)  # same initialization for all σ under the same (seed, K)
    model = LM(vocab_size(K))
    R0, _ = is_readout(model, K)
    floor = seg_rsa(R0, x, K, perm_seed=seed)
    loss = train(model, seqs, seed)
    R, pw = is_readout(model, K)
    ideal = text_ideal(obj, w, K)
    lm = seg_rsa(R, x, K, perm_seed=seed)
    out = dict(K=K, sigma=sigma, seed=seed, final_loss=loss,
               lm_rsa=lm[0], lm_p=lm[1],
               lm_pword_rsa=seg_rsa(pw, x, K, perm_seed=seed)[0],
               ideal_rsa=seg_rsa(ideal, x, K, perm_seed=seed)[0],
               untrained_rsa=floor[0], untrained_p=floor[1],
               tv_model_vs_text=float(0.5 * np.abs(pw - ideal).sum(1).mean()),
               seconds=time.time() - t0)
    json.dump(out, open(path, "w"), indent=1)
    print(time.strftime("%H:%M:%S"), f"K={K} σ={sigma} seed={seed} rsa={lm[0]:.3f} p={lm[1]:.4f}", flush=True)
    return path


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    with Pool(n) as P:
        list(P.imap_unordered(run, CONFIGS))
