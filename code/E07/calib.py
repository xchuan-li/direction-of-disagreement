"""Floor-control supplement: false-positive rate of the between-category permutation test when the representation is unrelated to position (random noise, untrained models). Writes out/calib.json."""
import json
import os
from multiprocessing import Pool

import numpy as np
import torch

from e07lib import *

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def one(args):
    K, i, kind = args
    torch.set_num_threads(1)
    x = positions()
    if kind == "noise":
        R = np.random.default_rng([K, i, 77]).standard_normal((N_OBJ, 64))
    else:
        torch.manual_seed(5000 + i)
        R, _ = is_readout(LM(vocab_size(K)), K)
    return seg_rsa(R, x, K, n_perm=1000, perm_seed=i)


if __name__ == "__main__":
    res = {}
    with Pool(8) as P:
        for K in (5, 8):
            for kind, n in (("noise", 400), ("untrained", 200)):
                rp = np.array(P.map(one, [(K, i, kind) for i in range(n)]))
                ps = rp[:, 1]
                res[f"K{K}_{kind}"] = dict(n=n, frac_p_lt_05=float(np.mean(ps < .05)),
                                           se_if_exact=float(np.sqrt(.05 * .95 / n)),
                                           frac_p_lt_10=float(np.mean(ps < .1)),
                                           mean_rsa=float(rp[:, 0].mean()), sd_rsa=float(rp[:, 0].std()))
                print(f"K={K} {kind}", res[f"K{K}_{kind}"], flush=True)
    json.dump(res, open(os.path.join(OUT, "calib.json"), "w"), indent=1)
