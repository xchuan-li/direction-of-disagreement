"""Known-answer test: false-positive rate of WCS block permutation on random representations (per language, mean distance over 3 independent random representations, as in the 3-seed average)."""
import json
from multiprocessing import Pool

import numpy as np

from common import FROZEN_LANGS, SegTest, edist, load_langs

LANGS = load_langs(FROZEN_LANGS)


def one(l):
    L = LANGS[l]
    S = SegTest(L.lab, L.maj)
    rng = np.random.default_rng([22, 99, l])
    single = S.test(edist(rng.standard_normal((L.n_obj, 64))), seed=l)
    avg3 = S.test(np.mean([edist(rng.standard_normal((L.n_obj, 64))) for _ in range(3)], axis=0), seed=l + 1000)
    return dict(lang=l, K=L.K, single=single, avg3=avg3)


if __name__ == "__main__":
    with Pool(8) as p:
        rows = p.map(one, FROZEN_LANGS)
    s = [r["single"][1] < .05 for r in rows]
    a = [r["avg3"][1] < .05 for r in rows]
    out = dict(n=len(rows), single_sig=int(sum(s)), avg3_sig=int(sum(a)),
               mean_rsa_single=float(np.mean([r["single"][0] for r in rows])),
               by_K={int(k): dict(n=int(sum(r["K"] == k for r in rows)),
                                  single_sig=int(sum(r["single"][1] < .05 for r in rows if r["K"] == k)),
                                  avg3_sig=int(sum(r["avg3"][1] < .05 for r in rows if r["K"] == k)))
                     for k in sorted({r["K"] for r in rows})})
    json.dump(dict(summary=out, rows=rows), open("test_wcs_null.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
