"""Known-answer tests for the E21 re-check: data-cleaning counts, vocabulary, known RSA values, invariants of N."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SegTest, edist  # noqa: E402
from e21_data import load_2021, load_2022  # noqa: E402

for d in (load_2022(), load_2021()):
    print(d.name, {k: v for k, v in d.info.items() if k not in ("vocab", "quantifiers")})
    print("  words", d.words)
    print("  majority words", [d.words[m] for m in sorted(set(d.maj))])
    S = SegTest(d.pos[:, None], d.maj)
    # true positions as representation give 1; majority-term one-hot gives 0; random representation about 0
    assert abs(S.rsa_dist(edist(d.pos[:, None])) - 1) < 1e-12
    assert S.rsa_dist(edist(np.eye(d.n_term)[d.maj])) == 0.0
    rng = np.random.default_rng(0)
    rr = [S.test(edist(rng.standard_normal((d.n_obj, 16))), nperm=200, seed=i) for i in range(40)]
    print("  random: mean RSA %.3f, p<.05 in %d/40" % (np.mean([r[0] for r in rr]), sum(r[1] < .05 for r in rr)))
    # N: non-departure answers unchanged, departure answers are never the majority term, number and positions of departures unchanged
    t = d.misdirect(np.random.default_rng(1))
    dev = d.term != d.majority()
    assert np.all(t[~dev] == d.term[~dev]) and np.all(t[dev] != d.majority()[dev])
    # every stimulus has at least one answer
    assert np.all(d.cnt.sum(1) > 0)
print("ok")
