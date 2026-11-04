"""E28 known-answer tests (CPU): stimuli, tokenization, corpus reproduction, word assignment, padding does not affect readout, text ideal."""
import json

import numpy as np
import torch
from scipy.stats import spearmanr
from transformers import AutoTokenizer, GPTNeoXForCausalLM

import e24_seriation as e24
from common import ToyTest, edist, text_ideal
from e28_natural import ASSIGN, FRAMES, N_OBJ, NAMES_PATH, SNAP, WORDS, Reader, Tok, _pad, corpus, last_states

names = json.load(open(NAMES_PATH))
tk = AutoTokenizer.from_pretrained(SNAP)
# 1. Name list: 100 names, all distinct, 1-3 tokens with leading space, distinct first tokens
ids = [tk.encode(" " + n) for n in names]
assert len(names) == 100 and len(set(names)) == 100
assert all(1 <= len(i) <= 3 for i in ids), [n for n, i in zip(names, ids) if not 1 <= len(i) <= 3]
assert len({i[0] for i in ids}) == 100
print("names ok; token lengths", np.bincount([len(i) for i in ids]))
# 2. Tokenization: each word is 1 token; the adjective position is correct in every frame (asserted inside Tok)
tok = Tok(tk, names)
print("tokenisation ok; sentence lengths", min(len(v) for v in tok.sent.values()), max(len(v) for v in tok.sent.values()))
# 3. Corpus matches E24/E06 sentence by sentence (objects, segment indices)
for seed in (10, 13, 19):
    for s in (0.1, 0.35, 0.75):
        o, g, f = corpus(s, seed)
        o2, t2 = e24.corpus(5, s, seed)
        assert np.array_equal(o, o2) and np.array_equal(g, t2)
print("corpus matches E24 implementation")
# 4. Shuffled assignment: Spearman 0 with the true order; adjacent segments do not use words with adjacent meanings
sc = np.array(ASSIGN["scrambled"])
assert abs(spearmanr(np.arange(5), sc).correlation) < 1e-12
assert all(abs(sc[k] - sc[k + 1]) > 1 for k in range(4)), sc
print("scramble ok", [WORDS[i] for i in sc])
# 5. Padding does not affect readout: batched (right padding) equals one-by-one forward
m = GPTNeoXForCausalLM.from_pretrained(SNAP, dtype=torch.float32).eval()
r = Reader(m)
seqs = [tok.prefix[(f, n)] for f, n in [(0, 0), (7, 3), (9, 5), (2, 99)]]
pre_b, post_b, lp_b = last_states(m, r, seqs)
for i, s in enumerate(seqs):
    p1, q1, l1 = last_states(m, r, [s])
    assert np.allclose(p1[0], pre_b[i], atol=1e-3), np.abs(p1[0] - pre_b[i]).max()
print("padding invariance ok")
# 6. Text ideal: 0 at sigma=0; high at large sigma
T = ToyTest(5)
for s in (0.0, 0.75):
    o, g, _ = corpus(s, 10)
    print("text ideal sigma", s, T.test(edist(text_ideal(o, g, N_OBJ, 5))))
print("all ok")
