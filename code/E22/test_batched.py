"""Known-answer tests: batched models match standard per-model implementations; models trained in the same group do not affect each other."""
import math

import numpy as np
import torch
import torch.nn.functional as F

from batched import BLSTM, BTransformer, readout, train

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
G, V, d, L, H, B, T = 3, 20, 16, 2, 4, 5, 5
tokens = torch.randint(0, V, (G, B, T))

# 1. transformer: compare with a per-model, per-head handwritten implementation
m = BTransformer([1, 2, 3], V, d, L, H)
logits, resid = m(tokens)


def ref_tf(g):
    x = m.tok[g][tokens[g]] + m.pos[g][:T]
    hd = d // H
    for b in m.blocks:
        h = F.layer_norm(x, (d,), b.ln1w[g], b.ln1b[g])
        qkv = h @ b.wqkv[g] + b.bqkv[g]
        q, k, v = qkv[..., :d], qkv[..., d:2 * d], qkv[..., 2 * d:]
        outs = []
        for hh in range(H):
            sl = slice(hh * hd, (hh + 1) * hd)
            s = q[..., sl] @ k[..., sl].transpose(-1, -2) / math.sqrt(hd)
            s = s.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float("-inf"))
            outs.append(torch.softmax(s, -1) @ v[..., sl])
        x = x + torch.cat(outs, -1) @ b.wo[g] + b.bo[g]
        h = F.layer_norm(x, (d,), b.ln2w[g], b.ln2b[g])
        x = x + F.gelu(h @ b.w1[g] + b.b1[g]) @ b.w2[g] + b.b2[g]
    r = x
    return F.layer_norm(x, (d,), m.lnfw[g], m.lnfb[g]) @ m.wout[g] + m.bout[g], r


for g in range(G):
    lg, r = ref_tf(g)
    assert torch.allclose(lg, logits[g], atol=1e-10) and torch.allclose(r, resid[g], atol=1e-10)
# initialization depends only on each model's own seed
m2 = BTransformer([2], V, d, L, H)
assert torch.equal(m2.tok[0], m.tok[1]) and torch.equal(m2.blocks[1].w2[0], m.blocks[1].w2[1])
print("transformer forward ok")

# 2. LSTM: compare with torch.nn.LSTM
ml = BLSTM([4, 5, 6], V, 8, 2)
lg, hs = ml(tokens)
for g in range(G):
    ref = torch.nn.LSTM(8, 8, num_layers=2, batch_first=True)
    with torch.no_grad():
        for l in range(2):
            getattr(ref, f"weight_ih_l{l}").copy_(ml.wih[l][g].T)
            getattr(ref, f"weight_hh_l{l}").copy_(ml.whh[l][g].T)
            getattr(ref, f"bias_ih_l{l}").copy_(ml.bih[l][g])
            getattr(ref, f"bias_hh_l{l}").copy_(ml.bhh[l][g])
    out, _ = ref(ml.emb[g][tokens[g]])
    assert torch.allclose(out, hs[g], atol=1e-10)
    assert torch.allclose(out @ ml.wout[g] + ml.bout[g], lg[g], atol=1e-10)
print("lstm forward ok")

# 3. Models in the same group do not affect each other: model a trained alone equals a trained with b and c in a group; masked words have no effect
from common import toy_corpus

O, Tm = 100, 8
VV = 3 + O + Tm


def make(items):
    n = torch.tensor([len(o) for o, t, k in items])
    corp = torch.zeros(len(items), int(n.max()), 5, dtype=torch.long)
    mask = torch.full((len(items), VV), float("-inf"))
    for g, (o, t, k) in enumerate(items):
        corp[g, :len(o)] = torch.stack([torch.zeros(len(o), dtype=torch.long), 3 + torch.as_tensor(o),
                                        torch.ones(len(o), dtype=torch.long), 3 + O + torch.as_tensor(t),
                                        torch.full((len(o),), 2)], -1)
        mask[g, :3 + O] = 0
        mask[g, 3 + O:3 + O + k] = 0
    return corp, n, mask


its = [(*toy_corpus(5, 0.75, 10), 5), (*toy_corpus(8, 0.35, 11), 8), (*toy_corpus(5, 0.0, 12), 5)]
for kind in ("tf", "lstm"):
    res = []
    for sel in ([0, 1, 2], [0]):
        corp, n, mask = make([its[i] for i in sel])
        mk = (lambda s: BTransformer(s, VV, 16, 2, 4)) if kind == "tf" else (lambda s: BLSTM(s, VV, 16, 2))
        mod = mk([100 + i for i in sel])
        train(mod, corp, n, mask, 3e-3, 30, 32, [200 + i for i in sel])
        st, lp = readout(mod, (3 + torch.arange(O))[None].repeat(len(sel), 1), mask, 3 + O, Tm)
        res.append((st[0], lp[0]))
    assert torch.allclose(res[0][0], res[1][0], atol=1e-8), (res[0][0] - res[1][0]).abs().max()
    assert torch.isinf(res[0][1][:, 5:]).all()
    print(kind, "group independence ok")
print("all ok")
