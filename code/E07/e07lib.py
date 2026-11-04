"""B18 E07: independent implementation (written only from the computation notes B18d1–d3, A2w §12.3, and E03 report §1).

World, language, model, training, between-category RSA, one-dimensional interchange intervention (DAS), communication cost.
"""
import itertools
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import norm, rankdata

N_OBJ = 100
N_SPK = 50
N_SENT = 20000
SIGMAS_ALL = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]

# Vocabulary: BOS, period, is, more, K adjectives, 100 objects
BOS, EOS, IS, MORE = 0, 1, 2, 3


def word_tok(k):
    return 4 + np.asarray(k)


def obj_tok(i, K):
    return 4 + K + np.asarray(i)


def vocab_size(K):
    return 4 + K + N_OBJ


# ---------------------------------------------------------------- world and language

def positions(n=N_OBJ):
    """Object positions x_i = (i+0.5)/n, evenly spaced over [0,1]."""
    return (np.arange(n) + 0.5) / n


def nominal_bounds(K):
    return np.arange(1, K) / K


def words_for(bounds, x):
    """bounds (S, K-1); returns (S, n): word index = number of boundaries at or below x."""
    return (bounds[:, :, None] <= x[None, None, :]).sum(1)


def segments(x, K):
    """Nominal categories: the words given by the equal-split boundaries that all speakers share at σ=0."""
    return words_for(nominal_bounds(K)[None, :], x)[0]


def speaker_boundaries(seed, K, sigma, n_spk=N_SPK):
    """Disagreement between speakers: each speaker draws boundaries once = equal-split point + σ·w·z.
    All σ under the same (seed, K) share the same z (paired design)."""
    rng = np.random.default_rng([seed, K, 101])
    z = rng.standard_normal((n_spk, K - 1))
    return nominal_bounds(K)[None, :] + sigma * (1.0 / K) * z


def corpus_adj(seed, K, sigma, n_sent=N_SENT):
    """Adjective sentence [BOS, object, is, word, .]; the speaker is not marked in the sentence.
    Sampling of speakers and objects depends only on seed (shared across σ and K)."""
    x = positions()
    W = words_for(speaker_boundaries(seed, K, sigma), x)  # (50, 100)
    rng = np.random.default_rng([seed, 202])
    spk = rng.integers(0, N_SPK, n_sent)
    obj = rng.integers(0, N_OBJ, n_sent)
    w = W[spk, obj]
    seqs = np.stack([np.full(n_sent, BOS), obj_tok(obj, K), np.full(n_sent, IS),
                     word_tok(w), np.full(n_sent, EOS)], 1)
    return seqs, obj, w, W


def corpus_cmp(seed, K, sigma, rho, n_sent=N_SENT):
    """E02 language: a fraction ρ of sentences is replaced by global pairwise comparatives [BOS, A, more, B, .], with A above B."""
    seqs, obj, w, W = corpus_adj(seed, K, sigma, n_sent)
    rng = np.random.default_rng([seed, 303])
    n_c = int(round(rho * n_sent))
    idx = rng.choice(n_sent, n_c, replace=False)
    a = rng.integers(0, N_OBJ, n_c)
    b = rng.integers(0, N_OBJ - 1, n_c)
    b = b + (b >= a)  # any two distinct objects, uniform
    hi, lo = np.maximum(a, b), np.minimum(a, b)  # index order = position order
    seqs = seqs.copy()
    seqs[idx] = np.stack([np.full(n_c, BOS), obj_tok(hi, K), np.full(n_c, MORE),
                          obj_tok(lo, K), np.full(n_c, EOS)], 1)
    is_cmp = np.zeros(n_sent, bool)
    is_cmp[idx] = True
    return seqs, is_cmp


def text_ideal(obj, w, K):
    """p(word | object) in the corpus."""
    P = np.zeros((N_OBJ, K))
    np.add.at(P, (obj, w), 1)
    return P / P.sum(1, keepdims=True)


# ---------------------------------------------------------------- model

class Attn(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = Attn(d, h)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class LM(nn.Module):
    """2-layer, 64-dim, 4-head pre-LN causal transformer; learned position vectors; output layer not tied to the embeddings."""

    def __init__(self, V, d=64, n_layer=2, n_head=4, T=5):
        super().__init__()
        self.tok = nn.Embedding(V, d)
        self.pos = nn.Embedding(T, d)
        self.blocks = nn.ModuleList([Block(d, n_head) for _ in range(n_layer)])
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def embed(self, idx):
        """Layer-0 residual stream: word embedding + position vector."""
        return self.tok(idx) + self.pos(torch.arange(idx.shape[1]))

    def forward(self, idx, override=None):
        """override=(pos, vecs): replace the whole layer-0 vector at position pos with vecs.
        Returns logits and the last-layer state (after the final LayerNorm)."""
        h = self.embed(idx)
        if override is not None:
            pos, vecs = override
            h = torch.cat([h[:, :pos], vecs[:, None, :], h[:, pos + 1:]], 1)
        for b in self.blocks:
            h = b(h)
        hf = self.lnf(h)
        return self.head(hf), hf


def train(model, seqs, seed, steps=3000, bs=64, lr=1e-3, warmup=100, wd=0.01):
    """Next-token prediction, loss at every position. AdamW; linear warmup for the first 100 steps, then cosine decay to 0.1x."""
    data = torch.as_tensor(seqs, dtype=torch.long)
    n = len(data)
    rng = np.random.default_rng([seed, 404])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=wd)

    def lr_at(s):
        warm = min(1.0, (s + 1) / warmup)
        return lr * warm * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / steps)))

    perm, ptr, losses = rng.permutation(n), 0, []
    model.train()
    for s in range(steps):
        if ptr + bs > n:
            perm, ptr = rng.permutation(n), 0
        batch = data[perm[ptr:ptr + bs]]
        ptr += bs
        for g in opt.param_groups:
            g["lr"] = lr_at(s)
        logits, _ = model(batch[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    model.eval()
    return float(np.mean(losses[-100:]))


@torch.no_grad()
def is_readout(model, K):
    """For each object, at the "is" position of [BOS, object, is]: the last-layer state and the model's p(word | object)."""
    idx = torch.tensor([[BOS, int(obj_tok(i, K)), IS] for i in range(N_OBJ)])
    logits, hf = model(idx)
    pw = torch.softmax(logits[:, 2, 4:4 + K], -1)
    return hf[:, 2].numpy().astype(np.float64), pw.numpy().astype(np.float64)


# ---------------------------------------------------------------- between-category RSA

def seg_rsa(R, x, K, n_perm=1000, perm_seed=0):
    """Only object pairs in different nominal categories: Spearman correlation between the Euclidean distance of the representations and the true distance.
    p: move whole categories to other places on the scale (relative positions within a category unchanged); exhaustive (identity included) when K! <= 120, otherwise n_perm random permutations."""
    seg = segments(x, K)
    I, J = np.triu_indices(len(x), 1)
    m = seg[I] != seg[J]
    I, J = I[m], J[m]
    d = np.linalg.norm(R[I] - R[J], axis=1)
    if np.ptp(d) < 1e-12:
        return 0.0, 1.0
    rd = rankdata(d)
    rd = (rd - rd.mean()) / np.linalg.norm(rd - rd.mean())

    def rs(xx):
        rt = rankdata(np.abs(xx[I] - xx[J]))
        rt = rt - rt.mean()
        return float(rd @ rt / np.linalg.norm(rt))

    obs = rs(x)
    if math.factorial(K) <= 120:
        perms = [np.array(p) for p in itertools.permutations(range(K))]
        null = np.array([rs(x + (p[seg] - seg) / K) for p in perms])
        p = float(np.mean(null >= obs - 1e-12))
    else:
        rng = np.random.default_rng([perm_seed, K, 505])
        perms = [rng.permutation(K) for _ in range(n_perm)]
        null = np.array([rs(x + (p[seg] - seg) / K) for p in perms])
        p = float((1 + np.sum(null >= obs - 1e-12)) / (n_perm + 1))
    return obs, p


# ---------------------------------------------------------------- one-dimensional interchange intervention

def layer0_obj(model, K):
    """Layer-0 vector at the object position (sequence position 1): object embedding + position vector of position 1."""
    with torch.no_grad():
        return (model.tok.weight[4 + K:4 + K + N_OBJ] + model.pos.weight[1]).clone()


def make_dist_fn(model, K, kind):
    """Returns H(n,64) -> log probabilities of a restricted distribution.
    adj: after [BOS, ·, is], renormalized over the K words; cmp: after [BOS, ·, more], renormalized over the 100 objects."""
    nxt = IS if kind == "adj" else MORE
    sl = slice(4, 4 + K) if kind == "adj" else slice(4 + K, 4 + K + N_OBJ)

    def f(H):
        idx = torch.tensor([[BOS, int(obj_tok(0, K)), nxt]]).expand(H.shape[0], 3)
        logits, _ = model(idx, override=(1, H))
        return torch.log_softmax(logits[:, 2, sl], -1)

    return f


def make_scalar_fn(dist_fn, kind, K, x):
    """Scalar readout: adj = expected word index; cmp = expected position of the predicted lower object."""
    vals = torch.arange(K, dtype=torch.float32) if kind == "adj" else torch.tensor(x, dtype=torch.float32)

    def g(H):
        return (dist_fn(H).exp() * vals).sum(-1)

    return g


def swap(Ha, Hb, u):
    """Replace A's component along the unit direction u with B's; u=None swaps the whole vector."""
    if u is None:
        return Hb.clone()
    return Ha + ((Hb - Ha) @ u)[:, None] * u[None, :]


def pairs_of(ids):
    a, b = zip(*[(i, j) for i in ids for j in ids if i != j])
    return np.array(a), np.array(b)


def das(dist_fn, H0, train_ids, seed, steps=300, lr=0.05, restarts=3, bs=256):
    """Distributed alignment search, one-dimensional: learn a unit direction u so that the output distribution after interchange matches B's original output (KL(p_B || q)).
    Model weights frozen; Adam, each step samples bs random training pairs; 3 random starts, keeping the one with the lowest loss over all training pairs."""
    a, b = pairs_of(train_ids)
    Ha, Hb = H0[a], H0[b]
    with torch.no_grad():
        target = dist_fn(Hb)
    best = (np.inf, None)
    g = torch.Generator().manual_seed(seed)
    for r in range(restarts):
        v = torch.randn(H0.shape[1], generator=g).requires_grad_(True)
        opt = torch.optim.Adam([v], lr=lr)
        for s in range(steps):
            mb = torch.randint(0, len(a), (min(bs, len(a)),), generator=g)
            u = v / v.norm()
            q = dist_fn(swap(Ha[mb], Hb[mb], u))
            loss = (target[mb].exp() * (target[mb] - q)).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            u = v / v.norm()
            final = (target.exp() * (target - dist_fn(swap(Ha, Hb, u)))).sum(-1).mean().item()
        if final < best[0]:
            best = (final, u.detach().clone())
    return best[1], best[0]


@torch.no_grad()
def transfer(scalar_fn, H0, test_ids, u, thr):
    """Transfer: fraction by which the readout moves from A toward B after interchange (1 = fully becomes B, 0 = unchanged), averaged over ordered pairs whose original readout difference is >= thr."""
    a, b = pairs_of(test_ids)
    fa, fb = scalar_fn(H0[a]), scalar_fn(H0[b])
    keep = (fb - fa).abs() >= thr
    if keep.sum() == 0:
        return float("nan"), 0
    a_, b_ = a[keep.numpy()], b[keep.numpy()]
    fs = scalar_fn(swap(H0[a_], H0[b_], u))
    t = (fs - fa[keep]) / (fb[keep] - fa[keep])
    return float(t.mean()), int(keep.sum())


# ---------------------------------------------------------------- communication cost (E03 §1)

def pbar_jitter(x, K, sigma):
    """Per-utterance jitter, analytic p(word | x): each of the K−1 boundaries falls below x with probability Φ((x−b_j)/(σw)); word = Poisson-binomial count."""
    if sigma == 0:
        return np.eye(K)[segments(x, K)]
    p = norm.cdf((x[:, None] - nominal_bounds(K)[None, :]) / (sigma / K))
    dist = np.zeros((len(x), K))
    dist[:, 0] = 1.0
    for j in range(K - 1):
        pj = p[:, j:j + 1]
        new = dist * (1 - pj)
        new[:, 1:] += dist[:, :-1] * pj
        dist = new
    return dist


def pbar_between(bounds, x, K):
    """Between speakers: words under each speaker's sharp boundaries, averaged over the population."""
    W = words_for(bounds, x)
    return np.stack([(W == k).mean(0) for k in range(K)], 1)


def comm_cost(pbar, x, K, taus=(0.25, 0.5, 1.0)):
    """The listener knows only p̄(word | x), has a uniform prior over objects, and reports the posterior mean x̂(k); exact expectation over object × word."""
    mass = pbar.sum(0)
    xhat = np.where(mass > 0, (pbar * x[:, None]).sum(0) / np.maximum(mass, 1e-300), 0.5)
    err = np.abs(xhat[None, :] - x[:, None])
    mse = float((pbar * err ** 2).sum(1).mean())
    succ = {t: float((pbar * (err <= t / K + 1e-15)).sum(1).mean()) for t in taus}
    return mse, succ, xhat
