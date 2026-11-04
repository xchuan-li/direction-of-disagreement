"""E22: stack G mutually independent small models in one tensor and train them together (each model has its own initialization, corpus, batch sampling and gradient clipping).

Vocabulary layout (same for every model): 0 = sentence start, 1 = is, 2 = period, 3..3+O-1 = objects, 3+O.. = graded terms;
words a model does not use are masked to -inf at the output, equivalent to that model having only its own small vocabulary.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

BOS, IS, DOT = 0, 1, 2
T_LEN = 5  # <bos> object is word .


def _normal(shape, gens, std):
    return torch.stack([torch.randn(shape, generator=g) * std for g in gens])


def _uniform(shape, gens, a):
    return torch.stack([(torch.rand(shape, generator=g) * 2 - 1) * a for g in gens])


class BTransformer(nn.Module):
    """Pre-LN decoder transformer; learned position embeddings; MLP width 4d, GELU; output matrix not tied to the input embedding."""

    def __init__(self, seeds, V, d, L, H, std=0.02):
        super().__init__()
        G = len(seeds)
        gens = [torch.Generator().manual_seed(int(s)) for s in seeds]
        self.G, self.V, self.d, self.L, self.H = G, V, d, L, H
        P = lambda t: nn.Parameter(t)
        self.tok = P(_normal((V, d), gens, std))
        self.pos = P(_normal((T_LEN, d), gens, std))
        self.blocks = nn.ModuleList()
        for _ in range(L):
            b = nn.Module()
            b.ln1w, b.ln1b = P(torch.ones(G, d)), P(torch.zeros(G, d))
            b.wqkv, b.bqkv = P(_normal((d, 3 * d), gens, std)), P(torch.zeros(G, 3 * d))
            b.wo, b.bo = P(_normal((d, d), gens, std)), P(torch.zeros(G, d))
            b.ln2w, b.ln2b = P(torch.ones(G, d)), P(torch.zeros(G, d))
            b.w1, b.b1 = P(_normal((d, 4 * d), gens, std)), P(torch.zeros(G, 4 * d))
            b.w2, b.b2 = P(_normal((4 * d, d), gens, std)), P(torch.zeros(G, d))
            self.blocks.append(b)
        self.lnfw, self.lnfb = P(torch.ones(G, d)), P(torch.zeros(G, d))
        self.wout, self.bout = P(_normal((d, V), gens, std)), P(torch.zeros(G, V))

    @staticmethod
    def _ln(x, w, b):
        return F.layer_norm(x, x.shape[-1:]) * w[:, None, None, :] + b[:, None, None, :]

    @staticmethod
    def _lin(x, w, b):
        return torch.einsum("gbtd,gde->gbte", x, w) + b[:, None, None, :]

    def forward(self, tokens):
        """tokens [G,B,T] -> (logits [G,B,T,V], residual before the last-layer LN [G,B,T,d])"""
        G, B, T = tokens.shape
        gi = torch.arange(G, device=tokens.device)[:, None, None]
        x = self.tok[gi, tokens] + self.pos[:, None, :T, :]
        hd = self.d // self.H
        for b in self.blocks:
            h = self._ln(x, b.ln1w, b.ln1b)
            q, k, v = self._lin(h, b.wqkv, b.bqkv).split(self.d, dim=-1)
            q, k, v = (t.reshape(G * B, T, self.H, hd).transpose(1, 2) for t in (q, k, v))
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            a = a.transpose(1, 2).reshape(G, B, T, self.d)
            x = x + self._lin(a, b.wo, b.bo)
            h = self._ln(x, b.ln2w, b.ln2b)
            x = x + self._lin(F.gelu(self._lin(h, b.w1, b.b1)), b.w2, b.b2)
        resid = x
        logits = self._lin(self._ln(x, self.lnfw, self.lnfb), self.wout, self.bout)
        return logits, resid


class BLSTM(nn.Module):
    """L-layer LSTM (gate order i,f,g,o, as in PyTorch); embedding dim = hidden dim; readout = top-layer hidden state. Initialization mimics the PyTorch default."""

    def __init__(self, seeds, V, hid, L):
        super().__init__()
        G = len(seeds)
        gens = [torch.Generator().manual_seed(int(s)) for s in seeds]
        self.G, self.V, self.hid, self.L = G, V, hid, L
        P = lambda t: nn.Parameter(t)
        a = 1 / math.sqrt(hid)
        self.emb = P(_normal((V, hid), gens, 1.0))
        self.wih = nn.ParameterList([P(_uniform((hid, 4 * hid), gens, a)) for _ in range(L)])
        self.whh = nn.ParameterList([P(_uniform((hid, 4 * hid), gens, a)) for _ in range(L)])
        self.bih = nn.ParameterList([P(_uniform((4 * hid,), gens, a)) for _ in range(L)])
        self.bhh = nn.ParameterList([P(_uniform((4 * hid,), gens, a)) for _ in range(L)])
        self.wout = P(_uniform((hid, V), gens, a))
        self.bout = P(_uniform((V,), gens, a))

    def forward(self, tokens):
        G, B, T = tokens.shape
        gi = torch.arange(G, device=tokens.device)[:, None, None]
        x = self.emb[gi, tokens]  # [G,B,T,h]
        for l in range(self.L):
            h = x.new_zeros(G, B, self.hid)
            c = x.new_zeros(G, B, self.hid)
            xin = torch.einsum("gbtd,gde->gbte", x, self.wih[l]) + (self.bih[l] + self.bhh[l])[:, None, None, :]
            outs = []
            for t in range(T):
                gates = xin[:, :, t] + torch.bmm(h, self.whh[l])
                i, f, g, o = gates.chunk(4, dim=-1)
                c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
                h = torch.sigmoid(o) * torch.tanh(c)
                outs.append(h)
            x = torch.stack(outs, dim=2)
        logits = torch.einsum("gbtd,gde->gbte", x, self.wout) + self.bout[:, None, None, :]
        return logits, x


LEARNERS = {
    "tf2-64": dict(kind="tf", d=64, L=2, H=4, lr=3e-3),
    "tf4-128": dict(kind="tf", d=128, L=4, H=4, lr=1e-3),
    "tf6-256": dict(kind="tf", d=256, L=6, H=8, lr=5e-4),
    "lstm2-256": dict(kind="lstm", d=256, L=2, lr=1e-3),
}


def build(learner, seeds, V):
    c = LEARNERS[learner]
    if c["kind"] == "tf":
        return BTransformer(seeds, V, c["d"], c["L"], c["H"])
    return BLSTM(seeds, V, c["d"], c["L"])


@torch.no_grad()
def readout(model, obj_ids, vocab_mask, term_lo, n_term_max):
    """For each object feed <bos> object is, and take the readout state at the is position and the output distribution over graded terms.
    obj_ids [G,O] object tokens; returns states [G,O,d], term_logp [G,O,n_term_max] (normalized over the full vocabulary, then the graded-term columns taken)."""
    G, O = obj_ids.shape
    toks = torch.stack([torch.full_like(obj_ids, BOS), obj_ids, torch.full_like(obj_ids, IS)], dim=-1)
    logits, resid = model(toks)
    lg = logits[:, :, 2, :] + vocab_mask[:, None, :]
    logp = torch.log_softmax(lg.float(), dim=-1)
    return resid[:, :, 2, :].float(), logp[:, :, term_lo:term_lo + n_term_max]


def train(model, corpora, n_sent, vocab_mask, lr, steps, batch, seeds, warmup=100, clip=1.0, log=None):
    """corpora [G,Nmax,5] long (GPU); n_sent [G]; vocab_mask [G,V] (0 or -inf);
    each model's batch sampling is set by its own seed (with replacement). Loss = mean cross-entropy over the four prediction positions in a sentence, averaged per model and then summed over models."""
    dev = corpora.device
    G = corpora.shape[0]
    gens = [torch.Generator().manual_seed(int(s)) for s in seeds]
    idx = torch.stack([(torch.rand(steps, batch, generator=g) * int(n)).long().clamp_max(int(n) - 1)
                       for g, n in zip(gens, n_sent.tolist())]).to(dev)  # [G,steps,B]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0,
                            foreach=True)
    gi = torch.arange(G, device=dev)[:, None]
    params = [p for p in model.parameters()]
    for step in range(steps):
        for pg in opt.param_groups:
            pg["lr"] = lr * min(1.0, (step + 1) / warmup)
        b = corpora[gi, idx[:, step]]  # [G,B,5]
        logits, _ = model(b[..., :4])
        logits = logits + vocab_mask[:, None, None, :]
        loss_g = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), b[..., 1:].reshape(-1),
                                 reduction="none").view(G, -1).mean(1)
        opt.zero_grad(set_to_none=True)
        loss_g.sum().backward()
        # gradient-norm clipping per model
        sq = torch.zeros(G, device=dev)
        for p in params:
            sq += p.grad.reshape(G, -1).pow(2).sum(1)
        scale = (clip / (sq.sqrt() + 1e-6)).clamp(max=1.0)
        for p in params:
            p.grad.mul_(scale.view(G, *([1] * (p.dim() - 1))))
        opt.step()
        if log is not None and (step % 500 == 0 or step == steps - 1):
            log(f"step {step} loss mean {loss_g.mean().item():.4f} max {loss_g.max().item():.4f}")
    return loss_g.detach()
