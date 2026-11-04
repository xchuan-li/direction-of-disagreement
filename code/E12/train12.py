"""E12 · training: one small transformer per language, corpus, and seed.

Sentence: "<chip> is <term> ." (speaker not marked), one sentence per naming, batches drawn with replacement.
Readout: residual-stream state at the is position in the last layer (block 2).

Usage: python train12.py --lang 2 --out OUTDIR [--steps 3000] [--seeds 0 1 2 3 4]
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import wcs12

CORPORA = ["R", "M", "N", "Rp", "Np"]
IS_TOK, DOT_TOK, TERM0 = wcs12.N_CHIPS, wcs12.N_CHIPS + 1, wcs12.N_CHIPS + 2
D_MODEL, N_HEADS, D_MLP, N_LAYERS, SEQ = 64, 4, 256, 2, 4
LR, BATCH, WD = 3e-3, 256, 0.01


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(D_MODEL)
        self.qkv = nn.Linear(D_MODEL, 3 * D_MODEL)
        self.proj = nn.Linear(D_MODEL, D_MODEL)
        self.ln2 = nn.LayerNorm(D_MODEL)
        self.fc1 = nn.Linear(D_MODEL, D_MLP)
        self.fc2 = nn.Linear(D_MLP, D_MODEL)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, dim=-1)
        q, k, v = (z.view(B, T, N_HEADS, D // N_HEADS).transpose(1, 2) for z in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class LM(nn.Module):
    """2 layers, 64 dims, 4 heads, MLP 256, pre-LN, learned position embeddings."""

    def __init__(self, vocab):
        super().__init__()
        self.tok = nn.Embedding(vocab, D_MODEL)
        self.pos = nn.Embedding(SEQ, D_MODEL)
        self.blocks = nn.ModuleList([Block() for _ in range(N_LAYERS)])
        self.ln_f = nn.LayerNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, vocab, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, idx):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos.weight[:T]
        for b in self.blocks:
            x = b(x)
        return x, self.head(self.ln_f(x))


def encode(lang, namings):
    return np.array([[c, IS_TOK, TERM0 + lang.tidx[t], DOT_TOK] for _, c, t in namings], np.int64)


def train(model, data, seed, steps, device):
    g = torch.Generator().manual_seed(10_000 + seed)        # the same seed draws the same rows for every corpus
    order = torch.randint(len(data), (steps, BATCH), generator=g).to(device)
    data = torch.as_tensor(data, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD,
                            **({"fused": True} if device.type == "cuda" else {}))
    model.train()
    losses = []
    for step in range(steps):
        x = data[order[step]]
        _, logits = model(x)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step >= steps - 100:
            losses.append(loss.detach())
    return float(torch.stack(losses).mean()) if losses else float("nan")


@torch.no_grad()
def read_states(model, lang, device):
    model.eval()
    chips = torch.as_tensor(lang.chips, device=device)
    x = torch.stack([chips, torch.full_like(chips, IS_TOK)], 1)
    h, logits = model(x)
    pre = h[:, 1].double().cpu().numpy()
    post = model.ln_f(h)[:, 1].double().cpu().numpy()
    p = torch.softmax(logits[:, 1].double(), -1).cpu().numpy()
    p_terms = p[:, TERM0:TERM0 + len(lang.terms)]
    return pre, post, p_terms, float(p_terms.sum(1).mean())


def build_corpora(lang, seed):
    return {
        "R": wcs12.corpus_R(lang),
        "M": wcs12.corpus_M(lang),
        "N": wcs12.corpus_N(lang, np.random.default_rng([lang.lnum, seed, 1])),
        "Rp": wcs12.corpus_Rp(lang),
        "Np": wcs12.corpus_Np(lang, np.random.default_rng([lang.lnum, seed, 2])),
    }


def run_language(lnum, seeds, steps, device, out):
    t0 = time.time()
    lab = wcs12.load_lab()
    lang = wcs12.Language(lnum, wcs12.load_terms()[lnum], lab)
    vocab = TERM0 + len(lang.terms)
    arrays, meta = {}, {"lnum": lnum, "seeds": seeds, "steps": steps, "device": str(device),
                        "n_chips": int(len(lang.chips)), "n_terms": len(lang.terms), "K": lang.K,
                        "loss": {}, "term_mass": {}}
    for seed in seeds:
        corpora = build_corpora(lang, seed)
        torch.manual_seed(seed)
        init = LM(vocab).to(device)
        pre, post, _, _ = read_states(init, lang, device)
        arrays[f"untrained_pre_s{seed}"], arrays[f"untrained_post_s{seed}"] = pre, post
        for name in CORPORA:
            enc = encode(lang, corpora[name])
            if name in ("N", "Np"):
                arrays[f"corpus_{name}_s{seed}"] = enc[:, 2].astype(np.int16)
            model = copy.deepcopy(init)
            loss = train(model, enc, seed, steps, device)
            pre, post, pt, mass = read_states(model, lang, device)
            arrays[f"{name}_pre_s{seed}"], arrays[f"{name}_post_s{seed}"] = pre, post
            arrays[f"{name}_pterm_s{seed}"] = pt
            meta["loss"][f"{name}_s{seed}"] = loss
            meta["term_mass"][f"{name}_s{seed}"] = mass
            print(f"L{lnum} seed {seed} {name} loss {loss:.4f} ({time.time() - t0:.0f}s)", flush=True)
    meta["train_seconds"] = time.time() - t0
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, f"states_L{lnum}.npz"), **arrays)
    with open(os.path.join(out, f"train_L{lnum}.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return lang, arrays, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--analyze", action="store_true", help="compute between-category RSA and p right after training")
    a = ap.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lang, arrays, meta = run_language(a.lang, a.seeds, a.steps, device, a.out)
    if a.analyze:
        import analyze12
        res = analyze12.analyze_trained(lang, arrays, a.seeds)
        with open(os.path.join(a.out, f"model_L{a.lang}.json"), "w") as f:
            json.dump(res, f, indent=1)
        print(f"L{a.lang} analysed", flush=True)


if __name__ == "__main__":
    main()
