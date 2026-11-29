#!/usr/bin/env python3
"""E35 trained-learner part (spec B18c3 · E35, frozen E35/frozen.json). Learner copied unchanged from E11/wcs_lm.py.
Trains R, N, M x seeds 10-14 per language and saves the seed-averaged state distance matrices (and untrained) for the E35 analyses.
Original E11 docstring: E11 (confirmation, B18d6): WCS colour naming.

Per language: text ideal (W1) for R, R', N, N', M, and small transformers (W2) trained on
corpora R, M, N, R', N' with seeds from frozen.json. Learner and readout as in E01/vague.py
(no speaker in the sentence): "<BOS> <chip> is <term> ." ; state = last layer at "is".
LM: distance matrices are averaged over seeds before the between-category RSA and its block p.
"""
import argparse, json, os, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wcs_common as W   # copied unchanged from E11

FR = json.load(open(os.path.join(HERE, "frozen.json")))
LM = FR["lm"]
SEEDS, STEPS, BS, LR, T = LM["seeds"], LM["steps"], LM["batch"], LM["lr"], 6
PAD, BOS, IS, DOT, OBJ0 = 0, 1, 2, 3, 4

# ---------- model (as E01/vague.py) ----------

class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__()
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.att = nn.MultiheadAttention(d, h, batch_first=True)
        s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(s, x, mask):
        a = s.ln1(x)
        x = x + s.att(a, a, a, attn_mask=mask, need_weights=False)[0]
        return x + s.mlp(s.ln2(x))

class GPT(nn.Module):
    def __init__(s, V, d=64, h=4, L=2):
        super().__init__()
        s.tok, s.pos = nn.Embedding(V, d), nn.Embedding(T, d)
        s.blocks = nn.ModuleList([Block(d, h) for _ in range(L)])
        s.ln, s.out = nn.LayerNorm(d), nn.Linear(d, V)
        s.register_buffer("mask", torch.triu(torch.ones(T, T, dtype=torch.bool), 1))
    def forward(s, x, return_h=False):
        n = x.shape[1]
        h = s.tok(x) + s.pos(torch.arange(n, device=x.device))
        for b in s.blocks:
            h = b(h, s.mask[:n, :n])
        return h if return_h else s.out(s.ln(h))

def train_states(Yc, L, seed, device, steps):
    """Train on one corpus (naming matrix Yc: speakers x chips, -1 = no answer)."""
    s, c = np.nonzero(Yc >= 0)
    W0 = OBJ0 + L.n
    V = W0 + L.T
    data = np.zeros((len(s), T), dtype=np.int64)
    data[:, :5] = np.stack([np.full_like(c, BOS), OBJ0 + c, np.full_like(c, IS), W0 + Yc[s, c], np.full_like(c, DOT)], 1)
    data = torch.tensor(data, device=device)
    torch.manual_seed(seed)
    model = GPT(V).to(device)
    pr = torch.tensor([[BOS, OBJ0 + i, IS] for i in range(L.n)], device=device)
    def states():
        model.eval()
        with torch.no_grad():
            h = model(pr, return_h=True)[:, 2]
        model.train()
        return h.cpu().numpy().astype(np.float64)
    st0 = states()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(steps):
        b = data[torch.randint(0, len(data), (BS,), generator=gen).to(device)]
        logits = model(b[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, V), b[:, 1:].reshape(-1), ignore_index=PAD)
        opt.zero_grad(); loss.backward(); opt.step()
    return st0, states(), float(loss.detach())

def dist(st):
    return W.eucdist(st - st.mean(0))

def run_language(lid, rows, X, device, steps, out):
    t0 = time.time()
    L = W.Lang(rows, X)
    Y = L.Y
    s, c = L.deviations(Y)
    Ym = L.restore(Y, s, c)
    Dsum = {k: np.zeros((L.n, L.n)) for k in LM["corpora"] + ["untrained"]}
    loss = {k: [] for k in LM["corpora"]}
    for seed in SEEDS:
        nrng = np.random.default_rng(LM["lm_seed_base"] + 100 * lid + seed)
        corp = dict(R=Y, M=Ym, N=L.misdirect(Y, nrng))
        for k in LM["corpora"]:
            st0, st, ls = train_states(corp[k], L, seed, device, steps)
            Dsum[k] += dist(st); loss[k].append(ls)
            if k == "R":
                Dsum["untrained"] += dist(st0)
    np.savez_compressed(os.path.join(out, f"lang{lid:03d}.npz"), **{k: v / len(SEEDS) for k, v in Dsum.items()})
    json.dump(dict(lang=lid, n=L.n, loss=loss, steps=steps, secs=round(time.time() - t0, 1)), open(os.path.join(out, f"lang{lid:03d}.json"), "w"))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--nslots", type=int, default=1)
    ap.add_argument("--langs", default="")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("NTHREADS", "1")))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    langs = [int(x) for x in a.langs.split(",")] if a.langs else FR["languages"][a.slot::a.nslots]
    os.makedirs(a.out, exist_ok=True)
    X, data = W.load_lab(), W.load_terms()
    print(f"device={dev} slot={a.slot}/{a.nslots} langs={langs} steps={a.steps}", flush=True)
    for lid in langs:
        if os.path.exists(os.path.join(a.out, f"lang{lid:03d}.npz")):
            continue
        run_language(lid, data[lid], X, dev, a.steps, a.out)
        print("done", lid, flush=True)
