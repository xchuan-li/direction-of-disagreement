#!/usr/bin/env python3
"""E11 (confirmation, B18d6): WCS colour naming.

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
import wcs_common as W

FROZEN = json.load(open(os.path.join(HERE, "frozen.json")))
SEEDS, STEPS, BS, LR, T = FROZEN["seeds"], FROZEN["steps"], 256, 3e-3, 6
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

def run_language(lid, rows, X, name, device, steps):
    t0 = time.time()
    L = W.Lang(rows, X)
    assert L.S >= FROZEN["min_spk"] and L.K >= FROZEN["min_k"], lid
    g = W.Geo(L.X, L.cat)
    Y = L.Y
    s, c, ty = L.types(Y)
    Ym = L.restore(Y, s, c)
    Yp = L.restore(Y, s[ty["merge"]], c[ty["merge"]])
    res = dict(lang=lid, name=name, S=L.S, T=L.T, n=L.n, K=L.K)
    # W1: text ideal
    rng = np.random.default_rng(FROZEN["ideal_seed_base"] + lid)
    res["ideal_R"], res["ideal_R_p"] = g.pval(dist(L.rep(Y)), rng)
    res["ideal_Rp"], res["ideal_Rp_p"] = g.pval(dist(L.rep(Yp)), rng)
    res["ideal_M"] = g.rsa(dist(L.rep(Ym)))
    res["ideal_N"] = float(np.mean([g.rsa(dist(L.rep(L.misdirect(Y, rng)))) for _ in range(FROZEN["n_draws_ideal"])]))
    res["ideal_Np"] = float(np.mean([g.rsa(dist(L.rep(L.misdirect(Yp, rng)))) for _ in range(FROZEN["n_draws_ideal"])]))
    # W2: trained learners
    keys = FROZEN["corpora"]
    Dsum = {k: np.zeros((L.n, L.n)) for k in keys + ["untrained"]}
    per = {k: [] for k in keys + ["untrained"]}
    loss = {k: [] for k in keys}
    for seed in SEEDS:
        nrng = np.random.default_rng(FROZEN["lm_seed_base"] + 100 * lid + seed)
        corp = dict(R=Y, M=Ym, N=L.misdirect(Y, nrng), Rp=Yp, Np=L.misdirect(Yp, nrng))
        for k in keys:
            st0, st, ls = train_states(corp[k], L, seed, device, steps)
            D = dist(st)
            Dsum[k] += D; per[k].append(g.rsa(D)); loss[k].append(ls)
            if k == "R":                      # untrained state depends only on seed and vocabulary
                D0 = dist(st0)
                Dsum["untrained"] += D0; per["untrained"].append(g.rsa(D0))
    prng = np.random.default_rng(FROZEN["perm_seed_base"] + lid)
    for k in Dsum:
        res[f"lm_{k}"], res[f"lm_{k}_p"] = g.pval(Dsum[k] / len(SEEDS), prng)
    res["lm_seed_rsa"] = {k: [float(v) for v in vs] for k, vs in per.items()}
    res["lm_loss"] = loss
    res["lm_RminusN"] = float(np.mean(np.array(per["R"]) - np.array(per["N"])))
    res["lm_RpminusNp"] = float(np.mean(np.array(per["Rp"]) - np.array(per["Np"])))
    res["secs"] = round(time.time() - t0, 1)
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--nslots", type=int, default=1)
    ap.add_argument("--langs", default="", help="comma-separated language ids (smoke tests)")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("NTHREADS", "1")))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    langs = [int(x) for x in a.langs.split(",")] if a.langs else FROZEN["languages"][a.slot::a.nslots]
    os.makedirs(a.out, exist_ok=True)
    X, data, names = W.load_lab(), W.load_terms(), W.load_names()
    print(f"device={dev} slot={a.slot}/{a.nslots} langs={langs} steps={a.steps}", flush=True)
    for lid in langs:
        path = os.path.join(a.out, f"lang{lid:03d}.json")
        if os.path.exists(path):
            continue
        r = run_language(lid, data[lid], X, names.get(lid, ""), dev, a.steps)
        r["steps"] = a.steps
        json.dump(r, open(path + ".tmp", "w"), indent=1)
        os.replace(path + ".tmp", path)
        print(f"lang {lid} done in {r['secs']}s: ideal R {r['ideal_R']:.3f} N {r['ideal_N']:.3f} | lm R {r['lm_R']:.3f} N {r['lm_N']:.3f} M {r['lm_M']:.3f} untrained {r['lm_untrained']:.3f}", flush=True)
