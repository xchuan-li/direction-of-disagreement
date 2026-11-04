"""E09: independent implementation of the B18d4 held-out object behavioral test (written only from B18d4, B18d1 and A2w §12.3).

Usage:
  python3 e09.py kat            # known-answer tests (section 5)
  python3 e09.py grid --procs 8 # 60 models: σ{0,0.5} × ρ{0,0.05,0.2} × seeds 20–29
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")

# ---------- world ----------
N_OBJ, K, N_SPK, N_SENT = 100, 5, 50, 20000
X = (np.arange(N_OBJ) + 0.5) / N_OBJ          # evenly spaced grid, exactly 20 objects per segment
CAT = np.floor(X * K).astype(int)             # true category = segment the object lies in
TRUE_B = np.arange(1, K) / K                  # 0.2, 0.4, 0.6, 0.8
HOLD = np.arange(2, N_OBJ, 5)                 # 2, 7, 12, ..., 97: 4 per segment, evenly spaced
SEEN = np.setdiff1d(np.arange(N_OBJ), HOLD)

# ---------- vocabulary ----------
BOS, DOT, IS, MORE = 0, 1, 2, 3
W0 = 4                    # 5 adjectives, index 0..4 from low to high
O0 = W0 + K               # 100 objects
V = O0 + N_OBJ
SEQ = 5                   # both sentence types are 5 tokens

SIGMAS = [0.0, 0.5]
RHOS = [0.0, 0.05, 0.2]
SEEDS = list(range(20, 30))
STEPS, BATCH, LR = 3000, 256, 3e-3
N_PERM = 10000


# ---------- corpus ----------
def make_corpus(sigma, rho, seed):
    """Return (sentence array [N,5], stats). Under one seed, all σ share speaker noise and sampling, for pairing."""
    z = np.random.default_rng([seed, 0]).standard_normal((N_SPK, K - 1))
    bounds = TRUE_B[None, :] + sigma * (1.0 / K) * z          # σ in units of one segment width
    n_cmp = int(round(rho * N_SENT))
    n_adj = N_SENT - n_cmp

    r1 = np.random.default_rng([seed, 1])
    a_obj = r1.choice(SEEN, size=n_adj)                       # adjective sentences use only the 80 seen objects
    a_spk = r1.integers(0, N_SPK, size=n_adj)                 # speaker not in the sentence
    a_word = (X[a_obj][:, None] > bounds[a_spk]).sum(1)       # number of boundaries below = term index (same as sorting boundaries first)
    adj = np.stack([np.full(n_adj, BOS), O0 + a_obj, np.full(n_adj, IS),
                    W0 + a_word, np.full(n_adj, DOT)], 1)

    r2 = np.random.default_rng([seed, 2])
    a = r2.integers(0, N_OBJ, size=n_cmp)
    b = r2.integers(0, N_OBJ - 1, size=n_cmp)
    b = b + (b >= a)                                          # global pairing: any two distinct objects
    hi, lo = np.maximum(a, b), np.minimum(a, b)               # larger index = higher position; stated truthfully
    cmp_ = np.stack([np.full(n_cmp, BOS), O0 + hi, np.full(n_cmp, MORE),
                     O0 + lo, np.full(n_cmp, DOT)], 1)

    seqs = np.concatenate([adj, cmp_], 0)
    seqs = seqs[np.random.default_rng([seed, 3]).permutation(len(seqs))]

    info = dict(
        n_adj=int(n_adj), n_cmp=int(n_cmp),
        hold_in_adj=int(np.isin(a_obj, HOLD).sum()),
        hold_cmp_counts=[int(((hi == h) | (lo == h)).sum()) for h in HOLD],
        cmp_all_true=bool(np.all(X[hi] > X[lo])) if n_cmp else True,
        bounds=bounds.tolist(),
    )
    # text reference: corpus p(word|object) for seen objects; least-squares magnitude from comparatives
    cnt = np.zeros((N_OBJ, K))
    np.add.at(cnt, (a_obj, a_word), 1)
    info["text_E_seen"] = ((cnt[SEEN] * np.arange(K)).sum(1) / cnt[SEEN].sum(1)).tolist()
    if n_cmp:
        A = np.zeros((n_cmp, N_OBJ))
        A[np.arange(n_cmp), hi] = 1
        A[np.arange(n_cmp), lo] = -1
        pos = np.linalg.lstsq(A, np.ones(n_cmp), rcond=None)[0]
        info["text_lsq_hold"] = pos[HOLD].tolist()
    else:
        info["text_lsq_hold"] = None
    return seqs, info


# ---------- model ----------
class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, -1)
        q, k, v = (t.view(B, T, self.h, D // self.h).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x))


class LM(nn.Module):
    """2-layer, d=64, 4-head pre-LN decoder; input and output embeddings untied (otherwise output-layer gradients would move the held-out objects' input embeddings)."""

    def __init__(self, d=64, h=4, L=2):
        super().__init__()
        self.tok = nn.Embedding(V, d)
        self.pos = nn.Embedding(SEQ, d)
        self.blocks = nn.ModuleList([Block(d, h) for _ in range(L)])
        self.lnf = nn.LayerNorm(d)
        self.out = nn.Linear(d, V, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1]))
        for b in self.blocks:
            x = b(x)
        return self.out(self.lnf(x))


# ---------- readout ----------
@torch.no_grad()
def readout(model):
    """For each object o: p(word | BOS o is) normalized over the 5 terms; p(object | BOS o more) normalized over the 100 objects."""
    o = torch.arange(N_OBJ) + O0
    col = lambda t: torch.full((N_OBJ,), t)
    li = model(torch.stack([col(BOS), o, col(IS)], 1))[:, -1]
    lm = model(torch.stack([col(BOS), o, col(MORE)], 1))[:, -1]
    pw = F.softmax(li[:, W0:W0 + K].double(), -1).numpy()
    po = F.softmax(lm[:, O0:O0 + N_OBJ].double(), -1).numpy()
    full_i, full_m = F.softmax(li.double(), -1).numpy(), F.softmax(lm.double(), -1).numpy()
    return dict(
        E=(pw * np.arange(K)).sum(1),                    # expected term index
        top=pw.argmax(1),                                # term with the highest probability
        C=po @ X,                                        # expected position of the object named after "more"
        mass_w=full_i[:, W0:W0 + K].sum(1),              # diagnostic: probability mass on the 5 terms after "is"
        mass_o=full_m[:, O0:O0 + N_OBJ].sum(1),          # diagnostic: probability mass on objects after "more"
    )


# ---------- metrics and permutation tests ----------
_PERMS = {}


def perms(m):
    """Fixed 10,000 permutations (seed 2026), shared by all models."""
    if m not in _PERMS:
        _PERMS[m] = np.argsort(np.random.default_rng(2026).random((N_PERM, m)), 1)
    return _PERMS[m]


def _corr_rows(a, B):
    a = a - a.mean()
    B = B - B.mean(1, keepdims=True)
    den = np.sqrt((a * a).sum() * (B * B).sum(1))
    return np.where(den > 0, (B @ a) / np.where(den > 0, den, 1), 0.0)


def spearman_perm(pred, x):
    """Spearman(pred, x) and one-sided permutation p (10,000 shuffles of x; p=(1+#>=observed)/(1+10000)). If pred is constant, S=0 and p=1."""
    rp, rx = rankdata(pred), rankdata(x)
    if np.ptp(rp) == 0:
        return 0.0, 1.0
    s = float(_corr_rows(rp, rx[None])[0])
    null = _corr_rows(rp, rx[perms(len(x))])
    return s, float((1 + (null >= s - 1e-12).sum()) / (1 + N_PERM))


def hit_perm(top, cat):
    """Category hit rate A and one-sided permutation p (shuffle object positions, i.e. shuffle true categories)."""
    a = float((top == cat).mean())
    null = (top[None] == cat[perms(len(cat))]).mean(1)
    return a, float((1 + (null >= a - 1e-12).sum()) / (1 + N_PERM))


def metrics(r):
    out = {}
    out["S_form_hold"], out["p_S_form_hold"] = spearman_perm(r["E"][HOLD], X[HOLD])
    out["A_hold"], out["p_A_hold"] = hit_perm(r["top"][HOLD], CAT[HOLD])
    out["S_cmp_hold"], out["p_S_cmp_hold"] = spearman_perm(r["C"][HOLD], X[HOLD])
    out["S_form_seen"], out["p_S_form_seen"] = spearman_perm(r["E"][SEEN], X[SEEN])
    out["A_seen"] = float((r["top"][SEEN] == CAT[SEEN]).mean())
    out["S_cmp_seen"], out["p_S_cmp_seen"] = spearman_perm(r["C"][SEEN], X[SEEN])
    out["mass_w_hold"] = float(r["mass_w"][HOLD].mean())
    out["mass_o_hold"] = float(r["mass_o"][HOLD].mean())
    return out


# ---------- train one model ----------
def run_one(sigma, rho, seed, save=True):
    torch.set_num_threads(1)
    t0 = time.time()
    seqs, info = make_corpus(sigma, rho, seed)
    data = torch.tensor(seqs, dtype=torch.long)

    torch.manual_seed(seed)                       # same seed, same initialization (across σ, ρ)
    model = LM()
    emb0 = model.tok.weight.detach().clone()
    r_untr = readout(model.eval())
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.999), weight_decay=0.0)
    g = torch.Generator().manual_seed(seed)       # batch order: shuffle each epoch, without replacement, drop remainder
    perm, ptr, losses = torch.randperm(len(data), generator=g), 0, []
    for step in range(STEPS):
        if ptr + BATCH > len(data):
            perm, ptr = torch.randperm(len(data), generator=g), 0
        b = data[perm[ptr:ptr + BATCH]]
        ptr += BATCH
        logits = model(b[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, V), b[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == STEPS - 1:
            losses.append([step, float(loss.detach())])

    model.eval()
    r_tr = readout(model)
    d_emb = (model.tok.weight.detach() - emb0).abs()
    res = dict(
        sigma=sigma, rho=rho, seed=seed,
        trained=metrics(r_tr), untrained=metrics(r_untr),
        per_object=dict(E=r_tr["E"].tolist(), top=r_tr["top"].tolist(), C=r_tr["C"].tolist(),
                        E_untrained=r_untr["E"].tolist(), C_untrained=r_untr["C"].tolist()),
        hold_emb_maxabs_change=float(d_emb[O0 + HOLD].max()),
        hold_emb_unchanged=bool(torch.equal(model.tok.weight.detach()[O0 + HOLD], emb0[O0 + HOLD])),
        seen_emb_maxabs_change=float(d_emb[O0 + SEEN].max()),
        corpus=dict(n_adj=info["n_adj"], n_cmp=info["n_cmp"], hold_in_adj=info["hold_in_adj"],
                    hold_cmp_counts=info["hold_cmp_counts"], cmp_all_true=info["cmp_all_true"]),
        text_ref=dict(
            S_form_seen=spearman_perm(np.array(info["text_E_seen"]), X[SEEN])[0],
            S_cmp_hold_lsq=(spearman_perm(np.array(info["text_lsq_hold"]), X[HOLD])[0]
                            if info["text_lsq_hold"] is not None else None)),
        loss=losses, seconds=round(time.time() - t0, 1),
    )
    if save:
        os.makedirs(RES, exist_ok=True)
        with open(os.path.join(RES, f"s{sigma}_r{rho}_seed{seed}.json"), "w") as f:
            json.dump(res, f)
    return res


def _job(args):
    r = run_one(*args)
    t = r["trained"]
    print(f"σ={r['sigma']} ρ={r['rho']} seed={r['seed']}  S_adj={t['S_form_hold']:.3f}"
          f" A={t['A_hold']:.2f} S_cmp={t['S_cmp_hold']:.3f} seen={t['S_form_seen']:.3f}"
          f" ({r['seconds']}s)", flush=True)
    return r["seconds"]


# ---------- known-answer tests ----------
class Oracle(nn.Module):
    """Fake model that returns logits by token, used to check the readout pipeline:
    after "is", the term distribution is centered at 5x-0.5 (expectation strictly increasing in x, mode at the true category);
    after "more", uniform over objects with a lower position."""

    def forward(self, idx):
        o = (idx[:, 1] - O0).numpy()
        L = np.full((len(o), V), -1e9)
        c = K * X[o] - 0.5
        L[:, W0:W0 + K] = -4.0 * (np.arange(K)[None] - c[:, None]) ** 2
        for i, oi in enumerate(o):
            if oi > 0:
                L[i, O0:O0 + oi] = 0.0
        out = torch.zeros(len(o), idx.shape[1], V, dtype=torch.float64)
        out[:, -1] = torch.tensor(L)
        return out


class RandomOut(nn.Module):
    def __init__(self, rng):
        super().__init__()
        self.rng = rng

    def forward(self, idx):
        return torch.tensor(self.rng.standard_normal((idx.shape[0], idx.shape[1], V)) * 2.0)


def kat():
    rep, ok = {}, True

    def check(name, cond, val):
        nonlocal ok
        ok &= bool(cond)
        rep[name] = dict(pass_=bool(cond), value=val)
        print(("PASS " if cond else "FAIL ") + name + ": " + json.dumps(val, ensure_ascii=False))

    # 1. corpus
    hold_adj, cmp_cnt, all_true, n_cmp, rho0_hold = [], [], [], [], []
    for seed in SEEDS:
        for s in SIGMAS:
            for rho in RHOS:
                _, info = make_corpus(s, rho, seed)
                hold_adj.append(info["hold_in_adj"])
                all_true.append(info["cmp_all_true"])
                n_cmp.append(info["n_cmp"])
                if rho == 0.2:
                    cmp_cnt += info["hold_cmp_counts"]
                if rho == 0.0:
                    rho0_hold.append(info["hold_in_adj"] + sum(info["hold_cmp_counts"]))
    check("1a held-out object occurrences in adjective sentences (sum over 60 corpora)", sum(hold_adj) == 0, sum(hold_adj))
    check("1b rho=0.2 occurrences of each held-out object in comparatives (mean/min/max, expected about 80)",
          abs(np.mean(cmp_cnt) - 80) < 3, [round(float(np.mean(cmp_cnt)), 2), int(min(cmp_cnt)), int(max(cmp_cnt))])
    check("1c all comparatives are true", all(all_true), all(all_true))
    check("1d held-out object occurrences in the corpus at rho=0 (sum over 20 corpora)", sum(rho0_hold) == 0, sum(rho0_hold))
    check("1f number of comparative sentences = round(rho*20,000)", n_cmp == [int(round(r * N_SENT)) for _ in SEEDS for _ in SIGMAS for r in RHOS],
          sorted(set(n_cmp)))
    # 1e reported only, not part of pass: with a finite sample of 50 speakers at σ=0.5, share of objects whose majority term equals the true category (objects near a boundary can flip)
    fr_h, fr_s = [], []
    for seed in SEEDS:
        b = np.array(make_corpus(0.5, 0.2, seed)[1]["bounds"])
        maj = np.array([np.bincount((X[o] > b).sum(1), minlength=K).argmax() for o in range(N_OBJ)])
        fr_h.append(float((maj == CAT)[HOLD].mean())); fr_s.append(float((maj == CAT)[SEEN].mean()))
    rep["1e_info"] = dict(hold=fr_h, seen=fr_s)
    print("report 1e: share with majority term (50 speakers) = true category at σ=0.5, mean over seeds 20–29: held-out",
          round(float(np.mean(fr_h)), 3), "seen", round(float(np.mean(fr_s)), 3))

    # 2. metrics
    s, p = spearman_perm(X[HOLD], X[HOLD])
    check("2a S with true positions plugged in", abs(s - 1) < 1e-12, [s, p])
    a, p = hit_perm(CAT[HOLD], CAT[HOLD])
    check("2b A with true categories plugged in", a == 1.0, [a, p])
    m = metrics(readout(Oracle()))
    check("2c oracle model through the readout pipeline: S_adj, A, S_cmp (held-out)", m["S_form_hold"] > 0.999 and m["A_hold"] == 1.0
          and m["S_cmp_hold"] > 0.999, [m["S_form_hold"], m["A_hold"], m["S_cmp_hold"]])
    rng = np.random.default_rng(7)
    rs = [metrics(readout(RandomOut(rng))) for _ in range(1000)]
    S = np.array([r["S_form_hold"] for r in rs]); A = np.array([r["A_hold"] for r in rs])
    P = np.array([r["p_S_form_hold"] for r in rs]); C = np.array([r["S_cmp_hold"] for r in rs])
    check("2d random output 1000 times: mean S_adj, mean A, mean S_cmp, share of S_adj p<.05",
          abs(S.mean()) < 0.03 and abs(A.mean() - 0.2) < 0.02 and abs(C.mean()) < 0.03 and abs((P < .05).mean() - 0.05) < 0.02,
          [round(float(S.mean()), 4), round(float(A.mean()), 4), round(float(C.mean()), 4), round(float((P < .05).mean()), 4)])

    # 3. at ρ=0, held-out object input embeddings unchanged by training (seed 99, not one of the main seeds)
    r0 = run_one(0.5, 0.0, 99, save=False)
    check("3a rho=0 held-out object input embeddings bitwise identical before and after training", r0["hold_emb_unchanged"], r0["hold_emb_maxabs_change"])
    check("3b control: seen object input embeddings change", r0["seen_emb_maxabs_change"] > 0, r0["seen_emb_maxabs_change"])
    r2 = run_one(0.5, 0.2, 99, save=False)
    check("3c control: held-out object input embeddings change at rho=0.2", not r2["hold_emb_unchanged"], r2["hold_emb_maxabs_change"])
    rep["smoke_seed99"] = dict(rho0=r0["trained"], rho02=r2["trained"],
                               seconds=[r0["seconds"], r2["seconds"]], final_loss=[r0["loss"][-1], r2["loss"][-1]])
    print("smoke test (seed 99, not judged):", json.dumps(rep["smoke_seed99"], ensure_ascii=False))
    rep["all_pass"] = ok
    with open(os.path.join(HERE, "kat.json"), "w") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    return ok


def grid(procs):
    import multiprocessing as mp
    jobs = [(s, r, seed) for seed in SEEDS for s in SIGMAS for r in RHOS]
    with mp.get_context("spawn").Pool(procs) as pool:
        secs = pool.map(_job, jobs, chunksize=1)
    print(f"finished {len(jobs)} models, {min(secs)}–{max(secs)} s each")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["kat", "grid"])
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    if a.mode == "kat":
        sys.exit(0 if kat() else 1)
    grid(a.procs)
