"""A2w7 §12 (exploration): does vagueness, as speakers disagreeing on where a graded term's
boundaries lie, let a learner that only sees language recover the underlying scale?

World: 100 objects at known positions on a 1-D scale (like height). Language: K terms cut the
scale into K equal categories; 50 speakers. Sentences: [<speaker>] <object> is <term> .
Vagueness sigma = SD of boundary positions, in units of one category width.
  inter: each speaker draws boundaries once and keeps them (speakers disagree, each is sharp)
  intra: boundaries are redrawn for every utterance (each speaker is blurry)
A small transformer is trained on next-token prediction; we read out its internal state for each
object and ask whether the arrangement of categories along the scale is recovered.
"""
import argparse, itertools, json, math, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.stats import spearmanr

N_OBJ, N_SPK, T = 100, 50, 6
X = (np.arange(N_OBJ) + 0.5) / N_OBJ

# B18 E06 K1 (confirmation, B18d3 §4): copy of code/E01/vague.py; only GRID changed (new seeds 10-19).
GRID = dict(K=[5, 8], sigma=[0.0, 0.1, 0.35, 0.75],
            vtype=["inter"], spk=[0], n_sent=[20000], seed=list(range(10, 20)))

def conditions():
    keys = list(GRID)
    return [dict(zip(keys, v)) for v in itertools.product(*GRID.values())]

# ---------- language ----------

def corpus(K, sigma, vtype, n_sent, rng):
    w = 1.0 / K
    bm = np.arange(1, K) / K
    spk_b = np.sort(bm[None, :] + rng.normal(0, sigma * w, (N_SPK, K - 1)), axis=1)
    o = rng.integers(N_OBJ, size=n_sent)
    s = rng.integers(N_SPK, size=n_sent)
    if vtype == "inter":
        b = spk_b[s]
    else:
        b = np.sort(bm[None, :] + rng.normal(0, sigma * w, (n_sent, K - 1)), axis=1)
    word = (X[o][:, None] >= b).sum(1)          # index of the term this utterance uses
    return s, o, word

# ---------- model ----------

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

# ---------- metrics ----------

def eucdist(R):
    # Euclidean, not cosine: on a 1-D scale centred cosine distance collapses to "same side or not"
    R = R - R.mean(0, keepdims=True)
    sq = (R ** 2).sum(1)
    return np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * R @ R.T, 0))

def between_rsa(D, x, cat, iu, mask):
    d = D[iu][mask]
    if np.ptp(d) < 1e-9:
        return 0.0                                  # no between-category structure at all
    return float(spearmanr(d, np.abs(x[:, None] - x[None, :])[iu][mask]).statistic)

def block_null(D, cat, K, iu, mask, rng, nmax=1000):
    """Move whole categories to other slots of the scale (keeping order inside each category)."""
    w = 1.0 / K
    off = X - cat * w
    perms = list(itertools.permutations(range(K))) if math.factorial(K) <= nmax else \
        [tuple(rng.permutation(K)) for _ in range(nmax)]
    return np.array([between_rsa(D, np.array(p)[cat] * w + off, cat, iu, mask) for p in perms])

def evaluate(R, K, rng):
    cat = np.minimum((X * K).astype(int), K - 1)
    iu = np.triu_indices(N_OBJ, 1)
    mask = cat[iu[0]] != cat[iu[1]]
    D = eucdist(R)
    obs = between_rsa(D, X, cat, iu, mask)
    null = block_null(D, cat, K, iu, mask, rng)
    Xc = R - R.mean(0)
    pc1 = np.linalg.svd(Xc, full_matrices=False)[0][:, 0]
    return dict(rsa_between=obs, p=float((np.sum(null >= obs - 1e-12) + 1) / (len(null) + 1)),
                null95=float(np.quantile(null, 0.95)),
                rsa_all=float(spearmanr(D[iu], np.abs(X[:, None] - X[None, :])[iu]).statistic),
                pc1_rho=float(abs(spearmanr(pc1, X).statistic)))

# ---------- one run ----------

def run(c, steps=3000, bs=256, lr=3e-3, device="cpu"):
    rng = np.random.default_rng(10_000 * c["seed"] + 7)
    s, o, word = corpus(c["K"], c["sigma"], c["vtype"], c["n_sent"], rng)
    PAD, BOS, IS, DOT = 0, 1, 2, 3
    SPK0, OBJ0 = 4, 4 + N_SPK
    W0 = OBJ0 + N_OBJ
    V = W0 + c["K"]
    data = np.zeros((c["n_sent"], T), dtype=np.int64)
    if c["spk"]:
        data[:] = np.stack([np.full_like(o, BOS), SPK0 + s, OBJ0 + o, np.full_like(o, IS), W0 + word, np.full_like(o, DOT)], 1)
    else:
        data[:, :5] = np.stack([np.full_like(o, BOS), OBJ0 + o, np.full_like(o, IS), W0 + word, np.full_like(o, DOT)], 1)
    data = torch.tensor(data, device=device)
    torch.manual_seed(c["seed"])
    model = GPT(V).to(device)

    def reps(with_out=False):
        """Last-layer state at "is" (averaged over speakers if speakers are in the text);
        optionally also the model's own p(term | object) at that position."""
        model.eval()
        with torch.no_grad():
            if c["spk"]:
                pr = torch.tensor([[BOS, SPK0 + j, OBJ0 + i, IS] for i in range(N_OBJ) for j in range(N_SPK)], device=device)
                h = model(pr, return_h=True)[:, 3]
                st = h.reshape(N_OBJ, N_SPK, -1).mean(1)
                po = F.softmax(model.out(model.ln(h))[:, W0:W0 + c["K"]], -1).reshape(N_OBJ, N_SPK, -1).mean(1)
            else:
                pr = torch.tensor([[BOS, OBJ0 + i, IS] for i in range(N_OBJ)], device=device)
                h = model(pr, return_h=True)[:, 2]
                st = h
                po = F.softmax(model.out(model.ln(h))[:, W0:W0 + c["K"]], -1)
        model.train()
        return (st.cpu().numpy(), po.cpu().numpy()) if with_out else st.cpu().numpy()

    st0 = reps()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    gen = torch.Generator(device="cpu").manual_seed(c["seed"])
    t0 = time.time()
    for step in range(steps):
        b = data[torch.randint(0, c["n_sent"], (bs,), generator=gen).to(device)]
        logits = model(b[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, V), b[:, 1:].reshape(-1), ignore_index=PAD)
        opt.zero_grad(); loss.backward(); opt.step()
    st, pout = reps(with_out=True)
    # what the text itself contains: empirical p(term | object), and p(speaker, term | object)
    cnt = np.zeros((N_OBJ, c["K"])); np.add.at(cnt, (o, word), 1)
    ideal = cnt / cnt.sum(1, keepdims=True)
    cnt2 = np.zeros((N_OBJ, N_SPK * c["K"])); np.add.at(cnt2, (o, s * c["K"] + word), 1)
    ideal_spk = cnt2 / cnt2.sum(1, keepdims=True)
    erng = np.random.default_rng(99 + c["seed"])
    out = dict(c, loss=float(loss.detach()), secs=round(time.time() - t0, 1))
    for nm, R in (("lm", st), ("lmout", pout), ("untrained", st0), ("ideal", ideal), ("ideal_spk", ideal_spk)):
        for k, v in evaluate(R, c["K"], erng).items():
            out[f"{nm}_{k}"] = v
    return out

def self_test():
    """Known-answer checks for the metric."""
    rng = np.random.default_rng(0)
    for K in (5, 8):
        cat = np.minimum((X * K).astype(int), K - 1)
        truth = evaluate(X[:, None] * np.ones((1, 3)) + rng.normal(0, 1e-3, (N_OBJ, 3)), K, rng)
        onehot = evaluate(np.eye(K)[cat], K, rng)
        noise = evaluate(rng.normal(size=(N_OBJ, 64)), K, rng)
        print(f"K={K} truth: {truth['rsa_between']:.3f} p={truth['p']:.4f} | crisp one-hot: {onehot['rsa_between']:.3f} p={onehot['p']:.3f} | noise: {noise['rsa_between']:.3f} p={noise['p']:.3f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--ntasks", type=int, default=1)
    ap.add_argument("--out", default="results")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--only", default="", help="json filter for smoke tests")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        self_test(); raise SystemExit
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    conds = conditions()
    if a.only:
        f = json.loads(a.only)
        conds = [c for c in conds if all(c[k] in (v if isinstance(v, list) else [v]) for k, v in f.items())]
    mine = conds[a.task::a.ntasks]
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"task{a.task:02d}.jsonl")
    done = set()
    if os.path.exists(path):
        done = {json.dumps({k: r[k] for k in GRID}, sort_keys=True) for r in map(json.loads, open(path))}
    print(f"device={dev} task={a.task}/{a.ntasks} runs={len(mine)} already={len(done)}", flush=True)
    with open(path, "a") as fh:
        for c in mine:
            if json.dumps(c, sort_keys=True) in done:
                continue
            r = run(c, steps=a.steps, device=dev)
            fh.write(json.dumps(r) + "\n"); fh.flush()
            print(f"K={c['K']} sig={c['sigma']:<4} {c['vtype']} spk={c['spk']} n={c['n_sent']} s={c['seed']} "
                  f"lm={r['lm_rsa_between']:.3f} p={r['lm_p']:.3f} ideal={r['ideal_rsa_between']:.3f} "
                  f"idealspk={r['ideal_spk_rsa_between']:.3f} untr={r['untrained_rsa_between']:.3f} ({r['secs']}s)", flush=True)
