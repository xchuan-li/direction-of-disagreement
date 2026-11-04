"""B18 E02 (exploration): does boundary disagreement still help when the language also has comparatives?

Same world, learner and readout as E01 (code/E01/vague.py). New: a fraction rho of the sentences are
comparatives "<obj_i> more <obj_j> ." stating truthfully that obj_i lies higher on the scale than obj_j.
  pairing = global: any two objects;  local: only objects less than one category width apart.
Question: Delta_sigma = recovery(sigma) - recovery(sigma=0) at each rho. Explanation C (comparatives
carry the order) predicts Delta_sigma -> 0 once comparatives are present.
Speakers are not in the text and vagueness is inter-speaker (E01 showed both vagueness types alike there).
"""
import argparse, itertools, json, math, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.stats import spearmanr

N_OBJ, N_SPK, T = 100, 50, 6
X = (np.arange(N_OBJ) + 0.5) / N_OBJ

GRID = dict(K=[5], sigma=[0.0, 0.1, 0.2, 0.35, 0.5], rho=[0.0, 0.02, 0.05, 0.1, 0.2, 0.5],
            pairing=["global", "local"], steps=[3000, 12000], seed=[0, 1, 2, 3, 4])
N_SENT = 20000

def conditions():
    keys = list(GRID)
    return [dict(zip(keys, v)) for v in itertools.product(*GRID.values())]

# ---------- language ----------

def corpus(K, sigma, rho, pairing, n_sent, rng):
    """Returns adjective sentences (speaker, object, term) and comparatives (higher, lower)."""
    w = 1.0 / K
    bm = np.arange(1, K) / K
    spk_b = np.sort(bm[None, :] + rng.normal(0, sigma * w, (N_SPK, K - 1)), axis=1)
    n_cmp = int(round(rho * n_sent))
    n_adj = n_sent - n_cmp
    o = rng.integers(N_OBJ, size=n_adj)
    s = rng.integers(N_SPK, size=n_adj)
    word = (X[o][:, None] >= spk_b[s]).sum(1)
    pairs = []
    while len(pairs) < n_cmp:
        i, j = rng.integers(N_OBJ, size=2)
        if i == j or (pairing == "local" and abs(X[i] - X[j]) >= w):
            continue
        pairs.append((i, j) if X[i] > X[j] else (j, i))
    return s, o, word, np.array(pairs, dtype=int).reshape(-1, 2)

def comparative_ideal(pairs):
    """Least-squares scale from the comparatives alone: s_hi - s_lo = 1 for every stated pair."""
    if len(pairs) == 0:
        return np.zeros((N_OBJ, 1))
    L = np.zeros((N_OBJ, N_OBJ)); b = np.zeros(N_OBJ)
    for hi, lo in pairs:
        L[hi, hi] += 1; L[lo, lo] += 1; L[hi, lo] -= 1; L[lo, hi] -= 1; b[hi] += 1; b[lo] -= 1
    return np.linalg.lstsq(L, b, rcond=None)[0][:, None]

# ---------- model (identical to E01) ----------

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

# ---------- metrics (identical to E01) ----------

def eucdist(R):
    R = R - R.mean(0, keepdims=True)
    sq = (R ** 2).sum(1)
    return np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * R @ R.T, 0))

def between_rsa(D, x, cat, iu, mask):
    d = D[iu][mask]
    if np.ptp(d) < 1e-9:
        return 0.0
    return float(spearmanr(d, np.abs(x[:, None] - x[None, :])[iu][mask]).statistic)

def block_null(D, cat, K, iu, mask, rng, nmax=1000):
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
    dall = D[iu]
    rall = 0.0 if np.ptp(dall) < 1e-9 else float(spearmanr(dall, np.abs(X[:, None] - X[None, :])[iu]).statistic)
    return dict(rsa_between=obs, p=float((np.sum(null >= obs - 1e-12) + 1) / (len(null) + 1)),
                null95=float(np.quantile(null, 0.95)), rsa_all=rall)

# ---------- one run ----------

def run(c, steps=3000, bs=256, lr=3e-3, device="cpu"):
    rng = np.random.default_rng(10_000 * c["seed"] + 7)
    s, o, word, pairs = corpus(c["K"], c["sigma"], c["rho"], c["pairing"], N_SENT, rng)
    PAD, BOS, IS, DOT, MORE = 0, 1, 2, 3, 4
    OBJ0 = 5
    W0 = OBJ0 + N_OBJ
    V = W0 + c["K"]
    adj = np.zeros((len(o), T), dtype=np.int64)
    adj[:, :5] = np.stack([np.full_like(o, BOS), OBJ0 + o, np.full_like(o, IS), W0 + word, np.full_like(o, DOT)], 1)
    rows = [adj]
    if len(pairs):
        cmp_ = np.zeros((len(pairs), T), dtype=np.int64)
        cmp_[:, :5] = np.stack([np.full(len(pairs), BOS), OBJ0 + pairs[:, 0], np.full(len(pairs), MORE),
                                OBJ0 + pairs[:, 1], np.full(len(pairs), DOT)], 1)
        rows.append(cmp_)
    data = torch.tensor(np.concatenate(rows), device=device)
    n = len(data)
    torch.manual_seed(c["seed"])
    model = GPT(V).to(device)

    self_cmp = [None]
    def reps():
        model.eval()
        with torch.no_grad():
            pr = torch.tensor([[BOS, OBJ0 + i, IS] for i in range(N_OBJ)], device=device)
            h = model(pr, return_h=True)[:, 2]
            po = F.softmax(model.out(model.ln(h))[:, W0:W0 + c["K"]], -1)
            pm = torch.tensor([[BOS, OBJ0 + i, MORE] for i in range(N_OBJ)], device=device)
            hm = model(pm, return_h=True)[:, 2]          # state where the model predicts "which object is lower"
            emb = model.tok(torch.arange(OBJ0, OBJ0 + N_OBJ, device=device))
            # behavioural comparative readout (added after the local subset, post hoc): expected position of
            # the object the model names after "<obj> more", i.e. what it thinks lies below this object
            pl = F.softmax(model.out(model.ln(hm))[:, OBJ0:OBJ0 + N_OBJ], -1)
            cmp_score = (pl * torch.tensor(X, dtype=pl.dtype, device=device)[None, :]).sum(1, keepdim=True)
        model.train()
        self_cmp[0] = cmp_score.cpu().numpy()
        return h.cpu().numpy(), po.cpu().numpy(), emb.cpu().numpy(), hm.cpu().numpy()

    st0, _, _, hm0 = reps()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    gen = torch.Generator(device="cpu").manual_seed(c["seed"])
    t0 = time.time()
    for step in range(steps):
        b = data[torch.randint(0, n, (bs,), generator=gen).to(device)]
        logits = model(b[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, V), b[:, 1:].reshape(-1), ignore_index=PAD)
        opt.zero_grad(); loss.backward(); opt.step()
    st, pout, emb, hm = reps()
    cat_ = np.concatenate([st, hm], 1)                  # primary: both contexts together
    cat0 = np.concatenate([st0, hm0], 1)
    cnt = np.zeros((N_OBJ, c["K"])); np.add.at(cnt, (o, word), 1)
    ideal_term = cnt / np.maximum(cnt.sum(1, keepdims=True), 1)
    ideal_cmp = comparative_ideal(pairs)
    erng = np.random.default_rng(99 + c["seed"])
    out = dict(c, n_adj=int(len(o)), n_cmp=int(len(pairs)), loss=float(loss.detach()), secs=round(time.time() - t0, 1))
    for nm, R in (("lmcat", cat_), ("lm", st), ("lmmore", hm), ("lmout", pout), ("emb", emb), ("lmcmp", self_cmp[0]),
                  ("untrained", cat0),
                  ("ideal_term", ideal_term), ("ideal_cmp", ideal_cmp)):
        for k, v in evaluate(R, c["K"], erng).items():
            out[f"{nm}_{k}"] = v
    return out

def self_test():
    rng = np.random.default_rng(0)
    for pairing in ("global", "local"):
        _, _, _, pairs = corpus(5, 0.0, 0.2, pairing, 20000, rng)
        ok = np.all(X[pairs[:, 0]] > X[pairs[:, 1]])
        gap = np.abs(X[pairs[:, 0]] - X[pairs[:, 1]])
        r = evaluate(comparative_ideal(pairs), 5, rng)
        print(f"{pairing}: {len(pairs)} comparatives, all true={ok}, max gap={gap.max():.3f}, "
              f"comparative-ideal between-RSA={r['rsa_between']:.3f} p={r['p']:.4f} all-RSA={r['rsa_all']:.3f}")
    r = evaluate(comparative_ideal(np.zeros((0, 2), int)), 5, rng)
    print(f"no comparatives: comparative-ideal between-RSA={r['rsa_between']:.3f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--ntasks", type=int, default=1)
    ap.add_argument("--out", default="results")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--only", default="")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--exclude-tasks", default="", help="e.g. 0-5: drop conditions owned by these tasks of an earlier array")
    ap.add_argument("--exclude-ntasks", type=int, default=24)
    a = ap.parse_args()
    if a.selftest:
        self_test(); raise SystemExit
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(int(os.environ.get("NTHREADS", "4")))
    conds = conditions()
    if a.only:
        f = json.loads(a.only)
        conds = [c for c in conds if all(c[k] in (v if isinstance(v, list) else [v]) for k, v in f.items())]
    if a.exclude_tasks:
        lo, hi = map(int, a.exclude_tasks.split("-"))
        allc = conditions()
        excl = {json.dumps(c, sort_keys=True) for tt in range(lo, hi + 1) for c in allc[tt::a.exclude_ntasks]}
        conds = [c for c in conds if json.dumps(c, sort_keys=True) not in excl]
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
            r = run(c, steps=c.get("steps", a.steps), device=dev)
            fh.write(json.dumps(r) + "\n"); fh.flush()
            print(f"K={c['K']} sig={c['sigma']:<4} rho={c['rho']:<4} {c['pairing']:<6} steps={c['steps']} s={c['seed']} "
                  f"cat={r['lmcat_rsa_between']:.3f} p={r['lmcat_p']:.3f} is={r['lm_rsa_between']:.3f} more={r['lmmore_rsa_between']:.3f} "
                  f"term={r['ideal_term_rsa_between']:.3f} cmp={r['ideal_cmp_rsa_between']:.3f} ({r['secs']}s)", flush=True)
