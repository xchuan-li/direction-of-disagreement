"""B18 E08 (B18d4): held-out objects. 20 of the 100 objects never occur in adjective sentences, only in
comparatives. What does the learner call them after "<h> is"? If the order given by comparatives flows into
adjective use, the expected term index rises with the object's true position.

Language, learner and training as E02/E06 (code/E02/vague_c.py, copied verbatim here; training as
code/E05/e05b.py:train): K=5, global pairing, 20,000 sentences of which a fraction rho are comparatives;
2-layer transformer d=64, 4 heads; AdamW lr 3e-3 constant, no weight decay; batch 256; 3,000 steps.
Only change: adjective sentences draw their object from the 80 seen objects.
"""
import argparse, json, os, sys, time
import numpy as np
import torch, torch.nn.functional as F
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import vague_c as v

PAD, BOS, IS, DOT, MORE, OBJ0 = 0, 1, 2, 3, 4, 5
N, X, K = v.N_OBJ, v.X, 5
HELD = np.arange(2, N, 5)                      # 2, 7, ..., 97: 4 per category, evenly spaced
SEEN = np.setdiff1d(np.arange(N), HELD)
CAT = np.minimum((X * K).astype(int), K - 1)
GRID = [dict(sigma=s, rho=r, seed=sd) for s in (0.0, 0.5) for r in (0.0, 0.05, 0.2) for sd in range(20, 30)]
NPERM = 10_000

def corpus(sigma, rho, rng):
    """As vague_c.corpus (inter-speaker, global pairing), except adjective objects come from SEEN."""
    w = 1.0 / K
    bm = np.arange(1, K) / K
    spk_b = np.sort(bm[None, :] + rng.normal(0, sigma * w, (v.N_SPK, K - 1)), axis=1)
    n_cmp = int(round(rho * v.N_SENT)); n_adj = v.N_SENT - n_cmp
    o = SEEN[rng.integers(len(SEEN), size=n_adj)]
    s = rng.integers(v.N_SPK, size=n_adj)
    word = (X[o][:, None] >= spk_b[s]).sum(1)
    pairs = []
    while len(pairs) < n_cmp:
        i, j = rng.integers(N, size=2)
        if i == j:
            continue
        pairs.append((i, j) if X[i] > X[j] else (j, i))
    return s, o, word, np.array(pairs, dtype=int).reshape(-1, 2)

def tensors(o, word, pairs):
    W0 = OBJ0 + N
    adj = np.zeros((len(o), v.T), dtype=np.int64)
    adj[:, :5] = np.stack([np.full_like(o, BOS), OBJ0 + o, np.full_like(o, IS), W0 + word, np.full_like(o, DOT)], 1)
    rows = [adj]
    if len(pairs):
        cm = np.zeros((len(pairs), v.T), dtype=np.int64)
        cm[:, :5] = np.stack([np.full(len(pairs), BOS), OBJ0 + pairs[:, 0], np.full(len(pairs), MORE),
                              OBJ0 + pairs[:, 1], np.full(len(pairs), DOT)], 1)
        rows.append(cm)
    return torch.tensor(np.concatenate(rows))

def spearman_perm(a, x, rng):
    """Spearman(a, x) and one-sided permutation p (permute x, NPERM times)."""
    ra, rx = rankdata(a), rankdata(x)
    if np.ptp(ra) < 1e-12:
        return 0.0, 1.0
    ra = (ra - ra.mean()) / np.linalg.norm(ra - ra.mean())
    rx = (rx - rx.mean()) / np.linalg.norm(rx - rx.mean())
    obs = float(ra @ rx)
    null = np.array([ra @ rx[rng.permutation(len(rx))] for _ in range(NPERM)])
    return obs, float((np.sum(null >= obs - 1e-12) + 1) / (NPERM + 1))

def readouts(model, rng):
    W0 = OBJ0 + N
    model.eval()
    with torch.no_grad():
        pa = F.softmax(model(torch.tensor([[BOS, OBJ0 + i, IS] for i in range(N)]))[:, -1, W0:W0 + K], -1).numpy()
        pc = F.softmax(model(torch.tensor([[BOS, OBJ0 + i, MORE] for i in range(N)]))[:, -1, OBJ0:OBJ0 + N], -1).numpy()
    model.train()
    E = pa @ np.arange(K)                       # expected term index after "<obj> is"
    C = pc @ X                                  # expected position of the object named after "<obj> more"
    out = {}
    out["S_adj"], out["p_adj"] = spearman_perm(E[HELD], X[HELD], rng)
    out["A"] = float(np.mean(pa[HELD].argmax(1) == CAT[HELD]))
    out["S_cmp"], out["p_cmp"] = spearman_perm(C[HELD], X[HELD], rng)
    out["S_adj_seen"], out["p_adj_seen"] = spearman_perm(E[SEEN], X[SEEN], rng)
    out["A_seen"] = float(np.mean(pa[SEEN].argmax(1) == CAT[SEEN]))
    out["E_held"] = [float(z) for z in E[HELD]]
    return out

def run(c, steps=3000):
    rng = np.random.default_rng(10_000 * c["seed"] + 7)
    s, o, word, pairs = corpus(c["sigma"], c["rho"], rng)
    data = tensors(o, word, pairs); n = len(data)
    V = OBJ0 + N + K
    torch.manual_seed(c["seed"])
    model = v.GPT(V)
    emb0 = model.tok.weight.detach().clone()
    erng = np.random.default_rng(555 + c["seed"])
    untr = readouts(model, erng)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    gen = torch.Generator(device="cpu").manual_seed(c["seed"])
    t0 = time.time()
    for _ in range(steps):
        b = data[torch.randint(0, n, (256,), generator=gen)]
        loss = F.cross_entropy(model(b[:, :-1]).reshape(-1, V), b[:, 1:].reshape(-1), ignore_index=PAD)
        opt.zero_grad(); loss.backward(); opt.step()
    tr = readouts(model, erng)
    # text content for the seen objects: empirical p(term | object) -> expected index -> Spearman with x
    cnt = np.zeros((N, K)); np.add.at(cnt, (o, word), 1)
    Et = (cnt[SEEN] / cnt[SEEN].sum(1, keepdims=True)) @ np.arange(K)
    text_seen, _ = spearman_perm(Et, X[SEEN], np.random.default_rng(0))
    held_ids = OBJ0 + HELD
    r = dict(c, loss=float(loss.detach()), secs=round(time.time() - t0, 1),
             n_adj_held=int(np.isin(o, HELD).sum()),
             n_cmp_held_mean=float(np.mean([np.sum(pairs == h) for h in HELD])) if len(pairs) else 0.0,
             emb_held_maxchange=float((model.tok.weight.detach()[held_ids] - emb0[held_ids]).abs().max()),
             text_S_adj_seen=float(text_seen))
    r.update({k: tr[k] for k in tr}); r.update({"untr_" + k: untr[k] for k in untr if k != "E_held"})
    return r

def self_test():
    """B18d4 §5 known-answer tests."""
    rng = np.random.default_rng(0)
    s, o, word, pairs = corpus(0.5, 0.2, np.random.default_rng(7))
    print("corpus: adjective sentences about held-out objects:", int(np.isin(o, HELD).sum()),
          "| comparatives per held-out object (mean):", np.mean([np.sum(pairs == h) for h in HELD]))
    S, p = spearman_perm(X[HELD], X[HELD], rng)
    A = float(np.mean(np.eye(K)[CAT[HELD]].argmax(1) == CAT[HELD]))
    print(f"metric, true positions: S={S:.3f} p={p:.4f} | one-hot true category: A={A:.2f}")
    Ss, As = [], []
    for _ in range(200):
        pr = rng.dirichlet(np.ones(K), size=len(HELD))
        Ss.append(spearman_perm(pr @ np.arange(K), X[HELD], rng)[0] if _ < 20 else 0)
        As.append(np.mean(pr.argmax(1) == CAT[HELD]))
    print(f"metric, random outputs: S mean={np.mean(Ss[:20]):.3f} (20 draws) | A mean={np.mean(As):.3f} (200 draws)")
    global NPERM
    keep = NPERM; NPERM = 200
    r = run(dict(sigma=0.5, rho=0.0, seed=0), steps=300)
    NPERM = keep
    print("rho=0, 300 steps: held-out embedding max change =", r["emb_held_maxchange"], "| adjective sentences about held-out:", r["n_adj_held"])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, default=0); ap.add_argument("--ntasks", type=int, default=1)
    ap.add_argument("--out", default="results"); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("NTHREADS", "1")))
    if a.selftest:
        self_test(); raise SystemExit
    os.makedirs(a.out, exist_ok=True)
    for i in range(a.task, len(GRID), a.ntasks):
        c = GRID[i]
        r = dict(idx=i, **run(c))
        with open(os.path.join(a.out, f"task{a.task:02d}.jsonl"), "a") as fh:
            fh.write(json.dumps(r) + "\n")
        print(f"[{i}] sig={c['sigma']} rho={c['rho']} s={c['seed']} | S_adj={r['S_adj']:.2f} p={r['p_adj']:.3f} A={r['A']:.2f} | "
              f"S_cmp={r['S_cmp']:.2f} p={r['p_cmp']:.3f} | seen S_adj={r['S_adj_seen']:.2f} (text {r['text_S_adj_seen']:.2f}) | "
              f"untr S_adj={r['untr_S_adj']:.2f} | emb_change={r['emb_held_maxchange']:.1e} ({r['secs']}s)", flush=True)
