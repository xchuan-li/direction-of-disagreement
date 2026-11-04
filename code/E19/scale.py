#!/usr/bin/env python3
"""E19 = E14 confirmation (B18d9 §2, frozen 2026-10-17 07:39:35). Copy of E14/scale.py; only the job grid changed.
E14 (exploration, B18d7): do K1 (toy) and K4 (WCS R vs N) survive changes of learner size and architecture?

Learners: transformer L2-d64 (baseline, as E01), L4-d128, L6-d256, and a 2-layer LSTM (hidden 256).
Toy: E01 language, inter-speaker vagueness, no speaker in the sentence, 20,000 sentences; K 5/8 x sigma 0/0.1/0.35/0.75.
WCS: first 20 languages of the E11 frozen list; corpora R, N, M (definitions as E11).
Readout: top-layer state at "is"; metric: between-category RSA with block permutation (E01 / E11 code).
"""
import argparse, itertools, json, os, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "E01"))
sys.path.insert(0, os.path.join(HERE, "..", "E11"))
import vague as V           # E01: corpus(), evaluate(), GPT, constants
import wcs_common as W      # E11 copy of E10: Lang, Geo, eucdist, data loaders

ARCH = {"tf2-64": dict(kind="tf", L=2, d=64, h=4, lr=3e-3),
        "tf4-128": dict(kind="tf", L=4, d=128, h=4, lr=1e-3),
        "tf6-256": dict(kind="tf", L=6, d=256, h=8, lr=5e-4),
        "lstm2-256": dict(kind="lstm", L=2, d=256, lr=1e-3)}
STEPS, BS, T = 3000, 256, 6
PAD, BOS, IS, DOT = 0, 1, 2, 3

class LSTMLM(nn.Module):
    def __init__(s, Vn, d, L):
        super().__init__()
        s.tok = nn.Embedding(Vn, d)
        s.rnn = nn.LSTM(d, d, num_layers=L, batch_first=True)
        s.out = nn.Linear(d, Vn)
    def forward(s, x, return_h=False):
        h, _ = s.rnn(s.tok(x))
        return h if return_h else s.out(h)

def make(arch, Vn):
    a = ARCH[arch]
    if a["kind"] == "tf":
        return V.GPT(Vn, d=a["d"], h=a["h"], L=a["L"])
    return LSTMLM(Vn, a["d"], a["L"])

def train(data, Vn, probe, pos, arch, seed, device, steps):
    """data: (n, T) token array; probe: prompts whose state at index `pos` is read out."""
    data = torch.tensor(data, device=device)
    torch.manual_seed(seed)
    model = make(arch, Vn).to(device)
    pr = torch.tensor(probe, device=device)
    def states():
        model.eval()
        with torch.no_grad():
            h = model(pr, return_h=True)[:, pos]
        model.train()
        return h.cpu().numpy().astype(np.float64)
    st0 = states()
    opt = torch.optim.AdamW(model.parameters(), lr=ARCH[arch]["lr"], weight_decay=0.0)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(steps):
        b = data[torch.randint(0, len(data), (BS,), generator=gen).to(device)]
        logits = model(b[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, Vn), b[:, 1:].reshape(-1), ignore_index=PAD)
        opt.zero_grad(); loss.backward(); opt.step()
    return st0, states(), float(loss.detach())

# ---------- toy ----------

def toy_job(K, sigma, seed, arch, device, steps):
    rng = np.random.default_rng(10_000 * seed + 7)          # same corpus recipe as E01
    s, o, word = V.corpus(K, sigma, "inter", 20000, rng)
    OBJ0 = 4 + V.N_SPK
    W0 = OBJ0 + V.N_OBJ
    Vn = W0 + K
    data = np.zeros((len(o), T), dtype=np.int64)
    data[:, :5] = np.stack([np.full_like(o, BOS), OBJ0 + o, np.full_like(o, IS), W0 + word, np.full_like(o, DOT)], 1)
    probe = [[BOS, OBJ0 + i, IS] for i in range(V.N_OBJ)]
    st0, st, loss = train(data, Vn, probe, 2, arch, seed, device, steps)
    cnt = np.zeros((V.N_OBJ, K)); np.add.at(cnt, (o, word), 1)
    erng = np.random.default_rng(99 + seed)
    out = dict(task="toy", arch=arch, K=K, sigma=sigma, seed=seed, loss=loss)
    for nm, R in (("lm", st), ("untrained", st0), ("ideal", cnt / cnt.sum(1, keepdims=True))):
        e = V.evaluate(R, K, erng)
        out[f"{nm}_rsa"], out[f"{nm}_p"] = e["rsa_between"], e["p"]
    return out

# ---------- WCS ----------

def wcs_job(lid, arch, seeds, device, steps, data_all, X):
    L = W.Lang(data_all[lid], X)
    g = W.Geo(L.X, L.cat)
    Y = L.Y
    s, c, _ = L.types(Y)
    Ym = L.restore(Y, s, c)
    W0 = 4 + L.n
    Vn = W0 + L.T
    probe = [[BOS, 4 + i, IS] for i in range(L.n)]
    out = dict(task="wcs", arch=arch, lang=lid, K=L.K)
    Dsum = {k: np.zeros((L.n, L.n)) for k in ("R", "N", "M", "untrained")}
    per = {k: [] for k in Dsum}
    for seed in seeds:
        nrng = np.random.default_rng(400000 + 100 * lid + seed)
        for k, Yc in (("R", Y), ("N", L.misdirect(Y, nrng)), ("M", Ym)):
            ss, cc = np.nonzero(Yc >= 0)
            data = np.zeros((len(ss), T), dtype=np.int64)
            data[:, :5] = np.stack([np.full_like(cc, BOS), 4 + cc, np.full_like(cc, IS), W0 + Yc[ss, cc], np.full_like(cc, DOT)], 1)
            st0, st, _ = train(data, Vn, probe, 2, arch, seed, device, steps)
            D = W.eucdist(st - st.mean(0)); Dsum[k] += D; per[k].append(g.rsa(D))
            if k == "R":
                D0 = W.eucdist(st0 - st0.mean(0)); Dsum["untrained"] += D0; per["untrained"].append(g.rsa(D0))
    prng = np.random.default_rng(6000 + lid)
    for k in Dsum:
        out[f"{k}_rsa"], out[f"{k}_p"] = g.pval(Dsum[k] / len(seeds), prng)
        out[f"{k}_seed"] = [float(v) for v in per[k]]
    out["RminusN"] = float(np.mean(np.array(per["R"]) - np.array(per["N"])))
    return out

def jobs():
    archs = ("tf4-128", "tf6-256", "lstm2-256")
    js = [("toy", dict(K=K, sigma=sg, seed=sd, arch=a)) for a in archs for K in (5, 8)
          for sg in (0.0, 0.1, 0.35, 0.75) for sd in range(10, 20)]
    langs = json.load(open(os.path.join(HERE, "..", "E11", "frozen.json")))["languages"]
    js += [("wcs", dict(lid=l, arch=a)) for a in ("tf4-128", "tf6-256", "lstm2-256") for l in langs]
    return js

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--nslots", type=int, default=1)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--out", default="results")
    ap.add_argument("--only", default="", help="toy|wcs for smoke tests")
    ap.add_argument("--max", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("NTHREADS", "1")))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    js = [j for j in jobs() if not a.only or j[0] == a.only][a.slot::a.nslots]
    if a.max:
        js = js[:a.max]
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"slot{a.slot:02d}.jsonl")
    done = set()
    if os.path.exists(path):
        done = {json.dumps({k: r[k] for k in ("task", "arch", "K", "sigma", "seed", "lang") if k in r}, sort_keys=True) for r in map(json.loads, open(path))}
    X, data_all = (W.load_lab(), W.load_terms()) if any(j[0] == "wcs" for j in js) else (None, None)
    print(f"device={dev} slot={a.slot}/{a.nslots} jobs={len(js)}", flush=True)
    with open(path, "a") as fh:
        for kind, kw in js:
            t0 = time.time()
            if kind == "toy":
                key = json.dumps(dict(task="toy", arch=kw["arch"], K=kw["K"], sigma=kw["sigma"], seed=kw["seed"]), sort_keys=True)
                if key in done:
                    continue
                r = toy_job(kw["K"], kw["sigma"], kw["seed"], kw["arch"], dev, a.steps)
            else:
                key = json.dumps(dict(task="wcs", arch=kw["arch"], lang=kw["lid"]), sort_keys=True)
                if key in done:
                    continue
                r = wcs_job(kw["lid"], kw["arch"], (10, 11), dev, a.steps, data_all, X)
            r["secs"] = round(time.time() - t0, 1); r["steps"] = a.steps
            fh.write(json.dumps(r) + "\n"); fh.flush()
            print(kind, kw, f"{r['secs']}s", flush=True)
