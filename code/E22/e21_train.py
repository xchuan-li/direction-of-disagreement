"""E22 · E21 re-check: L1, L2 and validity for trained models (E11-style tf2-64, seeds 10-19).

Per dataset one group of 30 models (10 seeds x R/N/M); the three share the initialization for the same seed; untrained network = that initialization.
Usage: python -I e21_train.py --data prob2022|quant2021 [--steps 3000]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from batched import BOS, DOT, IS, LEARNERS, build, readout, train  # noqa: E402
from common import SegTest, edist  # noqa: E402
from e21_data import load_2021, load_2022  # noqa: E402

SEEDS = list(range(10, 20))
CORP = ("R", "N", "M")


def sd(*xs):
    return int(np.random.SeedSequence([22, 21, *xs]).generate_state(1)[0] & 0x7FFFFFFF)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=["prob2022", "quant2021"])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
    args = ap.parse_args()
    torch.set_num_threads(4)
    d = load_2022() if args.data == "prob2022" else load_2021()
    di = 0 if args.data == "prob2022" else 1
    O, T = d.n_obj, d.n_term
    V = 3 + O + T
    items = []
    for seed in SEEDS:
        for c in CORP:
            if c == "R":
                t = d.term
            elif c == "M":
                t = d.majority()
            else:
                t = d.misdirect(np.random.default_rng(sd(3, di, seed)))  # redraw a misdirected corpus for each seed
            items.append(dict(seed=seed, corpus=c, term=t, init=sd(1, di, seed), batch=sd(2, di, seed, CORP.index(c))))
    G = len(items)
    n = len(d.obj)
    corp = torch.zeros(G, n, 5, dtype=torch.long)
    for g, it in enumerate(items):
        corp[g, :, 0] = BOS
        corp[g, :, 1] = 3 + torch.as_tensor(d.obj)
        corp[g, :, 2] = IS
        corp[g, :, 3] = 3 + O + torch.as_tensor(it["term"])
        corp[g, :, 4] = DOT
    mask = torch.zeros(G, V)  # the vocabulary is exactly what this dataset needs, so no masking
    obj_ids = (3 + torch.arange(O))[None].repeat(G, 1)
    torch.manual_seed(0)
    model = build("tf2-64", [it["init"] for it in items], V)
    u_states, _ = readout(model, obj_ids, mask, 3 + O, T)
    t0 = time.time()
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {args.data} {s}", flush=True)
    train(model, corp, torch.full((G,), n), mask, LEARNERS["tf2-64"]["lr"], args.steps, 256,
          [it["batch"] for it in items], log=log)
    log(f"trained in {time.time() - t0:.0f}s")
    states, logp = readout(model, obj_ids, mask, 3 + O, T)
    S = SegTest(d.pos[:, None], d.maj)
    rows = []
    for g, it in enumerate(items):
        X = states[g].numpy()
        r, p = S.test(edist(X - X.mean(0)), nperm=1000, seed=sd(4, di, it["seed"], CORP.index(it["corpus"])))
        cnt = np.zeros((O, T))
        np.add.at(cnt, (d.obj, it["term"]), 1)
        lp = logp[g].numpy().astype(np.float64)
        pe = cnt / cnt.sum(1, keepdims=True)
        h = -np.where(cnt > 0, cnt * np.log(np.where(cnt > 0, pe, 1)), 0).sum() / cnt.sum()
        excess = float(-(cnt * lp).sum() / cnt.sum() - h)
        rows.append(dict(seed=it["seed"], corpus=it["corpus"], rsa=r, p=p, excess=excess))
    for seed in SEEDS:  # untrained network: the initialization of the same seed (shared by R/N/M, take the R one)
        g = [i for i, it in enumerate(items) if it["seed"] == seed and it["corpus"] == "R"][0]
        X = u_states[g].numpy()
        r, p = S.test(edist(X - X.mean(0)), nperm=1000, seed=sd(5, di, seed))
        rows.append(dict(seed=seed, corpus="U", rsa=r, p=p, excess=None))
        assert all(torch.equal(u_states[g], u_states[j]) for j, it in enumerate(items) if it["seed"] == seed)
    json.dump(dict(data=args.data, rows=rows, steps=args.steps), open(os.path.join(args.out, f"e21_train_{args.data}.json"), "w"),
              indent=1, default=float)
    for c in CORP + ("U",):
        rs = [r for r in rows if r["corpus"] == c]
        print(args.data, c, "sig %d/10" % sum(r["p"] < .05 for r in rs), "RSA %.3f..%.3f" % (min(r["rsa"] for r in rs), max(r["rsa"] for r in rs)))


if __name__ == "__main__":
    main()
