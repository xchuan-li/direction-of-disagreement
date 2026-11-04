"""E22 · E19 re-check: train tf4-128, tf6-256, lstm2-256 on toy and WCS, save readout states.

Usage: python e19_run.py --learner tf6-256 --part toy|wcs --out DIR [--steps 3000] [--langs N]
"""
import argparse
import os
import time

import numpy as np
import torch

from batched import BOS, DOT, IS, LEARNERS, build, readout, train
from common import FROZEN_LANGS, cond_entropy, load_langs, toy_corpus

LIDX = {"tf2-64": 0, "tf4-128": 1, "tf6-256": 2, "lstm2-256": 3}
SIGMAS = (0.0, 0.1, 0.35, 0.75)
CORP = {"R": 0, "M": 1, "N": 2}


def sd(*xs):
    return int(np.random.SeedSequence([22, *xs]).generate_state(1)[0] & 0x7FFFFFFF)


def run_group(learner, items, O_max, T_max, steps, batch, dev, log):
    """items: dict(obj, term, n_obj, n_term, init_seed, batch_seed). Returns untrained/trained states and excess loss for each model."""
    G = len(items)
    V = 3 + O_max + T_max
    n_sent = torch.tensor([len(it["obj"]) for it in items])
    Nmax = int(n_sent.max())
    corp = torch.zeros(G, Nmax, 5, dtype=torch.long)
    mask = torch.full((G, V), float("-inf"))
    obj_ids = torch.zeros(G, O_max, dtype=torch.long)
    for g, it in enumerate(items):
        n = len(it["obj"])
        corp[g, :n, 0] = BOS
        corp[g, :n, 1] = 3 + torch.as_tensor(it["obj"])
        corp[g, :n, 2] = IS
        corp[g, :n, 3] = 3 + O_max + torch.as_tensor(it["term"])
        corp[g, :n, 4] = DOT
        mask[g, :3] = 0
        mask[g, 3:3 + it["n_obj"]] = 0
        mask[g, 3 + O_max:3 + O_max + it["n_term"]] = 0
        obj_ids[g, :it["n_obj"]] = 3 + torch.arange(it["n_obj"])
        obj_ids[g, it["n_obj"]:] = 3
    corp, mask, obj_ids = corp.to(dev), mask.to(dev), obj_ids.to(dev)
    torch.manual_seed(0)
    model = build(learner, [it["init_seed"] for it in items], V).to(dev)
    u_states, _ = readout(model, obj_ids, mask, 3 + O_max, T_max)
    t0 = time.time()
    loss = train(model, corp, n_sent, mask, LEARNERS[learner]["lr"], steps, batch,
                 [it["batch_seed"] for it in items], log=log)
    log(f"trained G={G} in {time.time() - t0:.0f}s")
    states, logp = readout(model, obj_ids, mask, 3 + O_max, T_max)
    out = []
    for g, it in enumerate(items):
        n, k = it["n_obj"], it["n_term"]
        c = np.zeros((n, k))
        np.add.at(c, (it["obj"], it["term"]), 1)
        lp = logp[g, :n, :k].cpu().numpy().astype(np.float64)
        ce = -(c * lp).sum() / c.sum()
        excess = ce - cond_entropy(it["obj"], it["term"], n, k)
        out.append(dict(untrained=u_states[g, :n].cpu().numpy(), trained=states[g, :n].cpu().numpy(),
                        excess=float(excess), final_loss=float(loss[g])))
    del model
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--learner", required=True)
    ap.add_argument("--part", required=True, choices=["toy", "wcs"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seeds", default="10-19")
    ap.add_argument("--langs", type=int, default=92)
    ap.add_argument("--corpora", default="R,M,N")
    ap.add_argument("--gmax", type=int, default=92, help="max models per group (split groups when GPU memory is small; models are independent, results unaffected)")
    args = ap.parse_args()
    a, b = map(int, args.seeds.split("-"))
    seeds = list(range(a, b + 1))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    os.makedirs(args.out, exist_ok=True)
    li = LIDX[args.learner]
    logf = open(os.path.join(args.out, f"log_{args.learner}_{args.part}.txt"), "a")

    def log(s):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {s}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    log(f"start {vars(args)} device={dev} torch={torch.__version__}")
    if args.part == "toy":
        items, keys = [], []
        for K in (5, 8):
            for s in SIGMAS:
                for seed in seeds:
                    o, t = toy_corpus(K, s, seed)
                    items.append(dict(obj=o, term=t, n_obj=100, n_term=K, init_seed=sd(1, li, seed, K),
                                      batch_seed=sd(2, li, seed, K, int(s * 100))))
                    keys.append((K, s, seed))
        res = []
        for i in range(0, len(items), args.gmax):
            res += run_group(args.learner, items[i:i + args.gmax], 100, 8, args.steps, args.batch, dev, log)
        np.savez_compressed(os.path.join(args.out, f"{args.learner}_toy.npz"),
                            keys=np.array(keys, dtype=float),
                            untrained=np.stack([r["untrained"] for r in res]),
                            trained=np.stack([r["trained"] for r in res]),
                            excess=np.array([r["excess"] for r in res]),
                            final_loss=np.array([r["final_loss"] for r in res]))
    else:
        lang_ids = FROZEN_LANGS[:args.langs]
        langs = load_langs(lang_ids)
        T_max = max(L.n_term for L in langs.values())
        for cname in args.corpora.split(","):
            for seed in seeds:
                fn = os.path.join(args.out, f"{args.learner}_wcs_{cname}_s{seed}.npz")
                if os.path.exists(fn):
                    log(f"skip {fn}")
                    continue
                items = []
                for l in lang_ids:
                    L = langs[l]
                    o, t = L.corpus(cname, seed=seed)
                    items.append(dict(obj=o, term=t, n_obj=L.n_obj, n_term=L.n_term,
                                      init_seed=sd(3, li, seed, l), batch_seed=sd(4, li, seed, l, CORP[cname])))
                log(f"group {cname} seed {seed}: G={len(items)} gmax={args.gmax}")
                res = []
                for i in range(0, len(items), args.gmax):
                    res += run_group(args.learner, items[i:i + args.gmax], 330, T_max, args.steps, args.batch, dev,
                                     log)
                d = {"langs": np.array(lang_ids), "excess": np.array([r["excess"] for r in res]),
                     "final_loss": np.array([r["final_loss"] for r in res])}
                for l, r in zip(lang_ids, res):
                    d[f"tr_{l}"] = r["trained"].astype(np.float32)
                    d[f"un_{l}"] = r["untrained"].astype(np.float32)
                np.savez_compressed(fn, **d)
    log("done")


if __name__ == "__main__":
    main()
