"""E22 · E20 re-check: full-parameter fine-tuning of Pythia-160M (revision 50f5173), with objects/chips and graded terms as new tokens.

Independent implementation from the written descriptions in E15 REPORT sections 1 and 5 and B18d9 section 3. Each task saves one npz (skipped if it exists, so it can resume).
Usage: python plm.py --out DIR --shard i --nshards n [--worker w --nworkers W] [--steps 1500]
"""
import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from common import FROZEN_LANGS, cond_entropy, load_langs, toy_corpus

SNAP = os.environ.get("E22_PYTHIA", os.path.expanduser(
    "~/b18/E22/hf_cache/models--EleutherAI--pythia-160m/snapshots/50f5173d932e8e61f858120bcb800b97af589f46"))
BOS_ID, IS_ID, DOT_ID = 0, 310, 15
N_TOK = 50277  # actual number of tokenizer tokens; 50277-50303 are untrained padding rows, excluded from the empirical distribution
SIGMAS = (0.0, 0.1, 0.35, 0.75)
CORP = {"R": 0, "M": 1, "N": 2}


def sd(*xs):
    return int(np.random.SeedSequence([22, 20, *xs]).generate_state(1)[0] & 0x7FFFFFFF)


def task_list(toy_seeds, wcs_seeds, n_langs):
    tasks = []
    for K in (5, 8):
        for s in SIGMAS:
            for seed in toy_seeds:
                tasks.append(("toy", K, s, seed))
    for l in FROZEN_LANGS[:n_langs]:
        for seed in wcs_seeds:
            for c in ("R", "M", "N"):
                tasks.append(("wcs", l, c, seed))
    return tasks


def task_name(t):
    if t[0] == "toy":
        return f"toy_K{t[1]}_s{int(t[2] * 100):03d}_seed{t[3]}"
    return f"wcs_L{t[1]:03d}_{t[2]}_seed{t[3]}"


class RowSampler:
    """Empirical distribution N(mean, covariance) of the first N_TOK rows of the matrix; draw new rows with the given generator."""

    def __init__(self, W, cov_scale=1.0):
        X = W[:N_TOK].double()
        self.mu = X.mean(0)
        Xc = X - self.mu
        cov = cov_scale * (Xc.T @ Xc / X.shape[0])
        jitter = 0.0
        while True:
            try:
                self.Lc = torch.linalg.cholesky(cov + jitter * torch.eye(cov.shape[0], device=cov.device,
                                                                         dtype=cov.dtype))
                break
            except RuntimeError:
                jitter = max(jitter * 10, 1e-10)
        self.jitter = jitter

    def sample(self, n, gen):
        z = torch.randn(n, self.mu.shape[0], generator=gen, dtype=torch.float64)
        return (self.mu.cpu() + z @ self.Lc.cpu().T).float()


def set_vocab(model, base_in, base_out, new_in, new_out):
    dev = base_in.device
    V = base_in.shape[0] + new_in.shape[0]
    emb = model.gpt_neox.embed_in
    emb.weight = nn.Parameter(torch.cat([base_in, new_in.to(dev)]).contiguous())
    emb.num_embeddings = V
    head = model.lm_head
    head.weight = nn.Parameter(torch.cat([base_out, new_out.to(dev)]).contiguous())
    head.out_features = V
    model.config.vocab_size = V


class Reader:
    def __init__(self, model):
        self.cap = {}
        model.gpt_neox.layers[-1].register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        self.cap["x"] = out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def readout(model, reader, obj_tok, term_tok):
    """Feed <|endoftext|> object is; return pre-LN state, post-LN state, and log p over graded terms (normalized over the full vocabulary)."""
    model.eval()
    n = len(obj_tok)
    ids = torch.stack([torch.full((n,), BOS_ID), torch.as_tensor(obj_tok), torch.full((n,), IS_ID)], 1)
    ids = ids.to(model.lm_head.weight.device)
    out = model(input_ids=ids)
    pre = reader.cap["x"][:, 2].float()
    post = model.gpt_neox.final_layer_norm(reader.cap["x"])[:, 2].float()
    logp = torch.log_softmax(out.logits[:, 2].float(), -1)[:, torch.as_tensor(term_tok, device=ids.device)]
    return pre.cpu().numpy(), post.cpu().numpy(), logp.cpu().numpy().astype(np.float64)


def lr_at(step, lr, steps, warmup=100):
    if step < warmup:
        return lr * (step + 1) / warmup
    return lr * 0.5 * (1 + math.cos(math.pi * (step - warmup) / (steps - warmup)))


def finetune(model, toks, lr, steps, batch, gen):
    """toks [N,5] long (GPU). Next-token prediction, mean cross-entropy over the four positions in a sentence; AdamW fused, warmup + cosine, clipping 1.0, bf16 autocast."""
    model.train()
    dev = toks.device
    cuda = dev.type == "cuda"
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, fused=cuda)
    idx = torch.randint(0, toks.shape[0], (steps, batch), generator=gen).to(dev)
    losses = []
    for step in range(steps):
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step, lr, steps)
        b = toks[idx[step]]
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            logits = model(input_ids=b[:, :4]).logits
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), b[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 250 == 0 or step == steps - 1:
            losses.append((step, float(loss)))
    del opt
    return losses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--toy_seeds", default="10-19")
    ap.add_argument("--wcs_seeds", default="10-12")
    ap.add_argument("--langs", type=int, default=92)
    ap.add_argument("--only", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cov_scale", type=float, default=1.0,
                    help="scaling of the new-row covariance; main analysis 1.0 (N(mean, covariance) as in the written description), sensitivity 1e-5 (Hewitt blog post code)")
    args = ap.parse_args()
    from transformers import GPTNeoXForCausalLM
    rng_ = lambda s: list(range(int(s.split("-")[0]), int(s.split("-")[1]) + 1))
    tasks = task_list(rng_(args.toy_seeds), rng_(args.wcs_seeds), args.langs)
    if args.only:
        tasks = [t for t in tasks if task_name(t).startswith(args.only)]
    mine = tasks[args.shard::args.nshards][args.worker::args.nworkers]
    os.makedirs(args.out, exist_ok=True)
    dev = args.device
    logf = open(os.path.join(args.out, f"log_shard{args.shard}_w{args.worker}.txt"), "a")

    def log(s):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {s}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    log(f"start {vars(args)} n_tasks={len(mine)} torch={torch.__version__}")
    model = GPTNeoXForCausalLM.from_pretrained(SNAP, dtype=torch.float32).to(dev)
    reader = Reader(model)
    base = {k: v.detach().clone() for k, v in model.state_dict().items()}
    IN_K, OUT_K = "gpt_neox.embed_in.weight", "lm_head.weight"
    assert IN_K in base and OUT_K in base
    samp_in, samp_out = RowSampler(base[IN_K], args.cov_scale), RowSampler(base[OUT_K], args.cov_scale)
    log(f"pretrained loaded; cholesky jitter in={samp_in.jitter} out={samp_out.jitter}")
    config = model.config.__class__.from_dict(model.config.to_dict())
    langs = load_langs(sorted({t[1] for t in mine if t[0] == "wcs"})) if any(t[0] == "wcs" for t in mine) else {}

    for t in mine:
        fn = os.path.join(args.out, task_name(t) + ".npz")
        if os.path.exists(fn):
            continue
        t0 = time.time()
        if t[0] == "toy":
            _, K, s, seed = t
            o, w = toy_corpus(K, s, seed)
            n_obj, n_term = 100, K
            key = (1, seed, K)
            bkey = (2, seed, K, int(s * 100))
            do_base = (s == 0.0)  # floor depends only on (seed, K); computed once in the sigma=0 task
        else:
            _, l, c, seed = t
            L = langs[l]
            o, w = L.corpus(c, seed=seed)
            n_obj, n_term = L.n_obj, L.n_term
            key = (3, seed, l)
            bkey = (4, seed, l, CORP[c])
            do_base = (c == "R")  # R/M/N of the same (seed, language) share new rows; floor computed once in the R task
        n_new = n_obj + n_term
        obj_tok = np.arange(n_obj) + 50304
        term_tok = np.arange(n_term) + 50304 + n_obj
        toks = torch.stack([torch.full((len(o),), BOS_ID), torch.as_tensor(obj_tok[o]), torch.full((len(o),), IS_ID),
                            torch.as_tensor(term_tok[w]), torch.full((len(o),), DOT_ID)], 1).to(dev)
        # new rows: drawn per (seed, K) or (seed, language); input and output each use their own random stream
        new_in = samp_in.sample(n_new, torch.Generator().manual_seed(sd(*key, 0)))
        new_out = samp_out.sample(n_new, torch.Generator().manual_seed(sd(*key, 1)))
        with torch.no_grad():
            for k, p in model.named_parameters():
                if k not in (IN_K, OUT_K):
                    p.copy_(base[k])
        set_vocab(model, base[IN_K], base[OUT_K], new_in, new_out)
        res = {}
        if do_base:
            # V2: pretrained, new rows added, not fine-tuned
            res["v2_pre"], res["v2_post"], _ = readout(model, reader, obj_tok, term_tok)
            # V1: same architecture with random initialization (HF default N(0, 0.02)), new rows drawn from that matrix's row distribution, not trained
            torch.manual_seed(sd(*key, 5))
            rnd = GPTNeoXForCausalLM(config).to(dev)
            rr = Reader(rnd)
            si = RowSampler(rnd.gpt_neox.embed_in.weight.detach(), args.cov_scale)
            so = RowSampler(rnd.lm_head.weight.detach(), args.cov_scale)
            set_vocab(rnd, rnd.gpt_neox.embed_in.weight.detach(), rnd.lm_head.weight.detach(),
                      si.sample(n_new, torch.Generator().manual_seed(sd(*key, 6))),
                      so.sample(n_new, torch.Generator().manual_seed(sd(*key, 7))))
            res["v1_pre"], res["v1_post"], _ = readout(rnd, reader=rr, obj_tok=obj_tok, term_tok=term_tok)
            del rnd, rr
            torch.cuda.empty_cache()
        losses = finetune(model, toks, args.lr, args.steps, args.batch, torch.Generator().manual_seed(sd(*bkey)))
        pre, post, logp = readout(model, reader, obj_tok, term_tok)
        cnt = np.zeros((n_obj, n_term))
        np.add.at(cnt, (o, w), 1)
        ce = -(cnt * logp).sum() / cnt.sum()
        excess = ce - cond_entropy(o, w, n_obj, n_term)
        np.savez_compressed(fn, pre=pre, post=post, logp=logp.astype(np.float32), excess=excess,
                            losses=np.array(losses), seconds=time.time() - t0, **res)
        log(f"{task_name(t)} excess={excess:.4f} final_loss={losses[-1][1]:.4f} {time.time() - t0:.0f}s")
    log("done")


if __name__ == "__main__":
    main()
