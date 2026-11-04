"""E22 · E28: independent re-check of E27 (confirmation with a pretrained LM on natural sentence frames).

Written only from the written descriptions in B18d12 sections 2-4, B18d13 and paper sections 4.1 and 6; stimuli come only from the frozen code/E27/names.json.
Each fine-tuning run saves one npz (skipped if it exists).
Usage: python e28_natural.py --out DIR --shard i --nshards n [--worker w --nworkers W]
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

SNAP = os.environ.get("E22_PYTHIA", os.path.expanduser(
    "~/b18/E22/hf_cache/models--EleutherAI--pythia-160m/snapshots/50f5173d932e8e61f858120bcb800b97af589f46"))
NAMES_PATH = os.environ.get("E28_NAMES", os.path.join(os.path.dirname(os.path.abspath(__file__)), "e28_names.json"))
BOS_ID = 0
K = 5
N_OBJ, N_SPK, N_SENT = 100, 50, 20000
WORDS = ["tiny", "small", "medium", "large", "huge"]
ASSIGN = {"consistent": [0, 1, 2, 3, 4],
          "scrambled": [WORDS.index(w) for w in ["small", "huge", "medium", "tiny", "large"]]}
SIGMAS = (0.0, 0.1, 0.35, 0.75)
FRAMES = ["The {N} is {A}.", "I think the {N} is {A}.", "Honestly, the {N} is {A}.", "The {N} looks {A} to me.",
          "To me, the {N} looks {A}.", "The {N} seemed {A}.", "Someone said the {N} was {A}.",
          "Yesterday I saw the {N}; it was {A}.", "If you ask me, the {N} is {A}.", "My friend called the {N} {A}."]
PROBE = "The {N} is"
CMP_PROMPT = "Which is bigger, the {a} or the {b}? The"
N_PAIRS = 2000


def sd(*xs):
    return int(np.random.SeedSequence([22, 28, *xs]).generate_state(1)[0] & 0x7FFFFFFF)


def corpus(sigma, seed):
    """As in E06/E20: default_rng(10000*seed+7) draws boundaries, objects, speakers in order; the same rng then draws sentence frames.
    Returns (object, segment 0..4, frame index)."""
    rng = np.random.default_rng(10000 * seed + 7)
    w = 1.0 / K
    z = rng.standard_normal((N_SPK, K - 1))
    obj = rng.integers(0, N_OBJ, N_SENT)
    spk = rng.integers(0, N_SPK, N_SENT)
    frame = rng.integers(0, len(FRAMES), N_SENT)
    bounds = np.sort(np.arange(1, K) * w + sigma * w * z, axis=1)
    x = (np.arange(N_OBJ) + 0.5) / N_OBJ
    seg_of = np.stack([np.searchsorted(bounds[s], x, side="right") for s in range(N_SPK)])
    return obj, seg_of[spk, obj], frame


def prefix_suffix(frame):
    pre, post = frame.split("{A}")
    return pre.rstrip(" "), post


class Tok:
    """Pre-tokenize (frame, object, word): <|endoftext|> at sentence start + sentence; record the position of the adjective token."""

    def __init__(self, tokenizer, names):
        self.tk = tokenizer
        self.names = names
        self.word_ids = []
        for w in WORDS:
            ids = tokenizer.encode(" " + w)
            assert len(ids) == 1, (w, ids)
            self.word_ids.append(ids[0])
        self.sent = {}   # (f, n, a) -> ids
        self.apos = {}   # (f, n) -> index of the adjective in ids
        self.prefix = {}  # (f, n) -> ids before the adjective
        for f, fr in enumerate(FRAMES):
            pre, post = prefix_suffix(fr)
            for n, name in enumerate(names):
                p_ids = [BOS_ID] + tokenizer.encode(pre.replace("{N}", name))
                self.prefix[(f, n)] = p_ids
                self.apos[(f, n)] = len(p_ids)
                for a, w in enumerate(WORDS):
                    full = [BOS_ID] + tokenizer.encode(fr.replace("{N}", name).replace("{A}", w))
                    assert full[:len(p_ids)] == p_ids and full[len(p_ids)] == self.word_ids[a], (fr, name, w)
                    self.sent[(f, n, a)] = full
        self.probe = [[BOS_ID] + tokenizer.encode(PROBE.replace("{N}", nm)) for nm in names]
        for n, ids in enumerate(self.probe):
            assert ids == self.prefix[(0, n)]
        self.name_ids = [tokenizer.encode(" " + nm) for nm in names]

    def corpus_tensor(self, obj, word, frame):
        """Return ids [N, Lmax], targets [N, Lmax] (-100 at padding)."""
        seqs = [self.sent[(int(f), int(n), int(a))] for n, a, f in zip(obj, word, frame)]
        L = max(len(s) for s in seqs)
        ids = torch.zeros(len(seqs), L, dtype=torch.long)
        tgt = torch.full((len(seqs), L), -100, dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
            tgt[i, :len(s) - 1] = torch.tensor(s[1:])
        return ids, tgt


class Reader:
    def __init__(self, model):
        self.cap = {}
        model.gpt_neox.layers[-1].register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        self.cap["x"] = out[0] if isinstance(out, tuple) else out


def _pad(seqs):
    L = max(len(s) for s in seqs)
    ids = torch.zeros(len(seqs), L, dtype=torch.long)
    last = torch.tensor([len(s) - 1 for s in seqs])
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
    return ids, last


@torch.no_grad()
def last_states(model, reader, seqs, bs=250):
    """At the last token of each sequence: pre-LN residual, post-LN, log p over the 5 words (normalized over the full vocabulary). Right padding + causal attention, so padding does not affect earlier positions."""
    model.eval()
    dev = model.lm_head.weight.device
    pre, post, logits = [], [], []
    for i in range(0, len(seqs), bs):
        ids, last = _pad(seqs[i:i + bs])
        ids, last = ids.to(dev), last.to(dev)
        out = model(input_ids=ids)
        r = torch.arange(len(last), device=dev)
        x = reader.cap["x"][r, last]
        pre.append(x.float().cpu())
        post.append(model.gpt_neox.final_layer_norm(x).float().cpu())
        logits.append(torch.log_softmax(out.logits[r, last].float(), -1).cpu())
    return torch.cat(pre).numpy(), torch.cat(post).numpy(), torch.cat(logits)


def evaluate(model, reader, tok, counts=None):
    """Readout (main probe), mean over the 10 frame prefixes, output distribution over the 5 words; if counts[f,n,a] is given, also the cross-entropy at the adjective position."""
    pre, post, lp = last_states(model, reader, tok.probe)
    wid = torch.tensor(tok.word_ids)
    res = dict(pre=pre, post=post, logp_words=lp[:, wid].numpy().astype(np.float64))
    fs_pre = []
    allp = [tok.prefix[(f, n)] for f in range(len(FRAMES)) for n in range(N_OBJ)]
    p_pre, p_post, p_lp = last_states(model, reader, allp)
    res["frames_pre"] = p_pre.reshape(len(FRAMES), N_OBJ, -1).mean(0)
    if counts is not None:
        lw = p_lp[:, wid].numpy().astype(np.float64).reshape(len(FRAMES), N_OBJ, K)  # [f,n,a]
        res["ce_adj"] = float(-(counts * lw).sum() / counts.sum())
    return res


@torch.no_grad()
def comparatives(model, tok, seed):
    """Natural comparatives (never seen in training): Which is bigger, the {a} or the {b}? The -> compare the total log p of the two names."""
    model.eval()
    dev = model.lm_head.weight.device
    rng = np.random.default_rng(sd(9, seed))
    seg = np.floor((np.arange(N_OBJ) + 0.5) / N_OBJ * K).astype(int)
    pairs = []
    while len(pairs) < N_PAIRS:
        a, b = rng.integers(0, N_OBJ, 2)
        if seg[a] != seg[b]:
            pairs.append((int(a), int(b)))
    seqs, spans = [], []
    for a, b in pairs:
        p = [BOS_ID] + tok.tk.encode(CMP_PROMPT.format(a=tok.names[a], b=tok.names[b]))
        for c in (a, b):
            seqs.append(p + tok.name_ids[c])
            spans.append((len(p), len(tok.name_ids[c])))
    scores = []
    bs = 100  # with 4 processes per GPU, full-vocabulary logits at batch 500 run out of GPU memory (16 runs failed for this in 4610051)
    for i in range(0, len(seqs), bs):
        ids, _ = _pad(seqs[i:i + bs])
        ids = ids.to(dev)
        logits = model(input_ids=ids).logits
        for j, (st, ln) in enumerate(spans[i:i + bs]):
            t = ids[j, st:st + ln]
            lp = torch.log_softmax(logits[j, st - 1:st - 1 + ln].float(), -1)
            scores.append(float(lp.gather(1, t[:, None]).sum()))
        del logits
    scores = np.array(scores).reshape(-1, 2)
    x = (np.arange(N_OBJ) + 0.5) / N_OBJ
    bigger = np.array([0 if x[a] > x[b] else 1 for a, b in pairs])
    chose = (scores[:, 1] > scores[:, 0]).astype(int)
    wins, games = np.zeros(N_OBJ), np.zeros(N_OBJ)
    for (a, b), c in zip(pairs, chose):
        games[a] += 1
        games[b] += 1
        wins[[a, b][c]] += 1
    from scipy.stats import spearmanr
    rate = wins / np.maximum(games, 1)
    return dict(cmp_acc=float(np.mean(chose == bigger)), cmp_winrate_spearman=float(spearmanr(rate, x).correlation))


def lr_at(step, lr, steps, warmup=100):
    if step < warmup:
        return lr * (step + 1) / warmup
    return lr * 0.5 * (1 + math.cos(math.pi * (step - warmup) / (steps - warmup)))


def finetune(model, ids, tgt, lr, steps, batch, gen, amp=True):
    model.train()
    dev = model.lm_head.weight.device
    cuda = dev.type == "cuda"
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, fused=cuda)
    idx = torch.randint(0, ids.shape[0], (steps, batch), generator=gen)
    ids, tgt = ids.to(dev), tgt.to(dev)
    losses = []
    for step in range(steps):
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step, lr, steps)
        b = idx[step].to(dev)
        bi, bt = ids[b], tgt[b]
        L = int((bt != -100).sum(1).max()) + 1  # cut the tail where the whole batch is padding
        bi, bt = bi[:, :L], bt[:, :L]
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(input_ids=bi).logits
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), bt.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 250 == 0 or step == steps - 1:
            losses.append((step, float(loss)))
    del opt
    return losses


def task_list():
    return [(a, s, seed) for a in ASSIGN for s in SIGMAS for seed in range(10, 20)]


def task_name(t):
    return f"{t[0]}_s{int(t[1] * 100):03d}_seed{t[2]}"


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
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no_amp", action="store_true", help="CPU smoke test only")
    ap.add_argument("--only", default="")
    ap.add_argument("--tasklist", default="", help="run only the task names listed in the file (for reruns)")
    args = ap.parse_args()
    from transformers import AutoTokenizer, GPTNeoXForCausalLM
    names = json.load(open(NAMES_PATH))
    assert len(names) == N_OBJ
    tk = AutoTokenizer.from_pretrained(SNAP)
    tok = Tok(tk, names)
    tasks = [t for t in task_list() if task_name(t).startswith(args.only)]
    if args.tasklist:
        keep = set(open(args.tasklist).read().split())
        tasks = [t for t in tasks if task_name(t) in keep]
    mine = tasks[args.shard::args.nshards][args.worker::args.nworkers]
    os.makedirs(args.out, exist_ok=True)
    logf = open(os.path.join(args.out, f"log_shard{args.shard}_w{args.worker}.txt"), "a")

    def log(s):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {s}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    log(f"start {vars(args)} n_tasks={len(mine)}")
    dev = torch.device(args.device)
    model = GPTNeoXForCausalLM.from_pretrained(SNAP, dtype=torch.float32).to(dev)
    reader = Reader(model)
    base = {k: v.detach().clone() for k, v in model.named_parameters()}
    config = model.config.__class__.from_dict(model.config.to_dict())
    for t in mine:
        fn = os.path.join(args.out, task_name(t) + ".npz")
        if os.path.exists(fn):
            continue
        t0 = time.time()
        a_name, s, seed = t
        obj, seg, frame = corpus(s, seed)
        word = np.array(ASSIGN[a_name])[seg]
        counts = np.zeros((len(FRAMES), N_OBJ, K))
        np.add.at(counts, (frame, obj, word), 1)
        c_nw = counts.sum(0)
        p_nw = c_nw / c_nw.sum(1, keepdims=True)
        h_cond = float(-(np.where(c_nw > 0, c_nw * np.log(np.where(c_nw > 0, p_nw, 1)), 0)).sum() / c_nw.sum())
        ids, tgt = tok.corpus_tensor(obj, word, frame)
        with torch.no_grad():
            for k, p in model.named_parameters():
                p.copy_(base[k])
        res = {}
        if a_name == "consistent" and s == 0.0:
            # floor depends only on the seed: V2 (pretrained, not fine-tuned, independent of seed) and V1 (random initialization, one per seed)
            v2 = evaluate(model, reader, tok)
            res.update({f"v2_{k}": v for k, v in v2.items()})
            torch.manual_seed(sd(5, seed))
            rnd = GPTNeoXForCausalLM(config).to(dev)
            rr = Reader(rnd)
            v1 = evaluate(rnd, rr, tok)
            res.update({f"v1_{k}": v for k, v in v1.items()})
            del rnd, rr
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        losses = finetune(model, ids, tgt, args.lr, args.steps, args.batch,
                          torch.Generator().manual_seed(sd(2, list(ASSIGN).index(a_name), int(s * 100), seed)),
                          amp=not args.no_amp)
        ev = evaluate(model, reader, tok, counts=counts)
        cm = comparatives(model, tok, seed)
        excess = ev.pop("ce_adj") - h_cond
        np.savez_compressed(fn, excess=excess, h_cond=h_cond, losses=np.array(losses), seconds=time.time() - t0,
                            **ev, **cm, **res)
        log(f"{task_name(t)} excess={excess:.4f} cmp_acc={cm['cmp_acc']:.3f} loss={losses[-1][1]:.4f} "
            f"{time.time() - t0:.0f}s")
    log("done")


if __name__ == "__main__":
    main()
