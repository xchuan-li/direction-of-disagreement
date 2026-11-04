#!/usr/bin/env python3
"""E27 = confirmation of E25 (B18d13). Copy of E25/natural.py; the only changes: seeds 10-19 and the object names are
read from the frozen names.json (and checked against the generator).

E25 (exploration, B18d12, approved 2026-10-18 08:08:09): the B18 effect in more natural-looking text.

Same learner and readout as E20 (Pythia-160M, full fine-tuning, lr 1e-4, 1,500 steps; residual stream at the
last layer before the final LayerNorm). Only the language changes:
  terms   the model's own words " tiny small medium large huge" (K = 5), congruent ("real") or scrambled
          ("scram": segment k -> SCRAMBLE[k], as E15)
  objects 100 English-like nonce nouns (names.json), not new token rows
  frames  10 natural sentence frames, one drawn uniformly per sentence; the adjective follows the name
The (speaker, object, term) sequence is E06's corpus for the same seed (rng 10000*seed + 7); frames use a
separate rng. Loss: next-token cross-entropy over all tokens of each sentence.
Main readout: probe "The {N} is", last token. Descriptive: probe averaged over the 10 frame prefixes, post-LN
state, output distribution over the 5 words, excess loss at the probe, and a natural comparative never seen in
training ("Which is bigger, the {a} or the {b}? The" -> log p(" a") vs log p(" b")).
Floors: the pretrained model before fine-tuning; the same architecture at random initialization.
"""
import argparse, itertools, json, math, os, sys, time
import numpy as np
import torch, torch.nn.functional as F
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vague as V            # unchanged copy of E01/vague.py (corpus, evaluate)
from transformers import AutoTokenizer, GPTNeoXConfig, GPTNeoXForCausalLM

REV = "50f5173d932e8e61f858120bcb800b97af589f46"
SNAP = os.environ.get("PYTHIA_DIR", os.path.join(os.environ.get("HF_HOME", ""), "hub",
                      "models--EleutherAI--pythia-160m", "snapshots", REV))
WORDS = ["tiny", "small", "medium", "large", "huge"]
SCRAMBLE = [1, 4, 2, 0, 3]          # as E15: term index -> word index
FRAMES = ["The {N} is {A}.", "I think the {N} is {A}.", "Honestly, the {N} is {A}.", "The {N} looks {A} to me.",
          "To me, the {N} looks {A}.", "The {N} seemed {A}.", "Someone said the {N} was {A}.",
          "Yesterday I saw the {N}; it was {A}.", "If you ask me, the {N} is {A}.", "My friend called the {N} {A}."]
PROBE = "The {N} is"
CMP = "Which is bigger, the {a} or the {b}? The"
K, N_SENT, WARM, BS, BOS = 5, 20000, 100, 256, 0
GRID = dict(words=["real", "scram"], sigma=[0.0, 0.1, 0.35, 0.75], seed=list(range(10, 20)))
N_CMP_PAIRS = 2000
STOP = {"zork", "herp", "tred", "beeb"}   # proper nouns / slang that passed the word list (seen in the smoke test)

# ---------- names ----------

def make_names(tok, n=100, seed=25025):
    """CVC(C) nonce nouns of 4-6 letters: not in /usr/share/dict/words (copied as words.txt) nor in STOP, 1-3 tokens
    with a leading space, first tokens all distinct. Deterministic given the tokenizer."""
    on = ["b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "bl", "br", "dr", "fl", "fr", "gl",
          "gr", "kl", "kr", "pl", "pr", "sk", "sl", "sn", "sp", "st", "tr", "zw", "j", "h", "w", "y", "ch", "sh", "th"]
    vo = ["a", "e", "i", "o", "u", "oo", "ee", "ai", "ou", "oa"]
    co = ["b", "d", "g", "k", "m", "n", "p", "t", "x", "z", "sh", "rk", "rb", "lk", "mp", "nt", "sk", "ft", "nd", "rp"]
    dic = {w.strip().lower() for w in open(os.path.join(HERE, "words.txt"), encoding="utf-8")}
    cand = ["".join(x) for x in itertools.product(on, vo, co)]
    np.random.default_rng(seed).shuffle(cand)
    names, first = [], set()
    for w in cand:
        if w in dic or w in STOP or not (4 <= len(w) <= 6):     # >= 4 letters: no abbreviations such as "med"
            continue
        ids = tok(" " + w, add_special_tokens=False)["input_ids"]
        if not (1 <= len(ids) <= 3) or ids[0] in first:
            continue
        names.append(w); first.add(ids[0])
        if len(names) == n:
            return names
    raise RuntimeError(f"only {len(names)} names")

# ---------- model ----------

def build(kind, seed, device, tiny=False):
    torch.manual_seed(seed)
    if tiny:
        cfg = GPTNeoXConfig(vocab_size=50304, hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                            intermediate_size=256, rotary_pct=0.25, use_parallel_residual=True, tie_word_embeddings=False)
        m = GPTNeoXForCausalLM(cfg)
    elif kind == "pre":
        m = GPTNeoXForCausalLM.from_pretrained(SNAP, dtype=torch.float32)
    else:
        m = GPTNeoXForCausalLM(GPTNeoXConfig.from_pretrained(SNAP))
    m.config.use_cache = False
    return m.to(device)

def pad(seqs, value):
    L = max(len(s) for s in seqs)
    out = torch.full((len(seqs), L), value, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.tensor(s)
    return out

def readout(m, seqs, device):
    """Right-padded prompts; returns the last-layer pre-LN state, the post-LN state and log-probabilities at
    each prompt's last real token (causal attention: padding after it has no effect)."""
    m.eval()
    ids = pad(seqs, BOS).to(device)
    last = torch.tensor([len(s) - 1 for s in seqs], device=device)
    cap = []
    h = m.gpt_neox.layers[-1].register_forward_hook(lambda mod, i, o: cap.append(o[0] if isinstance(o, tuple) else o))
    with torch.no_grad():
        post = m.gpt_neox(input_ids=ids).last_hidden_state
        r = torch.arange(len(seqs), device=device)
        pre, post = cap[-1][r, last].float(), post[r, last].float()
        logp = F.log_softmax(m.get_output_embeddings()(post), -1)
    h.remove(); m.train()
    return pre.double().cpu().numpy(), post.double().cpu().numpy(), logp.double().cpu().numpy()

def cont_logprob(m, prompts, conts, device, bs=256):
    """Sum of log p(continuation tokens | prompt) for each (prompt, continuation) pair."""
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(prompts), bs):
            P, C = prompts[i:i + bs], conts[i:i + bs]
            seqs = [p + c for p, c in zip(P, C)]
            ids = pad(seqs, BOS).to(device)
            lp = F.log_softmax(m(input_ids=ids).logits.float(), -1)
            for j, (p, c) in enumerate(zip(P, C)):
                pos = torch.arange(len(p) - 1, len(p) - 1 + len(c), device=device)
                out.append(float(lp[j, pos, torch.tensor(c, device=device)].sum()))
    m.train()
    return np.array(out)

def comparative(m, tok, names, pairs, device):
    """Natural comparative never seen in training; pairs (a, b) with both orders of mention."""
    prompts, conts, meta = [], [], []
    for a, b in pairs:
        for x, y in ((a, b), (b, a)):
            p = [BOS] + tok(CMP.format(a=names[x], b=names[y]), add_special_tokens=False)["input_ids"]
            for z in (x, y):
                prompts.append(p); conts.append(tok(" " + names[z], add_special_tokens=False)["input_ids"]); meta.append((x, y, z))
    lp = cont_logprob(m, prompts, conts, device)
    wins, tot, correct, n = np.zeros(V.N_OBJ), np.zeros(V.N_OBJ), 0, 0
    for k in range(0, len(meta), 2):
        x, y, _ = meta[k]
        pick = x if lp[k] > lp[k + 1] else y
        big = x if V.X[x] > V.X[y] else y
        correct += pick == big; n += 1
        wins[pick] += 1; tot[x] += 1; tot[y] += 1
    rate = wins / np.maximum(tot, 1)
    return dict(acc=float(correct / n), rho=float(spearmanr(rate, V.X).statistic), n=n)

def excess_loss(logp, objs, terms, term_ids):
    cnt = np.zeros((logp.shape[0], len(term_ids))); np.add.at(cnt, (objs, terms), 1)
    w = cnt / cnt.sum()
    ce = -(w * logp[:, term_ids]).sum()
    p = cnt / np.maximum(cnt.sum(1, keepdims=True), 1)
    return float(ce + (w * np.log(np.where(p > 0, p, 1))).sum())

def train(m, data, steps, lr, seed, device):
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0, fused=(device == "cuda"))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / WARM) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    gen = torch.Generator().manual_seed(seed)
    cuda = device == "cuda"
    m.train()
    for step in range(steps):
        b = data[torch.randint(0, len(data), (BS,), generator=gen)].to(device)
        x, y = b[:, :-1], b[:, 1:].clone()
        y[y < 0] = -100
        x = x.clamp(min=0)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            logits = m(input_ids=x).logits
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sched.step()
    return float(loss.item())

# ---------- one run ----------

def run(c, steps, lr, device, tok, names, tiny=False):
    t0 = time.time()
    sigma, seed, words = c["sigma"], c["seed"], c["words"]
    rng = np.random.default_rng(10_000 * seed + 7)                    # E06 corpus: speakers, objects, terms
    _, o, term = V.corpus(K, sigma, "inter", N_SENT, rng)
    order = list(range(K)) if words == "real" else SCRAMBLE
    wstr = [WORDS[order[k]] for k in range(K)]                        # term index -> English word
    term_ids = [tok(" " + w, add_special_tokens=False)["input_ids"] for w in wstr]
    assert all(len(t) == 1 for t in term_ids), term_ids
    term_ids = [t[0] for t in term_ids]
    frng = np.random.default_rng(250_000 + seed)
    fr = frng.integers(len(FRAMES), size=N_SENT)
    texts = [FRAMES[f].format(N=names[oi], A=wstr[ti]) for f, oi, ti in zip(fr, o, term)]
    enc = tok(texts, add_special_tokens=False)["input_ids"]
    data = pad([[BOS] + e for e in enc], -1)                          # -1 = padding, ignored in the loss
    probe = [[BOS] + tok(PROBE.format(N=n), add_special_tokens=False)["input_ids"] for n in names]
    prefixes = [[[BOS] + tok(f.split("{A}")[0].rstrip().format(N=n), add_special_tokens=False)["input_ids"] for n in names] for f in FRAMES]
    prng = np.random.default_rng(260_000 + seed)
    cat = np.minimum((V.X * K).astype(int), K - 1)
    allp = [(a, b) for a in range(V.N_OBJ) for b in range(a + 1, V.N_OBJ) if cat[a] != cat[b]]
    pairs = [allp[i] for i in prng.choice(len(allp), size=N_CMP_PAIRS // 2, replace=False)]

    m = build("pre", seed, device, tiny)
    pre0, _, logp0 = readout(m, probe, device)
    cmp0 = comparative(m, tok, names, pairs, device)
    loss = train(m, data, steps, lr, seed, device)
    pre1, post1, logp1 = readout(m, probe, device)
    avg1 = np.mean([readout(m, pf, device)[0] for pf in prefixes], 0)
    cmp1 = comparative(m, tok, names, pairs, device)
    xs = excess_loss(logp1, o, term, term_ids)
    del m
    mr = build("rand", seed, device, tiny)
    rand0, _, _ = readout(mr, probe, device)
    del mr
    if device == "cuda":
        torch.cuda.empty_cache()
    pt = np.exp(logp1[:, term_ids]); mass = pt.sum(1)
    cnt = np.zeros((V.N_OBJ, K)); np.add.at(cnt, (o, term), 1)
    reps = dict(lm=pre1, lmavg=avg1, lmpost=post1, lmout=pt / mass[:, None], pre0=pre0, rand0=rand0,
                ideal=cnt / cnt.sum(1, keepdims=True))
    erng = np.random.default_rng(99 + seed)
    out = dict(c, steps=steps, lr=lr, loss=loss, excess=xs, term_mass=float(mass.mean()),
               cmp_pre=cmp0, cmp_ft=cmp1, frames_used=np.bincount(fr, minlength=len(FRAMES)).tolist())
    for nm, R in reps.items():
        for k, v in V.evaluate(R, K, erng).items():
            out[f"{nm}_{k}"] = v
    out["secs"] = round(time.time() - t0, 1)
    return out

def kat(tok, names):
    """Known answers for the new pieces: right-padded readout equals unpadded; names obey their rules."""
    dic = {w.strip().lower() for w in open(os.path.join(HERE, "words.txt"), encoding="utf-8")}
    assert len(set(names)) == 100 and not any(n in dic for n in names)
    firsts = [tok(" " + n, add_special_tokens=False)["input_ids"][0] for n in names]
    assert len(set(firsts)) == 100
    m = build("pre", 0, "cpu", tiny=not os.path.isdir(SNAP))
    s1 = [BOS] + tok(PROBE.format(N=names[0]), add_special_tokens=False)["input_ids"]
    s2 = [BOS] + tok("Yesterday I saw the " + names[1] + "; it was", add_special_tokens=False)["input_ids"]
    a = readout(m, [s1, s2], "cpu")[0]
    b = np.concatenate([readout(m, [s1], "cpu")[0], readout(m, [s2], "cpu")[0]])
    assert np.allclose(a, b, atol=1e-4), np.abs(a - b).max()
    return "passed"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--nslots", type=int, default=1)
    ap.add_argument("--out", default="results")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--kat", action="store_true")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(SNAP)
    names = json.load(open(os.path.join(HERE, "names.json")))
    assert names == make_names(tok), "frozen names differ from the generator"
    os.makedirs(a.out, exist_ok=True)
    json.dump(names, open(os.path.join(a.out, "names.json"), "w"))
    if a.kat:
        print("kat", kat(tok, names), flush=True); return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(int(os.environ.get("NTHREADS", "2")))
    U = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())][a.slot::a.nslots]
    path = os.path.join(a.out, f"slot{a.slot:02d}.jsonl")
    for c in U:
        r = run(c, a.steps, a.lr, dev, tok, names, tiny=a.tiny)
        with open(path, "a") as fh:
            fh.write(json.dumps(r) + "\n")
        print(c, "lm", round(r["lm_rsa_between"], 3), r["lm_p"], "cmp", r["cmp_ft"], f"{r['secs']}s", flush=True)

if __name__ == "__main__":
    main()
