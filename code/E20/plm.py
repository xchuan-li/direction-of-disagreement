#!/usr/bin/env python3
"""E20 = E15 confirmation (B18d9 §3, frozen 2026-10-17 07:39:35). Copy of E15/plm.py; the only change:
WCS new-token rows and the random-init floor are seeded per (seed, language) via wcs_init_seed(), so the
languages' floors are independent draws. Toy runs are seeded by seed alone, as in E15.

E15 (exploration): does the B18 effect survive in a pretrained LM?

Learner: EleutherAI/pythia-160m (GPT-NeoX, 12 layers, d=768), full fine-tuning on next-token
prediction. Objects (toy) / chips (WCS) and graded terms are NEW token rows with no prior meaning
(sampled from N(mean, cov) of the pretrained rows); " is" and "." are the model's own tokens;
sentence = <|endoftext|> <object> is <term> .   Variant "real"/"scram": terms are the existing
English words " tiny small medium large huge" in congruent / scrambled order (K=5 only).

Readout as E01: residual stream after the last layer (before the final LayerNorm) at the " is"
position; between-category RSA + block permutation p from the unchanged copies of E01/vague.py
(toy) and E11/wcs_common.py (WCS). Floors: same architecture at random init (untrained), and the
pretrained model with its new rows before fine-tuning.
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vague as V            # unchanged copy of E01/vague.py
import wcs_common as W       # unchanged copy of E11/wcs_common.py
from transformers import AutoTokenizer, GPTNeoXConfig, GPTNeoXForCausalLM

REV = "50f5173d932e8e61f858120bcb800b97af589f46"
SNAP = os.environ.get("PYTHIA_DIR", os.path.join(os.environ.get("HF_HOME", ""), "hub",
                      "models--EleutherAI--pythia-160m", "snapshots", REV))
SIZE_WORDS = [" tiny", " small", " medium", " large", " huge"]
SCRAMBLE = [1, 4, 2, 0, 3]   # term index -> word index: Spearman 0, no adjacent terms get adjacent words
N_SENT, WARM, BS = 20000, 100, 256
WCS_LANGS = [1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 21, 22, 24]   # first 20 of E11/frozen.json
LM_SEED_BASE, IDEAL_SEED_BASE, PERM_SEED_BASE, N_DRAWS = 300000, 2000, 5000, 20       # as E11

def wcs_init_seed(seed, lid):
    """E20: new-row sampling and random init depend on (seed, language)."""
    return 1_000_000 + 1000 * lid + seed

# ---------- model ----------

def build(kind, n_new, seed, device, snap=SNAP, tiny=False):
    """kind 'pre': pretrained weights; 'rand': same architecture, random init. Adds n_new rows to the
    input and output embeddings, sampled from N(mean, cov) of the existing rows (seeded)."""
    torch.manual_seed(seed)
    if tiny:                                    # smoke tests without the download
        cfg = GPTNeoXConfig(vocab_size=50304, hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                            intermediate_size=256, rotary_pct=0.25, use_parallel_residual=True, tie_word_embeddings=False)
        m = GPTNeoXForCausalLM(cfg)
    elif kind == "pre":
        m = GPTNeoXForCausalLM.from_pretrained(snap, dtype=torch.float32)
    else:
        m = GPTNeoXForCausalLM(GPTNeoXConfig.from_pretrained(snap))
    V0 = m.get_input_embeddings().weight.shape[0]
    m.resize_token_embeddings(V0 + n_new, mean_resizing=False)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for emb in (m.get_input_embeddings().weight, m.get_output_embeddings().weight):
            old = emb[:V0].double()
            mu, cov = old.mean(0), torch.cov(old.T)
            Lc = torch.linalg.cholesky(cov + 1e-8 * torch.eye(cov.shape[0], dtype=cov.dtype))
            z = torch.randn(n_new, old.shape[1], generator=g, dtype=torch.float64)
            emb[V0:] = (mu + z @ Lc.T).float()
    m.config.use_cache = False
    return m.to(device), V0

def readout(m, prompts):
    """Residual stream at the last prompt position: embeddings + after each layer (pre final LN),
    the post-LN state, and the full-vocabulary log-probabilities there."""
    m.eval()
    caps = []
    hook = lambda mod, inp, out: caps.append((out[0] if isinstance(out, tuple) else out)[:, -1].float())
    hs = [l.register_forward_hook(hook) for l in m.gpt_neox.layers]
    with torch.no_grad():
        emb = m.gpt_neox.embed_in(prompts)[:, -1].float()
        post = m.gpt_neox(input_ids=prompts).last_hidden_state[:, -1].float()
        logp = F.log_softmax(m.get_output_embeddings()(post), -1)
        relno = (m.gpt_neox.final_layer_norm(caps[-1]) - post).abs().max().item()
    for h in hs:
        h.remove()
    m.train()
    layers = torch.stack([emb] + caps).double().cpu().numpy()
    return layers, post.double().cpu().numpy(), logp.double().cpu().numpy(), relno

def excess_loss(logp, objs, terms, term_ids):
    """Corpus cross-entropy at the term position minus the empirical H(term | object), in nats."""
    n_obj = logp.shape[0]
    cnt = np.zeros((n_obj, len(term_ids)))
    np.add.at(cnt, (objs, terms), 1)
    w = cnt / cnt.sum()
    ce = -(w * logp[:, term_ids]).sum()
    p = cnt / np.maximum(cnt.sum(1, keepdims=True), 1)
    h = -(w * np.log(np.where(p > 0, p, 1))).sum()
    return float(ce - h)

def train(m, data, steps, lr, seed, device, probe=None, log_every=0):
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0, fused=(device == "cuda"))   # fused: speed only (pilot used foreach)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / WARM) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    gen = torch.Generator().manual_seed(seed)
    cuda = device == "cuda"
    log = []
    m.train()
    for step in range(steps):
        b = data[torch.randint(0, len(data), (BS,), generator=gen)].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            logits = m(input_ids=b[:, :-1]).logits
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), b[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sched.step()
        if probe and log_every and ((step + 1) % log_every == 0):
            log.append((step + 1, loss.item(), probe()))
    return loss.item(), log

def eucdist_c(R):
    return W.eucdist(R - R.mean(0))

def tok_ids(words, tiny=False):
    """Single-token ids of the given strings in Pythia's tokenizer (fixed fake ids for --tiny without the download)."""
    if tiny and not os.path.isdir(SNAP):
        return [[310 + i] for i in range(len(words))]
    tok = AutoTokenizer.from_pretrained(SNAP)
    return [tok(w, add_special_tokens=False)["input_ids"] for w in words]

# ---------- toy language (E01, inter-speaker, speaker not in the sentence, 20,000 sentences) ----------

def run_toy(c, steps, lr, device, tiny=False, log_every=0):
    t0 = time.time()
    K, sigma, seed, words = c["K"], c["sigma"], c["seed"], c.get("words", "new")
    rng = np.random.default_rng(10_000 * seed + 7)                    # identical corpus to E01
    s, o, word = V.corpus(K, sigma, "inter", N_SENT, rng)
    IS, DOT = tok_ids([" is", "."], tiny)
    assert len(IS) == 1 and len(DOT) == 1
    n_new = V.N_OBJ + (K if words == "new" else 0)
    m, V0 = build("pre", n_new, seed, device, tiny=tiny)
    OBJ0 = V0
    if words == "new":
        term_ids = [V0 + V.N_OBJ + k for k in range(K)]
    else:
        assert K == len(SIZE_WORDS)
        wid = tok_ids(SIZE_WORDS, tiny)
        assert all(len(x) == 1 for x in wid), wid
        order = list(range(K)) if words == "real" else SCRAMBLE
        term_ids = [wid[order[k]][0] for k in range(K)]
    data = torch.tensor(np.stack([np.zeros_like(o), OBJ0 + o, np.full_like(o, IS[0]),
                                  np.array(term_ids)[word], np.full_like(o, DOT[0])], 1), dtype=torch.long)
    prompts = torch.tensor([[0, OBJ0 + i, IS[0]] for i in range(V.N_OBJ)], device=device)
    L0, post0, logp0, _ = readout(m, prompts)                        # pretrained, not fine-tuned
    probe = lambda: excess_loss(readout(m, prompts)[2], o, word, term_ids)
    loss, log = train(m, data, steps, lr, seed, device, probe, log_every)
    L1, post1, logp1, relno = readout(m, prompts)
    xs = excess_loss(logp1, o, word, term_ids)
    del m
    mr, _ = build("rand", n_new, seed, device, tiny=tiny)           # same architecture, random init
    Lr, _, _, _ = readout(mr, prompts)
    del mr
    if device == "cuda":
        torch.cuda.empty_cache()
    pt = np.exp(logp1[:, term_ids]); mass = pt.sum(1)
    cnt = np.zeros((V.N_OBJ, K)); np.add.at(cnt, (o, word), 1)
    reps = dict(lm=L1[-1], lmpost=post1, lmout=pt / mass[:, None], pre0=L0[-1], rand0=Lr[-1],
                ideal=cnt / cnt.sum(1, keepdims=True))
    erng = np.random.default_rng(99 + seed)
    out = dict(c, unit="toy", steps=steps, lr=lr, loss=loss, excess=xs, term_mass=float(mass.mean()),
               ln_check=relno, log=log)
    for nm, R in reps.items():
        for k, v in V.evaluate(R, K, erng).items():
            out[f"{nm}_{k}"] = v
    cat = np.minimum((V.X * K).astype(int), K - 1)
    iu = np.triu_indices(V.N_OBJ, 1)
    mask = cat[iu[0]] != cat[iu[1]]
    for nm, LL in (("lm", L1), ("pre0", L0), ("rand0", Lr)):
        out[f"{nm}_layers"] = [V.between_rsa(V.eucdist(LL[l]), V.X, cat, iu, mask) for l in range(len(LL))]
    out["secs"] = round(time.time() - t0, 1)
    return out

# ---------- WCS (E11 corpora R, M, N; per language, seeds averaged as in E11) ----------

def run_wcs(lid, seeds, corpora, steps, lr, device, wcs, tiny=False, log_every=0):
    t0 = time.time()
    X, data_all, names = wcs
    L = W.Lang(data_all[lid], X)
    g = W.Geo(L.X, L.cat)
    Y = L.Y
    s, c, ty = L.types(Y)
    Ym = L.restore(Y, s, c)
    Yp = L.restore(Y, s[ty["merge"]], c[ty["merge"]])
    res = dict(unit="wcs", lang=lid, name=names.get(lid, ""), S=L.S, T=L.T, n=L.n, K=L.K, steps=steps, lr=lr,
               seeds=list(seeds))
    rng = np.random.default_rng(IDEAL_SEED_BASE + lid)                  # same call sequence as E11
    res["ideal_R"], res["ideal_R_p"] = g.pval(eucdist_c(L.rep(Y)), rng)
    res["ideal_Rp"], res["ideal_Rp_p"] = g.pval(eucdist_c(L.rep(Yp)), rng)
    res["ideal_M"] = g.rsa(eucdist_c(L.rep(Ym)))
    res["ideal_N"] = float(np.mean([g.rsa(eucdist_c(L.rep(L.misdirect(Y, rng)))) for _ in range(N_DRAWS)]))
    (IS,), (DOT,) = tok_ids([" is", "."], tiny)
    keys = list(corpora) + ["pre0", "rand0"]
    Dsum = {k: np.zeros((L.n, L.n)) for k in keys + ["Rpost"]}
    per = {k: [] for k in keys + ["Rpost"]}
    layers = {k: [] for k in list(corpora) + ["pre0"]}
    info = {k: [] for k in corpora}
    for seed in seeds:
        nrng = np.random.default_rng(LM_SEED_BASE + 100 * lid + seed)    # first draw = E11's N for this seed
        corp = dict(R=Y, M=Ym, N=L.misdirect(Y, nrng))
        for k in corpora:
            m, V0 = build("pre", L.n + L.T, wcs_init_seed(seed, lid), device, tiny=tiny)
            OBJ0, TERM0 = V0, V0 + L.n
            ss, cc = np.nonzero(corp[k] >= 0)
            tt = corp[k][ss, cc]
            data = torch.tensor(np.stack([np.zeros_like(cc), OBJ0 + cc, np.full_like(cc, IS),
                                          TERM0 + tt, np.full_like(cc, DOT)], 1), dtype=torch.long)
            prompts = torch.tensor([[0, OBJ0 + i, IS] for i in range(L.n)], device=device)
            term_ids = [TERM0 + t for t in range(L.T)]
            if k == "R":                                                    # pretrained, not fine-tuned
                L0, _, _, _ = readout(m, prompts)
                D = eucdist_c(L0[-1]); Dsum["pre0"] += D; per["pre0"].append(g.rsa(D))
                layers["pre0"].append([g.rsa(eucdist_c(L0[l])) for l in range(len(L0))])
            probe = lambda: excess_loss(readout(m, prompts)[2], cc, tt, term_ids)
            loss, log = train(m, data, steps, lr, seed, device, probe, log_every)
            L1, post1, logp1, relno = readout(m, prompts)
            D = eucdist_c(L1[-1]); Dsum[k] += D; per[k].append(g.rsa(D))
            if k == "R":
                Dp = eucdist_c(post1); Dsum["Rpost"] += Dp; per["Rpost"].append(g.rsa(Dp))
            layers[k].append([g.rsa(eucdist_c(L1[l])) for l in range(len(L1))])
            info[k].append(dict(seed=seed, loss=loss, excess=excess_loss(logp1, cc, tt, term_ids),
                                term_mass=float(np.exp(logp1[:, term_ids]).sum(1).mean()), ln_check=relno, log=log))
            del m
        mr, _ = build("rand", L.n + L.T, wcs_init_seed(seed, lid), device, tiny=tiny)
        Lr, _, _, _ = readout(mr, torch.tensor([[0, V0 + i, IS] for i in range(L.n)], device=device))
        D = eucdist_c(Lr[-1]); Dsum["rand0"] += D; per["rand0"].append(g.rsa(D))
        del mr
        if device == "cuda":
            torch.cuda.empty_cache()
    prng = np.random.default_rng(PERM_SEED_BASE + lid)
    for k in Dsum:
        res[f"lm_{k}"], res[f"lm_{k}_p"] = g.pval(Dsum[k] / len(seeds), prng)
    res["lm_seed_rsa"] = per
    res["lm_layers"] = {k: np.mean(v, 0).tolist() for k, v in layers.items()}
    res["train"] = info
    if "N" in corpora:
        res["lm_RminusN"] = float(np.mean(np.array(per["R"]) - np.array(per["N"])))
    res["secs"] = round(time.time() - t0, 1)
    return res

# ---------- driver ----------

def units(plan):
    """Expand a plan into work units: one toy run each, or one WCS language (all its seeds)."""
    out = []
    for c in plan.get("toy", []):
        out.append(dict(c, unit="toy"))
    for lid in plan.get("wcs_langs", []):
        out.append(dict(unit="wcs", lang=lid))
    return out

def key(u):
    return json.dumps({k: u[k] for k in sorted(u) if k in ("unit", "K", "sigma", "seed", "words", "lang", "lr")}, sort_keys=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--slot", type=int, default=0)
    ap.add_argument("--nslots", type=int, default=1)
    ap.add_argument("--out", default="results")
    ap.add_argument("--tiny", action="store_true", help="tiny random GPT-NeoX instead of Pythia (smoke test)")
    ap.add_argument("--steps", type=int, default=0, help="override plan steps (smoke test)")
    a = ap.parse_args()
    plan = json.load(open(a.plan))
    steps = a.steps or plan["steps"]
    torch.set_num_threads(int(os.environ.get("NTHREADS", "2")))
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    U = units(plan)
    lrs = plan["lr"] if isinstance(plan["lr"], list) else [plan["lr"]]
    U = [dict(u, lr=lr) for lr in lrs for u in U]
    mine = U[a.slot::a.nslots]
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"slot{a.slot:02d}.jsonl")
    done = {key(r) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
    wcs = (W.load_lab(), W.load_terms(), W.load_names()) if any(u["unit"] == "wcs" for u in mine) else None
    print(f"device={dev} slot={a.slot}/{a.nslots} units={len(mine)} done={len(done)} steps={steps} snap={SNAP}", flush=True)
    with open(path, "a") as fh:
        for u in mine:
            if key(u) in done:
                continue
            le = plan.get("log_every", 0)
            if u["unit"] == "toy":
                r = run_toy(u, steps, u["lr"], dev, tiny=a.tiny, log_every=le)
                print(f"toy K={u['K']} sig={u['sigma']} {u.get('words','new')} s={u['seed']} lr={u['lr']}: lm {r['lm_rsa_between']:.3f} "
                      f"p={r['lm_p']:.3f} | pre0 {r['pre0_rsa_between']:.3f} rand0 {r['rand0_rsa_between']:.3f} ideal {r['ideal_rsa_between']:.3f} "
                      f"| excess {r['excess']:.4f} mass {r['term_mass']:.3f} ({r['secs']}s)", flush=True)
            else:
                r = run_wcs(u["lang"], plan["wcs_seeds"], plan["wcs_corpora"], steps, u["lr"], dev, wcs, tiny=a.tiny, log_every=le)
                print(f"wcs {u['lang']} lr={u['lr']}: lm R {r['lm_R']:.3f} N {r.get('lm_N', float('nan')):.3f} M {r.get('lm_M', float('nan')):.3f} "
                      f"pre0 {r['lm_pre0']:.3f} rand0 {r['lm_rand0']:.3f} | ideal R {r['ideal_R']:.3f} N {r['ideal_N']:.3f} ({r['secs']}s)", flush=True)
            fh.write(json.dumps(r) + "\n"); fh.flush()
