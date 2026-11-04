"""B18 E05b (exploration): do the adjective order and the comparative order live in one shared
representation of the object, or in two separate ones?

Models: E02 language (code/E02/vague_c.py), K=5, global pairing, trained exactly as in E02 (same seeds,
so the same models as E02's local runs). Site: the object's residual stream at position 1 (after the
embedding = layer 0, primary; after block 1 = layer 1, secondary). Because of the causal mask this vector
is the same whether "is" or "more" follows: it is the one representation both constructions share.

Interchange along a unit direction u: r_base <- r_base + ((r_src - r_base) . u) u, then run the rest.
Outputs: adjective use = expected term index after "<obj> is"; comparative use = expected position of the
object named after "<obj> more". Transfer = (out_after - out_base) / (out_src - out_base), 1 = the base now
behaves like the source on that output, 0 = no effect.
Directions: u_adj and u_cmp found by DAS (gradient search for the 1-D subspace that best makes the base copy
the source on that output), the probe direction (ridge from r to true x), random directions, and the full
vector swap (upper bound). Key test: does u_adj also move comparatives, and u_cmp also move adjectives?
"""
import argparse, json, os, sys, time
import numpy as np
import torch, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # E06: vague_c.py copied verbatim from code/E02/
sys.dont_write_bytecode = True
import vague_c as v

PAD, BOS, IS, DOT, MORE, OBJ0 = 0, 1, 2, 3, 4, 5
N, X = v.N_OBJ, v.X

def train(c, steps):
    """Identical to vague_c.run's training, returns the trained model."""
    rng = np.random.default_rng(10_000 * c["seed"] + 7)
    s, o, word, pairs = v.corpus(c["K"], c["sigma"], c["rho"], c["pairing"], v.N_SENT, rng)
    W0 = OBJ0 + N; V = W0 + c["K"]
    adj = np.zeros((len(o), v.T), dtype=np.int64)
    adj[:, :5] = np.stack([np.full_like(o, BOS), OBJ0 + o, np.full_like(o, IS), W0 + word, np.full_like(o, DOT)], 1)
    rows = [adj]
    if len(pairs):
        cm = np.zeros((len(pairs), v.T), dtype=np.int64)
        cm[:, :5] = np.stack([np.full(len(pairs), BOS), OBJ0 + pairs[:, 0], np.full(len(pairs), MORE),
                              OBJ0 + pairs[:, 1], np.full(len(pairs), DOT)], 1)
        rows.append(cm)
    data = torch.tensor(np.concatenate(rows)); n = len(data)
    torch.manual_seed(c["seed"])
    model = v.GPT(V)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    gen = torch.Generator(device="cpu").manual_seed(c["seed"])
    for _ in range(steps):
        b = data[torch.randint(0, n, (256,), generator=gen)]
        loss = F.cross_entropy(model(b[:, :-1]).reshape(-1, V), b[:, 1:].reshape(-1), ignore_index=PAD)
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, W0, c["K"]

def run_from(model, toks, layer, new=None):
    """Forward pass; optionally replace the residual at (layer, position 1) with `new`. Returns
    (logits at position 2, residual at (layer, position 1))."""
    n = toks.shape[1]
    h = model.tok(toks) + model.pos(torch.arange(n))
    if layer == 0:
        r = h[:, 1]
        if new is not None:
            h = torch.cat([h[:, :1], new[:, None], h[:, 2:]], 1)
    for i, b in enumerate(model.blocks):
        h = b(h, model.mask[:n, :n])
        if layer == i + 1:
            r = h[:, 1]
            if new is not None:
                h = torch.cat([h[:, :1], new[:, None], h[:, 2:]], 1)
    return model.out(model.ln(h))[:, 2], r

class Readouts:
    def __init__(s, model, W0, K):
        s.m, s.W0, s.K = model, W0, K
        s.tadj = torch.tensor([[BOS, OBJ0 + i, IS] for i in range(N)])
        s.tcmp = torch.tensor([[BOS, OBJ0 + i, MORE] for i in range(N)])
        s.xs = torch.tensor(X, dtype=torch.float32)
        s.kidx = torch.arange(K, dtype=torch.float32)
    def adj(s, logits): return F.softmax(logits[:, s.W0:s.W0 + s.K], -1)
    def cmp(s, logits): return F.softmax(logits[:, OBJ0:OBJ0 + N], -1)
    def base(s, layer):
        la, r = run_from(s.m, s.tadj, layer)
        lc, _ = run_from(s.m, s.tcmp, layer)
        pa, pc = s.adj(la), s.cmp(lc)
        return r, pa, pc, (pa * s.kidx).sum(1), (pc * s.xs).sum(1)
    def swapped(s, layer, bi, si, R, u=None):
        rb, rs = R[bi], R[si]
        new = rs if u is None else rb + ((rs - rb) @ u)[:, None] * u[None, :]
        la, _ = run_from(s.m, s.tadj[bi], layer, new)
        lc, _ = run_from(s.m, s.tcmp[bi], layer, new)
        return s.adj(la), s.cmp(lc)

def das(ro, layer, R, PA, PC, target, train_idx, steps=300, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(R.shape[1], generator=g).requires_grad_(True)
    opt = torch.optim.Adam([w], lr=0.05)
    ti = torch.tensor(train_idx)
    for _ in range(steps):
        bi = ti[torch.randint(0, len(ti), (256,), generator=g)]
        si = ti[torch.randint(0, len(ti), (256,), generator=g)]
        u = w / w.norm()
        pa, pc = ro.swapped(layer, bi, si, R, u)
        if target == "adj":
            loss = F.kl_div(pa.clamp_min(1e-9).log(), PA[si], reduction="batchmean")
        else:
            loss = F.kl_div(pc.clamp_min(1e-9).log(), PC[si], reduction="batchmean")
        opt.zero_grad(); loss.backward(); opt.step()
    return (w / w.norm()).detach()

def transfer(ro, layer, R, EA, EC, u, pairs):
    bi, si = pairs
    with torch.no_grad():
        pa, pc = ro.swapped(layer, bi, si, R, u)
    ea, ec = (pa * ro.kidx).sum(1), (pc * ro.xs).sum(1)
    out = {}
    for nm, after, E, thr in (("adj", ea, EA, 0.5), ("cmp", ec, EC, 0.1)):
        d = E[si] - E[bi]
        m = d.abs() > thr
        out[nm] = float(((after[m] - E[bi][m]) / d[m]).clamp(-1, 2).mean()) if m.any() else float("nan")
        out[nm + "_n"] = int(m.sum())
    return out

def analyse(model, W0, K, seed):
    ro = Readouts(model, W0, K)
    rng = np.random.default_rng(1234 + seed)
    perm = rng.permutation(N); test = np.sort(perm[:30]); trn = np.sort(perm[30:])
    res = {}
    for layer in (0, 1):
        with torch.no_grad():
            R, PA, PC, EA, EC = ro.base(layer)
        # test pairs: both objects held out from the direction search
        bi = torch.tensor(rng.choice(test, 2000)); si = torch.tensor(rng.choice(test, 2000))
        keep = bi != si; pairs = (bi[keep], si[keep])
        u_adj = das(ro, layer, R, PA, PC, "adj", trn, seed=seed)
        u_cmp = das(ro, layer, R, PA, PC, "cmp", trn, seed=seed + 100)
        Rn = R.numpy(); A = np.c_[Rn[trn] - Rn[trn].mean(0)]
        wp = np.linalg.solve(A.T @ A + 1e-2 * np.eye(A.shape[1]), A.T @ (X[trn] - X[trn].mean()))
        u_probe = torch.tensor(wp / np.linalg.norm(wp), dtype=torch.float32)
        L = {}
        for nm, u in (("u_adj", u_adj), ("u_cmp", u_cmp), ("u_probe", u_probe), ("full", None)):
            L[nm] = transfer(ro, layer, R, EA, EC, u, pairs)
        g = torch.Generator().manual_seed(seed)
        rnd = [transfer(ro, layer, R, EA, EC, (lambda z: z / z.norm())(torch.randn(R.shape[1], generator=g)), pairs) for _ in range(20)]
        L["random"] = {k: float(np.nanmean([r[k] for r in rnd])) for k in ("adj", "cmp")}
        L["cos_adj_cmp"] = float(abs(u_adj @ u_cmp)); L["cos_adj_probe"] = float(abs(u_adj @ u_probe))
        L["cos_cmp_probe"] = float(abs(u_cmp @ u_probe))
        # behavioural readouts, to check these are the same models as E02's local runs
        L["beh_adj_rsa"] = v.evaluate(PA.numpy(), K, np.random.default_rng(99 + seed))["rsa_between"]
        L["beh_cmp_rsa"] = v.evaluate(EC.numpy()[:, None], K, np.random.default_rng(99 + seed))["rsa_between"]
        res[f"layer{layer}"] = L
    return res

# B18 E06 K2 (confirmation, B18d3 §5): copy of code/E05/e05b.py; only GRID and the vague_c import path changed.
GRID = [dict(K=5, sigma=s, rho=r, pairing="global", steps=3000, seed=sd) for s in (0.0, 0.5) for r in (0.05, 0.2) for sd in range(10, 20)]

def self_test():
    """Known-answer test for the interchange machinery on a toy where the answer is fixed: with u spanning
    the full difference (full swap) transfer must be 1; with u orthogonal to it, 0."""
    c = dict(K=5, sigma=0.35, rho=0.2, pairing="global", seed=0)
    model, W0, K = train(c, 300)
    ro = Readouts(model, W0, K)
    with torch.no_grad():
        R, PA, PC, EA, EC = ro.base(0)
    bi, si = torch.tensor([3, 10, 50, 80]), torch.tensor([90, 70, 5, 20])
    full = transfer(ro, 0, R, EA, EC, None, (bi, si))
    d = (R[si] - R[bi])[0]; u_par = d / d.norm()
    par = transfer(ro, 0, R, EA, EC, u_par, (bi[:1], si[:1]))
    z = torch.randn(R.shape[1]); z = z - (z @ u_par) * u_par; z = z / z.norm()
    orth = transfer(ro, 0, R, EA, EC, z, (bi[:1], si[:1]))
    print("full swap:", full, "| direction = this pair's difference:", par, "| orthogonal to it:", orth)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, default=0); ap.add_argument("--ntasks", type=int, default=1)
    ap.add_argument("--out", default="results"); ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--only", type=int, default=-1, help="run a single grid index")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("NTHREADS", "1")))
    if a.selftest:
        self_test(); raise SystemExit
    os.makedirs(a.out, exist_ok=True)
    idx = [a.only] if a.only >= 0 else list(range(a.task, len(GRID), a.ntasks))
    for i in idx:
        c = GRID[i]; t0 = time.time()
        model, W0, K = train(c, c["steps"])
        torch.save(model.state_dict(), os.path.join(a.out, f"model_{i:02d}.pt"))
        r = dict(c, idx=i, **analyse(model, W0, K, c["seed"]), secs=round(time.time() - t0, 1))
        with open(os.path.join(a.out, f"task{a.task:02d}.jsonl"), "a") as fh:
            fh.write(json.dumps(r) + "\n")
        L0 = r["layer0"]
        print(f"[{i}] sig={c['sigma']} rho={c['rho']} steps={c['steps']} s={c['seed']} | L0 u_adj adj={L0['u_adj']['adj']:.2f} cmp={L0['u_adj']['cmp']:.2f} | "
              f"u_cmp adj={L0['u_cmp']['adj']:.2f} cmp={L0['u_cmp']['cmp']:.2f} | full adj={L0['full']['adj']:.2f} cmp={L0['full']['cmp']:.2f} | "
              f"rand adj={L0['random']['adj']:.2f} cmp={L0['random']['cmp']:.2f} | cos={L0['cos_adj_cmp']:.2f} | beh adj={L0['beh_adj_rsa']:.2f} cmp={L0['beh_cmp_rsa']:.2f} ({r['secs']}s)", flush=True)
