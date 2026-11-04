"""E07 known-answer tests and floor controls (run before K1/K2). Results go to out/tests.json."""
import json
import os

import numpy as np
import torch

from e07lib import *

torch.set_num_threads(4)
OUT = os.path.join(os.path.dirname(__file__), "out")
os.makedirs(OUT, exist_ok=True)
res = {}
x = positions()


def check(name, ok, **info):
    res[name] = dict(pass_=bool(ok), **info)
    print(("PASS " if ok else "FAIL ") + name, info)


# T1 between-category RSA
for K in (5, 8):
    r, p = seg_rsa(x[:, None], x, K)
    check(f"T1a true positions K={K}", abs(r - 1) < 1e-9 and p <= (1 / 120 if K == 5 else 2 / 1001), rsa=r, p=p)
    oh = np.eye(K)[segments(x, K)]
    r, p = seg_rsa(oh, x, K)
    check(f"T1b one-hot with boundaries identical for all speakers K={K}", r == 0.0, rsa=r, p=p)
    rng = np.random.default_rng(K)
    rs, ps = zip(*[seg_rsa(rng.standard_normal((N_OBJ, 16)), x, K, n_perm=200, perm_seed=i) for i in range(200)])
    check(f"T1c random noise K={K}", abs(np.mean(rs)) < 0.02 and 0.0 < np.mean(np.array(ps) < .05) < 0.12,
          mean_rsa=float(np.mean(rs)), frac_p_lt_05=float(np.mean(np.array(ps) < .05)))

# T2 language generation
for K in (5, 8):
    W0 = words_for(speaker_boundaries(10, K, 0.0), x)
    check(f"T2a σ=0 every speaker's words equal the nominal categories K={K}", (W0 == segments(x, K)[None]).all())
    for sig in (0.35, 0.75):
        seqs, obj, w, W = corpus_adj(10, K, sig, n_sent=400000)
        emp = text_ideal(obj, w, K)
        pop = np.stack([(W == k).mean(0) for k in range(K)], 1)
        n_i = np.bincount(obj, minlength=N_OBJ)[:, None]
        z = (emp - pop) / np.sqrt(np.maximum(pop * (1 - pop), 1e-12) / n_i)
        z = z[(pop > 0) & (pop < 1)]
        check(f"T2b corpus frequencies ≈ population-mean word meaning K={K} σ={sig}", np.abs(z).max() < 5.5 and abs(np.mean(z ** 2) - 1) < 0.15,
              max_abs_z=float(np.abs(z).max()), mean_z2=float(np.mean(z ** 2)))
for rho in (0.05, 0.2):
    seqs, is_cmp = corpus_cmp(10, 5, 0.5, rho)
    c = seqs[is_cmp]
    check(f"T2c comparatives all true, fraction = ρ ρ={rho}", (c[:, 1] > c[:, 3]).all() and (c[:, 2] == MORE).all()
          and abs(is_cmp.mean() - rho) < 1e-9, frac=float(is_cmp.mean()))
seqs, obj, w, W = corpus_adj(10, 5, 0.0)
r, p = seg_rsa(text_ideal(obj, w, 5), x, 5)
check("T2d σ=0 text ideal RSA = 0", r == 0.0, rsa=r)

# T3 model: overriding with its own layer-0 vectors leaves the output unchanged
torch.manual_seed(0)
m = LM(vocab_size(5))
H0 = layer0_obj(m, 5)
f = make_dist_fn(m, 5, "adj")
idx = torch.tensor([[BOS, int(obj_tok(i, 5)), IS] for i in range(N_OBJ)])
with torch.no_grad():
    direct = torch.log_softmax(m(idx)[0][:, 2, 4:9], -1)
check("T3 override consistent", torch.allclose(direct, f(H0), atol=1e-5), max_diff=float((direct - f(H0)).abs().max()))

# T4 interchange intervention (on a briefly trained E02 model; seed 99 is not among the confirmation seeds)
seqs, _ = corpus_cmp(99, 5, 0.5, 0.2)
torch.manual_seed(99)
m = LM(vocab_size(5))
train(m, seqs, 99, steps=1500)
H0 = layer0_obj(m, 5)
for kind, thr in (("adj", 0.5), ("cmp", 0.05)):
    g = make_scalar_fn(make_dist_fn(m, 5, kind), kind, 5, x)
    tw, n = transfer(g, H0, list(range(30, 60)), None, thr)
    check(f"T4a whole-vector swap transfer = 1 {kind}", abs(tw - 1) < 1e-5, transfer=tw, n_pairs=n)
    diffs, orths = [], []
    for a, b in [(5, 80), (20, 95), (40, 70), (90, 10)]:
        d = H0[b] - H0[a]
        u = d / d.norm()
        diffs.append(transfer(g, H0, [a, b], u, 0.0)[0])
        o = torch.randn(64, generator=torch.Generator().manual_seed(a))
        o = o - (o @ u) * u
        orths.append(transfer(g, H0, [a, b], o / o.norm(), 0.0)[0])
    check(f"T4b transfer along the pair-difference direction = 1 {kind}", np.allclose(diffs, 1, atol=1e-4), transfers=diffs)
    check(f"T4c transfer along an orthogonal direction = 0 {kind}", np.allclose(orths, 0, atol=1e-4), transfers=orths)

# T5 DAS recovers a planted direction: the toy readout depends only on the projection of H onto u*
gen = torch.Generator().manual_seed(7)
u_star = torch.randn(64, generator=gen)
u_star /= u_star.norm()
Ht = torch.randn(N_OBJ, 64, generator=gen)
centers = torch.linspace(-2, 2, 5)


def toy_dist(H):
    s = H @ u_star
    return torch.log_softmax(-2.0 * (s[:, None] - centers[None]) ** 2, -1)


u_hat, loss = das(toy_dist, Ht, list(range(70)), seed=1)
gt = make_scalar_fn(toy_dist, "adj", 5, x)
t_hat = transfer(gt, Ht, list(range(70, 100)), u_hat, 0.5)[0]
rnd = [transfer(gt, Ht, list(range(70, 100)), (lambda r: r / r.norm())(torch.randn(64, generator=gen)), 0.5)[0]
       for _ in range(20)]
check("T5 DAS recovers the planted direction", abs(float(u_hat @ u_star)) > 0.99 and t_hat > 0.95 and abs(np.mean(rnd)) < 0.1,
      abs_cos=abs(float(u_hat @ u_star)), transfer=t_hat, random_transfer=float(np.mean(rnd)))

# Floor control: between-category RSA of untrained models (50 initializations)
for K in (5, 8):
    rs, ps = [], []
    for s in range(50):
        torch.manual_seed(1000 + s)
        R, _ = is_readout(LM(vocab_size(K)), K)
        r, p = seg_rsa(R, x, K, perm_seed=s)
        rs.append(r)
        ps.append(p)
    check(f"F1 untrained model RSA K={K}", abs(np.mean(rs)) < 0.05 and np.mean(np.array(ps) < .05) <= 0.12,
          mean_rsa=float(np.mean(rs)), sd_rsa=float(np.std(rs)), frac_p_lt_05=float(np.mean(np.array(ps) < .05)))

json.dump(res, open(os.path.join(OUT, "tests.json"), "w"), ensure_ascii=False, indent=1)
print("ALL PASS" if all(v["pass_"] for v in res.values()) else "SOME FAIL")
