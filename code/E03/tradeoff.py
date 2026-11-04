"""B18 E03 (exploration): communication cost vs. learnability of vague graded terms.

Communication: E01's world (100 objects on [0,1], K equal categories, 50 speakers, boundary SD sigma in
category widths; inter = each speaker keeps one set of boundaries, intra = boundaries redrawn per use).
A speaker names x with the number of its boundaries below x. The main listener knows only the
population-average meaning p(word | x) and decodes the posterior mean of x. Errors are exact
expectations over objects and speakers (no sampling); a Monte Carlo run checks them.
Learnability: E01 job 4584413, aggregated over seeds. See REPORT.md section 1 for the plan.
"""
import argparse, glob, json, os, sys
import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "E01"))
import vague  # E01 code: X, N_OBJ, N_SPK, corpus(), evaluate()  (imports torch)

X, N_OBJ, N_SPK = vague.X, vague.N_OBJ, vague.N_SPK
E01_RUNS = os.path.join(HERE, "..", "E01", "results", "4584413")
SIGMAS = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
KS, SEEDS, NS = [5, 8], range(5), [4000, 20000]
TAUS = [0.25, 0.5, 1.0]
LAMBDAS = [0.03, 0.1, 0.3, 1, 3, 10, 30]
EPS = 1e-9

# ---------- communication ----------

def speakers(K, sigma, seed):
    """The 50 speakers' boundaries exactly as E01 drew them (first draw of its rng for this seed)."""
    rng = np.random.default_rng(10_000 * seed + 7)
    bm = np.arange(1, K) / K
    return np.sort(bm[None, :] + rng.normal(0, sigma / K, (N_SPK, K - 1)), axis=1)

def crisp(b, K, x=X):
    """p(word | x) for one speaker with boundaries b."""
    return np.eye(K)[(x[:, None] >= b[None, :]).sum(1)]

def jitter(K, sigma, x=X):
    """p(word | x) when boundaries are redrawn every use: Poisson-binomial count of K-1 independent
    Gaussian boundaries below x."""
    bm = np.arange(1, K) / K
    if sigma == 0:
        return crisp(bm, K, x)
    p = norm.cdf((x[:, None] - bm[None, :]) / (sigma / K))
    P = np.zeros((len(x), K)); P[:, 0] = 1
    for j in range(K - 1):
        P[:, 1:] = P[:, 1:] * (1 - p[:, j:j + 1]) + P[:, :-1] * p[:, j:j + 1]
        P[:, 0] *= 1 - p[:, j]
    return P

def decode(P, x=X):
    """Posterior mean of x for each word under meaning P (uniform prior over objects)."""
    m = P.sum(0)
    return np.where(m > 0, (P * x[:, None]).sum(0) / np.maximum(m, 1e-300), 0.0)

def errors(P, K, x=X, Plist=None):
    """Exact expected errors when words are produced by P (n x K) and decoded under Plist (default P)."""
    xhat = decode(P if Plist is None else Plist, x)
    d = np.abs(x[:, None] - xhat[None, :])
    joint = P / len(x)
    out = dict(mse=float((joint * d ** 2).sum()))
    for t in TAUS:
        out[f"succ{t}"] = float((joint * (d <= t / K + EPS)).sum())
    return out

def comm_cell(K, sigma, vtype, seed=None):
    """Errors for the population listener and the speaker-aware listener."""
    if vtype == "intra":
        e = errors(jitter(K, sigma), K)
        return {**{f"pop_{k}": v for k, v in e.items()}, **{f"aware_{k}": v for k, v in e.items()}}
    B = speakers(K, sigma, seed)
    Ps = [crisp(b, K) for b in B]
    pop = errors(np.mean(Ps, 0), K)
    aw = [errors(P, K) for P in Ps]
    aware = {k: float(np.mean([a[k] for a in aw])) for k in aw[0]}
    return {**{f"pop_{k}": v for k, v in pop.items()}, **{f"aware_{k}": v for k, v in aware.items()}}

def comm_table():
    rows = []
    for K in KS:
        for s in SIGMAS:
            rows.append(dict(K=K, sigma=s, vtype="intra", seed=-1, **comm_cell(K, s, "intra")))
            for seed in SEEDS:
                rows.append(dict(K=K, sigma=s, vtype="inter", seed=seed, **comm_cell(K, s, "inter", seed)))
    base = {K: next(r["pop_mse"] for r in rows if r["K"] == K and r["sigma"] == 0 and r["vtype"] == "intra") for K in KS}
    for r in rows:
        r["pop_C"] = r["pop_mse"] / base[r["K"]] - 1
        r["aware_C"] = r["aware_mse"] / base[r["K"]] - 1
        r["pop_fail0.5"] = 1 - r["pop_succ0.5"]
    return rows, base

def comm_fine():
    """Expected communication curve (infinitely many speakers) on a finer sigma grid, incl. beyond 1."""
    grid = sorted(set(np.round(np.r_[0, 0.01, 0.02, np.arange(0.05, 2.001, 0.05)], 3)))
    out = []
    for K in KS:
        m0 = errors(jitter(K, 0), K)["mse"]
        for s in grid:
            e = errors(jitter(K, s), K)
            out.append(dict(K=K, sigma=float(s), C=e["mse"] / m0 - 1, **e))
    return out

# ---------- learnability (E01) ----------

def load_e01():
    R = [json.loads(l) for f in sorted(glob.glob(os.path.join(E01_RUNS, "task*.jsonl"))) for l in open(f)]
    assert len(R) == 640, len(R)
    return R

def learn_table(R):
    keys = ["lm_rsa_between", "ideal_rsa_between", "lmout_rsa_between", "ideal_spk_rsa_between"]
    out = {}
    for K in KS:
        for vt in ("inter", "intra"):
            for spk in (0, 1):
                for n in NS:
                    for s in SIGMAS:
                        rs = [r for r in R if (r["K"], r["vtype"], r["spk"], r["n_sent"], r["sigma"]) == (K, vt, spk, n, s)]
                        assert len(rs) == 5
                        d = {}
                        for k in keys:
                            v = np.array([r[k] for r in rs])
                            d[k] = (float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))))
                        out[(K, vt, spk, n, s)] = d
    return out

def infinite_ideal():
    """E01's between-category RSA applied to the population meaning itself (no corpus sampling)."""
    rng = np.random.default_rng(2026)
    out = {}
    for K in KS:
        for s in SIGMAS:
            out[(K, "intra", s)] = vague.evaluate(jitter(K, s), K, rng)["rsa_between"]
            out[(K, "inter", s)] = float(np.mean([vague.evaluate(np.mean([crisp(b, K) for b in speakers(K, s, sd)], 0), K, rng)["rsa_between"]
                                                  for sd in SEEDS]))
    return out

def rsa_only(R, K):
    """E01's between-category RSA without the permutation null (same metric, faster)."""
    cat = np.minimum((X * K).astype(int), K - 1)
    iu = np.triu_indices(N_OBJ, 1)
    return vague.between_rsa(vague.eucdist(R), X, cat, iu, cat[iu[0]] != cat[iu[1]])

def population(K, sigma, n, rng):
    """Population-average meaning of n speakers with fixed boundaries (one random population)."""
    B = np.sort(np.arange(1, K) / K + rng.normal(0, sigma / K, (n, K - 1)), axis=1)
    k = (X[None, :, None] >= B[:, None, :]).sum(2)
    return np.stack([(k == j).mean(0) for j in range(K)], 1)

def finite_population(base):
    """Is the inter/intra gap under an unseen speaker only due to having 50 speakers?"""
    rng = np.random.default_rng(31)
    out = []
    for K in KS:
        for s in (0.2, 0.5, 1.0):
            Pi = jitter(K, s)
            row = dict(K=K, sigma=s, C_intra=errors(Pi, K)["mse"] / base[K] - 1, L_intra=rsa_only(Pi, K))
            for n, reps in ((50, 200), (5000, 5)):
                Ps = [population(K, s, n, rng) for _ in range(reps)]
                c = [errors(P, K)["mse"] / base[K] - 1 for P in Ps]
                l = [rsa_only(P, K) for P in Ps]
                row[f"C_inter{n}"] = (float(np.mean(c)), float(np.std(c, ddof=1) / np.sqrt(reps)))
                row[f"L_inter{n}"] = (float(np.mean(l)), float(np.std(l, ddof=1) / np.sqrt(reps)))
            out.append(row)
    return out

def small_sigma(base):
    """Infinite-data ideal near sigma = 0: how fast does the order signal appear?"""
    out = []
    for K in KS:
        for s in (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1):
            P = jitter(K, s)
            out.append(dict(K=K, sigma=s, C=errors(P, K)["mse"] / base[K] - 1, L=rsa_only(P, K),
                            pmin=float(np.sort(P, 1)[:, -2].max())))
    return out

def pooled_front(groups):
    """groups: {label: points}. Front over all points of both vagueness types together."""
    allp = [dict(q, vtype=lab) for lab, pts in groups.items() for q in pts]
    for p in allp:
        cheaper = [q for q in allp if q["C"] < p["C"] - EPS]
        p["pfront_mean"] = not any(q["L"] >= p["L"] for q in cheaper)
        p["pfront_2se"] = not any(p["L"] - q["L"] < 2 * np.hypot(p["se"], q["se"]) for q in cheaper)
    return sorted(allp, key=lambda q: q["C"])

# ---------- trade-off ----------

def curve(comm, learn, K, vt, spk, n, lkey, ckey="pop_C"):
    pts = []
    for s in SIGMAS:
        cs = [r[ckey] for r in comm if r["K"] == K and r["sigma"] == s and r["vtype"] == vt]
        L, se = learn[(K, vt, spk, n, s)][lkey]
        pts.append(dict(sigma=s, C=float(np.mean(cs)), L=L, se=se))
    for j, p in enumerate(pts):
        cheaper = [q for q in pts if q["C"] < p["C"] - EPS]
        p["front_mean"] = not any(q["L"] >= p["L"] for q in cheaper)
        p["front_2se"] = not any(p["L"] - q["L"] < 2 * np.hypot(p["se"], q["se"]) for q in cheaper)
        p["lam0"] = (p["L"] - pts[0]["L"]) / p["C"] if p["C"] > EPS else float("nan")
    best = {lam: max(pts, key=lambda q: q["L"] - lam * q["C"])["sigma"] for lam in LAMBDAS}
    return pts, best

# ---------- checks ----------

def checks(comm, base):
    lines, ok = [], True
    def rec(name, cond, msg):
        nonlocal ok
        ok &= bool(cond)
        lines.append(f"[{'PASS' if cond else 'FAIL'}] {name}: {msg}")
    # 1. sigma = 0 equals within-category variance of the object grid
    for K in KS:
        cat = (X[:, None] >= (np.arange(1, K) / K)[None, :]).sum(1)
        within = sum(((X[cat == k] - X[cat == k].mean()) ** 2).sum() for k in range(K)) / N_OBJ
        closed = {5: 0.003325, 8: 0.0013}[K]
        r0 = next(r for r in comm if r["K"] == K and r["sigma"] == 0 and r["vtype"] == "intra")
        rec(f"sigma0 K={K}", abs(base[K] - within) < 1e-12 and abs(within - closed) < 1e-6 and abs(r0["pop_succ0.5"] - 1) < 1e-12,
            f"MSE={base[K]:.6f} within-var={within:.6f} closed={closed} succ0.5w={r0['pop_succ0.5']:.4f}")
    # 2. Monte Carlo agreement
    mc = np.random.default_rng(7)
    nmc = 200_000
    for K in KS:
        for s in (0.2, 1.0):
            for vt in ("inter", "intra"):
                B = speakers(K, s, 0)
                Pbar = np.mean([crisp(b, K) for b in B], 0) if vt == "inter" else jitter(K, s)
                xhat = decode(Pbar)
                o = mc.integers(N_OBJ, size=nmc)
                if vt == "inter":
                    b = B[mc.integers(N_SPK, size=nmc)]
                else:
                    b = np.sort(np.arange(1, K) / K + mc.normal(0, s / K, (nmc, K - 1)), axis=1)
                wd = (X[o][:, None] >= b).sum(1)
                se2 = (xhat[wd] - X[o]) ** 2
                ex = errors(Pbar, K)["mse"]
                z = (se2.mean() - ex) / (se2.std() / np.sqrt(nmc))
                rec(f"MC K={K} sigma={s} {vt}", abs(z) < 4, f"MC={se2.mean():.6f} exact={ex:.6f} z={z:+.2f}")
    # 3. analytic production vs E01's generator; reproduced speakers vs E01's corpus
    for K in KS:
        for s in (0.2, 1.0):
            o_s, o_o, o_w = vague.corpus(K, s, "intra", 400_000, np.random.default_rng(11))
            cnt = np.zeros((N_OBJ, K)); np.add.at(cnt, (o_o, o_w), 1)
            nx = cnt.sum(1, keepdims=True); emp = cnt / nx
            P = jitter(K, s)
            ex = nx * P; keep = ex >= 5
            chi2 = (((cnt - ex) ** 2 / np.maximum(ex, 1e-12))[keep]).sum(); df = keep.sum() - N_OBJ
            z = (chi2 - df) / np.sqrt(2 * df)
            rec(f"generator intra K={K} sigma={s}", abs(z) < 4,
                f"chi2={chi2:.0f} on ~{df} df (z={z:+.2f}); max |emp-P|={np.abs(emp - P).max():.4f}")
            for seed in (0, 3):
                s_, o_, w_ = vague.corpus(K, s, "inter", 4000, np.random.default_rng(10_000 * seed + 7))
                B = speakers(K, s, seed)
                same = np.array_equal(w_, (X[o_][:, None] >= B[s_]).sum(1))
                rec(f"speakers K={K} sigma={s} seed={seed}", same, "reproduced speakers give E01's words sentence by sentence")
    # 4. very large sigma: words nearly uninformative
    for K in KS:
        m = errors(jitter(K, 100.0), K)["mse"]
        var = X.var()
        rec(f"sigma=100 K={K}", (m - base[K]) / (var - base[K]) > 0.99, f"MSE={m:.5f} vs uninformative {var:.5f}")
    # 5. small-sigma order on a continuum grid
    xf = (np.arange(10_000) + 0.5) / 10_000
    ss = np.array([0.005, 0.01, 0.02, 0.04])
    for K in KS:
        m0 = errors(jitter(K, 0, xf), K, xf)
        dm = np.array([errors(jitter(K, s, xf), K, xf)["mse"] - m0["mse"] for s in ss])
        fl = np.array([1 - errors(jitter(K, s, xf), K, xf)["succ0.5"] for s in ss])
        sl_m = np.polyfit(np.log(ss), np.log(dm), 1)[0]
        sl_f = np.polyfit(np.log(ss), np.log(fl), 1)[0]
        coef_m = dm / ((K - 1) * ss ** 2 / K ** 3)
        coef_f = fl / (2 * norm.pdf(0) * (K - 1) * ss / K)
        rec(f"order K={K}", abs(sl_m - 2) < 0.15 and abs(sl_f - 1) < 0.15,
            f"slope dMSE={sl_m:.3f} (pred 2), dMSE/[(K-1)s^2w^3]={np.round(coef_m, 3).tolist()}; "
            f"slope fail0.5w={sl_f:.3f} (pred 1), fail/[0.8(K-1)s/K]={np.round(coef_f, 3).tolist()}")
        # speaker-aware listener with many speakers: cost from unequal cells, predicted half
        rng = np.random.default_rng(5)
        for s in (0.02, 0.05):
            b = np.sort(np.arange(1, K) / K + rng.normal(0, s / K, (200_000, K - 1)), axis=1)
            wdt = np.diff(np.c_[np.zeros(len(b)), b, np.ones(len(b))], axis=1)
            aware = (wdt ** 3).sum(1).mean() / 12 - 1 / (12 * K ** 2)
            pop = errors(jitter(K, s, xf), K, xf)["mse"] - m0["mse"]
            lines.append(f"[INFO] aware/pop cost K={K} sigma={s}: {aware / pop:.3f} (pred ~0.5)")
    return ok, lines

# ---------- output ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "results", "local-E03-3"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    comm, base = comm_table()
    ok, chk = checks(comm, base)
    fine = comm_fine()
    R = load_e01()
    learn = learn_table(R)
    inf = infinite_ideal()
    finpop = finite_population(base)
    small = small_sigma(base)

    with open(os.path.join(a.out, "comm.jsonl"), "w") as f:
        for r in comm: f.write(json.dumps(r) + "\n")
    with open(os.path.join(a.out, "comm_fine.jsonl"), "w") as f:
        for r in fine: f.write(json.dumps(r) + "\n")
    with open(os.path.join(a.out, "checks.txt"), "w") as f:
        f.write("\n".join(chk) + f"\nALL PASS: {ok}\n")

    L = []
    def p(s=""): L.append(s)
    p("# E03 summary (auto-generated)\n")
    p("## Verification\n"); p("```"); [p(c) for c in chk]; p(f"ALL PASS: {ok}"); p("```\n")

    # communication, population listener
    for K in KS:
        p(f"## Communication · main listener · K={K} (exact-language MSE={base[K]:.6f})\n")
        p("| σ | C jitter | C between speakers (mean of 5 groups, range) | RMSE/segment width | success rate τ=0.25w | τ=0.5w | τ=1w |")
        p("|---|---|---|---|---|---|---|")
        for s in SIGMAS:
            ri = next(r for r in comm if r["K"] == K and r["sigma"] == s and r["vtype"] == "intra")
            re = [r for r in comm if r["K"] == K and r["sigma"] == s and r["vtype"] == "inter"]
            ce = [r["pop_C"] for r in re]
            p(f"| {s} | {ri['pop_C']:.3f} | {np.mean(ce):.3f} ({min(ce):.3f}–{max(ce):.3f}) | {np.sqrt(ri['pop_mse']) * K:.3f} | "
              f"{ri['pop_succ0.25']:.3f} | {ri['pop_succ0.5']:.3f} | {ri['pop_succ1.0']:.3f} |")
        p()
    p("Success rate and RMSE use the jitter (analytic) values.\n")

    # communication, speaker-aware listener
    p("## Communication · supplementary listener (knows the speaker)\n")
    p("| σ | K=5 between speakers C | K=5 jitter C | K=8 between speakers C | K=8 jitter C |")
    p("|---|---|---|---|---|")
    for s in SIGMAS:
        cells = []
        for K in KS:
            ce = np.mean([r["aware_C"] for r in comm if r["K"] == K and r["sigma"] == s and r["vtype"] == "inter"])
            ci = next(r for r in comm if r["K"] == K and r["sigma"] == s and r["vtype"] == "intra")["aware_C"]
            cells += [f"{ce:.3f}", f"{ci:.3f}"]
        p(f"| {s} | " + " | ".join(cells) + " |")
    p()

    p("## Communication · fine grid (infinitely many speakers, jitter = population average)\n")
    p("| σ | K=5 C | K=5 success rate 0.5w | K=8 C | K=8 success rate 0.5w |"); p("|---|---|---|---|---|")
    for s in sorted({r["sigma"] for r in fine}):
        a5 = next(r for r in fine if r["K"] == 5 and r["sigma"] == s)
        a8 = next(r for r in fine if r["K"] == 8 and r["sigma"] == s)
        p(f"| {s} | {a5['C']:.3f} | {a5['succ0.5']:.3f} | {a8['C']:.3f} | {a8['succ0.5']:.3f} |")
    p()

    # learnability
    for K in KS:
        for n in NS:
            p(f"## Learnability · K={K} · {n} sentences (mean±SE, 5 seeds)\n")
            p("| σ | LM between, unmarked | LM jitter, unmarked | LM between, marked | LM jitter, marked | text ideal between | text ideal jitter | infinite data between | infinite data jitter |")
            p("|---|---|---|---|---|---|---|---|---|")
            for s in SIGMAS:
                g = lambda vt, spk, k: "{:.2f}±{:.2f}".format(*learn[(K, vt, spk, n, s)][k])
                p(f"| {s} | {g('inter', 0, 'lm_rsa_between')} | {g('intra', 0, 'lm_rsa_between')} | {g('inter', 1, 'lm_rsa_between')} | "
                  f"{g('intra', 1, 'lm_rsa_between')} | {g('inter', 0, 'ideal_rsa_between')} | {g('intra', 0, 'ideal_rsa_between')} | "
                  f"{inf[(K, 'inter', s)]:.2f} | {inf[(K, 'intra', s)]:.2f} |")
            p()

    # trade-off curves
    allcurves = {}
    for lkey, lname in (("lm_rsa_between", "LM internal state"), ("ideal_rsa_between", "text ideal")):
        for K in KS:
            for spk in (0, 1):
                for vt in ("inter", "intra"):
                    for n in NS:
                        pts, best = curve(comm, learn, K, vt, spk, n, lkey)
                        allcurves[(lkey, K, spk, vt, n)] = (pts, best)
    with open(os.path.join(a.out, "tradeoff.json"), "w") as f:
        json.dump([dict(lkey=k[0], K=k[1], spk=k[2], vtype=k[3], n_sent=k[4], points=v[0], best={str(l): s for l, s in v[1].items()})
                   for k, v in allcurves.items()], f, indent=1)

    for lkey, lname in (("lm_rsa_between", "LM internal state"), ("ideal_rsa_between", "text ideal")):
        p(f"## Trade-off · L = {lname} · main listener\n")
        p("Each cell: C / L / λ₀; ★ = on the frontier with 2 SE, · = tied by a cheaper σ.\n")
        for spk in ((0, 1) if lkey == "lm_rsa_between" else (0,)):
            heads = [(K, vt, n) for K in KS for vt in ("inter", "intra") for n in NS]
            p(f"### Speaker {'marked' if spk else 'not marked'} in the sentence\n" if lkey == "lm_rsa_between" else "### Text ideal does not depend on whether the speaker is marked (same corpus)\n")
            p("| σ | " + " | ".join(f"K{K} {'between' if vt == 'inter' else 'jitter'} {n // 1000}k" for K, vt, n in heads) + " |")
            p("|---|" + "---|" * len(heads))
            for i, s in enumerate(SIGMAS):
                cells = []
                for K, vt, n in heads:
                    q = allcurves[(lkey, K, spk, vt, n)][0][i]
                    mark = "★" if q["front_2se"] else "·"
                    lam = "—" if s == 0 else f"{q['lam0']:.2f}"
                    cells.append(f"{mark} {q['C']:.2f}/{q['L']:.2f}/{lam}")
                p(f"| {s} | " + " | ".join(cells) + " |")
            p()
            p("σ that maximizes U = L − λC:\n")
            p("| λ | " + " | ".join(f"K{K} {'between' if vt == 'inter' else 'jitter'} {n // 1000}k" for K, vt, n in heads) + " |")
            p("|---|" + "---|" * len(heads))
            for lam in LAMBDAS:
                p(f"| {lam} | " + " | ".join(str(allcurves[(lkey, K, spk, vt, n)][1][lam]) for K, vt, n in heads) + " |")
            p()

    p("## Alternative communication cost: failure rate at tolerance 0.5w (speaker not marked, main listener)\n")
    p("Each cell: failure rate / L / λ₀ (λ₀ = gain in L over σ=0 ÷ failure rate).\n")
    for lkey, lname in (("lm_rsa_between", "LM internal state"), ("ideal_rsa_between", "text ideal")):
        heads = [(K, vt, n) for K in KS for vt in ("inter", "intra") for n in NS]
        p(f"### L = {lname}\n")
        p("| σ | " + " | ".join(f"K{K} {'between' if vt == 'inter' else 'jitter'} {n // 1000}k" for K, vt, n in heads) + " |")
        p("|---|" + "---|" * len(heads))
        cv = {h: curve(comm, learn, h[0], h[1], 0, h[2], lkey, "pop_fail0.5")[0] for h in heads}
        for i, s in enumerate(SIGMAS):
            p(f"| {s} | " + " | ".join(f"{cv[h][i]['C']:.3f}/{cv[h][i]['L']:.2f}/" + ("—" if s == 0 else f"{cv[h][i]['lam0']:.1f}") for h in heads) + " |")
        p()

    p("## Finite speakers: 50 and 5,000 speakers (speaker not marked, main listener)\n")
    p("C, L are mean±SE; L is the infinite-data ideal (between-category RSA). 200 random populations of 50 speakers, 5 of 5,000.\n")
    p("| K | σ | C jitter | C between, 50 | C between, 5,000 | L jitter | L between, 50 | L between, 5,000 |")
    p("|---|---|---|---|---|---|---|---|")
    for r in finpop:
        f2 = lambda t: f"{t[0]:.3f}±{t[1]:.3f}"
        p(f"| {r['K']} | {r['sigma']} | {r['C_intra']:.3f} | {f2(r['C_inter50'])} | {f2(r['C_inter5000'])} | "
          f"{r['L_intra']:.3f} | {f2(r['L_inter50'])} | {f2(r['L_inter5000'])} |")
    p()
    p("## σ near 0: infinite-data ideal (jitter)\n")
    p("pmin = probability of the second most common term on the most vague object.\n")
    p("| K | σ | C | L infinite data | pmin |"); p("|---|---|---|---|---|")
    for r in small:
        p(f"| {r['K']} | {r['sigma']} | {r['C']:.4f} | {r['L']:.3f} | {r['pmin']:.2e} |")
    p()

    p("## Frontier with both vagueness types pooled\n")
    p("For the same K and sentence count, the 16 points of both vagueness types are pooled to find the frontier. Left column: points still on the frontier with 2 SE (σ·type); right column: judged on means only.\n")
    setups = [("speaker not marked · main listener · L = LM internal", 0, "pop_C", "lm_rsa_between"),
              ("speaker not marked · main listener · L = text ideal", 0, "pop_C", "ideal_rsa_between"),
              ("speaker marked · speaker-aware listener · L = LM internal", 1, "aware_C", "lm_rsa_between"),
              ("speaker marked · speaker-aware listener · L = LM output", 1, "aware_C", "lmout_rsa_between"),
              ("speaker marked · speaker-aware listener · L = text(speaker, word)", 1, "aware_C", "ideal_spk_rsa_between")]
    tag = {"inter": "b", "intra": "j"}
    pooled_out = []
    for title, spk, ckey, lkey in setups:
        p(f"### {title}\n")
        p("| K | sentences | frontier (2 SE) | frontier (mean) |"); p("|---|---|---|---|")
        for K in KS:
            for n in NS:
                pf = pooled_front({vt: curve(comm, learn, K, vt, spk, n, lkey, ckey)[0] for vt in ("inter", "intra")})
                pooled_out.append(dict(setup=title, K=K, n_sent=n, points=pf))
                a2 = " ".join(f"{q['sigma']}{tag[q['vtype']]}" for q in pf if q["pfront_2se"])
                am = " ".join(f"{q['sigma']}{tag[q['vtype']]}" for q in pf if q["pfront_mean"])
                p(f"| {K} | {n} | {a2} | {am} |")
        p()
    p("b = between speakers, j = jitter.\n")
    with open(os.path.join(a.out, "extra.json"), "w") as f:
        json.dump(dict(finite_population=finpop, small_sigma=small, pooled=pooled_out), f, indent=1)

    # vagueness type, speakers in text: speaker-aware listener, both LM readouts
    p("## Both vagueness types · speaker marked in the sentence · supplementary listener\n")
    p("| K | sentences | σ | C between | C jitter | LM internal between | LM internal jitter | LM output between | LM output jitter | text(speaker, word) between | text(speaker, word) jitter |")
    p("|---|---|---|---|---|---|---|---|---|---|---|")
    for K in KS:
        for n in NS:
            for s in SIGMAS[1:]:
                ce = np.mean([r["aware_C"] for r in comm if r["K"] == K and r["sigma"] == s and r["vtype"] == "inter"])
                ci = next(r for r in comm if r["K"] == K and r["sigma"] == s and r["vtype"] == "intra")["aware_C"]
                g = lambda vt, k: learn[(K, vt, 1, n, s)][k][0]
                p(f"| {K} | {n} | {s} | {ce:.3f} | {ci:.3f} | {g('inter', 'lm_rsa_between'):.2f} | {g('intra', 'lm_rsa_between'):.2f} | "
                  f"{g('inter', 'lmout_rsa_between'):.2f} | {g('intra', 'lmout_rsa_between'):.2f} | "
                  f"{g('inter', 'ideal_spk_rsa_between'):.2f} | {g('intra', 'ideal_spk_rsa_between'):.2f} |")
    p()
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(chk)); print("ALL PASS:", ok); print("wrote", a.out)

if __name__ == "__main__":
    main()
