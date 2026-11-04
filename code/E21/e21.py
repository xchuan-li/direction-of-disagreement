#!/usr/bin/env python3
"""E21 (confirmation of E16, B18d9 §4): probability and quantity words, OSF originals, the authors' coded categories.

prob2022   van Tiel, Sauerland & Franke 2022, Exp. 1 (codedResults.csv): red marbles 0-100 of 100; terms = coded
           responses produced at least 50 times plus "certain" and "impossible" (the authors' plotting script; 26).
quant2021  van Tiel, Franke & Sauerland 2021, Exp. 1a (exp1a.csv): red circles 0-432; CODE.L2, the authors' 17
           quantity words, their four excluded subjects and their clean_data rules; DOTS in bins of 10.
Text ideal as E16: representation of a stimulus = p(term | stimulus); category = majority term (ties: overall
frequency); between-category RSA against |difference in stimulus|; block p by moving categories onto other
centroids (E11 Geo). N = deviant responses redrawn by overall frequency, excluding the majority term.
  T1: block p of R.  T2: R - N, one-sided p from swapping whole speakers between the real and misdirected corpora.
Trained learner as E11 (tf2-64, 3000 steps, batch 256, lr 3e-3), one sentence "<BOS> <stimulus> is <term> ." per
kept response; per-seed RSA and block p for R, N, M and the untrained network.
Estimation-noise reference (descriptive, prob2022 only): synthetic speakers who share the majority boundaries and
differ only by an estimation error drawn from 2022 Exp. 2 (estimate - probability, trials within est_window).
usage: e21.py OUT_DIR [--steps N] [--quick]
"""
import argparse, csv, hashlib, json, os, sys, time
from collections import Counter, OrderedDict
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "E11"))
import wcs_common as W                      # Geo (block permutation), eucdist
DATA = os.path.join(HERE, "..", "..", "data", "vantiel", "osf")
FZ = json.load(open(os.path.join(HERE, "frozen.json")))

# ---------- data ----------

def check_hashes():
    for k, d in FZ["data"].items():
        h = hashlib.sha256(open(os.path.join(DATA, d["file"]), "rb").read()).hexdigest()
        assert h == d["sha256"], (k, h)

def load_prob():
    rows = list(csv.DictReader(open(os.path.join(DATA, FZ["data"]["prob2022"]["file"]), encoding="utf-8")))
    cnt = Counter(r["response"] for r in rows)
    terms = sorted([t for t, c in cnt.items() if c >= FZ["prob_cutoff"]] + FZ["prob_extra"])
    obs = [(r["expId"], int(r["probability"]), r["response"]) for r in rows if r["response"] in terms]
    return dict(obs=obs, terms=terms, n_rows=len(rows), n_speakers_all=len({r["expId"] for r in rows}), bin=1)

def load_quant():
    rows = list(csv.DictReader(open(os.path.join(DATA, FZ["data"]["quant2021"]["file"]), encoding="utf-8")))
    Q = FZ["quant_words"]
    n_all = len({r["SUBJECT"] for r in rows})
    rows = [r for r in rows if int(r["SUBJECT"]) not in FZ["quant_excluded_subjects"]]
    code = lambda r: None if r["CODE.L2"] == "na" else r["CODE.L2"]          # read.csv(na.strings = "na")
    by = OrderedDict()
    for r in rows:
        by.setdefault(r["SUBJECT"], []).append(code(r))
    # clean_data: fewer than 2 responses among the 17 words, or the response set is exactly one of these
    bad_sets = {"all, none", "all", "none", "some"}
    drop = set()
    for s, cs in by.items():
        uniq = list(OrderedDict.fromkeys("NA" if c is None else c for c in cs))
        if sum(c in Q for c in cs) < 2 or ", ".join(uniq) in bad_sets:
            drop.add(s)
    b = FZ["quant_bin"]
    obs = [(r["SUBJECT"], int(r["DOTS"]) // b, code(r)) for r in rows if r["SUBJECT"] not in drop and code(r) in Q]
    return dict(obs=obs, terms=sorted(Q), n_rows=len(rows), n_speakers_all=n_all, n_dropped_clean=len(drop), bin=b)

def load_est():
    rows = list(csv.DictReader(open(os.path.join(DATA, FZ["data"]["est2022"]["file"]), encoding="utf-8")))
    p = np.array([int(r["probability"]) for r in rows]); e = np.array([int(r["estimate"]) for r in rows])
    return p, e - p

class Data:
    def __init__(s, d):
        obs, terms, b = d["obs"], d["terms"], d["bin"]
        spk = sorted({o[0] for o in obs}); stim = sorted({o[1] for o in obs})
        si, vi, ti = ({v: i for i, v in enumerate(z)} for z in (spk, stim, terms))
        s.sp = np.array([si[o[0]] for o in obs]); s.st = np.array([vi[o[1]] for o in obs]); s.tm = np.array([ti[o[2]] for o in obs])
        s.S, s.n, s.T, s.terms = len(spk), len(stim), len(terms), terms
        s.val = np.array([(v + 0.5) * b if b > 1 else float(v) for v in stim])
        s.x = s.val[:, None]
        s.freq = np.bincount(s.tm, minlength=s.T).astype(float)
        C = s.counts(s.tm)
        best = C.max(1, keepdims=True)
        s.modal = np.where(C == best, s.freq[None, :] + 1, 0).argmax(1)       # ties: overall frequency
        u = np.unique(s.modal)
        s.cat, s.K, s.cat_terms = np.searchsorted(u, s.modal), len(u), [terms[i] for i in u]
        s.geo = W.Geo(s.x, s.cat)
        s.p0 = s.freq / s.freq.sum()
    def counts(s, tm):
        C = np.zeros((s.n, s.T))
        np.add.at(C, (s.st, tm), 1)
        return C
    def rsa(s, tm):
        C = s.counts(tm)
        return s.geo.rsa(W.eucdist(C / C.sum(1, keepdims=True)))
    def misdirect(s, tm, rng):
        tm = tm.copy()
        for k in np.nonzero(tm != s.modal[s.st])[0]:
            p = s.p0.copy(); p[s.modal[s.st[k]]] = 0
            tm[k] = rng.choice(s.T, p=p / p.sum())
        return tm

# ---------- text ideal ----------

def text_ideal(D, rng, nperm, nsp, ndraw):
    C = D.counts(D.tm)
    R, R_p = D.geo.pval(W.eucdist(C / C.sum(1, keepdims=True)), rng)
    Nd = [D.misdirect(D.tm, rng) for _ in range(ndraw)]
    Ns = np.array([D.rsa(t) for t in Nd])
    obs = R - Ns.mean()
    null = np.empty(nsp)
    for i in range(nsp):                     # swap whole speakers between the real and misdirected corpora
        f = (rng.random(D.S) < 0.5)[D.sp]
        null[i] = np.mean([D.rsa(np.where(f, t, D.tm)) - D.rsa(np.where(f, D.tm, t)) for t in Nd])
    T2_p = float((np.sum(null >= obs - 1e-12) + 1) / (nsp + 1))
    M = D.rsa(D.modal[D.st])
    return dict(R=R, R_p=R_p, N=float(Ns.mean()), N_draws=Ns.tolist(), M=M, RminusN=float(obs), T2_p=T2_p,
                T2_null_mean=float(null.mean()), T2_null_q99=float(np.quantile(null, 0.99)),
                disagree=float(np.mean(D.tm != D.modal[D.st])))

def estimation_reference(D, perr, err, rng, ndraw, window):
    """Synthetic speakers: the majority term at the stimulus nearest to clip(value + e), e from Exp. 2 trials whose
    probability lies within `window` of the value. Categories, deviations and misdirection relative to the real data."""
    pools = [err[np.abs(perr - v) <= window] for v in D.val]
    lo, hi = D.val.min(), D.val.max()
    out = dict(R=[], N=[], RminusN=[], disagree=[])
    for _ in range(ndraw):
        e = np.array([rng.choice(pools[j]) for j in D.st])
        v2 = np.clip(D.val[D.st] + e, lo, hi)
        syn = D.modal[np.abs(D.val[None, :] - v2[:, None]).argmin(1)]
        R = D.rsa(syn)
        N = float(np.mean([D.rsa(D.misdirect(syn, rng)) for _ in range(ndraw)]))
        for k, v in (("R", R), ("N", N), ("RminusN", R - N), ("disagree", float(np.mean(syn != D.modal[D.st])))):
            out[k].append(v)
    return {k: dict(mean=float(np.mean(v)), min=float(np.min(v)), max=float(np.max(v))) for k, v in out.items()}

# ---------- trained learner ----------

def _lm_job(args):
    name, didx, D, seed, steps = args
    import torch
    torch.set_num_threads(1)
    import wcs_lm as LM                         # E11 GPT and train_states (tf2-64, batch 256, lr 3e-3)
    t0 = time.time()
    nrng = np.random.default_rng(FZ["lm_seed_base"] + 1000 * didx + seed)
    prng = np.random.default_rng(FZ["perm_seed_base"] + 1000 * didx + seed)
    corp = dict(R=D.tm, N=D.misdirect(D.tm, nrng), M=D.modal[D.st])
    out = dict(seed=seed)
    for k, tm in corp.items():
        Yc = -np.ones((len(tm), D.n), dtype=np.int64)          # one row per kept response
        Yc[np.arange(len(tm)), D.st] = tm
        st0, st, loss = LM.train_states(Yc, D, seed, "cpu", steps)
        out[k], out[f"{k}_p"] = D.geo.pval(LM.dist(st), prng)
        out[f"{k}_loss"] = loss
        if k == "R":                                            # untrained state depends only on seed and vocabulary
            out["untrained"], out["untrained_p"] = D.geo.pval(LM.dist(st0), prng)
    out["secs"] = round(time.time() - t0, 1)
    return name, out

# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=FZ["steps"])
    ap.add_argument("--quick", action="store_true", help="smoke test: 2 seeds, 50 permutations, 3 draws")
    ap.add_argument("--procs", type=int, default=10)
    a = ap.parse_args()
    check_hashes()
    os.makedirs(a.out, exist_ok=True)
    seeds = FZ["seeds"][:2] if a.quick else FZ["seeds"]
    nperm, nsp, ndraw = (50, 50, 3) if a.quick else (FZ["nperm"], FZ["n_speaker_perm"], FZ["n_draws_ideal"])
    sets = dict(prob2022=load_prob(), quant2021=load_quant())
    Ds = {k: Data(d) for k, d in sets.items()}
    perr, err = load_est()
    res = {}
    for didx, (k, D) in enumerate(Ds.items()):
        d = sets[k]
        r = dict(n_rows=d["n_rows"], n_obs=len(d["obs"]), coverage=len(d["obs"]) / d["n_rows"],
                 n_speakers_all=d["n_speakers_all"], n_speakers=D.S, n_stimuli=D.n, n_terms=D.T, K=D.K,
                 terms=D.terms, categories=D.cat_terms)
        if "n_dropped_clean" in d:
            r["n_dropped_clean"] = d["n_dropped_clean"]
        t0 = time.time()
        rng = np.random.default_rng(FZ["ideal_seed"] + didx)
        r["ideal"] = text_ideal(D, rng, nperm, nsp, ndraw)
        if k == "prob2022":
            r["est_reference"] = estimation_reference(D, perr, err, np.random.default_rng(FZ["est_seed"]),
                                                      ndraw if a.quick else FZ["n_est_draws"], FZ["est_window"])
        r["ideal_secs"] = round(time.time() - t0, 1)
        res[k] = r
        print(k, {x: (round(v, 3) if isinstance(v, float) else v) for x, v in r["ideal"].items() if x != "N_draws"}, flush=True)
        if "est_reference" in r:
            print("  estimation reference", {x: round(v["mean"], 3) for x, v in r["est_reference"].items()}, flush=True)
    jobs = [(k, didx, D, s, a.steps) for didx, (k, D) in enumerate(Ds.items()) for s in seeds]
    with Pool(min(a.procs, len(jobs))) as pool:
        for k, out in pool.imap_unordered(_lm_job, jobs):
            res[k].setdefault("lm", []).append(out)
            print(k, "seed", out["seed"], {x: round(v, 3) for x, v in out.items() if x not in ("seed",)}, flush=True)
    for k in res:
        res[k]["lm"].sort(key=lambda o: o["seed"])
    meta = dict(steps=a.steps, quick=a.quick, seeds=seeds, nperm=nperm, n_speaker_perm=nsp, n_draws=ndraw)
    json.dump(dict(meta=meta, **res), open(os.path.join(a.out, "summary.json"), "w"), indent=1, ensure_ascii=False)

if __name__ == "__main__":
    main()
