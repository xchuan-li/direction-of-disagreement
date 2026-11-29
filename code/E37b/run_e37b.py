"""E37b: independent implementation of the hops-vs-weighted kNN-graph reconstruction test.

Written from SPEC.md only. Run: python3 run_e37b.py
"""
import json
import os
from collections import defaultdict

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
KNN = 8
KS = (20, 40)
N_DRAWS = 50
SEED_BASE = 812_000  # own seed (not 34000/35000/37000)
EPS = 1e-9


# ---------------------------------------------------------------- data
def load_lab():
    lab = {}
    with open(os.path.join(DATA, "cnum-vhcm-lab-new.txt")) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            p = line.rstrip("\n").split("\t")
            lab[int(p[0])] = (float(p[6]), float(p[7]), float(p[8]))
    assert len(lab) == 330
    return lab


def load_terms(langs):
    """naming[lang][(speaker, chip)] = term ; later lines overwrite earlier ones."""
    langs = set(langs)
    naming = defaultdict(dict)
    with open(os.path.join(DATA, "term.txt")) as f:
        for line in f:
            p = line.rstrip("\n").rstrip("\r").split("\t")
            if len(p) < 3:
                continue
            lang = int(p[0])
            if lang not in langs:
                continue
            spk, chip = int(p[1]), int(p[2])
            term = p[3].strip() if len(p) > 3 else ""
            key = (spk, chip)
            if term == "" or term == "*":
                # no answer: drop. A later '*' does not erase an earlier valid answer
                # (interpretation: '*' lines are simply discarded before de-duplication).
                continue
            naming[lang][key] = term
    return naming


# ---------------------------------------------------------------- matrices
def text_matrix(answers):
    """answers: dict (spk, chip) -> term. returns chips (sorted), distance matrix."""
    chips = sorted({c for (_, c) in answers})
    terms = sorted(set(answers.values()))
    ci = {c: i for i, c in enumerate(chips)}
    ti = {t: j for j, t in enumerate(terms)}
    P = np.zeros((len(chips), len(terms)))
    for (_, c), t in answers.items():
        P[ci[c], ti[t]] += 1
    P /= P.sum(axis=1, keepdims=True)
    sq = (P ** 2).sum(1)
    D2 = sq[:, None] + sq[None, :] - 2 * P @ P.T
    D = np.sqrt(np.clip(D2, 0, None))
    np.fill_diagonal(D, 0.0)
    return chips, D


def euclid(X):
    d = X[:, None, :] - X[None, :, :]
    return np.sqrt((d ** 2).sum(-1))


# ---------------------------------------------------------------- graph distances
def knn_graph_distances(D, k=KNN):
    n = D.shape[0]
    Dm = D.astype(float).copy()
    np.fill_diagonal(Dm, np.inf)
    nbr = np.argsort(Dm, axis=1, kind="stable")[:, :k]
    A = np.zeros((n, n), dtype=bool)
    rows = np.repeat(np.arange(n), k)
    A[rows, nbr.ravel()] = True
    A = A | A.T  # undirected: either chip chose the other
    Dsym = 0.5 * (D + D.T)  # D is symmetric already; guard against float asymmetry
    out = {}
    for name, W in (("weighted", np.where(A, Dsym + EPS, 0.0)),
                    ("hops", np.where(A, 1.0, 0.0))):
        G = shortest_path(csr_matrix(W), method="D", directed=False)
        fin = np.isfinite(G)
        if not fin.all():
            G = np.where(fin, G, 1.5 * G[fin].max())
        out[name] = G
    return out


# ---------------------------------------------------------------- MDS / Procrustes
def cmds(G, dim=3):
    n = G.shape[0]
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (G ** 2) @ J
    B = 0.5 * (B + B.T)
    w, V = np.linalg.eigh(B)
    idx = np.argsort(w)[::-1][:dim]
    w = np.clip(w[idx], 0, None)
    return V[:, idx] * np.sqrt(w)


def procrustes_fit(X, Y):
    """Similarity transform minimizing ||s X R + t - Y||; reflection allowed."""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd(Xc.T @ Yc)
    R = U @ Vt
    denom = (Xc ** 2).sum()
    s = S.sum() / denom if denom > 0 else 0.0
    t = my - s * mx @ R
    return s, R, t


def recon_error(Z, LAB, anchor_sets):
    n = LAB.shape[0]
    meds = []
    for anc in anchor_sets:
        s, R, t = procrustes_fit(Z[anc], LAB[anc])
        pred = s * Z @ R + t
        mask = np.ones(n, bool)
        mask[anc] = False
        dE = np.linalg.norm(pred[mask] - LAB[mask], axis=1)
        meds.append(np.median(dE))
    return float(np.median(meds))


def baseline_error(LAB, anchor_sets):
    n = LAB.shape[0]
    meds = []
    for anc in anchor_sets:
        mu = LAB[anc].mean(0)
        mask = np.ones(n, bool)
        mask[anc] = False
        meds.append(np.median(np.linalg.norm(LAB[mask] - mu, axis=1)))
    return float(np.median(meds))


# ---------------------------------------------------------------- main
def main():
    frozen = json.load(open(os.path.join(DATA, "frozen.json")))
    langs = frozen["languages"]
    assert frozen["knn"] == KNN and tuple(frozen["ks"]) == KS and frozen["anchor_draws"] == N_DRAWS
    lab = load_lab()
    naming = load_terms(langs)

    results = {}
    for li, lang in enumerate(langs):
        chips, Dtext = text_matrix(naming[lang])
        LAB = np.array([lab[c] for c in chips])
        Dtrue = euclid(LAB)
        R = np.load(os.path.join(DATA, "learner", f"lang{lang:03d}.npz"))["R"]
        assert R.shape == (len(chips), len(chips)), (lang, R.shape, len(chips))
        mats = {"text": Dtext, "learner": R, "true": Dtrue}
        embeds = {}
        for mname, D in mats.items():
            for gname, G in knn_graph_distances(D).items():
                embeds[f"{mname}_{gname}"] = cmds(G)
        n = len(chips)
        rec = {"n_chips": n}
        for k in KS:
            rng = np.random.default_rng(SEED_BASE + 1000 * lang + k)
            anchor_sets = [rng.choice(n, size=k, replace=False) for _ in range(N_DRAWS)]
            for name, Z in embeds.items():
                rec[f"{name}_{k}"] = recon_error(Z, LAB, anchor_sets)
            rec[f"baseline_{k}"] = baseline_error(LAB, anchor_sets)
        results[str(lang)] = rec
        print(f"[{li+1:2d}/{len(langs)}] lang {lang:3d} n={n} "
              f"true w/h {rec['true_weighted_20']:.2f}/{rec['true_hops_20']:.2f}  "
              f"learner w/h {rec['learner_weighted_20']:.2f}/{rec['learner_hops_20']:.2f}  "
              f"text w/h {rec['text_weighted_20']:.2f}/{rec['text_hops_20']:.2f}  "
              f"base {rec['baseline_20']:.2f}", flush=True)

    json.dump({"seed_base": SEED_BASE, "knn": KNN, "ks": list(KS), "anchor_draws": N_DRAWS,
               "languages": results}, open(os.path.join(HERE, "results.json"), "w"), indent=1)
    judge(results)


def judge(results):
    L = list(results.values())
    a = lambda key: np.array([r[key] for r in L])
    med = lambda x: float(np.median(x))
    frac = lambda b: float(np.mean(b))

    tw20, th20 = a("true_weighted_20"), a("true_hops_20")
    true_gap20 = med(th20 - tw20)
    q1 = {
        "median_true_weighted_20": med(tw20), "lt_10": med(tw20) < 10,
        "median_true_hops_20": med(th20), "lt_15": med(th20) < 15,
        "frac_true_hops_gt_weighted_20": frac(th20 > tw20),
        "ge_0.90": frac(th20 > tw20) >= 0.90,
    }
    q1["pass"] = bool(q1["lt_10"] and q1["lt_15"] and q1["ge_0.90"])

    lh20, base20 = a("learner_hops_20"), a("baseline_20")
    q2 = {"frac_learner_hops_lt_baseline_20": frac(lh20 < base20),
          "median_learner_hops_20": med(lh20), "median_baseline_20": med(base20)}
    q2["pass"] = bool(q2["frac_learner_hops_lt_baseline_20"] >= 0.90)

    lgap20 = med(a("learner_hops_20") - a("learner_weighted_20"))
    lgap40 = med(a("learner_hops_40") - a("learner_weighted_40"))
    q3 = {"median_learner_gap_20": lgap20, "le_1.0_at_20": lgap20 <= 1.0,
          "median_learner_gap_40": lgap40, "le_1.0_at_40": lgap40 <= 1.0,
          "median_true_gap_20": true_gap20, "threshold_0.25x_true_gap": 0.25 * true_gap20,
          "lt_0.25x_true_gap": lgap20 < 0.25 * true_gap20,
          "median_learner_weighted_20": med(a("learner_weighted_20")),
          "median_learner_hops_20": med(lh20),
          "median_learner_weighted_40": med(a("learner_weighted_40")),
          "median_learner_hops_40": med(a("learner_hops_40"))}
    q3["pass"] = bool(q3["le_1.0_at_20"] and q3["le_1.0_at_40"] and q3["lt_0.25x_true_gap"])

    tgap20 = med(a("text_hops_20") - a("text_weighted_20"))
    q4 = {"median_text_gap_20": tgap20, "le_1.5": tgap20 <= 1.5,
          "median_true_gap_20": true_gap20, "threshold_0.5x_true_gap": 0.5 * true_gap20,
          "lt_0.5x_true_gap": tgap20 < 0.5 * true_gap20,
          "median_text_weighted_20": med(a("text_weighted_20")),
          "median_text_hops_20": med(a("text_hops_20"))}
    q4["pass"] = bool(q4["le_1.5"] and q4["lt_0.5x_true_gap"])

    q5 = {"frac_learner_hops_gt_true_hops_20": frac(lh20 > th20)}
    q5["pass"] = bool(q5["frac_learner_hops_gt_true_hops_20"] >= 0.95)

    out = {"n_languages": len(L), "Q1": q1, "Q2": q2, "Q3": q3, "Q4": q4, "Q5": q5,
           "K7": bool(q1["pass"] and q2["pass"] and q3["pass"] and q5["pass"]),
           "K7_text": bool(q1["pass"] and q4["pass"])}
    out = json.loads(json.dumps(out, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o)))
    json.dump(out, open(os.path.join(HERE, "judgement.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
