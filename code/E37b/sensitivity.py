"""Sensitivity of the text/learner hops-weighted gaps to (a) a second anchor seed and
(b) random tie-breaking in the kNN choice for the text matrix (many zero distances)."""
import json, numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
import run_e37b as m

langs = json.load(open("data/frozen.json"))["languages"]
lab = m.load_lab(); nm = m.load_terms(langs)

def knn_random_ties(D, rng, k=8):
    n = len(D); Dm = D.copy(); np.fill_diagonal(Dm, np.inf)
    perm = rng.permutation(n)
    nb = perm[np.argsort(Dm[:, perm], 1, kind="stable")[:, :k]]
    A = np.zeros((n, n), bool); A[np.repeat(np.arange(n), k), nb.ravel()] = True; A |= A.T
    out = {}
    for name, W in (("weighted", np.where(A, D + m.EPS, 0.0)), ("hops", np.where(A, 1.0, 0.0))):
        G = shortest_path(csr_matrix(W), method="D", directed=False); f = np.isfinite(G)
        out[name] = np.where(f, G, 1.5 * G[f].max()) if not f.all() else G
    return out

gaps = {"text_seed2": [], "learner_seed2_20": [], "learner_seed2_40": [], "true_seed2": [], "text_randties": [], "ties_at_8th": []}
for lang in langs:
    chips, Dt = m.text_matrix(nm[lang]); LAB = np.array([lab[c] for c in chips]); n = len(chips)
    R = np.load(f"data/learner/lang{lang:03d}.npz")["R"]
    Dm = Dt.copy(); np.fill_diagonal(Dm, np.inf); s = np.sort(Dm, 1)
    gaps["ties_at_8th"].append(float(np.mean(np.isclose(s[:, 7], s[:, 8]))))
    for k in (20, 40):
        rng = np.random.default_rng(555_000 + 1000 * lang + k)
        A = [rng.choice(n, k, replace=False) for _ in range(50)]
        if k == 20:
            for nmn, D in (("text_seed2", Dt), ("true_seed2", m.euclid(LAB))):
                g = m.knn_graph_distances(D)
                gaps[nmn].append(m.recon_error(m.cmds(g["hops"]), LAB, A) - m.recon_error(m.cmds(g["weighted"]), LAB, A))
            g = knn_random_ties(Dt, np.random.default_rng(777 + lang))
            gaps["text_randties"].append(m.recon_error(m.cmds(g["hops"]), LAB, A) - m.recon_error(m.cmds(g["weighted"]), LAB, A))
        g = m.knn_graph_distances(R)
        gaps[f"learner_seed2_{k}"].append(m.recon_error(m.cmds(g["hops"]), LAB, A) - m.recon_error(m.cmds(g["weighted"]), LAB, A))
summ = {k: float(np.median(v)) for k, v in gaps.items()}
json.dump(summ, open("sensitivity.json", "w"), indent=1); print(json.dumps(summ, indent=1))
