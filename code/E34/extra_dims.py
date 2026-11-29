"""E34 post-hoc description (not in the spec): at k=20, split placement error into lightness |dL*| and hue-plane |d(a*,b*)|; correlate reduction with K."""
import json, numpy as np, sys
from multiprocessing import Pool
from scipy.stats import spearmanr
import e34, wcs_common as W
def one(args):
    lid, rows, X = args
    rng = np.random.default_rng(34000 + lid)
    L = W.Lang(rows, X); n = L.n
    out = {}
    for tag, Rep in (("R", L.rep(L.Y)), ("true", L.X)):
        G, _ = e34.geodesic(W.eucdist(Rep), e34.KNN); Z = e34.cmds(G, 3)
        dl, dab, base_l, base_ab = [], [], [], []
        for _ in range(50):
            a = rng.choice(n, 20, replace=False); rest = np.setdiff1d(np.arange(n), a)
            P = e34.simfit(Z, L.X, a)[rest]; T = L.X[rest]; m = L.X[a].mean(0)
            dl.append(np.median(np.abs(P[:, 0] - T[:, 0]))); dab.append(np.median(np.linalg.norm(P[:, 1:] - T[:, 1:], axis=1)))
            base_l.append(np.median(np.abs(m[0] - T[:, 0]))); base_ab.append(np.median(np.linalg.norm(m[1:] - T[:, 1:], axis=1)))
        out[tag] = dict(dL=float(np.median(dl)), dab=float(np.median(dab)), bL=float(np.median(base_l)), bab=float(np.median(base_ab)))
    return lid, L.K, out
if __name__ == "__main__":
    X, data = W.load_lab(), W.load_terms()
    langs = [int(l) for l in json.load(open("../E11/frozen.json"))["languages"]]
    with Pool(8) as p:
        res = p.map(one, [(l, data[l], X) for l in langs])
    md = lambda v: float(np.median(v))
    for tag in ("R", "true"):
        print(tag, "dL", md([r[2][tag]["dL"] for r in res]), "baseL", md([r[2][tag]["bL"] for r in res]),
              "dab", md([r[2][tag]["dab"] for r in res]), "baseab", md([r[2][tag]["bab"] for r in res]))
    redL = [1 - r[2]["R"]["dL"] / r[2]["R"]["bL"] for r in res]; redab = [1 - r[2]["R"]["dab"] / r[2]["R"]["bab"] for r in res]
    print("reduction L", md(redL), "ab", md(redab))
    main = {r["lang"]: r for r in json.load(open("results/e34_main.json"))["res"]}
    K = [main[l]["K"] for l in langs]; red = [1 - main[l]["R"]["C_err"]["20"] / main[l]["R"]["C_base"]["20"] for l in langs]
    print("K range", min(K), max(K), "spearman(K, reduction@20)", spearmanr(K, red))
    json.dump(res, open("results/e34_extra_dims.json", "w"))
