#!/usr/bin/env python3
"""E11 copy of E10/wcs_explore.py (only DATA made overridable). E10: WCS real colour naming, statistics only (text ideal, no LM). Exploration; see B18d5.

For each language: representation of a chip = p(term | chip) over that language's speakers.
Between-category RSA = Spearman(rep distance, CIELAB distance) over chip pairs whose majority
terms differ; p from moving whole categories onto other categories' centroids (as in E01).
Corpora: R real, M majority, N misdirected disagreement, S speaker swap, R' (merge deviations
restored), and R minus one deviation type (shift / merge / far).
"""
import os, sys, json, math, itertools, time
import numpy as np
from scipy.stats import rankdata, wilcoxon, spearmanr
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("WCS_DATA", os.path.join(HERE, "..", "..", "data", "wcs"))   # E11: overridable on cluster
TERM = os.path.join(DATA, "extracted", "WCS-Data-20110316", "term.txt")
LANG = os.path.join(DATA, "extracted", "WCS-Data-20110316", "lang.txt")
CNUM = os.path.join(DATA, "cnum", "cnum-vhcm-lab-new.txt")
MIN_SPK, MIN_K, NPERM, N_DRAWS, NN = 15, 5, 1000, 20, 6
SYN_SIGMA, SYN_SPK = [0.0, 0.1, 0.25, 0.5, 1.0], 24

# ---------- data ----------

def load_lab():
    lab = {}
    for line in open(CNUM, encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        f = line.rstrip("\r\n").split("\t")
        lab[int(f[0])] = (float(f[6]), float(f[7]), float(f[8]))
    assert len(lab) == 330
    return np.array([lab[c] for c in range(1, 331)])

def load_terms():
    data = {}
    for line in open(TERM, encoding="ascii"):
        f = line.rstrip("\r\n").split("\t")
        if len(f) < 4:
            continue
        data.setdefault(int(f[0]), []).append((int(f[1]), int(f[2]), f[3].strip()))
    return data

def load_names():
    out = {}
    for line in open(LANG, encoding="utf-8", errors="replace"):
        f = line.rstrip("\r\n").split("\t")
        if f and f[0].isdigit():
            out[int(f[0])] = f[1]
    return out

# ---------- colour difference ----------

def de2000(p, q):
    """CIEDE2000 between rows of p and q (Sharma, Wu & Dalal 2005)."""
    L1, a1, b1 = p.T; L2, a2, b2 = q.T
    Cb = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2
    G = 0.5 * (1 - np.sqrt(Cb ** 7 / (Cb ** 7 + 25.0 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    zero = C1p * C2p == 0
    dh = h2p - h1p
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(zero, 0, dh)
    dL, dC = L2 - L1, C2p - C1p
    dH = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))
    Lb, Cbp, hs = (L1 + L2) / 2, (C1p + C2p) / 2, h1p + h2p
    hb = np.where(zero, hs, np.where(np.abs(h1p - h2p) <= 180, hs / 2,
                                     np.where(hs < 360, (hs + 360) / 2, (hs - 360) / 2)))
    T = (1 - 0.17 * np.cos(np.radians(hb - 30)) + 0.24 * np.cos(np.radians(2 * hb))
         + 0.32 * np.cos(np.radians(3 * hb + 6)) - 0.20 * np.cos(np.radians(4 * hb - 63)))
    dth = 30 * np.exp(-((hb - 275) / 25) ** 2)
    Rc = 2 * np.sqrt(Cbp ** 7 / (Cbp ** 7 + 25.0 ** 7))
    SL = 1 + 0.015 * (Lb - 50) ** 2 / np.sqrt(20 + (Lb - 50) ** 2)
    SC, SH = 1 + 0.045 * Cbp, 1 + 0.015 * Cbp * T
    RT = -np.sin(np.radians(2 * dth)) * Rc
    return np.sqrt((dL / SL) ** 2 + (dC / SC) ** 2 + (dH / SH) ** 2 + RT * (dC / SC) * (dH / SH))

SHARMA = [((50, 2.6772, -79.7751), (50, 0, -82.7485), 2.0425),
          ((50, 0, 0), (50, -1, 2), 2.3669),
          ((50, 2.5, 0), (73, 25, -18), 27.1492),
          ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644)]

# ---------- metric ----------

def eucdist(R):
    sq = (R ** 2).sum(1)
    return np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * R @ R.T, 0))

def _z(r):
    r = r - r.mean()
    n = np.linalg.norm(r)
    return r / n if n > 0 else r

class Geo:
    """Chip positions X (n x 3), categories cat; between-category pairs and block null."""
    def __init__(self, X, cat, metric="lab"):
        self.X, self.cat, self.metric = X, cat, metric
        K = cat.max() + 1
        iu = np.triu_indices(len(X), 1)
        m = cat[iu[0]] != cat[iu[1]]
        self.i, self.j = iu[0][m], iu[1][m]
        self.K = K
        self.cent = np.array([X[cat == k].mean(0) for k in range(K)])
        self.true = self.dist(X)
    def dist(self, X):
        if self.metric == "lab":
            return np.linalg.norm(X[self.i] - X[self.j], axis=1)
        return de2000(X[self.i], X[self.j])
    def rsa(self, D):
        d = D[self.i, self.j]
        if np.ptp(d) < 1e-9:
            return 0.0
        return float(_z(rankdata(d)) @ _z(rankdata(self.true)))
    def perms(self, rng):
        K = self.K
        if math.factorial(K) <= NPERM:
            return [np.array(p) for p in itertools.permutations(range(K))]
        return [rng.permutation(K) for _ in range(NPERM)]
    def pval(self, D, rng):
        d = D[self.i, self.j]
        if np.ptp(d) < 1e-9:
            return 0.0, 1.0
        rd = _z(rankdata(d))
        obs = float(rd @ _z(rankdata(self.true)))
        off = self.X - self.cent[self.cat]
        null = np.array([rd @ _z(rankdata(self.dist(off + self.cent[p[self.cat]])))
                         for p in self.perms(rng)])
        return obs, float((np.sum(null >= obs - 1e-12) + 1) / (len(null) + 1))

# ---------- one language ----------

class Lang:
    def __init__(self, rows, X):
        spk = sorted({s for s, _, _ in rows})
        terms = sorted({t for _, _, t in rows if t not in ("*", "")})
        si, ti = {s: i for i, s in enumerate(spk)}, {t: i for i, t in enumerate(terms)}
        Y = -np.ones((len(spk), 330), int)
        self.dup = 0
        for s, c, t in rows:
            if t in ti:
                self.dup += Y[si[s], c - 1] >= 0
                Y[si[s], c - 1] = ti[t]
        valid = (Y >= 0).any(0)
        self.Y, self.X = Y[:, valid], X[valid]
        self.S, self.T, self.n = len(spk), len(terms), int(valid.sum())
        C = self.counts(self.Y)
        self.freq = C.sum(0)
        self.modal = self.modal_of(C)
        u = np.unique(self.modal)
        self.cat = np.searchsorted(u, self.modal)
        self.K = len(u)
        self.share = C[np.arange(self.n), self.modal] / C.sum(1)
        d = np.linalg.norm(self.X[:, None] - self.X[None], axis=2)
        np.fill_diagonal(d, np.inf)
        self.nn = np.argsort(d, 1)[:, :NN]
    def counts(self, Y):
        C = np.zeros((self.n, self.T))
        s, c = np.nonzero(Y >= 0)
        np.add.at(C, (c, Y[s, c]), 1)
        return C
    def modal_of(self, C):
        best = C.max(1, keepdims=True)
        score = np.where(C == best, self.freq[None, :] + 1, 0)   # ties: language-wide frequency
        return score.argmax(1)
    def rep(self, Y):
        C = self.counts(Y)
        return C / C.sum(1, keepdims=True)
    def rep_spk(self, Y):
        Z = np.zeros((self.n, self.S * self.T))
        s, c = np.nonzero(Y >= 0)
        nc = (Y >= 0).sum(0)
        Z[c, s * self.T + Y[s, c]] = 1.0 / nc[c]
        return Z
    def deviations(self, Y):
        s, c = np.nonzero((Y >= 0) & (Y != self.modal[None, :]))
        return s, c
    def types(self, Y):
        used = np.zeros((self.S, self.T), bool)
        ss, cc = np.nonzero(Y >= 0)
        used[ss, Y[ss, cc]] = True
        s, c = self.deviations(Y)
        m = self.modal[c]
        nbr = self.modal[self.nn[c]]                       # majority terms of the 6 nearest chips
        merge = ~used[s, m]
        shift = ~merge & (nbr == Y[s, c][:, None]).any(1)
        far = ~merge & ~shift
        return s, c, dict(shift=shift, merge=merge, far=far)
    def restore(self, Y, s, c):
        Y = Y.copy()
        Y[s, c] = self.modal[c]
        return Y
    def misdirect(self, Y, rng):
        Y = Y.copy()
        s, c = self.deviations(Y)
        for k in range(len(s)):
            p = self.freq.astype(float).copy()
            p[self.modal[c[k]]] = 0
            Y[s[k], c[k]] = rng.choice(self.T, p=p / p.sum())
        return Y
    def speaker_swap(self, Y, rng):
        Y = Y.copy()
        for c in range(self.n):
            a = np.nonzero(Y[:, c] >= 0)[0]
            Y[a, c] = Y[rng.permutation(a), c]
        return Y

def synthetic(L, sigma, rng):
    """Speakers jitter the category prototypes (centroids) and name chips by nearest prototype."""
    cent = np.array([L.X[L.cat == k].mean(0) for k in range(L.K)])
    dc = np.linalg.norm(cent[:, None] - cent[None], axis=2)
    np.fill_diagonal(dc, np.inf)
    scale = dc.min(1).mean()
    Y = np.zeros((SYN_SPK, L.n), int)
    for s in range(SYN_SPK):
        proto = cent + rng.normal(0, sigma * scale, cent.shape)
        Y[s] = np.linalg.norm(L.X[:, None] - proto[None], axis=2).argmin(1)
    return Y

def syn_rsa(L, Y, rng):
    """Text-ideal RSA for a synthetic naming matrix (categories = its own majority terms)."""
    C = np.zeros((L.n, L.K))
    s, c = np.nonzero(Y >= 0)
    np.add.at(C, (c, Y[s, c]), 1)
    modal = C.argmax(1)
    u = np.unique(modal)
    if len(u) < 2:
        return float("nan"), float("nan")
    g = Geo(L.X, np.searchsorted(u, modal))
    R = C / C.sum(1, keepdims=True)
    r = g.rsa(eucdist(R))
    Yn = Y.copy()
    ss, cc = np.nonzero(Yn != modal[None, :])
    freq = C.sum(0)
    for k in range(len(ss)):
        p = freq.copy(); p[modal[cc[k]]] = 0
        Yn[ss[k], cc[k]] = rng.choice(L.K, p=p / p.sum())
    Cn = np.zeros_like(C)
    s2, c2 = np.nonzero(Yn >= 0)
    np.add.at(Cn, (c2, Yn[s2, c2]), 1)
    return r, g.rsa(eucdist(Cn / Cn.sum(1, keepdims=True)))

def run_language(args):
    lid, rows, X, name = args
    rng = np.random.default_rng(1000 + lid)
    L = Lang(rows, X)
    out = dict(lang=lid, name=name, S=L.S, T=L.T, n=L.n, K=L.K, dup=int(L.dup))
    out["included"] = bool(L.S >= MIN_SPK and L.K >= MIN_K)
    if not out["included"]:
        return out
    g = Geo(L.X, L.cat)
    Y = L.Y
    s, c, ty = L.types(Y)
    out["disagree"] = float(len(s) / (Y >= 0).sum())
    out.update({f"share_{k}": float(v.mean()) if len(v) else 0.0 for k, v in ty.items()})
    out["R"], out["R_p"] = g.pval(eucdist(L.rep(Y)), rng)
    out["M"] = g.rsa(eucdist(L.rep(L.restore(Y, s, c))))
    N = [g.rsa(eucdist(L.rep(L.misdirect(Y, rng)))) for _ in range(N_DRAWS)]
    out["N_mean"], out["N_sd"], out["N_ge_R"] = float(np.mean(N)), float(np.std(N)), float(np.mean(np.array(N) >= out["R"]))
    for k, v in ty.items():
        out[f"R_minus_{k}"] = g.rsa(eucdist(L.rep(L.restore(Y, s[v], c[v]))))
    Yp = L.restore(Y, s[ty["merge"]], c[ty["merge"]])         # R': merge deviations not counted
    out["Rp"], out["Rp_p"] = g.pval(eucdist(L.rep(Yp)), rng)
    out["Np_mean"] = float(np.mean([g.rsa(eucdist(L.rep(L.misdirect(Yp, rng)))) for _ in range(N_DRAWS)]))
    out["Rspk"] = g.rsa(eucdist(L.rep_spk(Y)))
    out["Sspk_mean"] = float(np.mean([g.rsa(eucdist(L.rep_spk(L.speaker_swap(Y, rng)))) for _ in range(5)]))
    # sensitivity: drop chips whose majority share < 0.5
    keep = L.share >= 0.5
    if keep.sum() > 10 and len(np.unique(L.cat[keep])) >= 2:
        cat2 = np.searchsorted(np.unique(L.cat[keep]), L.cat[keep])
        g2 = Geo(L.X[keep], cat2)
        out["R_sens"] = g2.rsa(eucdist(L.rep(Y)[keep]))
        out["N_sens_mean"] = float(np.mean([g2.rsa(eucdist(L.rep(L.misdirect(Y, rng))[keep])) for _ in range(5)]))
        out["sens_chips"] = int(keep.sum())
    g3 = Geo(L.X, L.cat, metric="de2000")
    out["R_de00"] = g3.rsa(eucdist(L.rep(Y)))
    out["N_de00_mean"] = float(np.mean([g3.rsa(eucdist(L.rep(L.misdirect(Y, rng)))) for _ in range(5)]))
    # known-answer tests
    kat = {}
    kat["true"] = g.pval(eucdist(L.X), rng)
    kat["majority_onehot"] = g.rsa(eucdist(np.eye(L.K)[L.cat]))
    kat["random"] = g.pval(eucdist(rng.normal(size=(L.n, 10))), rng)
    kat["centroid"] = g.pval(eucdist(g.cent[L.cat]), rng)
    kat["resid"] = g.pval(eucdist(L.X - g.cent[L.cat]), rng)
    kat["syn"] = {str(sg): syn_rsa(L, synthetic(L, sg, rng), rng) for sg in SYN_SIGMA}
    out["kat"] = kat
    return out

def summarize(res):
    inc = [r for r in res if r["included"]]
    a = lambda k: np.array([r[k] for r in inc if k in r])
    med = lambda v: float(np.median(v))
    def wx(x):
        x = x[np.abs(x) > 1e-12]
        return float(wilcoxon(x, alternative="greater").pvalue) if len(x) else float("nan")
    R, N, Rp, Np = a("R"), a("N_mean"), a("Rp"), a("Np_mean")
    s = dict(n_lang=len(res), n_included=len(inc),
             R_median=med(R), R_sig_frac=float(np.mean(a("R_p") < .05)),
             N_median=med(N), RminusN_median=med(R - N), RminusN_pos=int(np.sum(R > N)), RminusN_wilcoxon_p=wx(R - N),
             Rp_median=med(Rp), Rp_sig_frac=float(np.mean(a("Rp_p") < .05)), RpminusNp_median=med(Rp - Np),
             RpminusNp_pos=int(np.sum(Rp > Np)), RpminusNp_wilcoxon_p=wx(Rp - Np),
             M_max=float(np.max(np.abs(a("M")))),
             disagree_median=med(a("disagree")),
             share_shift_median=med(a("share_shift")), share_merge_median=med(a("share_merge")), share_far_median=med(a("share_far")),
             drop_shift_median=med(R - a("R_minus_shift")), drop_merge_median=med(R - a("R_minus_merge")), drop_far_median=med(R - a("R_minus_far")),
             Rspk_median=med(a("Rspk")), Sspk_median=med(a("Sspk_mean")),
             R_sens_median=med(a("R_sens")), N_sens_median=med(a("N_sens_mean")),
             R_de00_median=med(a("R_de00")), N_de00_median=med(a("N_de00_mean")),
             rho_disagree_R=float(spearmanr(a("disagree"), R).statistic))
    k = [r["kat"] for r in inc]
    s["kat"] = dict(true_rsa_min=float(min(x["true"][0] for x in k)), true_p_max=float(max(x["true"][1] for x in k)),
                    onehot_absmax=float(max(abs(x["majority_onehot"]) for x in k)),
                    random_rsa_median=float(np.median([x["random"][0] for x in k])),
                    random_sig_frac=float(np.mean([x["random"][1] < .05 for x in k])),
                    centroid_rsa_median=float(np.median([x["centroid"][0] for x in k])),
                    centroid_sig_frac=float(np.mean([x["centroid"][1] < .05 for x in k])),
                    resid_sig_frac=float(np.mean([x["resid"][1] < .05 for x in k])),
                    syn={sg: dict(R=float(np.nanmedian([x["syn"][sg][0] for x in k])),
                                  N=float(np.nanmedian([x["syn"][sg][1] for x in k]))) for sg in map(str, SYN_SIGMA)})
    return s

def main():
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.strftime("%Y-%m-%d %H:%M:%S")
    got = [float(de2000(np.array([p]), np.array([q]))[0]) for p, q, _ in SHARMA]
    assert all(abs(g - e) < 1e-3 for g, (_, _, e) in zip(got, SHARMA)), got
    X, data, names = load_lab(), load_terms(), load_names()
    jobs = [(lid, data[lid], X, names.get(lid, "")) for lid in sorted(data)]
    with Pool(8) as pool:
        res = pool.map(run_language, jobs)
    s = summarize(res)
    s["sharma_de2000"] = got
    s["time_start"], s["time_end"] = t0, time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(res, open(os.path.join(out_dir, "per_lang.json"), "w"), indent=1)
    json.dump(s, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    print(json.dumps(s, indent=1))

if __name__ == "__main__":
    main()
