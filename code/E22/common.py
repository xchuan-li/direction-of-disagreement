"""E22 independent re-check: data, corpora and metrics (written only from B18d9/d7/d5, E15 REPORT sections 1/5, and paper section 3)."""
import collections
import itertools
import math
import os

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import rankdata

# ---------------------------------------------------------------- toy language (paper section 3.1)
N_OBJ = 100
N_SPK = 50
N_SENT = 20000


def toy_positions(n_obj=N_OBJ):
    return (np.arange(n_obj) + 0.5) / n_obj


def toy_nominal(K, n_obj=N_OBJ):
    x = toy_positions(n_obj)
    return np.searchsorted(np.arange(1, K) / K, x, side="right")


def toy_corpus(K, sigma, seed, n_sent=N_SENT, n_spk=N_SPK, n_obj=N_OBJ):
    """Return (obj, term), each of length n_sent. Random numbers depend only on (seed, K); all sigma share the same z, speakers and object draws."""
    rng = np.random.default_rng([22, 1, seed, K])
    z = rng.standard_normal((n_spk, K - 1))
    spk = rng.integers(0, n_spk, n_sent)
    obj = rng.integers(0, n_obj, n_sent)
    w = 1.0 / K
    bounds = np.sort(np.arange(1, K) * w + sigma * w * z, axis=1)
    x = toy_positions(n_obj)
    term_of = np.stack([np.searchsorted(bounds[s], x, side="right") for s in range(n_spk)])
    return obj, term_of[spk, obj]


def text_ideal(obj, term, n_obj, n_term):
    c = np.zeros((n_obj, n_term))
    np.add.at(c, (obj, term), 1)
    return c / np.maximum(c.sum(1, keepdims=True), 1)


def cond_entropy(obj, term, n_obj, n_term):
    """Empirical conditional entropy H(word | object) of the corpus, nats, averaged over sentences."""
    c = np.zeros((n_obj, n_term))
    np.add.at(c, (obj, term), 1)
    p = c / np.maximum(c.sum(1, keepdims=True), 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.where(c > 0, c * np.log(p), 0.0).sum()
    return h / c.sum()


# ---------------------------------------------------------------- between-category RSA and block permutation (section 3.4, B18d5 section 2)
def _pearson(a, b):
    a = a - a.mean()
    b = b - b.mean()
    den = math.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else 0.0


def _perm_list(K, nperm, rng):
    """If K! <= 1000, enumerate all non-identity permutations; otherwise nperm random ones. Return (list of permutations, whether exhaustive)."""
    if math.factorial(K) <= 1000:
        ident = tuple(range(K))
        return [np.array(p) for p in itertools.permutations(range(K)) if p != ident], True
    return [rng.permutation(K) for _ in range(nperm)], False


def _p_value(null, obs, exhaustive):
    c = int(np.sum(np.asarray(null) >= obs - 1e-12))
    return (c + 1) / (len(null) + 1)


class ToyTest:
    """Toy between-category RSA: representation Euclidean distance vs |x_i - x_j|, only pairs in different nominal segments; whole segments swap slots, within-segment offsets unchanged."""

    def __init__(self, K, n_obj=N_OBJ):
        self.K = K
        self.x = toy_positions(n_obj)
        self.cat = toy_nominal(K, n_obj)
        self.off = self.x - self.cat / K
        iu = np.triu_indices(n_obj, 1)
        self.iu = iu
        self.mask = self.cat[iu[0]] != self.cat[iu[1]]

    def _true(self, xp):
        return np.abs(xp[self.iu[0]] - xp[self.iu[1]])[self.mask]

    def rsa_dist(self, D):
        a = D[self.iu][self.mask] if D.ndim == 2 else D[self.mask]
        if np.ptp(a) == 0:
            return 0.0
        return _pearson(rankdata(a), rankdata(self._true(self.x)))

    def test(self, D, nperm=1000, seed=0):
        a = D[self.iu][self.mask] if D.ndim == 2 else D[self.mask]
        if np.ptp(a) == 0:
            return 0.0, 1.0
        ra = rankdata(a)
        obs = _pearson(ra, rankdata(self._true(self.x)))
        perms, ex = _perm_list(self.K, nperm, np.random.default_rng([22, 2, seed, self.K]))
        null = [_pearson(ra, rankdata(self._true(p[self.cat] / self.K + self.off))) for p in perms]
        return obs, _p_value(null, obs, ex)


class SegTest:
    """WCS between-category RSA: representation Euclidean distance vs CIELAB dE; whole segment shifted to another segment's centroid, relative positions within the segment unchanged."""

    def __init__(self, lab, seg):
        self.lab = np.asarray(lab, float)
        segs, self.si = np.unique(seg, return_inverse=True)
        self.K = len(segs)
        self.cent = np.stack([self.lab[self.si == k].mean(0) for k in range(self.K)])
        self.off = self.lab - self.cent[self.si]
        n = len(seg)
        iu = np.triu_indices(n, 1)
        self.iu = iu
        self.mask = self.si[iu[0]] != self.si[iu[1]]
        self.true0 = pdist(self.lab)[self.mask]
        self.rt0 = rankdata(self.true0)

    def _a(self, D):
        return D[self.iu][self.mask] if D.ndim == 2 else D[self.mask]

    def rsa_dist(self, D):
        a = self._a(D)
        if np.ptp(a) == 0:
            return 0.0
        return _pearson(rankdata(a), self.rt0)

    def test(self, D, nperm=1000, seed=0):
        return self.test_many([D], nperm, seed)[0]

    def test_many(self, Ds, nperm=1000, seed=0):
        """Several representations of the same language share the same set of permutations (true distances ranked only once per permutation)."""
        A = [self._a(D) for D in Ds]
        live = [i for i, a in enumerate(A) if np.ptp(a) > 0]
        R = np.stack([rankdata(A[i]) for i in live]) if live else np.zeros((0, len(self.rt0)))
        R = R - R.mean(1, keepdims=True)
        Rn = np.sqrt((R * R).sum(1))

        def stats(rt):
            rt = rt - rt.mean()
            return (R @ rt) / (Rn * np.sqrt((rt * rt).sum()))

        obs = stats(self.rt0)
        perms, ex = _perm_list(self.K, nperm, np.random.default_rng([22, 3, seed, self.K]))
        null = np.stack([stats(rankdata(pdist(self.off + self.cent[p[self.si]])[self.mask])) for p in perms]) \
            if live else np.zeros((len(perms), 0))
        out = [(0.0, 1.0)] * len(Ds)
        for j, i in enumerate(live):
            out[i] = (float(obs[j]), _p_value(null[:, j], obs[j], ex))
        return out


def edist(X):
    """Euclidean distance matrix of the representation (n x n)."""
    X = np.asarray(X, float)
    sq = (X * X).sum(1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0)
    np.fill_diagonal(d2, 0)
    return np.sqrt(d2)


# ---------------------------------------------------------------- WCS (B18d5 sections 1, 3)
HERE = os.path.dirname(os.path.abspath(__file__))
WCS_DIR = os.environ.get("E22_WCS", os.path.join(HERE, "..", "..", "data", "wcs"))


def load_lab(wcs_dir=WCS_DIR):
    lab = {}
    with open(os.path.join(wcs_dir, "cnum", "cnum-vhcm-lab-new.txt")) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            p = line.split()
            lab[int(p[0])] = (float(p[6]), float(p[7]), float(p[8]))
    return lab


def load_terms(wcs_dir=WCS_DIR):
    """{language: [(speaker, chip, word), ...]}, with "*" removed."""
    out = collections.defaultdict(list)
    path = os.path.join(wcs_dir, "extracted", "WCS-Data-20110316", "term.txt")
    with open(path, encoding="latin-1") as f:
        for line in f:
            p = line.rstrip("\r\n").split("\t")
            if len(p) < 4:
                continue
            t = p[3].strip()
            if t == "*" or t == "":
                continue
            out[int(p[0])].append((int(p[1]), int(p[2]), t))
    return out


class Lang:
    """One language: chips, words, majority terms, segments, and R/M/N corpora (sentence = (chip index, word index))."""

    def __init__(self, lid, rows, lab):
        self.lid = lid
        self.n_spk = len({r[0] for r in rows})
        self.chips = sorted({r[1] for r in rows})
        cidx = {c: i for i, c in enumerate(self.chips)}
        freq = collections.Counter(r[2] for r in rows)
        self.terms = sorted(freq)
        tidx = {t: i for i, t in enumerate(self.terms)}
        self.freq = np.array([freq[t] for t in self.terms], float)
        self.obj = np.array([cidx[r[1]] for r in rows])
        self.term = np.array([tidx[r[2]] for r in rows])
        cnt = np.zeros((len(self.chips), len(self.terms)))
        np.add.at(cnt, (self.obj, self.term), 1)
        maj = []
        for i in range(len(self.chips)):
            m = cnt[i].max()
            cand = [j for j in range(len(self.terms)) if cnt[i, j] == m]
            # ties: take the higher frequency in the whole language; if still tied, the lexicographically smaller term abbreviation
            cand.sort(key=lambda j: (-self.freq[j], self.terms[j]))
            maj.append(cand[0])
        self.maj = np.array(maj)
        self.K = len(set(maj))
        self.lab = np.array([lab[c] for c in self.chips])
        self.n_obj = len(self.chips)
        self.n_term = len(self.terms)

    def corpus(self, kind, seed=0):
        if kind == "R":
            return self.obj, self.term
        if kind == "M":
            return self.obj, self.maj[self.obj]
        if kind == "N":
            return self.obj, self.misdirect(np.random.default_rng([22, 4, seed, self.lid]))
        raise ValueError(kind)

    def misdirect(self, rng):
        """Namings that differ from the majority term are replaced by another word of the language: drawn by word frequency in the whole language, excluding only that chip's majority term."""
        t = self.term.copy()
        dev = np.where(self.term != self.maj[self.obj])[0]
        p_all = self.freq / self.freq.sum()
        for m in np.unique(self.maj[self.obj[dev]]):
            idx = dev[self.maj[self.obj[dev]] == m]
            p = p_all.copy()
            p[m] = 0
            p /= p.sum()
            t[idx] = rng.choice(self.n_term, size=len(idx), p=p)
        return t


def load_langs(lang_ids, wcs_dir=WCS_DIR):
    lab = load_lab(wcs_dir)
    terms = load_terms(wcs_dir)
    return {l: Lang(l, terms[l], lab) for l in lang_ids}


def inclusion(wcs_dir=WCS_DIR, min_spk=15, min_k=5):
    lab = load_lab(wcs_dir)
    terms = load_terms(wcs_dir)
    out = []
    for l in sorted(terms):
        L = Lang(l, terms[l], lab)
        if L.n_spk >= min_spk and L.K >= min_k:
            out.append(l)
    return out


FROZEN_LANGS = [1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 21, 22, 24, 25, 26, 27, 28, 29,
                30, 31, 33, 34, 35, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 51, 52, 53, 54, 55,
                56, 57, 58, 59, 61, 62, 63, 64, 65, 67, 68, 69, 70, 71, 72, 73, 75, 76, 79, 80, 81, 82, 84,
                85, 86, 87, 88, 89, 90, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 106, 107, 108, 109, 110]
