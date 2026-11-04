"""E12 · independent implementation of the WCS confirmation experiment: data, corpora, text ideal, between-category RSA, and block permutation.

Written only from B18d6, B18d5, B18b1 §4, and paper §3.3–3.4.
"""
import itertools
import math
import os
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.normpath(os.path.join(HERE, "..", "..", "data", "wcs"))
DATA = os.environ.get("E12_DATA", DEFAULT_DATA)
TERM_TXT = os.path.join(DATA, "extracted", "WCS-Data-20110316", "term.txt")
LANG_TXT = os.path.join(DATA, "extracted", "WCS-Data-20110316", "lang.txt")
CNUM_TXT = os.path.join(DATA, "cnum", "cnum-vhcm-lab-new.txt")

N_CHIPS = 330
MIN_SPEAKERS = 15
MIN_K = 5
N_RANDOM_PERMS = 1000
EXHAUSTIVE_MAX = 1000          # exhaustive when K! ≤ 1000
N_NEIGHBORS = 6                # number of nearest neighbors for the shift type
N_TEXT_DRAWS = 20              # number of N, N′ draws in the text ideal


# ---------------------------------------------------------------- data

def load_lab():
    """Returns a (330, 3) array; row i is the CIELAB of WCS chip i+1."""
    lab = np.full((N_CHIPS, 3), np.nan)
    with open(CNUM_TXT) as f:
        next(f)
        for line in f:
            a = line.split()
            lab[int(a[0]) - 1] = [float(a[6]), float(a[7]), float(a[8])]
    assert not np.isnan(lab).any()
    return lab


def load_terms():
    """{language number: [(speaker, chip (0-based), term), ...]}, with "*" removed."""
    rows = defaultdict(list)
    with open(TERM_TXT) as f:
        for line in f:
            a = line.rstrip("\n").split("\t")
            if a[3] == "*":
                continue
            rows[int(a[0])].append((int(a[1]), int(a[2]) - 1, a[3]))
    return dict(rows)


def load_lang_names():
    names = {}
    with open(LANG_TXT, encoding="latin-1") as f:
        for line in f:
            a = line.rstrip("\n").split("\t")
            names[int(a[0])] = a[1]
    return names


class Language:
    """Naming data, majority terms, categories, and between-category pairs of one language."""

    def __init__(self, lnum, namings, lab):
        self.lnum = lnum
        self.namings = namings                       # [(s, c, t)]
        self.speakers = sorted(set(s for s, _, _ in namings))
        self.term_freq = Counter(t for _, _, t in namings)
        self.terms = sorted(self.term_freq)          # vocabulary: terms that occur in R
        self.tidx = {t: i for i, t in enumerate(self.terms)}
        by_chip = defaultdict(Counter)
        for _, c, t in namings:
            by_chip[c][t] += 1
        self.chips = np.array(sorted(by_chip))       # chips with at least one response
        self.n_missing_chips = N_CHIPS - len(self.chips)
        self.majority = {}
        self.n_tied = 0
        for c in self.chips:
            cnt = by_chip[c]
            top = max(cnt.values())
            cands = [t for t in cnt if cnt[t] == top]
            if len(cands) > 1:
                self.n_tied += 1
            # ties: higher language-wide frequency wins; remaining ties: alphabetical by term abbreviation
            self.majority[c] = sorted(cands, key=lambda t: (-self.term_freq[t], t))[0]
        seg_terms = sorted(set(self.majority.values()))
        self.seg_of_term = {t: k for k, t in enumerate(seg_terms)}
        self.K = len(seg_terms)
        self.seg = np.array([self.seg_of_term[self.majority[c]] for c in self.chips])
        self.lab = lab[self.chips]
        n = len(self.chips)
        iu, ju = np.triu_indices(n, 1)
        keep = self.seg[iu] != self.seg[ju]
        self.pi, self.pj = iu[keep], ju[keep]        # between-category pairs (indices into self.chips)
        self.row_of_chip = {c: i for i, c in enumerate(self.chips)}

    @property
    def n_speakers(self):
        return len(self.speakers)

    # -------------------------------------------------- departure types

    def deviation_types(self):
        """Return 'none' / 'shift' / 'merge' / 'jump' for each naming (B18b1 §4.3)."""
        used = defaultdict(set)
        for s, _, t in self.namings:
            used[s].add(t)
        # for each chip, the 6 nearest chips in CIELAB (among answered chips, excluding itself)
        d = np.linalg.norm(self.lab[:, None, :] - self.lab[None, :, :], axis=-1)
        np.fill_diagonal(d, np.inf)
        nn = np.argsort(d, axis=1, kind="stable")[:, :N_NEIGHBORS]
        nb_terms = {}
        for i, c in enumerate(self.chips):
            nb_terms[c] = {self.majority[self.chips[j]] for j in nn[i]}
        out = []
        for s, c, t in self.namings:
            m = self.majority[c]
            if t == m:
                out.append("none")
            elif m not in used[s]:
                out.append("merge")
            elif t in nb_terms[c]:
                out.append("shift")
            else:
                out.append("jump")
        return out


def select_languages(lab=None):
    lab = load_lab() if lab is None else lab
    rows = load_terms()
    langs = []
    for L in sorted(rows):
        lang = Language(L, rows[L], lab)
        if lang.n_speakers >= MIN_SPEAKERS and lang.K >= MIN_K:
            langs.append(lang)
    return langs


# ---------------------------------------------------------------- corpora

def corpus_R(lang):
    return list(lang.namings)


def corpus_M(lang):
    return [(s, c, lang.majority[c]) for s, c, _ in lang.namings]


def scramble(lang, namings, rng):
    """Construction of N: each naming that departs from the majority term gets another term of the language.

    Drawn by language-wide term frequency in this corpus, excluding the chip's majority term; chip and speaker unchanged.
    """
    freq = Counter(t for _, _, t in namings)
    terms = sorted(freq)
    w = np.array([freq[t] for t in terms], float)
    tpos = {t: i for i, t in enumerate(terms)}
    out = []
    for s, c, t in namings:
        m = lang.majority[c]
        if t == m:
            out.append((s, c, t))
            continue
        ww = w.copy()
        if m in tpos:
            ww[tpos[m]] = 0.0
        ww /= ww.sum()
        out.append((s, c, terms[rng.choice(len(terms), p=ww)]))
    return out


def corpus_N(lang, rng):
    return scramble(lang, corpus_R(lang), rng)


def corpus_without(lang, kind):
    """Revert one departure type to the majority term (kind is 'merge', 'shift', or 'jump')."""
    types = lang.deviation_types()
    return [(s, c, lang.majority[c]) if ty == kind else (s, c, t)
            for (s, c, t), ty in zip(lang.namings, types)]


def corpus_Rp(lang):
    return corpus_without(lang, "merge")


def corpus_Np(lang, rng):
    return scramble(lang, corpus_Rp(lang), rng)


def text_ideal(lang, namings):
    """p(term|chip) for each chip; rows in the order of lang.chips."""
    P = np.zeros((len(lang.chips), len(lang.terms)))
    for _, c, t in namings:
        P[lang.row_of_chip[c], lang.tidx[t]] += 1
    P /= P.sum(axis=1, keepdims=True)
    return P


# ---------------------------------------------------------------- RSA and block permutation

def pair_dists(X, pi, pj):
    return np.linalg.norm(X[pi] - X[pj], axis=-1)


def _centered_ranks(d):
    r = rankdata(d)
    r = r - r.mean()
    nrm = math.sqrt(float(r @ r))
    return None if nrm == 0 else r / nrm


def block_perms(K, seed):
    """Block permutations (identity excluded): exhaustive if K! ≤ 1000, otherwise 1000 distinct random ones."""
    if math.factorial(K) <= EXHAUSTIVE_MAX:
        perms = [p for p in itertools.permutations(range(K)) if list(p) != list(range(K))]
        return np.array(perms), True
    rng = np.random.default_rng(seed)
    ident, seen, perms = tuple(range(K)), set(), []
    while len(perms) < N_RANDOM_PERMS:
        p = tuple(int(v) for v in rng.permutation(K))
        if p != ident and p not in seen:
            seen.add(p)
            perms.append(p)
    return np.array(perms), False


class PermTester:
    """Between-category RSA for one language; all representations share the same set of permuted true-distance ranks."""

    def __init__(self, lang, perm_seed=None):
        self.lang = lang
        seed = 12_000 + lang.lnum if perm_seed is None else perm_seed
        self.perms, self.exhaustive = block_perms(lang.K, seed)
        X, g = lang.lab, lang.seg
        C = np.stack([X[g == k].mean(0) for k in range(lang.K)])
        self.true_r = _centered_ranks(pair_dists(X, lang.pi, lang.pj))
        self.null_r = np.empty((len(self.perms), len(lang.pi)), np.float32)
        for b, p in enumerate(self.perms):
            Xp = X - C[g] + C[p[g]]
            self.null_r[b] = _centered_ranks(pair_dists(Xp, lang.pi, lang.pj))

    def rsa_from_pairdist(self, d, with_p=True):
        r = _centered_ranks(d)
        if r is None:                      # all representation distances equal: record 0, p = 1
            return 0.0, (1.0 if with_p else None)
        obs = float(r @ self.true_r)
        if not with_p:
            return obs, None
        null = self.null_r @ r.astype(np.float32)
        p = (int(np.sum(null >= obs - 1e-6)) + 1) / (len(null) + 1)
        return obs, p

    def rsa(self, rep, with_p=True):
        """rep: representation matrix with rows in the order of lang.chips."""
        return self.rsa_from_pairdist(pair_dists(rep, self.lang.pi, self.lang.pj), with_p)

    def rsa_from_distmat(self, D, with_p=True):
        """D: (n, n) distance matrix, rows and columns in the order of lang.chips."""
        return self.rsa_from_pairdist(D[self.lang.pi, self.lang.pj], with_p)


def distmat(rep):
    rep = np.asarray(rep, np.float64)
    return np.linalg.norm(rep[:, None, :] - rep[None, :, :], axis=-1)
