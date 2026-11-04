"""E22 · E21 re-check: probability words (2022 Exp. 1) and quantity words (2021 Exp. 1a) of van Tiel et al.: read data, build categories, R/N/M.

Written only from B18d9 section 4 and section 6 item 4 (execution details). Data are read locally only and not copied.
"""
import collections
import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OSF = os.environ.get("E21_OSF", os.path.join(HERE, "..", "..", "data", "vantiel", "osf"))
EXCLUDE_2021 = {"56", "173", "15", "236"}
DROP_PATTERNS_2021 = {"all, none", "all", "none", "some"}


def _rows(fn):
    with open(os.path.join(OSF, fn), newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


class Data:
    """One dataset: each kept answer = (speaker, stimulus index, word index); stimulus positions; majority terms and categories."""

    def __init__(self, name, spk, stim_val, word, position_of):
        self.name = name
        self.stims = sorted(set(stim_val))
        sidx = {v: i for i, v in enumerate(self.stims)}
        freq = collections.Counter(word)
        self.words = sorted(freq)
        widx = {w: i for i, w in enumerate(self.words)}
        self.freq = np.array([freq[w] for w in self.words], float)
        spk_ids = sorted(set(spk))
        self.spk_ids = spk_ids
        pidx = {p: i for i, p in enumerate(spk_ids)}
        self.spk = np.array([pidx[p] for p in spk])
        self.obj = np.array([sidx[v] for v in stim_val])
        self.term = np.array([widx[w] for w in word])
        self.pos = np.array([position_of(v) for v in self.stims], float)
        self.n_obj, self.n_term, self.n_spk = len(self.stims), len(self.words), len(spk_ids)
        cnt = np.zeros((self.n_obj, self.n_term))
        np.add.at(cnt, (self.obj, self.term), 1)
        self.cnt = cnt
        maj = []
        for i in range(self.n_obj):
            m = cnt[i].max()
            cand = [j for j in range(self.n_term) if cnt[i, j] == m]
            cand.sort(key=lambda j: (-self.freq[j], self.words[j]))  # ties: higher total frequency in the full data, then alphabetical
            maj.append(cand[0])
        self.maj = np.array(maj)
        self.K = len(set(maj))

    def misdirect(self, rng, term=None):
        """For every answer that differs from the majority term of its stimulus, redraw a word by total frequency in the full data (excluding that stimulus's majority term)."""
        term = self.term if term is None else term
        t = term.copy()
        dev = np.where(term != self.maj[self.obj])[0]
        p_all = self.freq / self.freq.sum()
        for m in np.unique(self.maj[self.obj[dev]]):
            idx = dev[self.maj[self.obj[dev]] == m]
            p = p_all.copy()
            p[m] = 0
            t[idx] = rng.choice(self.n_term, size=len(idx), p=p / p.sum())
        return t

    def majority(self):
        return self.maj[self.obj]

    def ideal(self, term):
        c = np.zeros((self.n_obj, self.n_term))
        np.add.at(c, (self.obj, term), 1)
        return c / c.sum(1, keepdims=True)


def load_2022(min_count=50):
    rows = _rows("khf3n_exp1_codedResults.csv")
    c = collections.Counter(r["response"] for r in rows)
    vocab = {w for w, n in c.items() if n >= min_count} | {"certain", "impossible"}
    keep = [r for r in rows if r["response"] in vocab]
    d = Data("prob2022", [r["expId"] for r in keep], [int(r["probability"]) for r in keep],
             [r["response"] for r in keep], lambda v: float(v))
    d.info = dict(rows_all=len(rows), rows_kept=len(keep), vocab=sorted(vocab), n_vocab=len(vocab),
                  speakers=d.n_spk, stimuli=d.n_obj, K=d.K)
    return d


def quantifiers_2021(rows, min_count=50):
    """17 quantity words: expressions occurring >= 50 times in CODE.L2 over the full data, excluding numbers (N) and missing (na)."""
    c = collections.Counter(r["CODE.L2"] for r in rows)
    return sorted(w for w, n in c.items() if n >= min_count and w not in ("N", "na"))


def load_2021():
    rows = _rows("hsytk_exp1a.csv")
    Q = set(quantifiers_2021(rows))
    assert len(Q) == 17, sorted(Q)
    rows1 = [r for r in rows if r["SUBJECT"] not in EXCLUDE_2021]
    by = collections.OrderedDict()
    for r in rows1:  # in file row order
        by.setdefault(r["SUBJECT"], []).append(r)
    drop = set()
    for s, rs in by.items():
        words = ["NA" if r["CODE.L2"] == "na" else r["CODE.L2"] for r in rs]
        n_in = sum(w in Q for w in words)
        uniq = list(dict.fromkeys(words))
        if n_in < 2 or ", ".join(uniq) in DROP_PATTERNS_2021:
            drop.add(s)
    keep = [r for r in rows1 if r["SUBJECT"] not in drop and r["CODE.L2"] in Q]
    d = Data("quant2021", [r["SUBJECT"] for r in keep], [int(r["DOTS"]) // 10 for r in keep],
             [r["CODE.L2"] for r in keep], lambda b: (b + 0.5) * 10)
    d.info = dict(rows_all=len(rows), subjects_all=len({r["SUBJECT"] for r in rows}),
                  excluded_listed=sorted(EXCLUDE_2021 & {r["SUBJECT"] for r in rows}),
                  dropped_by_clean=len(drop), rows_kept=len(keep), quantifiers=sorted(Q),
                  speakers=d.n_spk, stimuli=d.n_obj, K=d.K)
    return d


def exp2_errors():
    rows = _rows("khf3n_exp2_cleanedResults.csv")
    p = np.array([int(r["probability"]) for r in rows])
    e = np.array([int(r["estimate"]) for r in rows]) - p
    return p, e
