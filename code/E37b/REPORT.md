# E37b · Independent implementation report (2026-11-25)

Written from SPEC.md only; no code or notes outside this folder were opened. `data/` untouched.
Code: `run_e37b.py` (full analysis → `results.json`, `judgement.json`); `sensitivity.py` → `sensitivity.json` (extra robustness check, not part of the frozen test).

## 1. What was implemented
1. **Data.** `term.txt` read line by line; lines with term `*` or empty are dropped; for each (language, speaker, chip) a later valid line overwrites an earlier one. CIELAB = columns 7–9 (L*, a*, b*) of `cnum-vhcm-lab-new.txt`.
2. **Chips.** Chips with ≥1 valid answer, sorted by chip number. 91/92 languages have all 330 chips; language 31 has 265. In every language the chip count matched `R`'s shape (asserted).
3. **Matrices.** text = Euclidean distance between per-chip term-proportion vectors (counts / number of valid answers for that chip); learner = `R` from the npz (symmetric to 3e-14, diagonal ~1e-7); true = Euclidean distance in CIELAB.
4. **kNN graph.** k = 8; for each chip, its 8 nearest other chips (diagonal excluded, stable argsort); edge set = A ∪ Aᵀ. weighted: edge length D + 1e-9; hops: edge length 1; all-pairs Dijkstra (`scipy.sparse.csgraph.shortest_path`). Disconnected pairs → 1.5 × largest finite value of that graph distance. (One language's text graph and one language's learner graph were disconnected; true graphs always connected.)
5. **Classical MDS.** B = −½ J (G∘G) J, top 3 eigenvectors × √λ, negative λ → 0.
6. **Anchors / Procrustes.** Per language and k ∈ {20, 40}: 50 anchor sets drawn without replacement with `np.random.default_rng(812000 + 1000·lang + k)` (own seed); the same 50 sets used for all six reconstructions and the baseline. Similarity transform = orthogonal Procrustes with one global scale (s = trace(Σ)/‖X̃‖², reflection allowed) + translation, fit on anchors only, applied to all chips; median ΔE over non-anchor chips; error = median over the 50 sets.
7. **Baseline.** Per set: median ΔE from the anchors' mean CIELAB to every non-anchor chip; median over 50 sets.

## 2. Interpretation choices
1. "Keep the last answer" vs `*`: `*` lines are dropped *before* deduplication, so a later `*` does not erase an earlier valid answer. Moot here: the 92 languages contain no duplicate (speaker, chip) lines.
2. Ties in kNN: broken by chip order (stable argsort). This matters for the text matrix (many chips have identical naming distributions; in ~49% of rows the 8th and 9th distances tie). Checked with random tie-breaking in §4 — conclusion unchanged.
3. "Median over languages of (hops − weighted)" = median of per-language differences (not difference of medians).
4. Edge weights use ½(D + Dᵀ) (D is already symmetric; only removes float noise).
5. "Largest finite value" for disconnected pairs = over the whole graph-distance matrix of that graph.
6. Anchor sets are seeded per language and k, so they are reproducible and independent of processing order.

## 3. Known-answer sanity
True-coordinate reconstruction behaves as expected: median true-weighted error(20) = **8.13 ΔE** (per-language range 7.8–8.4), true-hops(20) = 11.91 ΔE, hops worse than weighted in 100% of languages. Baseline(20) median = 46.1 ΔE.

## 4. Judgement (judgement.json)
| Criterion | Numbers | Pass |
|---|---|---|
| Q1 | true-weighted median 8.13 < 10; true-hops median 11.91 < 15; hops > weighted in 100% (≥ 90%) | **pass** |
| Q2 | learner-hops(20) < baseline(20) in 100% of languages (learner-hops median 30.08, baseline 46.08) | **pass** |
| Q3 | learner gap median 0.208 (k=20), 0.194 (k=40), both ≤ 1.0; true gap median 3.780, 0.25× = 0.945 > 0.208 | **pass** |
| Q4 | text gap median **1.845 > 1.5** (fail); 1.845 < 0.5 × 3.780 = 1.890 (pass, narrowly) | **fail** |
| Q5 | learner-hops(20) > true-hops(20) in 100% (≥ 95%) | **pass** |
| **K7** (learner) | Q1 & Q2 & Q3 & Q5 | **PASS** |
| **K7_text** | Q1 & Q4 | **FAIL** |

Supporting medians (k = 20): learner weighted 29.99 / hops 30.08; text weighted 29.07 / hops 32.04; true weighted 8.13 / hops 11.91. At k = 40: learner weighted 29.36 / hops 29.37.

Sensitivity (sensitivity.json, not part of the frozen test): with a second anchor seed (555000+…) and, for text, random kNN tie-breaking, the medians are text gap 1.95 (seed 2) / 1.86 (random ties), learner gap 0.163 (k=20) / 0.138 (k=40), true gap 3.83. The text-side Q4 failure (> 1.5) and the learner-side pass are both robust; the second half of Q4 (< 0.5 × true gap) is marginal and flips under seed 2 (1.95 > 1.91).

## 5. Completion note
K7 (learner) passes: the learner's hops and weighted reconstructions are nearly identical (median gap 0.21 ΔE at k = 20, 0.19 at k = 40, versus 3.78 for true coordinates). K7_text fails on Q4's absolute threshold (median text gap 1.85 > 1.5 ΔE) and is only barely below half the true gap. Sanity holds (true weighted 8.13 ΔE, true hops 11.91 ΔE).
