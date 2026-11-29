# Task: independent implementation of a frozen analysis (E35b)

You are writing an INDEPENDENT second implementation of an analysis from this written specification only. Do not look for any other implementation. Work only inside the current folder. Write your own Python code (numpy/scipy available via `python3`), run it, and produce the outputs listed at the end. If anything is ambiguous, choose the most natural reading, and record each choice in REPORT.md.

## Data (in ./data)
- `term.txt`: World Color Survey naming, tab-separated: language id, speaker id, chip number (1–330), term abbreviation. The term `*` (or empty) means no answer: drop it. If a speaker gave more than one answer for the same chip, keep the last one.
- `lang.txt`: language id and name (only for labels).
- `cnum-vhcm-lab-new.txt`: tab-separated, header line starts with `#`. Columns: cnum, V (lightness row letter), H (hue column; 0 = achromatic, 1–40 chromatic hue columns that wrap around: 40 is adjacent to 1), C, MunH, MunV, L*, a*, b*. Use L*, a*, b* as each chip's CIELAB coordinates.
- `frozen.json`: the 92 languages to analyse (`languages`), settings (`ks`, `knn`, `n_draws`, `anchor_draws`, `adjacent_dE_threshold`) and the frozen judgement criteria (`criteria`).

## Per language
1. Chips: keep only chips that received at least one valid answer in that language (in chip-number order).
2. Naming distribution ("text ideal") of chip c: the vector of counts of each term over the speakers' answers for c, divided by the number of answers for c.
3. Majority term of a chip: the term with the most answers for that chip; break ties by the term's total frequency in the whole language (more frequent wins).
4. Corpora (each gives a set of naming answers, from which naming distributions are recomputed):
   - **R**: the real answers.
   - **M**: every answer replaced by its chip's majority term.
   - **N** ("misdirected"): every answer that differs from its chip's majority term (a "departure") is replaced by a term drawn at random from the language's terms with probability proportional to each term's total answer count in the language, excluding that chip's majority term. Answers equal to the majority term stay. Do 20 independent draws; report metrics averaged over the 20 draws.
   - **rand**: each chip represented by a 10-dimensional standard-normal random vector (instead of a naming distribution); 20 draws, metrics averaged.
   - **true**: each chip represented by its true CIELAB coordinates (known-answer check).
5. Text distance D_T(c,c'): Euclidean distance between the two chips' representations. Perceptual distance D_P: Euclidean distance in CIELAB (ΔE*ab).
6. Graph distance G: build a k-nearest-neighbour graph on D_T with k = 8 (each chip links to its 8 nearest other chips; edge weight = D_T + 1e-9 so that zero-distance edges still count; make it undirected: an edge exists if either chip chose the other). G = all-pairs shortest-path length. If some pairs are disconnected, set them to 1.5 × the largest finite G.

## Analysis A (order by distance range)
Over all unordered chip pairs, split pairs into three equal-count bins by D_P (near: D_P ≤ 1/3 quantile; mid; far: > 2/3 quantile). Report Spearman(D_T, D_P) on all pairs (`A_all_direct`), Spearman(G, D_P) on all pairs (`A_all_geo`) and Spearman(D_T, D_P) on near pairs (`A_near_direct`). If D_T is constant on a bin, the correlation is 0.

## Analysis B (hue circle)
Only chromatic chips (H ≥ 1). For hue columns a ≠ b, Dh[a,b] = mean over lightness rows V of G between chip (V,a) and chip (V,b), over rows where both chips are present. Using the upper triangle of Dh (finite entries): circle score `B_circle_score` = Spearman(Dh, circular column distance min(|a−b|, 40−|a−b|)) − Spearman(Dh, linear column distance |a−b|). Closure ratio `B_closure` = Dh[40,1] / median over h = 1..40 of Dh[h, h+20 (wrapping)].

## Analysis C (anchors)
1. Embed with classical MDS in 3 dimensions: B = −½ J (G∘G) J with J the centring matrix; take the top 3 eigenvectors scaled by the square roots of their eigenvalues (negative eigenvalues set to 0).
2. For each k in {4, 6, 10, 20, 40}: draw 50 random anchor sets of k chips (without replacement). Within a language, use the same 50 anchor sets for every corpus (R, M, N draws, rand draws, true).
3. For each anchor set: fit a similarity transform from the embedding to CIELAB on the anchors only — rotation (reflection allowed), one global scale, translation (orthogonal Procrustes with scaling). Apply it to all chips. Error = median ΔE between mapped and true CIELAB over the non-anchor chips. Baseline (no language) = median ΔE between the anchors' mean CIELAB and each non-anchor chip.
4. Report, per k, the median over the 50 anchor sets: `C_err` (embedding of G), `C_err_direct` (same but MDS of D_T instead of G), `C_base` (baseline).

## Known-answer checks (run first, report in REPORT.md)
true CIELAB: C_err_direct ≈ 0; circle score clearly positive and closure near 0. rand: circle ≈ 0, closure ≈ 1, C_err not better than baseline. M: worse than R on C.

## Outputs
1. `results.json`: {"res": [ {"lang": id, "R": {...}, "N": {...}, "M": {...}, "rand": {...}, "true": {...}} , ... ]} where each corpus dict has keys `A_all_direct`, `A_all_geo`, `A_near_direct`, `B_circle_score`, `B_closure`, `C_err`, `C_base`, `C_err_direct`; the three C entries are dicts keyed by k as strings ("4","6","10","20","40").
2. `judgement.json` and a printed summary: apply `frozen.json` → `criteria` for kind "text" yourself (your own code): V1 (true), V2 (rand; base20 = median over languages of R's C_base at k=20), T1 (R−N circle score; N−R closure: median > 0, fraction of languages positive ≥ threshold, one-sided Wilcoxon signed-rank p < .01), T2 (R−N A_near_direct), M1 (fraction of languages with R's C_err(20) < its C_base(20); N−R C_err(20)), M2 (fraction of languages with R's C_err(40) > 6.6; median over languages of (R C_err(10) − R C_err(40)) / (R C_err(40) − true C_err(40))). Claims: K5 = V1 & V2 & T1 & T2; K6 = V1 & V2 & M1 & M2.
3. `REPORT.md`: what you implemented, every interpretation choice, the known-answer results and the judgement. Return a one-paragraph completion note.

Use your own random seeds (do not use 34000 or 35000).
