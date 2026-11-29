# Task: independent implementation of a frozen analysis (E37b)

You are writing an INDEPENDENT second implementation of an analysis from this written specification only. Do not look at any other code in this project (in particular nothing under ../E35, ../E36, ../E37, ../E35b). Work only inside this folder (E37b). Write your own Python code (numpy/scipy via `python3`), run it, and produce the outputs listed at the end. If anything is ambiguous, choose the most natural reading and record each choice in REPORT.md. Use your own random seeds (not 34000, 35000 or 37000).

## Question
Colour chips can be placed in CIELAB from a distance matrix between chips. We compare two reconstructions from the same k-nearest-neighbour graph: one where graph edges carry the distances ("weighted"), and one where every edge has length 1 ("hops", i.e. only who is a neighbour of whom). If the hops reconstruction is about as good as the weighted one, the distance matrix carries almost no distance information beyond its neighbourhood structure.

## Data (in ./data)
- `term.txt`: World Color Survey naming, tab-separated: language id, speaker id, chip number (1–330), term abbreviation. Term `*` (or empty) means no answer: drop it. If a speaker gave more than one answer for the same chip, keep the last one.
- `cnum-vhcm-lab-new.txt`: tab-separated, header line starts with `#`. Columns: cnum, V, H, C, MunH, MunV, L*, a*, b*. Use L*, a*, b* as each chip's CIELAB coordinates.
- `frozen.json`: the 92 languages (`languages`), settings and the frozen criteria (`criteria`, in words).
- `learner/langXXX.npz` (XXX = zero-padded language id): distance matrices between chips from a trained learner; use key `R`. Rows/columns are the chips that received at least one valid answer in that language, in chip-number order (same chip set as in step 1 below).

## Per language
1. Chips: keep only chips that received at least one valid answer in that language, in chip-number order.
2. Three distance matrices over these chips:
   - **text**: each chip's naming distribution (counts of each term over the speakers' answers for that chip, divided by the number of answers for that chip); Euclidean distance between chips' distributions.
   - **learner**: the `R` matrix from `learner/langXXX.npz`.
   - **true**: Euclidean distance between chips' CIELAB coordinates.
3. For each distance matrix D, two graph distances, both from the same k-nearest-neighbour graph with k = 8 (each chip links to its 8 nearest other chips by D; undirected: an edge exists if either chip chose the other):
   - **weighted**: edge length = D (add 1e-9 so zero-distance edges count); all-pairs shortest-path length.
   - **hops**: every edge length 1; all-pairs shortest-path length (number of edges).
   If some pairs are disconnected, set them to 1.5 × the largest finite value of that graph distance.
4. Reconstruction error for a graph distance G and anchor count k ∈ {20, 40}: classical MDS of G into 3 dimensions (B = −½ J (G∘G) J, top 3 eigenvectors scaled by sqrt of eigenvalues, negative eigenvalues set to 0); draw 50 random anchor sets of k chips (same 50 sets for all six reconstructions of the language at that k); for each set, fit a similarity transform (rotation with reflection allowed, one global scale, translation; orthogonal Procrustes with scaling) from the embedding to CIELAB on the anchors only, apply it to all chips, take the median ΔE (Euclidean in CIELAB) over non-anchor chips; the error is the median over the 50 sets.
5. Baseline (no language) for each k: for each anchor set, median ΔE between the anchors' mean CIELAB and each non-anchor chip; median over the 50 sets.

## Judgement (apply frozen.json → criteria yourself)
- Q1 (true coordinates): median over languages of true-weighted error(20) < 10; median of true-hops error(20) < 15; true-hops(20) > true-weighted(20) in ≥ 90% of languages.
- Q2 (learner): learner-hops error(20) < baseline(20) in ≥ 90% of languages.
- Q3 (learner): median over languages of (learner-hops − learner-weighted) ≤ 1.0 at k = 20 and at k = 40; and that median at k = 20 < 0.25 × median over languages of (true-hops − true-weighted) at k = 20.
- Q4 (text): median over languages of (text-hops − text-weighted) at k = 20 ≤ 1.5; and < 0.5 × the true gap median above.
- Q5: learner-hops(20) > true-hops(20) in ≥ 95% of languages.
- K7 (learner) = Q1 & Q2 & Q3 & Q5. K7_text = Q1 & Q4.

## Outputs (in this folder)
1. `results.json`: per language, the six reconstruction errors and the baseline at k = 20 and 40.
2. `judgement.json` with each criterion's numbers and pass/fail, and a printed summary.
3. `REPORT.md`: what you implemented, every interpretation choice, known-answer sanity (true-weighted error should be small, about 8 ΔE), the judgement. Return a one-paragraph completion note.
