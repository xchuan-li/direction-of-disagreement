# E35b independent reimplementation: report

The subagent's file tool refused to write report files, so the main session saved its completion message as this
file without changing any numbers or choices. (Translated into English for this release.)

- Implementation: `analysis.py` (8 processes, about 2 minutes) writes `results.json`; `judge.py` (the subagent's own
  code) applies the text criteria in `frozen.json` and writes `judgement.json`.
- Isolation: the subagent reported that it only read and wrote files in its working folder and did not open,
  search or read any file outside it, and did not use memory or project knowledge to reconstruct the other
  implementation.
- Known answers: true colours give C_err_direct about 3e-14, circle score 0.235, closure 0.057; random gives circle
  0.003, closure 1.000, C_err(20) 49.4 >= baseline 46.15; M is worse than R on C by 10.1-10.4 Delta E.
- Verdict: V1, V2, T1, T2, M1, M2 all pass; K5 and K6 hold. T1 circle R-N median 0.087, 94.6% positive; closure N-R
  median 0.086, 95.7%; T2 near ordering 100%; M1 below baseline 100%, N-R 98.9%; M2 above 6.6 in 100%,
  improvement ratio 0.114.
- R medians: circle 0.197, closure 0.144; C_err at k = 4/6/10/20/40 is 40.4/34.2/30.7/29.1/28.5.
- Interpretation choices listed by the subagent: ties for the modal term are finally broken by alphabetical order
  of the abbreviation; a term drawn for N may equal the original departing term; seed default_rng([777123, lang]);
  kNN ties are broken by stable sorting on chip number; for N and rand, each draw builds its own graph and MDS and
  the measures are averaged over 20 draws, with C taken as the median over 50 anchor sets and then averaged over the
  20 draws; tertiles use numpy's default linear interpolation; Spearman is set to 0 when either vector is constant
  or NaN; the closure denominator is the median over the 40 values Dh[h, h+20], taken literally; Procrustes uses
  Umeyama without a determinant correction (reflections allowed), and degenerate anchors map to the anchor mean;
  V1 and V2 take medians across languages; "positive fraction" means strictly greater than 0; Wilcoxon drops zero
  differences by default; the M2 denominator uses the graph version of C_err(40) for true colours.
