# The Direction of Disagreement / What Mary Knows

Code and summary-level results for two versions of one project:

> Xiaochuan Li. *What Mary Knows: Separating Conceptual Understanding from Conceptual Relations through Language.*
> Preprint, November 2026. (Current version.)

> Xiaochuan Li. *The Direction of Disagreement: What Departures from the Majority Term Teach a Text-Only Learner.*
> Preprint, November 2026. (Earlier version.)

Small language models are trained from scratch on color naming responses from single languages of the World
Color Survey; they read which words speakers use for each chip but never see the chips. The current version asks
which relations between colors naming provides and such a learner can acquire (adjacency, including a hue circle,
but only rough distances) and shows that adjacency comes from which neighboring terms minority
responses use.

This repository contains the code, the frozen pass criteria, checksums and summary-level results for every
experiment in both versions. Raw model states and corpora are not included: every corpus is regenerated from its
seed, and the naming data are downloaded from their public sources.

## Map from *What Mary Knows* to the code

| Paper | Reference implementation | Independent implementation |
|---|---|---|
| Method, measures (color-circle score, loop closure, local ordering, anchor reconstruction); exploration | `E34/e34.py` | - |
| Results: adjacency, and the redirected (N) and modal (M) corpora at the chip level (frozen criteria) | `E35/e35.py` (direct naming statistics), `E35/lm/` and `E35/analyze_model.py` (learners), `E35/judge.py` | `E35b/` (analysis only; training code shared) |
| Results: distance beyond adjacency (adjacency-only baseline, frozen criteria) | `E37/e37.py` (exploration: `E36/e36.py`) | `E37b/` |
| Results: calibration of the adjacency-only comparison (noisy actual colors) | `E38/e38.py` | - |
| Results: floor of the color-circle score (modal categories only) | `E36/e36b.py` | - |
| Results: category level, R vs N and M (Figure 3) | `E11/` | `E12/` |
| Results: concentration-preserving control | `E30/concentration.py` | - |
| Results: artificial languages (Table 1) | `E06/`, `E01/` | `E07/` |
| Results: other learners (Appendix C) | `E19/`, `E20/` | `E22/` |
| Appendix A, formal statement | `E17/theory_check.py`, `E31/noise_check.py` | `E18/` |
| Figures 1-3 | `figs/paper_figs_1127.py`, `figs/wcs_strip.py` | - |

Files named `*_kat.json` are known-answer tests run on the first five languages before each full run. The map for the earlier version follows below.

## How the experiments were run

Each claim went through the same steps.

1. **Exploration** on seeds that are not used later.
2. **Frozen criteria.** The claims, pass thresholds and analysis code were written down before the
   confirmatory run (`frozen.json`, `judge.py`); `SHA256SUMS` records the code that ran.
3. **Confirmation** on new seeds, judged only by the frozen script.
4. **Independent reimplementation.** A second implementation, written from the written specification of the
   computations without access to the reference code or results, ran the same seeds. A result counts as
   confirmed only if both implementations reach the same verdict on every criterion; effect sizes are reported
   as the range across the two.

Comments, docstrings and printed messages were translated into English for this release after the runs.
The program logic is unchanged, but for this reason the checksums in `SHA256SUMS` match the files as they
ran, not the translated files here, and job scripts that verify `SHA256SUMS` before running (for example
`code/E20/submit.sh`) will report a mismatch; skip that check or regenerate the file with `sha256sum`.
In `code/E12` the departure types are named `shift`, `merge` and `jump`.

## Map from *The Direction of Disagreement* to the code

| Paper | Reference implementation | Independent implementation |
|---|---|---|
| Sec. 3, Proposition 1 (numerical check, Appendix A) | `E17/theory_check.py` | `E18/` |
| Sec. 3.2, listener's cost | `E03/tradeoff.py` | `E18/` |
| Sec. 3.2, speakers who misperceive the objects | `E31/noise_check.py` | `E18/e32_*.py` |
| Sec. 4, Experiment 1: language, learner, between-category RSA | `E01/` | `E07/` |
| Sec. 4, Table 1 and Figure 2 (frozen run and judge) | `E06/` | `E07/` |
| Sec. 4, spectral seriation of the co-naming table | `E24/seriation.py` | `E22/e24_seriation.py` |
| Sec. 5, Experiment 2: text ideal (specified before download) | `E10/wcs_explore.py` | `E12/` |
| Sec. 5, Table 2 and Figure 3: corpora R, N, M, R′, N′ | `E11/` (`wcs_common.py`, `wcs_lm.py`, `judge.py`) | `E12/` |
| Sec. 5, concentration-preserving control (descriptive) | `E30/concentration.py` | - |
| Sec. 5, pooled cross-language reference (descriptive) | `E13/pooled.py` | - |
| Sec. 6, Experiment 3: probability and quantity words | `E21/` | `E22/e21_*.py` |
| Sec. 6, Experiment 4: other learners trained from scratch | `E19/` | `E22/e19_*.py`, `E22/batched.py` |
| Sec. 6, Experiment 4: Pythia-160M | `E20/` | `E22/plm.py`, `E22/e20_analyze.py` |
| Sec. 6, Experiment 5: real English size words | `E27/` | `E22/e28_*.py` |
| Appendix C, held-out comparatives | `E08/` | `E09/` |
| Figures | `figs/make_figs.py`, `figs/concept*.py` | - |

`MANIFEST.json` lists the role of every folder.

## Data

- **World Color Survey** (Cook, Kay & Regier, 2005). Download `WCS-Data-20110316.zip` and
  `cnum-vhcm-lab-new.txt` from the WCS data page (https://linguistics.berkeley.edu/wcs/data.html), unzip the
  archive into `data/wcs/extracted/` and put the coordinate table in `data/wcs/cnum/`, or set `WCS_DATA` to
  that folder.
- **Probability and quantity words** (van Tiel, Sauerland & Franke, 2022; van Tiel, Franke & Sauerland, 2021).
  The authors deposited the data on OSF without a licence, so the data are not redistributed here. Download
  `codedResults.csv` (Exp. 1) and `cleanedResults.csv` (Exp. 2) from https://osf.io/khf3n/ and `exp1a.csv`
  from https://osf.io/hsytk/, and save them in `data/vantiel/osf/` as `khf3n_exp1_codedResults.csv`,
  `khf3n_exp2_cleanedResults.csv` and `hsytk_exp1a.csv`. `E21/frozen.json` lists their SHA-256 hashes, and
  `e21.py` checks them.
- **Pythia-160M** (Biderman et al., 2023): Hugging Face `EleutherAI/pythia-160m`, revision
  `50f5173d932e8e61f858120bcb800b97af589f46`.

## Environment

Python 3.11, PyTorch 2.x, transformers 5.x, NumPy, SciPy, Matplotlib. The artificial-language and color runs
used one NVIDIA A40 per eight processes; the seriation baseline and the theory checks run on a CPU in seconds.
Job scripts (`*.sh`, `*.sbatch`) are written for a Slurm cluster; set `$SCRATCH` to the folder that holds the
Python environment.

## Reproducing a verdict

Each confirmatory folder contains `frozen.json` (criteria), `judge.py` (the frozen judge) and the summary of the
run. For example, `python3 code/E19/judge.py code/E19/results/<job>/all.jsonl` prints every criterion with its
value and verdict.

## License

The code is released under the MIT License (see `LICENSE`). The data belong to their original authors.
