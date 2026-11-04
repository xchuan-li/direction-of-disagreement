# The Direction of Disagreement

Code and summary-level results for

> Xiaochuan Li. *The Direction of Disagreement: What Departures from the Majority Term Teach a Text-Only Learner.*
> Preprint, 2026.

Speakers of one language draw category boundaries in slightly different places, so a chip that most speakers
call *green* is called *blue* by some. The paper shows that, for a learner who meets only the names, the direction
of these departures records which categories are neighbors. The experiments train small language models on
naming sentences only, in an artificial language with a known scale and in 92 languages of the World Color Survey.

This repository contains the code, the frozen pass criteria, checksums and summary-level results for every
experiment in the paper. Raw model states and corpora are not included: every corpus is regenerated from its
seed, and the naming data are downloaded from their public sources.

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

## Map from the paper to the code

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
