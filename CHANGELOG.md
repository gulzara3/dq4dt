# Changelog

## 2.0.1 (2026-12-18)

Documentation release. No code path, result table or figure of release 2.0.0 is changed.

- `README.md`: Zenodo DOI added, test count corrected to 43, and a note on which operators the package module
  `dq4dt/injectors.py` holds.
- `CITATION.cff`: description and concept DOI added.
- `ANALYSIS_PLAN.md`: the commit identifiers quoted in Amendment 2 are updated. The history of the repository
  was rewritten on 18 December 2026. This replaced the author e-mail addresses and changed every commit
  identifier. Author dates, commit subjects and file contents are unchanged.
- `results/README.md`: notes on the set labels of `T_R9b_signature_sign_tests` and on the commit recorded in
  `summary.json`.

## 2.0.0 (2026-12-18)

Release that accompanies the first revision of the manuscript (TR-2026-1676.R1).

Added
- `notebooks/DQ4DT_revision_experiments.ipynb`: all experiments of the revision. Four C-MAPSS subsets and
  N-CMAPSS DS02, eight seeds, fine severity grids, sensor-level injection, continuous breakpoint estimation
  with existence tests, four interval constructions, deep ensembles, MC dropout, alternative imputers,
  mask-aware training, a decision-level analysis, the six-estimator monitor and its validation.
- `ANALYSIS_PLAN.md`: hypotheses, estimators and decision rules, with two amendments. The file was first
  committed as `docs/analysis_plan_TR-2026-1676.md` and is moved to the repository root in this release.
- `results/`: every table of the revised paper and the run summary.
- `figures/`: figures named after their numbers in the revised manuscript.
- `scripts/make_fig1_framework.py`: draws Fig. 1 of the revised manuscript from the FD001 files and two result tables.
- `scripts/make_revision_figures.py`: draws Figs. 5 and 6 of the revised manuscript.

Fixed
- `dq4dt/data.py`: sensor and operating-setting columns are cast to float on load. Under recent pandas
  versions the 1.0.0 loader failed on the six-regime subsets FD002 and FD004.
- `dq4dt/data.py`: operating settings are scaled with training bounds for every partition. Release 1.0.0
  scaled the test file with its own bounds. The seed-mean RMSE changes by less than 0.1 cycles.
- `CITATION.cff`: the author of the preferred citation is corrected.
- `.github/workflows/tests.yml`: the tests now run on pushes to `master`, the default branch. They were set
  to run on `main` only.

Changed
- The physics-regularised TCN is now called the monotonicity-regularised TCN (Mono-TCN) in the paper.
  The class name in the code is unchanged.

Claims of the first submission that the revision withdraws are listed in the README.
Moved
- The results, figures, notebook and documentation pages of release 1.0.0 are now in `legacy/v1.0.0/`.
  The scripts `analyze_results.py` and `make_figures.py` read them from there by default. The tag `v1.0.0`
  marks the repository as it was at that release.

## 1.0.0 (2026-09-06)

First public release, matching the manuscript submitted to IEEE Transactions on Reliability.

- Eight degradation operators with severity-to-quality mapping.
- Three surrogate architectures with heteroscedastic heads and post-hoc sigma calibration.
- Resumable sweep over two C-MAPSS subsets, five seeds, and six severity levels (1,440 cells).
- Elasticity, breakpoint, cross-dataset, interaction, signature, injection-point, and gating analyses.
- Live data-quality monitor.
- Released results and figures from the paper run.
- 41 CPU-only unit tests.
