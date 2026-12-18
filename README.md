# Data-Quality Elasticity: Benchmarking and Monitoring Digital-Twin Reliability Under Sensing Degradation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25380941.svg)](https://doi.org/10.5281/zenodo.25380941)

A benchmark and metric framework for measuring how sensor data quality affects the reliability of digital-twin prognostic models.

DQ4DT treats data quality as a measurable design parameter rather than a precondition. It injects controlled degradation along eight quality dimensions into sensor windows, measures a four-component fidelity vector (RMSE, PHM08 score, calibration error, interval coverage), and reports the **data-quality elasticity**: the rate at which fidelity falls as quality falls. The framework also locates collapse points, compares architectures, follows the effect through to maintenance decisions and provides an online monitor.

This repository contains the full pipeline, the results reported in the paper, and the figures. Everything is resumable, seeded, and tested.

![DQ4DT framework](figures/fig1_framework.png)

## What is in the paper

The numbers below are those of the revised manuscript (TR-2026-1676.R1) and of releases 2.0.0 and 2.0.1, which hold the same results. The study covers the four NASA C-MAPSS subsets and N-CMAPSS DS02, three surrogate architectures (LSTM, transformer, monotonicity-regularised TCN), eight seeds and 120 trained models. Nine operators are applied on grids of 9 to 29 severity levels.

| Finding | Result |
|---|---|
| Collapse under informative missingness with forward filling | RMSE collapses at a missing fraction of 0.37 to 0.39 on the four C-MAPSS subsets and at 0.30 on N-CMAPSS DS02 |
| Nature of that collapse point | it belongs to the operator and the imputer, and mask-aware training largely removes it |
| Other dimensions | no other dimension has a collapse point on every dataset; consistency comes closest, on three of the four C-MAPSS subsets |
| Informative (MNAR) against random (MCAR) missingness | MNAR is more damaging in all 15 architecture and dataset pairs |
| Offset against zero-mean noise | an offset dominates in 8 of 15 pairs, and a first-order identity based on the input gradient predicts the measured ratio |
| Order of operations | on multi-regime data, sensor-level injection raises the elasticity of missing and late data several times over |
| Architecture contrasts fixed on FD001 | 10 of 12 hold on FD002 and FD003, 5 of 6 on FD004 and 3 of 6 on N-CMAPSS |
| Training on degraded data | helps for bias and for informative missingness alike, in 11 of 12 cases |
| Interactions between dimensions | no consistent sign |
| Interval coverage | calibrated 90% intervals fall to 0.71 or lower at maximum severity under every uncertainty method tested |
| Maintenance decisions | missed failures under a threshold policy rise from 0.09 to 0.23 |

Some claims of the first submission did not survive the larger design and are no longer made. These are the invariant collapse point, the closed-form bound for bias against noise, the twelve of twelve confirmed signatures, the sub-additive interaction and the poisoning of training by informative missingness. The iso-fidelity budgets failed their validation rule and are shown as an illustration only. The analysis plan in `ANALYSIS_PLAN.md` was not registered with an independent time stamp, so the paper makes no pre-registration claim.

## Reproducing the paper

The revised manuscript is reproduced by one notebook, `notebooks/DQ4DT_revision_experiments.ipynb`.
It runs on Google Colab with a GPU and stores finished stages on Google Drive, so it can be resumed.

1. Open the notebook in Colab and choose a GPU runtime.
2. For the external dataset, place `N-CMAPSS_DS02-006.h5` in `MyDrive/DQ4DT/data/NCMAPSS/`. Without it,
   every C-MAPSS stage still runs and the N-CMAPSS stage is skipped.
3. Run all cells. Tables are written to `tables/` and figures to `figures/` in the output folder.

The analysis plan is in `ANALYSIS_PLAN.md`. The outputs of the run reported in the paper are in
`results/` and `figures/`. The mapping from manuscript tables and figures to files is
given in the README of each folder.

## Release 1.0.0 material

The results, figures, notebook and documentation pages of release 1.0.0 are kept in `legacy/v1.0.0/`. That run used FD001 and FD004, five seeds and six severity levels (1,440 evaluation cells), and it matched the first submission. The tag `v1.0.0` marks the repository exactly as it was then. The package in `dq4dt/` serves both releases. The revision notebook uses its data pipeline, models and training loop and adds the new operators and analyses on top. The module `dq4dt/injectors.py` keeps the operators of release 1.0.0 unchanged, including a consistency operator that draws one channel subset per call. The operators used in the paper are defined in the revision notebook, where the consistency operator draws the affected channels for each window.

## Repository layout

```
dq4dt/            Python package
  config.py         experiment configuration
  data.py           C-MAPSS download, leakage-safe preprocessing
  injectors.py      the degradation operators of release 1.0.0
  models.py         LSTM, transformer, monotonicity-regularised TCN (class name unchanged), optional gate
  metrics.py        losses, fidelity-vector metrics, sigma calibration
  stats.py          Holm correction, effect sizes, segmented regression
  training.py       resumable training loop and model cache
  sweep.py          the degradation sweep of release 1.0.0
  analysis.py       elasticity, breakpoints, interactions and studies of release 1.0.0
  monitor.py        three-estimator monitor of release 1.0.0
  plotting.py       figures of release 1.0.0
notebooks/        DQ4DT_revision_experiments.ipynb, which produces every result of the paper
results/          every table of the paper, the tables as printed, and the run summary
figures/          Figs. 1 to 6 of the paper, and the remaining notebook figures in other/
scripts/          figure scripts of the paper and the command-line entry points of release 1.0.0
ANALYSIS_PLAN.md  hypotheses, estimators and decision rules, with amendments
legacy/v1.0.0/    results, figures, notebook and documentation pages of the first submission
tests/            unit tests (CPU only, no data needed)
```

## Quick start

```bash
git clone https://github.com/gulzara3/dq4dt.git
cd dq4dt
pip install -r requirements.txt
pip install -e .
python -m pytest tests/        # 43 tests, about a minute on CPU
```

### Use the operators and metrics without any data

```python
import torch
from dq4dt import degrade, INJECTORS, fit_sigma_scale, coverage

x = torch.randn(32, 30, 17)            # batch of sensor windows
g = torch.Generator().manual_seed(0)
x_bad, q = degrade(x, "completeness_MNAR", severity=4, gen=g)
print(q.mean())                        # per-channel quality estimate
```

### Redraw Figs. 1, 5 and 6 of the paper from the released tables (CPU, seconds)

```bash
python scripts/make_revision_figures.py
python scripts/make_fig1_framework.py data/CMAPSSData
```

### Recompute the release 1.0.0 analysis from its released results (CPU, seconds)

```bash
python scripts/analyze_results.py
python scripts/make_figures.py
```

### Run the release 1.0.0 benchmark (GPU, about 4 to 8 hours)

```bash
python scripts/run_benchmark.py --root ./runs/full
```

The command downloads C-MAPSS from a public mirror on first use, trains every model, runs the sweep and all follow-up studies, and writes CSVs into `./runs/full`. It resumes at model and block granularity, so it can be interrupted and restarted freely. Add `--quick` for a one-hour smoke test on FD001 only.

## Configuration

`dq4dt/config.py` holds every knob. The defaults reproduce release 1.0.0. To add the remaining C-MAPSS subsets:

```python
from dq4dt.config import Config
cfg = Config(subsets=["FD001", "FD002", "FD003", "FD004"])
```

## Reproducibility notes

- All random seeds are fixed. Model checkpoints are keyed by (subset, model, seed, gate, tag).
- Scalers and regime clusters are fit on training data only. Splits are engine-level.
- Operating settings are scaled with training bounds for every partition from release 2.0.0 on. Release 1.0.0 scaled the test file with its own bounds, which changed the seed-mean RMSE by less than 0.1 cycles.
- The released results were produced on a single NVIDIA L4 with PyTorch 2.x in bfloat16. Small numerical differences on other hardware are expected.
- `scripts/analyze_results.py` reproduces the release 1.0.0 elasticity table from the released sweep to machine precision.
- `results/summary.json` records the configuration of the revision run and the checksum of the N-CMAPSS file.

The definitions used in the paper are in the manuscript and in `ANALYSIS_PLAN.md`. The walk-through and definitions of release 1.0.0 are in `legacy/v1.0.0/docs/`.

## Data

C-MAPSS is public domain (NASA Prognostics Center of Excellence). The loader tries the NASA Open Data Portal, then a PHM Society mirror, then a GitHub mirror. If all fail, download the twelve text files manually and place them in `data/CMAPSSData/`. N-CMAPSS DS02 is also distributed by NASA. The revision notebook reads the file `N-CMAPSS_DS02-006.h5`.

## Citation

If you use this code or the benchmark, please cite the paper (see `CITATION.cff`). Each release is archived on Zenodo. The DOI https://doi.org/10.5281/zenodo.25380941 covers all versions and leads to the latest one. The paper cites the DOI of the exact release it used, which is listed on that Zenodo page.

## Acknowledgements

The author thanks Ian McChesney for his guidance on this work.

## License

MIT. See `LICENSE`.
