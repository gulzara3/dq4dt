# Release 1.0.0 (first submission)

This folder keeps the material of release 1.0.0, which matched the manuscript as first submitted in
September 2026. It is not the current state of the paper. The revised paper uses the folders at the
repository root.

| Folder | Content |
|---|---|
| `results/` | result CSVs and tables of the 1.0.0 run (FD001 and FD004, five seeds, 1,440 evaluation cells) |
| `figures/` | figures of the first submission |
| `notebooks/` | the Colab notebook of the 1.0.0 run |
| `docs/` | methodology, reproduction guide and results summary of release 1.0.0 |

Several conclusions drawn from this run were withdrawn in the revision. The README at the repository
root lists them. The tag `v1.0.0` marks the repository exactly as it was at that release.

The 1.0.0 pipeline still runs from the repository root:

    python scripts/analyze_results.py
    python scripts/make_figures.py
    python scripts/run_benchmark.py --root ./runs/full
