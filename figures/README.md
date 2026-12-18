# Figures of the paper (revised manuscript TR-2026-1676.R1)

| Manuscript | File | Source |
|---|---|---|
| Fig. 1 | fig1_framework.png | `scripts/make_fig1_framework.py`: panel a is a schematic, panel b uses the FD001 files, panels c and d use `T_R6_breakpoints.csv` and `T_R12b_uq_summary.csv` |
| Fig. 2 | fig2_dose_response_fine_grid | notebook, stages E3 and E4 |
| Fig. 3 | fig3_coverage_by_dimension_FD001 | notebook, stage E9 |
| Fig. 4 | fig4_interval_width_vs_error_FD001 | notebook, stage E9 |
| Fig. 5 | fig5_missed_failures_FD004.png | `scripts/make_revision_figures.py`, from `T_R14_decision_level.csv` |
| Fig. 6 | fig6_monitor_validation_FD004.png | `scripts/make_revision_figures.py`, from `_monitor_scenarios_FD004.csv` |

Figs. 2 to 4 are given as PNG (600 dpi) and PDF, as the notebook writes them. Figs. 1, 5 and 6 are
PNG at 600 dpi. To draw them again, run

    python scripts/make_fig1_framework.py <folder with the C-MAPSS text files>
    python scripts/make_revision_figures.py

The folder `other/` holds the notebook figures for the remaining datasets, the breakpoint forest, the
reliability diagrams, the budget surfaces, and the four-panel and notebook versions of Figs. 5 and 6.
They keep the names that the notebook writes.

The figures of release 1.0.0 and the first submission are in `legacy/v1.0.0/figures/`.
