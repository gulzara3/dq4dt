# Results of the paper (revised manuscript TR-2026-1676.R1)

`tables/` holds every table written by `notebooks/DQ4DT_revision_experiments.ipynb`, as CSV and LaTeX.
`manuscript_tables/` holds the tables as they are printed in the paper. `summary.json` records the
configuration of the run, the commit of the code, the N-CMAPSS file and its SHA-256 checksum.

| Manuscript | Source table |
|---|---|
| Table II | T_R1_operator_spec |
| Table III | T_R3_hyperparameters, T_R2_training_log |
| Table IV | T_R4_clean_baselines, T_R4_clean_per_seed |
| Table V, Table VI | T_R5_elasticity_long |
| Table VII | T_R5b_ratios, T_R8_scaling_argument |
| Table VIII | T_R6_breakpoints, T_R7_H2_all_dimensions |
| Table IX | T_R5c_order_of_operations |
| Table X | T_R9b_signature_sign_tests, T_R9_architecture_contrasts |
| Table XI | T_R13_imputers, T_R13b_mask_aware |
| Table XII | T_R11_injection_points |
| Table XIII | T_R12b_uq_summary, T_R12_uq_long, T_R12c_uq_per_dimension |
| Table XIV | T_R14_decision_level |
| Table XV | T_R15_monitor_validation, T_R15b_estimator_accuracy, T_R16_monitor_streams |
| Section IV-H, interactions | T_R10_interactions |
| Section IV-J, budgets | T_R17_budget_validation |
| Section III-B, operating-setting scaling | T_R18_operating_setting_scaling |
| Section IV-B, reconciliation of the submitted Tables IV and V | T_R19_released_vs_revised |

## Notes on labels and identifiers

- The set labels "pre-registered" in `tables/T_R9b_signature_sign_tests` and in `summary.json` are the labels
  that the notebook wrote at run time. They mark the tests whose predictions were fixed in `ANALYSIS_PLAN.md`.
  As Amendment 2 of that plan explains, the plan has no independent time stamp, and the paper describes these
  tests as a held-out confirmation.
- `summary.json` records the commit of the code that the notebook cloned as 30a83a3. The history of the
  repository was rewritten on 18 December 2026, which changed every commit identifier. That commit is now
  74b9d22, with the tag `v1.0.0`. Its files are unchanged.

The results of release 1.0.0 and the first submission are in `legacy/v1.0.0/results/`.
