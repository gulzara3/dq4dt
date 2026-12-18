# Analysis plan for the revision of TR-2026-1676

Manuscript: Data-Quality Elasticity: Benchmarking and Monitoring Digital-Twin Reliability Under Sensing Degradation

Author: Gulzar Alam, Ulster University

Purpose of this file: to fix, before any new data are looked at, the hypotheses, estimators and
decision rules used in the revision. The commit that adds this file is the time stamp.

## 1. What has and has not been seen

Seen before this plan was written:

- FD001 and FD004 results of the submitted paper (three architectures, five seeds, eight
  dimensions, five severities). These are in `results/` at commit 30a83a3 (tag `v1.0.0`; see the note on commit identifiers in Amendment 2).
- The reviewers' reports dated 6 December 2026.

Not seen before this plan was written:

- Any result on FD002 or FD003. No model has been trained on either subset.
- Any result on N-CMAPSS. The dataset has not been downloaded or opened.
- Any result on the fine severity grid, on sensor-level injection, on the additional
  uncertainty methods, on the monitor validation or on the budget validation.

The FD001 to FD004 comparison in the submitted paper was a held-out-dataset confirmation. It was
not pre-registered, because no dated record existed before the FD004 runs. Only the tests on
FD002, FD003 and N-CMAPSS DS02 defined below are pre-registered.

## 2. Fixed settings

- Subsets: FD001, FD002, FD003, FD004. Preprocessing as in the repository, with operating
  settings scaled by training bounds.
- External dataset: N-CMAPSS sub-dataset DS02 (Arias Chao et al., 2021), which records
  run-to-failure trajectories under real flight profiles. Development units 2, 5, 10, 16, 18
  and 20; test units 11, 14 and 15. Inputs are the 4 scenario descriptors and the 14 measured
  sensors. Signals are averaged from 1 Hz to 0.1 Hz and standardised with statistics of the
  training units only. Windows hold 50 samples and stay inside one flight cycle. The target is
  the remaining number of flight cycles. One development unit, chosen by the fixed seed, is
  held out for validation. All non-overlapping windows of the test units are evaluated, and the
  bootstrap resamples whole flight cycles, because windows of one cycle are not independent.
  With three test units, variability between units is not captured and is stated as a limit.
- Architectures: LSTM, transformer, monotonicity-regularised TCN. Hyperparameters unchanged.
- Seeds: 0 to 7 for every subset and architecture.
- Severity grid: 21 equally spaced levels of the physical parameter from zero to the maximum of
  the submitted paper. Timeliness uses delays 0 to 8 cycles. The three missingness dimensions
  are swept further, to a probability of 0.70 in steps of 0.025, so that a breakpoint between
  0.4 and 0.5 is not confused with the edge of the tested range. Elasticities use the levels up
  to the submitted maximum of 0.50. Breakpoint estimation uses every level.
- Each corruption is realised 5 times and averaged. The same realisations are used for every
  model and every injection protocol.
- Uncertainty: 1,000 bootstrap resamples over seeds and over test engines. Intervals are 95%
  percentile intervals unless stated.
- Tests are two-sided unless a direction is fixed in this file.

## 3. Pre-registered predictions for FD002, FD003 and N-CMAPSS DS02

Every prediction below is tested on FD002 and FD003, and separately on N-CMAPSS DS02. The two
sets are reported side by side and are not pooled. N-CMAPSS is the harder test, since the
operating conditions, the window length and the target unit all differ from the discovery data.

### P1. Architecture contrasts (six directional predictions)

The normalised RMSE elasticity of the first architecture is lower than that of the second:

1. Consistency: TCN below LSTM
2. Consistency: TCN below transformer
3. Drift: transformer below LSTM
4. Drift: transformer below TCN
5. Bias (offset plus noise): LSTM below transformer
6. Missing not at random: LSTM below transformer

These six were chosen by inspecting the FD001 pilot results. The full candidate set has 24
contrasts (8 dimensions by 3 architecture pairs). All 24 will be reported for every subset.

Primary test: one-sided sign test over the 12 predictions on FD002 and FD003 together. The
direction is fixed here, so a one-sided test is appropriate. The two-sided p-value is also
reported. Secondary: for each contrast, the 95% bootstrap interval of the elasticity difference.
The six predictions are tested again on N-CMAPSS DS02 with their own sign test.

### P2. Orderings

- Offset-only elasticity exceeds noise elasticity at equal injected magnitude, for every
  architecture.
- Elasticity under missing not at random exceeds elasticity under missing completely at random
  at equal realised missing fraction, for every architecture.

A prediction counts as confirmed for an architecture when the 95% bootstrap interval of the
difference excludes zero in the predicted direction.

### P3. Collapse points

A collapse point is reported for a dimension only when all of the following hold:

1. The sup-F test of a slope change rejects linearity at 0.05 after Holm correction across the
   dimensions of the same architecture.
2. The segmented model is preferred to a smooth quadratic by more than 2 BIC units.
3. The 95% bootstrap interval of the slope change lies above zero, and the slope after the
   breakpoint is at least twice the slope before it.
4. The breakpoint is interior: the estimate and the upper end of its 95% bootstrap interval lie
   strictly inside the range of candidate locations.

Breakpoints are estimated by profile least squares over a dense grid of candidate locations.
Davies' test is reported alongside the sup-F test. Results are reported for all eight
dimensions, whether or not a collapse point is found.

Cross-subset equivalence of a breakpoint uses two one-sided tests with a tolerance of 0.10 on
the 1 - q scale: two subsets are called equivalent when the 90% bootstrap interval of the
difference lies inside plus or minus 0.10. They are called different when the 95% interval
excludes zero. Otherwise the result is inconclusive.

Prediction: the missing-not-at-random dimension shows a collapse point on FD002 and FD003, and
its location is equivalent to that on FD001. No prediction is made for the other dimensions.
For N-CMAPSS DS02 the existence of a collapse point under missing not at random is predicted.
Equivalence of its location with FD001 is reported but not predicted.

### P4. Interactions

Family: two pairs (missing not at random with timeliness; bias with consistency) by three
architectures, at severity 5, eight seeds, two-sided Wilcoxon signed-rank test, Holm correction
within the family, on the RMSE scale. The same gaps are reported on the MSE scale. The two pairs
were chosen on mechanistic grounds before the original runs. A screen of all 28 pairs is
reported as exploratory, with Benjamini-Hochberg q-values.

No directional prediction is registered for FD002, FD003 or N-CMAPSS DS02.

### P5. Interval reliability

Prediction: at maximum severity, mean 90% coverage over the eight dimensions falls below 0.90
for every uncertainty method tested (single model, deep ensemble, MC dropout; variance scaling,
quantile recalibration, split conformal). No prediction is made about which method loses least.

## 4. Decision rules for the two artifacts

### Monitor

The monitor is evaluated on test engines not used to fit its dose-response curves, over random
scenarios that include pairs of dimensions never used in fitting. It is described as validated
only if, pooled over architectures on each subset, the Spearman correlation between predicted
and realised RMSE inflation is at least 0.6 and the area under the ROC curve for detecting an
inflation above 1.3 is at least 0.8. If either criterion fails on any subset, the monitor is
presented as illustrative and removed from the abstract and the list of contributions.

### Budgets

A budget surface is described as validated only if, at a target inflation of 1.3, no more than
10% of the held-out combinations it declares admissible violate the target. Otherwise it is
presented as illustrative.

The monitor and the budgets are studied on the C-MAPSS subsets only. Their cross-sensor
estimators rely on regime-wise standardisation, which N-CMAPSS does not have. This restriction
is stated in the paper.

## 5. Reporting commitments

- Every dimension, architecture and subset is reported, including results that contradict the
  submitted paper.
- Sensor-level and feature-level injection are both reported. No direction is predicted.
- Elasticity is reported for each component of the fidelity vector.
- The code that produces every number is `notebooks/DQ4DT_revision_experiments.ipynb`.

## 6. Amendments

### Amendment 1, 17 December 2026

Made after the first complete run on FD001 to FD004 and before N-CMAPSS was opened. No
prediction, estimator or decision rule in Sections 3 and 4 is changed. The results of that first
run on FD002 and FD003 have now been seen. N-CMAPSS DS02 has still not been opened.

1. Timeliness under sensor-level injection. The first implementation delayed the standardised
   values and mapped them back to engineering units with the regime of the current cycle. A late
   record is late in engineering units, so the delay is now applied after the inverse map. With
   sensors late and operating settings current, a stale reading can meet the statistics of
   another regime. With the whole record late, the result equals feature-level injection, which
   the notebook checks. Only the two sensor-level sweeps on FD002 and FD004 are recomputed.
   Feature-level results, on which every prediction is tested, are unaffected.
2. Models selected during the MSE warm-up. Early stopping tracks validation RMSE. Six of the 96
   surrogates (five transformers on FD002, one on FD004) reached their best validation RMSE
   inside the five warm-up epochs, before the likelihood loss was switched on, so their variance
   head was never trained. They are kept in every analysis as trained. They are now flagged in
   the training record, and the interval-reliability analysis is repeated without them as a
   sensitivity check. Prediction P5 is judged on the full set, as registered.
3. A formatting error in the last cell, which stopped the run after all tables were written,
   is corrected. It changes no number.

### Amendment 2, 18 December 2026

Made after all runs were complete. It records the status of this plan, the deviations from it and
the outcome of each prediction. No prediction, estimator or decision rule was changed.

**Status of this plan.** The plan was written before the first run of the revision notebook, and
Amendment 1 was written before N-CMAPSS was opened. The file was first added to the public
repository on 17 December 2026 as `docs/analysis_plan_TR-2026-1676.md` (commit 2768ffc), on the
same day as the runs, and Amendment 1 was added later that day (commit fabfc41). Commit dates are
set by the author's machine, and these commits do not establish that the plan preceded the runs.
The plan therefore has no independent time stamp. For that reason the paper does not call the
tests on FD002, FD003 and N-CMAPSS DS02 pre-registered. It describes them as a held-out
confirmation with predictions fixed in this plan. The word "pre-registered" in Sections 1 and 3
above must be read in that sense, and the sentence in the header that the commit is the time stamp
no longer applies. The file was moved to `ANALYSIS_PLAN.md` in release 2.0.0.

**Commit identifiers.** On 18 December 2026 the history of the repository was rewritten. This replaced
the author e-mail addresses and changed every commit identifier. It left the author dates, the commit
subjects and the file contents as they were. The two commits named above were 6a1088a and d8a7ecc before that change,
and release 2.0.0 quotes those earlier identifiers. The commit of release 1.0.0, quoted as 30a83a3 in
Section 1 and in `results/summary.json`, is now 74b9d22 and carries the tag `v1.0.0`.

**Deviations.**

1. N-CMAPSS test windows. Section 2 says that all non-overlapping windows of the test units are
   evaluated. The implementation takes one window of 50 samples every 100 samples, which is every
   second non-overlapping window.
2. Models selected during the MSE warm-up. With N-CMAPSS included, 12 of 120 surrogates are
   affected: five transformers on FD002, one on FD004, five LSTMs and one transformer on N-CMAPSS.
3. Convergence on N-CMAPSS. The LSTM did not converge in five of eight seeds. All seeds are kept,
   as planned, and the paper bases its N-CMAPSS conclusions on the other two architectures.

**Outcomes.**

- P1, architecture contrasts. FD002 and FD003: 10 of 12 directions hold, one-sided sign test
  p = 0.019, two-sided p = 0.039. Confirmed. N-CMAPSS DS02: 3 of 6, p = 0.656. Not confirmed.
  FD004 (held out in the submitted paper): 5 of 6, p = 0.109.
- P2, orderings. Missing not at random above missing completely at random: the interval of the
  difference excludes zero in 15 of 15 architecture and dataset pairs. Confirmed. Offset above
  noise: 8 of 15 pairs, reversed in 3. Not confirmed as a general ordering.
- P3, collapse points. Missing not at random shows a collapse point on FD002 and FD003, equivalent
  in location to FD001. Confirmed. It also shows one on N-CMAPSS DS02, as predicted, at a lower
  location (0.302 against 0.365 to 0.392).
- P4, interactions. No direction was predicted. On C-MAPSS, 8 of 24 planned tests are significant
  after Holm correction, with different signs.
- P5, interval reliability. Mean 90% coverage at maximum severity is below 0.90 for every method.
  Confirmed. The highest value is 0.71.
- Monitor rule. Both criteria are met on all four C-MAPSS subsets. The monitor is described as
  validated, with its weak offset detection on multi-regime data stated.
- Budget rule. The false-admit rate at a target of 1.3 is 23% and 11% on FD001. The rule fails, so
  budgets are presented as illustrative and are removed from the abstract and the contributions.
