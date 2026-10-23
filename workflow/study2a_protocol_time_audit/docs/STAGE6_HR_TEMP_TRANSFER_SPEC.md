# Stage 6 narrower HR-plus-temperature transfer specification

This specification is frozen before inspecting transfer performance. It is a
separately labelled narrower analysis, not the blocked primary EDA +
temperature + HR transfer endpoint.

## Scope and inputs

Use the existing primary scored, non-overlapping 60-second windows and stable
participant IDs from `manifests/generated/STAGE1_COMMON_FEATURE_TABLE.csv`.
Retain the existing WESAD Baseline/Stress and Non-EEG first
Relaxation/Cognitive Stress endpoints; exclude all reserved windows. Use only
the following 13 frozen columns:

- Temperature: `temp_mean`, `temp_median`, `temp_std`, `temp_variance`,
  `temp_min`, `temp_max`, `temp_range`, `temp_rms`, `temp_mean_abs`,
  `temp_first_diff_mean`, `temp_first_diff_std`, `temp_first_diff_mean_abs`.
- Heart rate: `hr_median_bpm`.

WESAD temperature is the 4-Hz wrist temperature stream in degrees C. Non-EEG
temperature is the 8-Hz `AccTempEDA` temperature stream in degrees C. The
temperature features use the already frozen native-rate formulas, including
first differences expressed per second.

WESAD HR is derived from 64-Hz wrist BVP and summarized as the median accepted
HR in bpm under `docs/HR_DERIVATION_PROPOSAL.md`. Non-EEG HR is recorded 1-Hz
HR decoded to bpm and summarized by the same median rule after the frozen
30--220 bpm and 45-valid-sample quality rule. These are not identical
measurement paths: WESAD HR is BVP-derived and Non-EEG HR is recorded.

For Non-EEG, use the frozen zero-offset/same-start convention: the first
`SpO2HR` sample is aligned with the first `AccTempEDA` sample. This is an
explicit unverified convention, not source-verified synchronization. The
6.125-second duration difference and the label-blind shift sensitivity checks
do not establish the true offset; this limitation must remain attached to all
transfer results.

## Source-only transfer pipeline

Run two directions separately:

1. train on all eligible WESAD participants and test on all eligible Non-EEG
   participants;
2. train on all eligible Non-EEG participants and test on all eligible WESAD
   participants.

For each direction, fit median imputation and standardization on source rows
only, then fit L2 logistic regression with `C=1`, `solver="lbfgs"`,
`max_iter=2000`, `tol=1e-8`, and intercept enabled. Give every source
participant--class combination equal total training weight. Use a 0.5
probability threshold. Do not use target features to fit preprocessing or
target labels for selection, tuning, thresholding, calibration, or eligibility
changes.

## Outputs and interpretation

Save target-window probabilities and predictions, per-target-participant
sensitivity, specificity, balanced accuracy, and AUROC, equal-participant
means, directional comparison, and participant bootstrap percentile intervals
(10,000 resamples, NumPy seed 2027). Undefined metrics remain explicit.
Transfer performance is descriptive evidence about this narrower HR-plus-
temperature representation under the stated assumptions; it does not
establish stress-specific generalization and cannot be generalized to the
blocked primary three-signal endpoint.
