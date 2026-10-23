# Stage 3 protocol-variables-only label diagnostic

This specification is frozen before fitting the diagnostic. It completes the
missing protocol-only component of Stage 3 and is not a stress-physiology
model or a causal test.

## Data and predictor

Analyze WESAD and Non-EEG separately using exactly the 539 frozen primary
scored, all-three-valid 60-second rows used by Stage 2: WESAD Baseline versus
Stress (400 rows) and Non-EEG first Relaxation versus Cognitive Stress (139
rows). Reserved initial Baseline/Relaxation 1 windows are excluded.

The sole predictor is `normalized_session_midpoint`: the midpoint of each
window on the native recording clock divided by that participant's complete
native sensor-record duration. WESAD uses the synchronized 700-Hz label-clock
coordinate; Non-EEG uses the `AccTempEDA` 8-Hz coordinate. It is computed from
the recording clock, manifest interval, and record duration without using the
window's label, condition identity, block order, or condition start time.

## LOSO pipeline

For each dataset, hold out one complete participant per fold. Fit every step
on the training participants only:

1. median imputation;
2. standardization;
3. L2 logistic regression with `C=1`, `solver="lbfgs"`, `max_iter=2000`,
   `tol=1e-8`, and intercept enabled.

Training sample weights give each training participant--class combination
equal total weight, matching Stage 2. The probability threshold is 0.5.
No physiology, condition/block identifier, label-derived variable, feature
selection, tuning, or target-participant fitting is allowed.

## Outputs and interpretation

Save one held-out probability and prediction per eligible window, plus
participant-level sensitivity, specificity, balanced accuracy, and AUROC.
Summaries are equal-participant means with 10,000 participant bootstrap
replicates, NumPy seed 2027, and percentile 2.5--97.5% intervals. Undefined
metrics remain explicit. Compare descriptively with Stage 2 only; differences
are not causal estimates of protocol-time effects.
