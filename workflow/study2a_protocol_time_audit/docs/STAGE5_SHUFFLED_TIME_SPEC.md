# Stage 5 shuffled-time falsification-control specification

This procedure is frozen before inspecting shuffled-time performance. It is a
label-blind falsification control for the frozen Stage 4 nuisance-removal
pipeline; it is not an offset estimate and does not change the Stage 4 method.

## Repetitions and randomization

Run exactly 500 repetitions per dataset using NumPy `default_rng(2027)`. In
each repetition, independently within each participant, randomly permute the
the multiset of `normalized_session_midpoint` values among that
participant's eligible primary scored windows is permuted and assigned to the
same fixed window rows. The participant, window ID, features, labels, and
number of time values are unchanged. The resulting assignment is shared by
all LOSO folds in that repetition. No label, condition, block identifier,
prediction, or performance result is used to construct the permutation.

## Eligible rows and time

The eligible rows are exactly the 539 Stage 2/Stage 4 primary scored,
all-three-valid windows: 400 WESAD rows and 139 Non-EEG rows. Reserved initial
baseline/Relaxation 1 windows remain excluded. The shuffled variable is the
Stage 4 `normalized_session_midpoint` time coordinate, based on the native
recording clock and available without labels.

## Per-repetition pipeline

For every dataset, repetition, and participant-wise LOSO fold:

1. Fit each frozen feature nuisance model on training participants only,
   using the permuted time assignment and pooled weighted OLS
   `feature = beta0 + beta1 * shuffled_time`; each training participant has
   equal total nuisance-fit weight.
2. Residualize training and held-out rows with those training-fold
   coefficients.
3. Fit training-fold median imputation, standardization, and the unchanged
   L2 logistic regression (`C=1`, `solver=lbfgs`, `max_iter=2000`, `tol=1e-8`).
4. Use the unchanged participant--class equal-total training weights and
   threshold probabilities at 0.5. Predict each eligible held-out window
   exactly once.

Held-out labels are never used in nuisance fitting, preprocessing, weighting,
or time assignment. Held-out shuffled time is used only to apply the
training-fold nuisance coefficients, exactly as in Stage 4.

## Comparison and inference

For each participant, calculate shuffled minus Stage 2 metrics for sensitivity,
specificity, balanced accuracy, and AUROC on the same held-out windows. The
primary statistic is the equal-participant mean balanced-accuracy change. The
real comparator is the saved Stage 4 minus Stage 2 change. The one-sided
empirical permutation p-value tests whether shuffled changes are at least as
negative as the real change:

`(1 + count(shuffled_mean_change <= real_mean_change)) / (500 + 1)`.

The report gives the shuffled 2.5th--97.5th percentile interval, the real
change's ascending rank (`1 + count(shuffled <= real)`), all four metrics, and
participant-level results. Undefined metrics remain explicit.

## Interpretation

The shuffle preserves participant membership, window rows, labels, features,
the participant-specific distribution of time values, and every Stage 2/Stage
4 setting. It disrupts the real coupling between a window's physiology/label
and its protocol-time value while retaining each participant's available time
range. If true labels themselves occupy different protocol times, a real-time
performance drop can reflect removal of genuine label-related physiology as
well as protocol-associated structure. The permutation control alone cannot
distinguish those explanations.
