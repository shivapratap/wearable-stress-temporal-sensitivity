# Stage 4 temporal nuisance-removal specification

Frozen before examining nuisance-removed performance. This specification
implements the Student Research Brief instruction to start with a simple
linear model of each physiological feature against normalized protocol time.
No alternative time model, within-block term, or result-driven adjustment will
be tested in this run.

## Eligible data

Use the same 539 primary scored, all-three-valid 60-second windows used by
Stage 2: WESAD Baseline/Stress and Non-EEG first Relaxation/Cognitive Stress.
The 35 held-out participants and all window IDs remain unchanged. Reserved
initial Baseline/Relaxation 1 windows are excluded.

## Time variable

For every window, use `t_norm`, the midpoint of the window’s native recording
coordinate divided by that participant’s complete native sensor-record
duration. WESAD’s coordinate is the synchronized 700-Hz label clock; Non-EEG’s
coordinate is the `AccTempEDA` 8-Hz clock. Both values are available without
stress labels. The transformation does not use condition, block ID, label, or
held-out prediction. This avoids silently giving the nuisance model a direct
label proxy.

## Nuisance model and transformation

For each of the 25 frozen physiological features separately, fit one pooled
weighted ordinary least-squares model on the training participants only:

`feature = beta_0 + beta_1 * t_norm + error`

Each training participant contributes equal total nuisance-fit weight
(`1 / number_of_training_windows_for_participant`). Labels are not used in
this fit. The fitted source-fold coefficients are applied to both training and
held-out rows:

`feature_residual = feature - (beta_0 + beta_1 * t_norm)`

The held-out participant’s time and feature values are allowed at application
time; their labels, condition names, block identifiers, and Stage 2
predictions are not used to fit or select the transformation. No within-block
position or protocol condition is included in this first prespecified model.

## Training and evaluation order

For each dataset and LOSO participant:

1. Select the fixed primary scored rows.
2. Fit the 25 nuisance regressions using training rows only.
3. Residualize training and held-out features using those training-fold
   coefficients.
4. Fit median imputation, standardization, and the fixed Stage 2 logistic
   regression (`C=1`, `solver="lbfgs"`, `max_iter=2000`, `tol=1e-8`) on
   residualized training rows only.
5. Use equal total sample weight for every training participant–class
   combination, as in Stage 2.
6. Predict held-out probabilities and threshold at 0.5.

No held-out label, target participant, alternative setting, or classifier
selection enters fitting. The original Stage 2 predictions are paired by the
same held-out window IDs.

## Metrics

Compute per-participant sensitivity, specificity, balanced accuracy, and
AUROC for nuisance-removed predictions. Compare each to the original Stage 2
metric for the same participant. Summaries are equal-participant means with
participant-level bootstrap percentile intervals (10,000 resamples, NumPy
seed 2027), matching Stage 2. Undefined metrics remain explicit.

Any performance change is interpreted as an association with removing the
training-fold time-predicted component; it is not evidence that protocol time
caused the original prediction or that the removed component was purely
non-physiological.
