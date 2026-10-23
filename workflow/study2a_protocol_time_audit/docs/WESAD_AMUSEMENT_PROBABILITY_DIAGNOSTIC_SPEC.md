# Frozen WESAD Amusement Probability Diagnostic Specification

Status: **pre-inference freeze; scoring is not authorized until the
reproduction gate passes**.

## Purpose and endpoint

The only trained endpoint remains the existing WESAD **Baseline versus Stress**
endpoint. Amusement is an **untrained-condition challenge**. It is not added
as a training class, baseline class, calibration set, or validated stress
ground truth.

The diagnostic is a frozen-model extension/replication probe of WESAD task
order. *Stress Lingers* already studied WESAD task-order effects using task
labels, 60-second windows, CNN modelling, and subject-wise/random-split
comparisons; this diagnostic must not be described as the first WESAD order
analysis. See
`reports/generated/STUDY2A_LITERATURE_AND_TIME_DECOMPOSITION_AUDIT.md` and
the cited paper links therein.

## Frozen input population

Use the existing raw-derived `STAGE1_WINDOW_MANIFEST.csv` and
`STAGE1_COMMON_FEATURE_TABLE.csv` without changing boundaries or features.
The exact Amusement input IDs are frozen in
`reports/generated/STUDY2A_WESAD_AMUSEMENT_WINDOW_IDS.csv`.

The input predicate is:

```text
dataset == "WESAD"
condition == "amusement"
all_three_valid == 1
```

No `scoring_included` filter is applied to Amusement because it is retained as
`non_primary_diagnostic`; the predicate does not include any reserved Baseline
windows. The feasibility audit establishes 15 participants, Version A=8 and
Version B=7, six valid condition-pure 60-second Amusement windows per
participant, and 10–12 valid frozen Stress windows per participant.
Participant-specific posture is unavailable and remains unknown.

## Frozen Stage 2 model and fold assignment

For participant `i`, use only the Stage 2 LOSO model whose held-out
participant is `i`. The model is trained on Baseline and Stress windows from
the other WESAD participants, using the exact Stage 2 implementation and
settings recorded in `reports/generated/STAGE2_AUDIT.md` and
`src/stage2_loso.py`:

- 25 columns, in this exact order:

  ```text
  eda_mean, eda_median, eda_std, eda_variance, eda_min, eda_max,
  eda_range, eda_rms, eda_mean_abs, eda_first_diff_mean,
  eda_first_diff_std, eda_first_diff_mean_abs,
  temp_mean, temp_median, temp_std, temp_variance, temp_min, temp_max,
  temp_range, temp_rms, temp_mean_abs, temp_first_diff_mean,
  temp_first_diff_std, temp_first_diff_mean_abs, hr_median_bpm
  ```

- `SimpleImputer(strategy="median")`, fit on the training participants only;
- `StandardScaler()`, fit after training-fold imputation only;
- `LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, tol=1e-8,
  fit_intercept=True)`;
- training weights: every training participant–class combination has total
  weight 1, so window-rich participants do not dominate;
- stress probability is class-1 probability from `predict_proba`;
- no feature selection, tuning, target-data preprocessing, calibration, or
  threshold selection is permitted.

The existing Stage 2 held-out Stress probabilities are the first term of the
contrast below. They are not recomputed or changed by this specification.

## Primary contrast and summaries

For each participant `i`, calculate only after the reproduction gate passes:

```text
Delta_i = mean(frozen stress probability on i's scored Stress windows)
          - mean(frozen stress probability on i's six Amusement windows)
```

The Stress term uses the existing Stage 2 held-out probabilities for the
participant’s LOSO fold. The Amusement term uses the same fold model and the
six frozen Amusement window IDs. Participants—not windows—are the independent
units. Each participant contributes one `Delta_i`, regardless of the 10–12
Stress-window count.

Report:

1. every participant’s `Delta_i`, order version, Stress-window count,
   Amusement-window count, and the two probability means;
2. the arithmetic mean of `Delta_i` separately for Version A (n=8) and
   Version B (n=7);
3. the pooled 15-participant mean only as context, never as a replacement for
   the order-stratified summaries.

Descriptive uncertainty intervals are participant-level percentile bootstrap
intervals within each order group: 10,000 resamples with replacement, NumPy
random seed **2027**, 2.5th and 97.5th percentiles of the mean `Delta_i`.
These intervals are descriptive because the order subgroups are small; no
window-level resampling and no small-subgroup significance claim is allowed.

## Predefined interpretation

`Delta_i > 0` means that the frozen model assigns a higher mean stress
probability to that participant’s labelled Stress windows than to their
Amusement windows. `Delta_i = 0` means equal means, and `Delta_i < 0` means
the Amusement mean is higher. These meanings apply within both order groups.

For Version A, Stress occurs after Amusement, so a positive contrast is
compatible with—but does not prove—a simple later-is-more-stress rule. For
Version B, Stress occurs before Amusement, so a positive contrast can challenge
a simple monotonic later-means-more-stress explanation. It cannot establish
stress specificity or isolate time from posture, arousal magnitude, task
differences, recovery, or protocol history. A contrast that differs by order
has multiple possible explanations and is not causal evidence. Amusement
windows must not be called newly validated stress or non-stress outcomes.

## Hard reproduction gate

No persisted fitted Stage 2 fold models were found in the repository outside
raw data. Therefore, before scoring one Amusement window, reconstruct the
frozen Stage 2 pipeline from `src/stage2_loso.py` and the frozen feature table.
The reconstructed run must reproduce **all 400 original WESAD held-out
Stress/Baseline probabilities** and their row identities, labels, fold IDs,
and threshold-0.5 predictions.

The predeclared numerical tolerance is:

```text
absolute probability difference <= 1e-10 for every row
```

IDs, labels, fold IDs, and predictions must match exactly. If any probability
exceeds the tolerance, any row is missing/duplicated, or any identity/label/
fold/prediction differs, scoring is **BLOCKED**: stop, report the first and
maximum discrepancy, and do not score Amusement or alter the pipeline. No
Amusement feature or label may enter fitting, imputation, scaling, calibration,
feature selection, threshold selection, or reconstruction decisions.

## Frozen later-task outputs

The later scoring task may create only these primary outputs:

- `reports/generated/STUDY2A_WESAD_AMUSEMENT_PROBABILITIES.csv`: one row per
  frozen Amusement window with `window_id`, dataset, participant, fold ID,
  order version, condition, start/end, stress probability, and model version;
- `reports/generated/STUDY2A_WESAD_AMUSEMENT_PARTICIPANT_CONTRASTS.csv`: one
  row per participant with both probability means, counts, `Delta_i`, order
  version, and posture=`unknown`;
- `reports/generated/STUDY2A_WESAD_AMUSEMENT_ORDER_SUMMARY.csv`: Version A,
  Version B, and pooled context means with bootstrap settings and intervals;
- `reports/generated/STUDY2A_WESAD_AMUSEMENT_INTEGRITY.json`: reproduction,
  fold, row-count, ID uniqueness, six-window-per-participant, source-manifest,
  and no-target-fitting checks.

No window-level inferential summary, classifier refit, new threshold, or
Amusement training label is permitted.

## Pre-inference integrity checks

The freeze audit verifies before inference that the ID manifest contains 90
rows, 15 participants, six rows per participant, 60-second windows, no
within-participant overlap, condition-pure Amusement labels, all-three-valid
feature rows, no reserved windows, and 25 exact feature columns. It also
records that no fitted fold artifacts were persisted and that probabilities
were not read.

## Limitations frozen in advance

Version A/B groups are small (8/7), posture is unavailable, and order is
confounded with elapsed time, task history, arousal/recovery, and task
differences. The same WESAD recording clock that verifies order does not make
these causes separable. The future diagnostic can challenge a simple
monotonic-time account under the stated ordering, but it cannot identify a
stress-specific physiological mechanism or provide causal evidence.
