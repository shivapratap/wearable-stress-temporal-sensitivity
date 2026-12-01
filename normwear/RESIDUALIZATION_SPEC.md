# Study 2E participant-contained residualization analysis freeze

Date: 2026-10-03

## Status

This specification and cohort/fold-check gate passed. Execution is documented in `docs/study2e/STUDY2E_RESIDUALIZATION_RESULTS.md`; existing probe outputs and hashes are preserved.

## Exact cohort and arms

Use the 539-row frozen primary stress cohort in `data/study2e/STUDY2E_PRIMARY_539_COHORT.csv`, retaining exactly its `study2e_window_id` values: 400 WESAD rows and 139 Non-EEG rows, 35 participants. Use the existing stress-probe LOSO folds separately by dataset: 15 WESAD folds and 20 Non-EEG folds. No 1,419-window technical-universe rows outside this map enter the primary residualization analysis.

Primary arm: EDA-only R2 NormWear, R1 matched EDA, and R3 matched EDA. Secondary arm: EDA+ACC R2 NormWear, R1 matched EDA+ACC, and R3 matched EDA+ACC. Each comparison uses identical rows, participant folds, and stress labels. Native-signal controls are not residualized in the primary analysis because this analysis is designed to separate the frozen processed-input encoder from matched processed-input controls; native controls remain in the interpretive audit.

## Nuisance variables and fitting

Residualize the two frozen protocol-time variables separately and jointly as a prespecified nuisance set: `midpoint_session_elapsed_sec / 60` (`elapsed_minutes`) and `normalized_session_midpoint`, using `study2a_protocol_time_audit/reports/generated/STAGE3_TIME_VARIABLES.csv` joined through the cohort's `study2a_window_id`. Its SHA-256 is `0517347a5fc1a7ae44ad2aac79dfc132512f8a6f8a86f0a5004e0b64824e0000`. Do not infer time from row order, condition, or labels.

For every outer participant-held-out fold and every feature arm:

1. Select the training rows only.
2. Fit training-only median imputation and standardization for the representation.
3. Fit training-only standardization for the two nuisance variables.
4. Fit a multi-output ridge nuisance model (`alpha=1.0`, intercept; fixed before outcome inspection) mapping the two standardized time variables to the standardized representation dimensions.
5. Subtract the nuisance prediction from standardized representations for both training and held-out rows using the training-fold nuisance model. The held-out rows are never used to fit imputation, scaling, or nuisance coefficients.
6. Fit the already frozen stress model on residualized training representations: participant-condition equal weights, L2 logistic regression with `C=1`, `solver=lbfgs`, `max_iter=2000`, `tol=1e-8`, threshold 0.5. No outcome-based tuning is added.

Report balanced accuracy and AUROC separately by dataset and arm, with participant-bootstrap 95% intervals for residualized-minus-original differences. Also report the same residualized-minus-shuffled-control contrast.

## Shuffled-time control

Within each training participant only, independently permute the two time-variable columns across that participant's training windows using NumPy seed 2027 plus a deterministic fold/variable offset. Keep the held-out time values untouched but do not use them to fit anything. Refit the same nuisance model and repeat the stress probe. This is a negative control for a generic rowwise nuisance-regression effect; it is not treated as a null distribution for all temporal confounding.

## Decision criteria

The audit will call time-associated information materially removed only when the observed residualized-minus-original participant-level interval excludes zero and the corresponding shuffled-time interval does not show a comparable change in the same direction. It will call the result a representation-specific residualization effect only when the observed effect differs from the matched-control effect; a common effect across R2 and matched controls is attributed to preprocessing or the shared cohort/time structure. These are descriptive criteria, not claims of causal removal.

The residualization report must include: cohort and fold counts, missingness, per-arm dimensions, finite-value checks, stress balanced accuracy and AUROC, participant-level bootstrap intervals, original/residualized/shuffled-control values, and any convergence or numerical deviations. No time, stress, participant identity, or activity labels may be used to alter preprocessing or pooling.

## Stop rule

If the exact 539-window join, time-variable join, participant fold isolation, finite-value checks, or matched-arm row identity fails, stop before fitting and mark the analysis blocked. Do not access restricted auxiliary datasets.
