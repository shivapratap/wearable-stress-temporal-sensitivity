# Analysis methods and execution order

The analysis retains the existing Study 2A numerical implementations. Original specifications are under `workflow/study2a_protocol_time_audit/docs/`. Those documents describe the historical development stages; a fresh reproduction does not establish their historical timing. The repository runner controls execution and records a new run.

| Stage | Implementation | Output and scope |
|---|---|---|
| Raw provenance | `audit_stage0.py`, `closure_checks.py` | Raw file hashes, protocol intervals, sensor timing, annotation checks |
| HR audit | `hr_rules.py`, `noneeg_alignment_check.py` | BVP derivation rules, recorded-HR quality, fixed alignment sensitivity |
| Windows/features | `stage1_partial.py`, `stage1_three_signal.py` | Raw-derived half-open 60-second windows and common 25-feature table |
| Order reconstruction | `wesad_order_feasibility_audit.py` | Questionnaire-derived WESAD order strata |
| Primary LOSO | `stage2_loso.py` | Independent leave-one-participant-out fits within each dataset |
| Protocol-time diagnostics | `stage3_time_diagnostics.py`, `stage3_protocol_only.py` | Time coordinates, within-label associations, time-only classification |
| Temporal sensitivity | `stage4_nuisance_loso.py`, `stage4_time_covariance_decomposition.py` | Training-participant weighted temporal regression, residualized classifier, covariance decomposition |
| Later relaxation | `noneeg_relaxation_probability_audit.py` | R1 reproduction gate, then frozen-fold model scores on R2–R4 |
| WESAD amusement | `reproduce_stage2_wesad_gate.py`, `freeze_wesad_amusement_spec.py`, `score_wesad_amusement.py` | Model reproduction, eligibility, order-stratified score diagnostic |
| HR/temperature transfer | `stage6_hr_temp_transfer.py` | Source-only fits across datasets, excluding EDA |
| HR-free sensitivity | `run_hr_free_sensitivity.py` | Same primary rows/folds using 24 EDA/temperature features; later relaxation scores |
| Shuffle reference | `stage5_shuffled_time.py` | 500 within-participant time permutations; operation-specific reference |
| Synthetic calibration | `run_minimal_simulation.py` | Condition-only, linear-time-only, and zero-signal controls; original and partially counterbalanced schedules |
| Displays | `generate_validated_figures.py`, `assemble_publication_displays.py` | Diagnostic and publication figures/tables from newly computed files |

## Cohort and feature definition

Windows are 60 seconds, non-overlapping, condition-pure, and anchored to raw annotation intervals. Incomplete tails are excluded. The first three initial baseline/Relaxation windows per participant are reserved and do not enter primary fitting or scoring.

Primary WESAD rows contain 240 baseline and 160 stress windows from 15 participants. Primary Non-EEG rows contain 38 first-Relaxation and 101 cognitive-stress windows from 20 participants. Total: 539 windows and 35 participant folds. Later-block diagnostics retain their historical eligibility rules; Non-EEG relaxation challenge counts are 38/99/97/95 across R1/R2/R3/R4, excluding reserved calibration windows.

The common representation has 12 EDA and 12 skin-temperature summaries plus median HR. Summaries are mean, median, population SD/variance, minimum, maximum, range, RMS, mean absolute value, and mean/SD/mean absolute first derivative. Native-rate first differences are multiplied by sampling frequency. WESAD EDA/TEMP are 4 Hz; Non-EEG EDA/TEMP are 8 Hz. WESAD HR is derived from 64-Hz wrist BVP; Non-EEG uses recorded 1-Hz HR.

## Fitting and uncertainty

Each LOSO fold uses training-only median imputation, StandardScaler, and L2 logistic regression (`C=1`, `lbfgs`, `max_iter=2000`, `tol=1e-8`). Each training participant–class stratum contributes total classifier weight 1. The prediction threshold is 0.5. Metrics are computed within participant and averaged equally across participants. Bootstrap intervals use 10,000 participant resamples and seed 2027; paired changes resample participants with their pairing preserved.

Temporal regression uses an intercept and normalized session midpoint, fitted on training participants only, with equal total nuisance weight per participant. Held-out time is used to apply the training-fitted transformation. This access is diagnostic and does not demonstrate deployable time invariance. The shuffled-time procedure retains its original 500 repetitions and seed.

The synthetic calibration retains 100 repetitions per main dataset/generator/schedule stratum, 10 zero-signal repetitions, master seed 20261022, and 44,100 classifier fits. Smoke mode uses one main and one control repetition per stratum, totaling 630 fits. Uncertainty across synthetic repetitions is Monte Carlo SD/SE, conditional on the fixed schedules.

Non-EEG HR alignment is the same-start convention and remains unverified. Non-EEG EDA is retained in its native `NU` unit; three-signal EDA transfer across datasets is not added. Synthetic results calibrate interpretation but cannot identify the origin of the real physiological signal.
