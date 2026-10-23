# Study 2A EMBC four-page technical outline

This is a positioning outline, not manuscript prose. It is restricted to the
validated facts pack and preserves the strict three-signal transfer block.

## Page 1 — Motivation, protocol, and reproducibility boundary

- Problem: protocol-defined stress labels can be inseparable from elapsed time,
  task order, recovery, and broader activation.
- Prior boundary: *Stress Lingers* already examined WESAD task-order effects;
  the present Amusement analysis is a frozen-model extension, not the first
  WESAD order study.
- Related-work boundary: Aydoğan and Villagra Povina (2026), “Stress or
  arousal? Exercise confounding in wearable stress detection,”
  DOI `10.1088/1873-4030/aea41e`, provides an exercise-specificity challenge
  and a separate transfer analysis. Its exact PhysioNet accession/record
  overlap with this project’s Non-EEG release is unverified; do not claim the
  same cohort or first exercise-confounding evidence.
- Data and provenance: WESAD (15 participants) and PhysioNet Non-EEG (20);
  original-file reconstruction, hashes, raw annotations, condition-pure
  60-second windows.
- Primary endpoint: WESAD Baseline vs Stress; Non-EEG first Relaxation vs
  Cognitive Stress. Participant is the independent unit.
- Measurement limits stated before results: WESAD BVP-derived HR, Non-EEG
  recorded HR under unverified same-start convention, and Non-EEG EDA `NU`
  without authoritative μS calibration.
- Keep Hongn out of the paper and out of this validation path; it remains a
  separately locked one-shot external-validation resource.

## Page 2 — Frozen benchmark and protocol-time diagnostic

- Frozen feature table: EDA, skin temperature, and median HR; first differences
  expressed per second; no HRV or dynamics claim.
- Stage 2: training-fold median imputation, standardization, weighted L2
  logistic regression, participant-wise LOSO, threshold 0.5.
- Report WESAD and Non-EEG participant-level sensitivity, specificity, BA, and
  AUROC with equal-participant bootstrap intervals.
- Stage 3: normalized session midpoint computed from recording time and duration
  without labels; protocol-only LOSO diagnostic; interpret perfect decoding as
  structural label/time separation.

## Page 3 — Temporal sensitivity, decomposition, and control

- Stage 4: for each fold and feature, fit training-participant weighted OLS on
  normalized session midpoint; transform held-out rows; rerun the unchanged
  classifier pipeline.
- Report paired participant-level changes. Use “sensitivity to removing a
  time-associated component,” not “confound removed” or causal effect.
- Show the law-of-total-covariance decomposition: between-condition and
  within-condition components; state that it does not partition accuracy loss.
- Stage 5: 500 within-participant shuffles of time, full fold-contained rerun.
  The frozen primary criterion is the one-sided empirical statistic
  `(1 + count(shuffled_change <= real_change)) / 501`; the real balanced-
  accuracy change is more negative than all 500 shuffled changes in both
  datasets (p=0.001996). Describe this as differing from the shuffled-time
  control, not as proof of temporal causality.

## Page 4 — Frozen Amusement challenge and limits

- Score six eligible Amusement windows per participant with the corresponding
  reproduced Stage 2 LOSO model; Amusement never enters fitting.
- Show participant-level Stress-minus-Amusement probability contrasts by order:
  Version A n=8, Version B n=7, pooled n=15; 10,000 participant resamples,
  seed 2027.
- Verify and state the source order: Version A is Baseline → Amusement →
  Meditation I → Stress → Rest → Meditation II; Version B is Baseline → Stress
  → Rest → Meditation I → Amusement → Meditation II. The observed positive
  Version A Stress-minus-Amusement contrast and near-zero Version B contrast
  are consistent with an order-related difference, including possible carryover
  after Stress. They cannot identify causality or separate order from posture,
  recovery, task history, or task identity.
- Close with strict-transfer **BLOCKED** status. Do not show a transfer figure
  or report transfer performance in the main narrative.

## Figure-to-claim map

| Figure | Claim permitted |
|---|---|
| Stage 2 LOSO | Frozen within-dataset benchmark performance under participant-wise validation. |
| Stage 3 time-only | Protocol time structurally separates labels; not causal evidence. |
| Stage 4 nuisance/removal and covariance | Performance is sensitive to removal of a fold-contained time-associated component; covariance has between- and within-label contributions; neither is causal attribution. |
| Stage 5 shuffle | Under the frozen one-sided criterion, the real balanced-accuracy change is more negative than all 500 shuffled changes in both datasets (p=0.001996); this is a control contrast, not proof of causality or artifact. |
| WESAD Amusement | Descriptive order-stratified frozen-model challenge; not stress specificity, ground-truth Amusement classification, or causal order evidence. |
| No strict-transfer figure | Measurement/provenance gate is unresolved; no validated three-signal cross-dataset claim. |

## Required language discipline

Use “associated with,” “sensitive to,” “descriptive,” “challenge diagnostic,”
and “blocked by measurement provenance.” Avoid “caused,” “confounded” as a
causal conclusion, “stress-specific,” “validated,” “generalizes across
datasets,” and “first task-order evidence.”
