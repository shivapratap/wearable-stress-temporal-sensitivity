# Minimal temporal-sensitivity simulation

**Specification date:** 22 October 2026  
**Status:** Frozen before synthetic outcome generation.  
**Question:** Can the frozen temporal-adjustment diagnostic reduce participant-held-out classification when features contain a known condition response but no independent time drift, and how does that compare with a linear time-only signal? This experiment calibrates interpretation; it does not identify the mechanism generating real recordings.

## Schedule and rows

Analyse WESAD and Non-EEG separately. Use exactly the audited primary participants, selected window IDs, binary labels, start/end timestamps, normalized session midpoints, per-participant counts, and leave-one-participant-out (LOSO) folds: WESAD has 400 windows/15 participants (Baseline versus Stress); Non-EEG has 139 windows/20 participants (first Relaxation versus Cognitive Stress). Times are the existing `normalized_session_midpoint` based on full recording duration. Read schedule metadata only; never load or use real feature values. Use 25 synthetic standardized dimensionless coordinates with the same names/order as the frozen Stage 2 features.

Run two label schedules on the same IDs and times:

1. **Original:** the exact audited labels.
2. **Partially counterbalanced illustration:** within each participant, sort by `(start_sec, window_id)`. In lexically sorted participant order, alternate stress-first and rest-first. For stress-first, assign the participant's exact observed stress count to the earliest ranks and rest to remaining ranks. For rest-first, assign the exact observed rest count to earliest ranks and stress to remaining ranks. This preserves each participant's class counts, rows, times, durations, and folds, changing only synthetic labels/order. Do not optimize the allocation. Check and report class counts in five fixed bins `[0,.2), [.2,.4), [.4,.6), [.6,.8), [.8,1]` (the final bin includes 1), pooled time range for each class, and Pearson correlation of binary label with normalized time. Call this a partially counterbalanced illustration: overlapping ranges do not guarantee condition/time independence, and the synthetic schedule does not repair the real recordings.

## Synthetic feature generator

For participant `i`, window `w`, and coordinate `j`, use

`X_iw = u_i + a_i * lambda_C * A * y_iw + lambda_T * B * g(t_iw) + epsilon_iw`.

Here `y=-1` for rest and `y=+1` for stress. `u_i` is a 25-vector with independent `Normal(0, 0.5^2)` entries. `a_i=exp(Z_i - 0.5*0.2^2)`, `Z_i~Normal(0,0.2^2)`, so gains are positive with mean one; the gain multiplies only the condition term. `A` and `B` are fixed, dense, orthogonal 25-vectors of norm `sqrt(25)`: normalize `sin(j*sqrt(2))`, `j=1..25`, to get A; remove the projection of `cos(j*sqrt(3))` on A and normalize to get B. Both vectors are fixed for every replicate.

The noise coordinates are independent `Normal(0,1)` for every row and feature. On the linear-time arm, `g(t)` is normalized session midpoint centered and scaled to root-mean-square one over the selected dataset rows. It is the same for both schedules because timestamps do not change.

The single SNR is `0.04`, defined as expected total squared signal norm divided by expected total squared noise norm. With 25 independent unit-variance feature-noise coordinates and loading norms squared equal to 25, this is also the average coordinate-wise SNR. It is not the SNR along an oracle-known unit loading direction: projection aggregates independent noise across 25 coordinates and yields directional SNR `25*0.04=1.0`.

| Generator | `lambda_C` | `lambda_T` | Absent term |
|---|---:|---:|---|
| Condition-only | `sqrt(0.04 / exp(0.04))` | `0` | Time term, exactly (`B` contribution zero) |
| Linear-time-only | `0` | `sqrt(0.04)` | Condition term, exactly (`A` contribution zero) |
| Zero-signal control | `0` | `0` | Both signal terms, exactly |

The condition amplitude accounts for `E[a_i^2]=exp(0.04)`. The time amplitude uses `RMS(g)=1`. The zero-signal control retains participant intercepts and noise. Use 100 repetitions per main generator/schedule/dataset and 10 control repetitions per schedule/dataset. Do not require each zero-signal finite sample to equal chance.

## Random numbers and pairing

Master seed: `20261022`. Use NumPy `SeedSequence` and `default_rng` with integer seed tuple `(master_seed, dataset_code, repetition_index, component_code)`. Dataset codes: WESAD 1, Non-EEG 2. Component codes: participant intercepts 1, participant gains 2, feature noise 3, within-participant time permutation 4. Main repetitions are indexed 1–100; zero-control repetitions are indexed 1001–1010. Draw participants and windows in the fixed sorted schedule order.

Generator and schedule are omitted from the seed tuple to pair intercepts, gains, noise, and time permutations across those comparisons. The counterbalanced labels change the condition feature term while preserving all other row draws. The shuffled-time assignment uses one independent component stream per repetition/dataset, permutes observed normalized times within each participant, and is reused across both generators and schedules. For each component stream, save the seed tuple. Verify that regenerating a chosen feature array with the same tuple gives exactly the same array.

## Frozen analysis pipeline

For every dataset, schedule, repetition, and held-out participant, use these three arms:

1. **Original:** fit on generated features as is.
2. **Actual-time-adjusted:** for each coordinate, fit `X_j=beta_0j+beta_1j*t_norm+error` by weighted least squares on training participants only. Each training participant contributes total nuisance-fit weight one (`1 / that participant's training-window count`). Apply those training coefficients to training and held-out rows at actual normalized time and subtract the fitted value.
3. **Shuffled-time-adjusted:** use the repetition's one within-participant permutation of normalized times. Keep feature rows, labels, IDs, and participants fixed. Fit the same weighted training-only nuisance regressions against permuted training times and residualize using those permuted times, including for the held-out participant.

In every arm, fit median imputation and `StandardScaler` on training rows only, then `LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, tol=1e-8, fit_intercept=True)`. Use classifier weights `1 / count(training participant, class)`, so each training participant-class total is one. Use threshold 0.5. No hyperparameter search or other classifier is allowed. The imputer and scaler use their usual unweighted training-row fit, matching Stage 2. Temporal regression is fitted before imputation/scaling, matching Stage 4. Keep participant folds disjoint.

## Outcomes

For each held-out participant, compute BA and AUROC separately for all three arms. Primary: participant-equal mean paired BA change (adjusted minus original), with actual-time and shuffled-time adjustment reported separately. Secondary: participant-equal mean AUROC and paired AUROC change. Report original and adjusted means, mean paired changes, standard deviation across repetitions (Monte Carlo SD), and `SD/sqrt(R)` Monte Carlo standard error, separately by dataset, schedule, generator, and adjustment arm. Show the zero-signal controls separately with `R=10`. Store participant-level rows and repetition-level equal-participant summaries. These Monte Carlo summaries condition on the fixed audited participants/schedule; they are not participant-bootstrap intervals or population uncertainty.

## Required validation and interpretation

Before outcome generation, verify source schedule IDs/participants/labels/times/counts/folds, the counterbalanced rule and participant-specific class counts, five-bin counts/ranges/correlation, loading dimensions/norms/orthogonality, exact absent terms, amplitudes, and the expected 42,000 main plus 2,100 zero-control classifier fits. Run a functional smoke test through all generators, schedules, arms, zero control, and folds. Check participant disjointness, training-only preprocessing/regression, shuffle multiset preservation, finite outputs, participant-equal metrics, and deterministic regeneration. Record any implementation defect and correction without changing scientific parameters.

If condition-only features lose BA under actual-time adjustment, that shows this operation can remove information from a known condition response under the schedule despite no independent drift in the generator. If time-only features classify above chance, that shows the schedule/time relationship can support prediction in that generator. The comparisons cannot identify the source of temporal association in real data, establish that removed accuracy was artefactual, prove universal non-identifiability, or turn the shuffled-time operation into a causal test. Report all results, including weak or contrary findings, without an outcome-dependent gate.

## Planned outputs

The dated run directory contains the amendment/spec/config, runner, environment and seed manifest, source/config/code hashes, validation results, schedule diagnostics, participant metrics, repetition metrics, summary table, a compact figure, and a run log. Store only synthetic generated feature values/predictions in this run directory; never write to historical real-data outputs.
