# Dated amendment: minimal temporal-sensitivity simulation

**Date:** 22 October 2026  
**Status:** Frozen minimal design before synthetic outcome generation.  
**Supersedes for execution:** `../simulation_spec_20261022/SIMULATION_SPEC.md` and its YAML configuration. The earlier candidate remains unchanged as the historical planning record.

## Prior execution and outcome exposure

A targeted filename search of the project and a file inventory of `reports/publication_20261022/` found no prior synthetic feature arrays, simulation predictions/metrics, or simulation run manifest. The earlier candidate states that it had generated no samples or model fits. Before this amendment, schedule-only arithmetic was performed to check the proposed counterbalanced labels against the audited participant/time rows. That check did not generate synthetic features or inspect simulated classification results.

Real-data results were already inspected: the Step 1 audit and publication plan report the original and time-adjusted metrics. The counterbalanced rule and this amendment therefore follow real-data outcome review; this document is not prospective registration relative to the real results. No synthetic simulation outcomes were found or reviewed before fixing this reduced design. The earlier schedule-only check is prior design inspection and is disclosed rather than described as a simulation.

## Changes from the earlier candidate

Retain only condition-only (`B=0`) and linear-time-only (`A=0`) generators, the original and existing alternating-order counterbalanced schedules, one total/per-coordinate average SNR of 0.04, independent Gaussian window noise, 100 repetitions per main stratum, and 10 zero-signal repetitions per dataset/schedule. Keep the three fixed classifier arms: original features, actual-time adjustment, and one within-participant shuffled-time adjustment. Remove the mixed generator, OU noise, circular-shift trajectory, additional SNR, and any new classifier or parameter search.

Preserve the earlier loading construction, participant intercepts, positive condition gains, and amplitude rule. With 25 independent unit-variance feature-noise coordinates and loading norms `sqrt(25)`, SNR 0.04 is the expected signal energy divided by total noise energy, equivalently the average across-coordinate signal/noise ratio. Projection onto the known unit signal direction aggregates 25 independent noise coordinates and has directional SNR 1.0. Thus 0.04 is not the SNR after an oracle projection onto the loading. For condition-only, `lambda_C=sqrt(0.04/exp(0.04))`; for time-only, `lambda_T=sqrt(0.04)`.

## Fit-count check

For each generator/schedule/repetition, the total LOSO folds across datasets are `15 + 20 = 35`; each fold fits one classifier in each of three arms.

- Main: `2 generators * 2 schedules * 100 repetitions * 35 folds * 3 arms = 42,000` classifier fits.
- Zero-signal control: `2 schedules * 10 repetitions * 35 folds * 3 arms = 2,100` classifier fits.

These counts exclude smoke-test fits, which are separately reported. This amendment fixes the 42,000 and 2,100 production counts before simulation outcomes.

## Counterbalanced interpretation

Retain the existing label-assignment rule: sort each participant's windows by start time then window ID; alternate stress-first and rest-first across lexically sorted participants, assigning the exact observed participant-specific class counts to consecutive early/late ranks. Keep timestamps, participants, IDs, windows, and folds fixed. Before generating features, report pooled class counts in five fixed equal-width normalized-time bins, each class's pooled time range, and the point-biserial/Pearson correlation between binary class and normalized time. Require participant-specific class counts to match and both orders to occur. Describe the result as a partially counterbalanced illustration. Range overlap does not imply independence, and the allocation will not be optimized from classifier outcomes.

The full equations, pipeline, seed streams, checks, outputs, and interpretation limits are in `MINIMAL_SIMULATION_SPEC.md` and `simulation_config.yaml`. Those two files and this amendment are the frozen pre-outcome record. Source and configuration hashes are recorded in `validation_results.md` before production execution; the run manifest also stores them.
