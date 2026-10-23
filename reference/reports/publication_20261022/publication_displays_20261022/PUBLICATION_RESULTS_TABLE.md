# Publication results table

Primary participant-held-out classification (539 windows; 35 participants total). Values are equal-participant means; intervals are percentile participant bootstrap CIs, 10,000 resamples. Paired-change CIs are calculated from paired participant values, not from marginal intervals.

| Dataset | Features | Participants / windows | BA original (95% CI) | BA adjusted (95% CI) | Paired BA change (95% CI) | AUROC original (95% CI) | AUROC adjusted (95% CI) | Paired AUROC change (95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Non-EEG | EDA+temp sensitivity | 20 / 139 | 0.910 (0.833, 0.975) | 0.509 (0.405, 0.610) | -0.401 (-0.489, -0.316) | 0.970 (0.910, 1.000) | 0.468 (0.358, 0.573) | -0.502 (-0.607, -0.402) |

The 500 shuffled-time comparison is an operation-specific reference, not a causal test. Simulation SD/SE values are Monte Carlo variation conditional on the fixed schedules; they are not participant bootstrap uncertainty. The relaxation challenge reports uncalibrated classifier scores, not stress labels. See the full-precision CSVs for source paths, all simulation arms, challenge endpoints, and zero-signal controls.
