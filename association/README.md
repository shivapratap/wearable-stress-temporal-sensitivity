# Schedule association and prediction-error analyses

These scripts reproduce the supplemental analysis for the schedule-based diagnostic. They reuse the frozen primary classifier and synthetic generator. The public reference files contain aggregate real-data outcomes and simulated repetition summaries. Real participant-level predictions and features must be generated locally from licensed copies of the datasets. Keep generated runs out of version control.

## Inputs and environments

From the repository root, follow the main README to create the main and simulation environments. To reproduce these results, create a fresh full main run. Set the following shell variables to your local directories:

```sh
study_run=runs/full-reproduction
wesad=/path/to/WESAD
output=runs/association-reproduction
```

Use a new output subdirectory for each analysis. The WESAD root must contain participant folders with the original questionnaires, which provide the order of amusement and stress. The full main run provides Stage 1 window features, Stage 3 time metadata and the saved primary and HR-free held-out predictions.

## Analysis

```sh
.venv-simulation/bin/python association/nine_cell_adjustment.py \
  --study-run "$study_run" --wesad "$wesad" --output "$output/nine"

.venv-simulation/bin/python association/sweep_simulation.py \
  --study-run "$study_run" --wesad "$wesad" --output "$output/sweep"

.venv-simulation/bin/python association/run_robustness.py \
  --study-run "$study_run" --wesad "$wesad" --output "$output/robustness"

.venv-simulation/bin/python association/run_weighting_bootstrap.py \
  --study-run "$study_run" --wesad "$wesad" --nine-results "$output/nine" \
  --output "$output/bootstrap"
```

The nine-contrast script uses 100 condition-only repetitions and 10,000 participant bootstraps. The sweep uses 50 repetitions per version/flip-count/SNR stratum and seed 20261212. The robustness runs use the archived sweep to select fixed low, intermediate and high association schedules and use 100 paired repetitions, derived from the frozen feature seed 20261022. Reversal assignments are regenerated locally. Bootstrap intervals use seed 20261214, are pointwise, and are conditional on saved predictions. The nine contrasts share participants and windows.

## Figures

Install the additional dependencies in the main display environment, then render standalone vector PDFs.

```sh
.venv/bin/python -m pip install -r association/requirements-figures.txt
mkdir -p "$output/figures"
.venv/bin/python association/generate_figure1.py \
  --study-run "$study_run" --output "$output/figures/figure1.pdf"
.venv/bin/python association/generate_figure2.py \
  --study-run "$study_run" --wesad "$wesad" --output "$output/figures/figure2.pdf"
```

Figure 1 reads the scored time metadata and the original bundled simulation summary. Figure 2 reads the archived diagnostic summaries and reconstructs the protocol timeline from the permitted local inputs. Both use vector drawing commands and embed their plot fonts.

The nine-contrast ledger in `reference/` contains only contrast-level summaries. The weighting and robustness reference tables omit held-out participant identifiers and schedule reversal rosters, respectively. The scripts regenerate those inputs locally as needed. The historical figure diagnostics use a rounded archived ledger; manuscript prediction errors use the full-precision weighting and bootstrap outputs.
