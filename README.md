# Study 2A: temporal sensitivity of wearable stress classifiers

Reproduce the Study 2A analyses of WESAD and PhysioNet Non-EEG: raw-data auditing, 60-second windows, physiological features, participant-held-out classification, temporal sensitivity, shuffled-time controls, later-block score diagnostics, and synthetic calibration.

The frozen primary cohort contains **539 windows from 35 participants**: 400 WESAD windows from 15 participants and 139 Non-EEG windows from 20 participants. The primary endpoint is scheduled stress versus initial rest. Later relaxation and amusement blocks are descriptive challenges.

## Setup

Use Python 3.13 for the analysis/display environment and Python 3.12 for the separate simulation environment. The historical simulation used an older numerical stack. Matching both environments avoids silently changing that experiment during reproduction.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
python3.12 -m venv .venv-simulation
.venv-simulation/bin/python -m pip install -r requirements-simulation.txt
.venv/bin/python run_study.py check
.venv/bin/python -m unittest discover -s tests -v
```

Obtain the original datasets as described in [docs/DATA.md](docs/DATA.md). Raw recordings and participant/window feature data are supplied locally and excluded from Git. No GPU, R installation, notebooks, or external feature package is needed.

## Reproduce all results

Run from this repository directory, giving the two extracted dataset folders:

```bash
.venv/bin/python run_study.py run \
  --wesad /path/to/WESAD \
  --noneeg /path/to/noneeg/1.0.0 \
  --simulation-python .venv-simulation/bin/python \
  --profile full \
  --output runs/full-reproduction
```

`full` recomputes the raw-to-results pipeline, all **500** shuffled-time repetitions, all **44,100** simulation fits, and the publication tables and figures. It compares every packaged reference CSV. Existing output directories are refused; choose a new directory for each run.

`core` runs raw processing, primary analyses, later-block diagnostics, HR-free sensitivity, and HR/temperature transfer, while omitting the large shuffle/simulation experiments and publication displays. `smoke` adds the 630-fit simulation smoke experiment to `core`; it is a partial pipeline check. Neither profile reproduces every publication result.

```bash
.venv/bin/python run_study.py run \
  --wesad /path/to/WESAD --noneeg /path/to/noneeg/1.0.0 \
  --simulation-python .venv-simulation/bin/python \
  --profile smoke --output runs/smoke
```

The run creates:

- `run_manifest.json`: environments, input hashes, cohort checks, executed commands, timestamps, and run status.
- `logs/`: one retained stdout/stderr log per stage.
- `comparison.json`: file and cell comparisons against the packaged aggregate references.
- `output_hashes.json`: SHA-256 hashes of produced files.
- `work/study2a_protocol_time_audit/`: newly computed manifests, predictions, diagnostics, tables, and figures.

The three publication figures and results tables are under `work/study2a_protocol_time_audit/reports/publication_20261022/publication_displays_20261022/`. The date labels preserve the historical workflow layout; the actual execution timestamps are in the run manifest.

## Repository guide

| Location | Contents |
|---|---|
| `run_study.py` | Portable orchestration, preflight checks, run recording, and numerical comparisons |
| `workflow/` | Study-specific analytical code, configuration, and original method specifications |
| `reference/` | Frozen aggregate numerical targets; no individual physiological data |
| `provenance/` | Original/package source hashes and explicit adaptation diffs |
| `docs/` | Data preparation, methods, reproduction limits, code changes, and local validation |
| `tests/` | Data-free checks of result comparison, source integrity, and fold isolation |

A private feature-cache route is documented in [docs/DATA.md](docs/DATA.md). It supports faster downstream checks but does not validate raw-data processing.

See [docs/METHODS.md](docs/METHODS.md) for the analysis sequence, [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for acceptance rules and historical limits, and [docs/VALIDATION.md](docs/VALIDATION.md) for the executed local reproduction.

## Interpretation and reuse

Temporal adjustment is a sensitivity diagnostic under condition–time collinearity. A performance drop does not identify a causal proportion of confounding. Later-block outputs are classifier scores, with no validated stress ground truth for those blocks. Non-EEG HR alignment remains an explicit same-start assumption; cross-dataset EDA units are not established as comparable.

This repository was assembled after inspection of the study results. It provides a fresh reproducible execution record. Contemporaneous Stage 2–5 source/environment snapshots and first-inspection records were not recovered in the source audit. The historical relaxation challenge is exploratory.

Code licensing has not been selected by the owner; see [NOTICE.md](NOTICE.md). Dataset terms remain with their original publishers. This directory is prepared locally; publishing to GitHub is a separate action.
