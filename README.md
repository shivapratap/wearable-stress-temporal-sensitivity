# Temporal sensitivity of wearable stress classifiers

This repository contains code to reproduce experiments on whether wearable stress classifiers are sensitive to **time within a recording session**. In laboratory protocols, rest and stress tasks often occur at different times. A classifier may therefore distinguish the scheduled conditions using physiological information associated with session time, the tasks themselves, or both. The analyses measure how predictions change under temporal adjustment; they do not determine the causal source of predictive information.

Two publicly available datasets are analyzed separately: **WESAD** and **PhysioNet Non-EEG**. The primary comparison uses 60-second, non-overlapping windows of scheduled stress and initial rest. It contains 400 windows from 15 WESAD participants and 139 windows from 20 Non-EEG participants. Models are evaluated by leaving one participant out at a time, so the participant being scored is excluded from training and training-time preprocessing.

The main workflow extracts electrodermal activity (EDA), skin temperature and heart-rate features; fits the classifiers; and examines temporal adjustment, shuffled-time controls, later-condition scores and synthetic simulations. An additional, separately installed workflow evaluates the pretrained **NormWear** encoder and matched conventional features for EDA and EDA plus acceleration.

## What you need

- macOS or Linux; Windows users can use a Linux environment such as WSL.
- Python **3.13** for the main analysis and Python **3.12** for the simulation and optional NormWear environment. CPU execution is sufficient; no GPU or R installation is required.
- The original datasets, downloaded separately. The repository does not include recordings, questionnaires, participant-level feature tables or model weights.
- Disk space for extracted data and run outputs. Runs create separate working directories and retain logs and generated files.

Obtain [WESAD](https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html) and [PhysioNet Non-EEG v1.0.0](https://physionet.org/content/noneeg/1.0.0/) under their publishers' terms. Place the WESAD participant folders directly under a `WESAD` directory. Place the Non-EEG files directly under another directory, retaining the `SubjectN_AccTempEDA.hea`, `.dat` and `.atr` files and `SubjectN_SpO2HR.hea` and `.dat` files for subjects 1–20. The `.atr` annotation files are required. Full file requirements and dataset citations are in [data preparation](docs/DATA.md).

## Install and check the main analysis

From the repository directory, create the two environments and run the data-free checks:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
python3.12 -m venv .venv-simulation
.venv-simulation/bin/python -m pip install -r requirements-simulation.txt

.venv/bin/python run_study.py check
.venv/bin/python -m unittest discover -s tests -v
```

The first check should report `"status": "PASS"`; the tests should finish with `OK`. These checks verify packaged files and selected analysis properties without the datasets. The separate environments preserve the numerical stacks used for the main analysis and simulations.

## Run the main analysis

Replace the example paths with your extracted dataset directories. Quote paths containing spaces. Choose a **new** output directory; the runner refuses to overwrite an existing one.

```bash
.venv/bin/python run_study.py run \
  --wesad /path/to/WESAD \
  --noneeg /path/to/noneeg/1.0.0 \
  --simulation-python .venv-simulation/bin/python \
  --profile full \
  --output runs/full-reproduction
```

The `full` profile starts with the raw datasets, runs the primary and sensitivity analyses, performs 500 shuffled-time repetitions and 44,100 simulation classifier fits, and generates the main analysis tables and figures. It compares the resulting aggregate tables with the packaged reference results. A previous local full run took approximately eight minutes, but runtime depends on hardware and storage.

For a shorter check, use `--profile core` for raw processing, primary analyses and selected sensitivity analyses, without the shuffle experiment, simulations or publication displays. Use `--profile smoke` to add a 630-fit simulation check. These profiles do **not** reproduce every result. Both require the raw datasets unless you supply an existing private feature cache as described in [data preparation](docs/DATA.md).

The run directory contains:

- `run_manifest.json` — status, input hashes, environment information, commands and timestamps.
- `comparison.json` — comparisons against the applicable aggregate reference tables. A successful full run reports `"status": "PASS"`; inspect mismatches if it fails.
- `logs/` — retained output and errors for each stage.
- `output_hashes.json` — hashes of generated files.
- `work/` — generated windows, features, participant-level predictions, tables and figures. The publication displays are in the `publication_displays_20261022/` directory beneath `work/`.

A run can also be checked again with `.venv/bin/python run_study.py compare --output runs/full-reproduction --full`. The historical names in output paths are preserved for compatibility; output timestamps in the run manifest identify the new execution.

## Run the NormWear comparison

This optional analysis uses a fixed pretrained encoder and compares its EDA and EDA-plus-acceleration representations with matched conventional features. It fits participant-held-out classifiers before and after ridge adjustment for two time coordinates. It is a complementary experiment: its ridge adjustment differs from the main workflow's linear adjustment, so their numerical effects are not directly interchangeable.

First complete a `core` or `full` main run. Obtain [NormWear v1.0.0-alpha](https://github.com/Mobile-Sensing-and-UbiComp-Laboratory/NormWear/releases/tag/v1.0.0-alpha) and its `normwear_pretrain_ckpt.pth` checkpoint under the upstream terms. The checkout directory must be named `NormWear`, at commit `ae87d940d907e1a0d104d313bde968aa8ce23099`. The runner checks the commit, tracked changes and checkpoint SHA-256. The checkpoint is approximately 545 MB and is not included here.

```bash
python3.12 -m venv .venv-normwear
.venv-normwear/bin/python -m pip install -r normwear/requirements.txt

.venv-normwear/bin/python normwear/run_normwear.py \
  --study-run runs/full-reproduction \
  --wesad /path/to/WESAD \
  --noneeg /path/to/noneeg/1.0.0 \
  --normwear-repo /path/to/NormWear \
  --checkpoint /path/to/normwear_pretrain_ckpt.pth \
  --output runs/normwear-reproduction
```

This generates technical windows, extracts 1,419 EDA and EDA-plus-acceleration representations on the CPU, joins the primary cohort and runs the comparison. It can take **hours**. On macOS, `caffeinate -i` before the command can prevent idle sleep during the run; keep the datasets available throughout. Logs and intermediate participant-level data are in the output directory. A successful aggregate comparison is recorded as `"pass": true` in `runs/normwear-reproduction/comparison.json`.

The runner can also use private precomputed representations with `--representations`; that skips encoder extraction and does not verify raw processing. See the [NormWear guide](normwear/README.md) for file requirements, model details and validation limits.

## How to interpret the results

The task labels identify experimental protocol conditions, not a clinical stress diagnosis. Later relaxation and amusement outputs are classifier scores, not validated measures of stress in those conditions. The main temporal adjustment is a sensitivity analysis: when condition and time are correlated, a performance decline after adjustment does not by itself establish how much prediction was caused by time or confounding. The simulations illustrate this interpretive limitation and do not simulate NormWear.

Non-EEG heart-rate alignment uses an unverified same-start assumption, and cross-dataset EDA units are not established as comparable. The exact pretraining exposure of the NormWear checkpoint is incomplete. The historical later-relaxation challenge is exploratory; contemporaneous source/environment snapshots and independently verified first-inspection records were not recovered for all analyses. A new run records its own execution but does not resolve those historical uncertainties. See [methods](docs/METHODS.md) and [reproduction limits](docs/REPRODUCIBILITY.md).

## What was validated

A local full main-analysis run reproduced all 16 aggregate reference CSVs exactly. A separate raw-data NormWear extraction using the frozen technical-window manifests reproduced all 72 paired aggregate reference rows exactly. Technical-window generation was checked separately in a clean Python 3.12 environment and matched the original manifests byte for byte; it was not combined with fresh extraction in a single clean-environment run. Details are in [main validation](docs/VALIDATION.md) and the [NormWear guide](normwear/README.md). Numerical results can vary across environments; review comparison reports instead of assuming a mismatch is equivalent.

## Repository contents and reuse

| Path | Purpose |
| --- | --- |
| `run_study.py` | Main workflow, input checks, run records and reference comparisons |
| `workflow/` | Analysis scripts and method specifications |
| `normwear/` | Optional pretrained-encoder workflow, dependencies and documentation |
| `reference/` | Aggregate reference outputs used for verification |
| `provenance/` | Source hashes and documented adaptations |
| `docs/` | Dataset instructions, methods, validation and limitations |
| `tests/` | Data-free checks |

Raw data, private caches, model checkpoints and generated runs must remain outside version control; the supplied `.gitignore` excludes the usual local locations. Review files before sharing, including generated outputs and any files added outside those locations.

No code license has yet been selected. Public access alone does not grant permission to reuse the code. Dataset and NormWear terms apply separately; see [NOTICE.md](NOTICE.md). Citation and publication metadata still need to be completed by the project owner.

### Schedule-association diagnostic

The [association workflow](association/README.md) contains the schedule sweep, nine WESAD contrasts, robustness checks, conditional prediction-error bootstrap, aggregate reference outputs, and scripts for the two manuscript figures.
