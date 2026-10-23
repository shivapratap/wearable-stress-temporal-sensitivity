# Data preparation

The analysis uses only the original WESAD release and PhysioNet Non-EEG v1.0.0. Obtain each dataset through its publisher and retain the publisher's attribution and use terms. No participant recordings, questionnaire files, or feature tables are bundled in the public repository.

- [WESAD public release](https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html): extract the subject folders into a directory named `WESAD`. Required participants are S2–S17 excluding S12. Each folder must contain its synchronized `<subject>.pkl` and `<subject>_quest.csv`. The full original release is recommended because the provenance auditor inventories and hashes all files beneath the supplied directory.
- [PhysioNet Non-EEG v1.0.0](https://physionet.org/content/noneeg/1.0.0/), [dataset DOI](https://doi.org/10.13026/C26Q2Z): place all records directly in a directory. For Subject1 through Subject20, supply `SubjectN_AccTempEDA.hea/.dat/.atr` and `SubjectN_SpO2HR.hea/.dat`. Preserve the original annotations and headers.

Pass the extracted directories with `--wesad` and `--noneeg`. Paths may be outside the repo and may contain spaces when shell-quoted. The runner creates directory symlinks in its private run workspace and reads the source files in place. It does not download or duplicate the raw release. Linux and macOS are the supported execution platforms; Windows should use WSL or Linux containers.

The preflight checks the expected subjects and required files. Stage 0 records the actual source hashes and raw protocol timing; the feature gate requires the expected cohort and finite features. The original releases remain the authority for source identity. The package does not claim that arbitrary altered raw data can reproduce the original study.

## Optional private feature cache

A cache skips raw preprocessing and uses an existing Stage 1 feature table. It must contain these six files, relative to its root:

```text
manifests/generated/STAGE1_COMMON_FEATURE_TABLE.csv
manifests/generated/STAGE1_WINDOW_MANIFEST.csv
manifests/generated/participant_timeline.csv
manifests/generated/STAGE1_WINDOW_EXCLUSIONS.csv
reports/generated/STUDY2A_WESAD_ORDER_PARTICIPANTS.csv
reports/generated/STUDY2A_WESAD_ORDER_POSTURE_CROSSTAB.csv
```

Create a cache by copying those files from a completed run's `work/study2a_protocol_time_audit/` tree, or use the private `local_inputs/` folder provided in the author's local checkout. Keep the cache in `local_inputs/` or another location outside version control.

```bash
.venv/bin/python reproduce.py run \
  --input-bundle local_inputs \
  --simulation-python .venv-simulation/bin/python \
  --profile core --output runs/cached-core
```

Cached runs record `input_mode: features`; they do not substantiate raw-data reproduction. A fresh raw run is required to verify feature extraction and questionnaire-derived order strata.

## Local settings

For convenience, `local_config.json` may contain `wesad`, `noneeg`, and `simulation_python` absolute paths. Command-line paths override these settings. This file and `local_inputs/` are ignored by Git. An ignored local settings file is supplied in this author's checkout; it is not part of a public clone.

## Optional Linux container

The Docker recipe installs both numerical environments under Python 3.12. It is provided as a packaging aid; the local validation did not build or execute this image.

```bash
docker build -t study2a .
mkdir -p runs
docker run --rm \
  -v /absolute/path/to/WESAD:/datasets/WESAD:ro \
  -v /absolute/path/to/noneeg/1.0.0:/datasets/noneeg:ro \
  -v "$PWD/runs":/outputs \
  study2a --wesad /datasets/WESAD --noneeg /datasets/noneeg \
  --profile full --output /outputs/full
```
