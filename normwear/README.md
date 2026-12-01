# NormWear complementary analysis

This component reconstructs the NormWear EDA and EDA+ACC comparison and its matched conventional controls. It is separate from the main handcrafted analysis; the main runner does not install or execute NormWear.

## Status and limitations

The adapter and numerical routines are adapted from the Study 2E source files; the stress-only runner omits unrelated Study 2E probes. A full raw-to-results extraction has been validated locally with the original Python 3.12 model environment and the frozen technical-window manifests. The separate manifest-generation stage was tested in a clean Python 3.12 environment and reproduced both historical manifests byte for byte. A single uninterrupted run combining manifest generation with extraction in the clean environment has not been tested. Cached representations are participant-level derived data and should remain private.

The original [implementation record](IMPLEMENTATION_RECORD.md) identifies the official repository commit and checkpoint. The encoder uses fixed parameters; preprocesses EDA or EDA plus three-axis acceleration at 65 Hz; extracts ten six-second segments; and averages patch-0 CLS embeddings across segments. The [frozen residualization specification](RESIDUALIZATION_SPEC.md) describes the analysis. Primary linear adjustment and this ridge adjustment use different methods and should not be treated as directly comparable. Checkpoint pretraining exposure is incompletely documented.

## Inputs and environment

Run the main analysis with the `core` or `full` profile first. The NormWear pipeline needs its feature table and time-variable output. For raw extraction, obtain the official [NormWear v1.0.0-alpha release](https://github.com/Mobile-Sensing-and-UbiComp-Laboratory/NormWear/releases/tag/v1.0.0-alpha), check out commit `ae87d940d907e1a0d104d313bde968aa8ce23099` in a directory named `NormWear`, and obtain `normwear_pretrain_ckpt.pth` separately under the upstream terms. The runner checks its SHA-256. Do not commit model weights or raw recordings. The frozen adapter versions are in `adapter_environment.lock` (the `python==3.12` line is descriptive, not a pip requirement). `requirements.txt` adds scikit-learn and pandas for the downstream analysis and manifest generator. The combined environment was installed and tested on macOS with Python 3.12; confirm historical downstream versions before claiming historical environment identity.

```bash
python3.12 -m venv .venv-normwear
.venv-normwear/bin/python -m pip install -r normwear/requirements.txt
```

The raw route creates two technical-window CSVs from the input recordings using the original provenance rules. The Non-EEG path must include the 20 `SubjectN_AccTempEDA.atr` annotation files; a copy containing only signal files is insufficient. These are distinct from the main analysis window manifest; extraction expects 1,419 unique rows. Alternatively, pass an existing private directory with `--windows`. Each raw dataset path must follow the layouts in `../docs/DATA.md`.

```bash
.venv-normwear/bin/python normwear/run_normwear.py --study-run runs/core \
  --wesad /path/to/WESAD --noneeg /path/to/noneeg/1.0.0 \
  --normwear-repo /path/to/NormWear --checkpoint /path/to/normwear_pretrain_ckpt.pth \
  --output runs/normwear-raw
```

Alternatively, downstream analysis can start from the ten original private representation CSVs, or the six matched and NormWear CSVs used by this paper:

```bash
.venv-normwear/bin/python normwear/run_normwear.py --study-run runs/core \
  --representations /path/to/representations_v1 --output runs/normwear-cached
```

This skips encoder inference and does not verify raw preprocessing or checkpoint identity. The runner records input hashes and individual stage logs; output directories must be new. The six files required are `normwear_eda_only.csv`, `normwear_eda_acc.csv`, and `r1_matched_eda_only.csv`, `r1_matched_eda_acc.csv`, `r3_matched_eda_only.csv`, `r3_matched_eda_acc.csv`. Derived cohort, predictions and outputs stay under the ignored `runs/` directory. The runner compares paired aggregate results against `reference/normwear_paired_differences.csv` with absolute tolerance 1e-8 and writes `comparison.json`. Differences can arise from numerical environments; investigate a failed comparison rather than assuming it is equivalent.

## Local validation

The technical-window generator produced 705 Non-EEG and 714 WESAD windows; both CSVs matched the original manifests byte for byte. A cached-representation run reproduced all 72 aggregate paired-comparison rows with maximum absolute difference 0 on Python 3.13.9, NumPy 2.3.5, SciPy 1.16.3 and scikit-learn 1.7.2. This does not test the separate pinned encoder environment or fresh embedding extraction.

On 1 December 2026, the external checkout and checkpoint matched the recorded commit and SHA-256. A clean Python 3.12 installation passed `pip check`, imports, and all eight repository tests. In that environment, regenerated technical-window CSVs matched both historical files byte for byte, and a cached-representation run matched all 72 paired comparison rows exactly. Fresh inference was checked on one WESAD window for both input configurations; its embeddings differed from the historical cache by at most 1.67e-6 and matched-control features matched exactly. A subsequent fresh raw-to-results run using the frozen technical manifests completed: 1,419 cache entries were generated and all 72 paired aggregate reference rows matched exactly. The run matched all 110 files in the original source-identity audit. The residualization metadata reports 539 cohort windows, 6,468 finite predictions, 420 participant-metric rows, 210 fold checks, no train/test overlap and matching held-out window IDs. Extraction used four local workers with the thread settings recorded in the ignored run directory `runs/normwear-raw-validation/parallel_worker_record.txt`. It did not use the clean installation or regenerate the technical manifests within that same run.

The exact dependency resolution from the clean validation environment is recorded in `requirements-resolved-macos-arm64.lock` for inspection; it is specific to the tested macOS ARM64 environment.
