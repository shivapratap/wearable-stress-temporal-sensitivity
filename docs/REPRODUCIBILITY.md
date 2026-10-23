# Reproduction contract and limits

A `full` run starts with local raw releases and recomputes every implemented analysis and publication display. Each execution has a new output directory, source/input hashes, environment versions, commands, stage logs, and numerical comparisons. Scripts run with numerical thread counts fixed to one. The private raw files are accessed through directory links; generated outputs are written only under the chosen run directory.

## Acceptance

The runner checks packaged source/reference integrity before execution. It then checks the frozen cohort, feature finiteness, primary ID uniqueness and the frozen primary-ID fingerprint, and raw protocol closure. The existing analytical scripts retain their fold isolation, training-only preprocessing, row identity, held-out reproduction, and metric recomputation assertions. All required reference CSVs must be generated for a full comparison.

`comparison.json` compares column names/order, row counts/order, strings, and every numerical field. Default numerical tolerances are absolute `1e-8` and relative `1e-6`, allowing serialization and floating-point differences while rejecting changed rounded results. Undefined values remain explicit empty fields. No threshold or hyperparameter is tuned to achieve a match. A mismatch is reported as a failed comparison and causes a nonzero exit status. Partial profiles identify reference files they did not execute.

A passing run is evidence for the numerical reproduction under its recorded inputs and environments. It does not prove correct construct validity or establish historical preregistration.

## Two numerical environments

The source bundle used a newer NumPy/scikit-learn stack for its real-data sensitivity analysis and an older stack for the simulation. Requirements files pin those stacks separately. The local validation records the interpreters actually used. Reinstalling all dependencies from a public package index in a clean machine/container is a separate portability check; consult `VALIDATION.md` for what was executed locally.

`--simulation-python` selects the simulation interpreter. For historical comparison, use the dedicated simulation requirements. Omitting it uses the analysis interpreter unless a private local setting supplies another interpreter. Different library versions can affect optimization and rank-based outputs; the comparison reports those differences rather than masking them.

## Source history

`provenance/source_manifest.csv` records source-relative paths and both original and packaged SHA-256 values. Adaptation diffs are retained under `provenance/patches/`. The runner copies the workflow into each run's working tree, preserving the relative paths on which the existing scripts depend. Thus analytical code is isolated from generated outputs without a large statistical refactor.

The source closure audit dated 23 October 2026 reported a numerical/provenance audit with 51 PASS, 0 FAIL, and 5 UNVERIFIABLE checks, and 2,406 numerical comparisons with no mismatches. That audit reviewed located evidence and did not rerun every model. It did not recover a standalone contemporaneous Stage 2 specification, immutable Stage 2–5 source/environment snapshots, fitted historical model artifacts, or independently timestamped first-result-inspection records. This repository does not fill those historical gaps retroactively.

The historical Non-EEG relaxation challenge has no located independently dated pre-execution specification and remains exploratory. Some preserved original specifications and generated reports contain stronger historical freeze wording. The limits stated here govern the reproduction package. Freshly running an eligibility/specification script does not make the already inspected analysis prospective.

Prior-work novelty was also not cleared by the source audit. This repository reproduces analyses and makes no priority claim.

## Data and distribution

Public references contain aggregate study statistics and synthetic repetition statistics. Raw signals, individual features, questionnaire-derived participant tables, and held-out individual predictions remain in ignored local inputs/runs. The repository contains no trained weights or pickled model objects. `git status --ignored` can be used to inspect the local boundary before publishing. No repository remote or GitHub publication is created automatically.
