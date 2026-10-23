# Executed local validation — 23 October 2026

**PASS.** A complete raw-to-results reproduction ran successfully in the new repository directory. It included all 500 shuffled-time repetitions, all 44,100 production simulation classifier fits, the diagnostic figures, and all three publication figures/tables. Elapsed time: 8.2 minutes on the local machine.

- The raw-derived feature table and window manifest are byte-for-byte identical to the original local Study 2A artifacts.
- All **16 aggregate reference CSVs** matched, covering **36,318 cells** with maximum numerical difference **0**.
- Eight additional private local CSV comparisons covered **60,210 cells** in the primary held-out predictions, participant metrics, time variables, temporal coefficients, relaxation scores, and WESAD amusement scores. They also matched with maximum numerical difference **0**. Individual-level files are not included in the public package.
- The final runner and public files were copied into a separate temporary directory, without local settings/cache. The relocated cached-data smoke run passed all 10 applicable references and all 630 simulation smoke fits. That check validates the portable runner and cached route; it does not replace the full raw run.
- Seven automated checks passed: source/reference integrity, result-change detection, identity/nonfinite-value detection, protection against overwriting existing runs, exclusion of individual-level reference data, rejection of altered same-size cohorts, and held-out label isolation. All 24 Python sources parsed successfully.
- The corrected publication Markdown table has all four dataset/representation rows; the numerical CSV continues to match the historical CSV.

The analysis used Python 3.13.9 with NumPy 2.3.5, SciPy 1.16.3, scikit-learn 1.7.2, and Matplotlib 3.10.6. Simulation used Python 3.12.14 with NumPy 1.26.4, SciPy 1.11.4, and scikit-learn 1.4.2. Requirements pin the installed numerical stacks.

Machine-readable aggregate evidence is in `validation_summary.json`. Complete local logs and outputs are retained under the Git-ignored `runs/raw-reproduction-20261023/` and `runs/final-portability-smoke-20261023/` directories. A public clone creates new evidence by running `run_study.py` with the original datasets.

The raw reproduction was started while final packaging checks were being completed; the numerical workflow files were unchanged during execution. The final runner adds a primary-ID fingerprint gate and driver/requirements snapshots; that gate also passed on the fresh raw feature table, and the final relocated smoke run exercised the final runner.

Dependency installation into a clean environment and a Docker image build were not performed. These checks establish local numerical reproduction and relocation, with the historical/scientific limits in `REPRODUCIBILITY.md` retained.
