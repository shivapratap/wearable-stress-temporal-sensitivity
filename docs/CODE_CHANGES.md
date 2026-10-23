# Packaging changes

The core `src/*.py` numerical implementations are copied byte-for-byte from the located Study 2A bundle. Their provenance is in `provenance/source_manifest.csv`. The original sources remain in the parent workspace.

1. Added `run_study.py` to create isolated run workspaces, stage code, link local raw locations, enforce cohort/input checks, execute analyses in dependency order, record hashes/environments/logs, and compare reference outputs. It preserves the analytical scripts' historical directory layout within each run. New cache and environment handling is outside the numerical implementations.
2. Adapted the simulation's source-file inventory and hash handling. The old script required exact hashes of historical feature/time files and historical audit documents, which are not a valid freeze check for newly computed inputs. Packaged code/reference hashes are verified by the new runner; the simulation records hashes of actual current inputs/code/specification. It explicitly reports zero newly established historical pre-outcome hash checks. The original numerical simulation, seeds, repetitions, fitting, and assertions are preserved.
3. Removed R/ggplot2 subprocesses from simulation plotting/environment capture. The Python publication stage produces the simulation calibration figure. This avoids an unnecessary R dependency; it does not change synthetic arrays, predictions, or metrics.
4. Corrected the indentation of the Markdown results table append in `assemble_publication_displays.py`. The original CSV already had all rows, but its Markdown table contained only the last dataset/representation. The new table includes all four dataset/representation rows. Reference comparisons use the original full-precision CSVs.
5. Added two pinned numerical environments, data instructions, source attribution links, meaningful data-free checks, an optional Docker recipe, and CI checks. The code license remains for the owner to select.

The two modified historical files have unified diffs under `provenance/patches/`. New wrapper/docs/test files are covered by the package release hash inventory. No scientific redesign or new analysis is introduced.
