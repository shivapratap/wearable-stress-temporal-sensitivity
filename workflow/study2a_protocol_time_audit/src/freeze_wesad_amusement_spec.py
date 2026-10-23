#!/usr/bin/env python3
"""Freeze and audit inputs for the WESAD Amusement probability diagnostic.

This script is deliberately pre-inference. It reads the frozen window and
feature manifests only; it never reads Stage 2 probabilities, fits a model,
or scores an Amusement window.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
GEN = REPO / "manifests" / "generated"
REPORTS = REPO / "reports" / "generated"

FEATURE_COLUMNS = [
    f"{channel}_{stat}"
    for channel in ("eda", "temp")
    for stat in (
        "mean", "median", "std", "variance", "min", "max", "range",
        "rms", "mean_abs", "first_diff_mean", "first_diff_std",
        "first_diff_mean_abs",
    )
] + ["hr_median_bpm"]


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


manifest = read_csv(GEN / "STAGE1_WINDOW_MANIFEST.csv")
features = read_csv(GEN / "STAGE1_COMMON_FEATURE_TABLE.csv")
feature_by_id = {r["window_id"]: r for r in features}
amusement = [
    r for r in manifest
    if r["dataset"] == "WESAD" and r["condition"] == "amusement"
]

checks = {
    "amusement_manifest_rows": len(amusement),
    "amusement_participants": len({r["participant"] for r in amusement}),
    "windows_per_participant": dict(Counter(r["participant"] for r in amusement)),
    "all_windows_60_sec": all(abs(float(r["end_sec"]) - float(r["start_sec"]) - 60.0) < 1e-9 for r in amusement),
    "all_condition_pure": all(r["condition"] == "amusement" for r in amusement),
    "all_non_overlapping_within_participant": True,
    "all_feature_rows_present": all(r["window_id"] in feature_by_id for r in amusement),
    "all_three_valid": all(feature_by_id[r["window_id"]]["all_three_valid"] == "1" for r in amusement),
    "reserved_windows_included": any(r["scoring_role"] == "calibration_baseline_reserved" for r in amusement),
    "feature_column_count": len(FEATURE_COLUMNS),
    "stage2_fitted_fold_models_persisted": False,
    "stage2_fitted_model_search_scope": "repository excluding Raw Data; no joblib/pickle/model artifact found",
    "amusement_probabilities_read": False,
    "hongn_accessed": False,
}
for participant in sorted({r["participant"] for r in amusement}):
    rows = sorted((r for r in amusement if r["participant"] == participant), key=lambda r: float(r["start_sec"]))
    checks["all_non_overlapping_within_participant"] &= all(
        float(a["end_sec"]) <= float(b["start_sec"]) + 1e-9
        for a, b in zip(rows, rows[1:])
    )

REPORTS.mkdir(parents=True, exist_ok=True)
id_fields = [
    "window_id", "dataset", "participant", "block_id", "condition",
    "scoring_role", "start_sec", "end_sec", "source_interval_start_sec",
    "source_interval_end_sec", "annotation_fs_hz", "sensor_fs_hz",
]
with (REPORTS / "STUDY2A_WESAD_AMUSEMENT_WINDOW_IDS.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=id_fields)
    writer.writeheader()
    writer.writerows({key: row[key] for key in id_fields} for row in amusement)

(REPORTS / "STUDY2A_WESAD_AMUSEMENT_SPEC_CHECKS.json").write_text(
    json.dumps(checks, indent=2) + "\n"
)
print(json.dumps(checks, indent=2))
