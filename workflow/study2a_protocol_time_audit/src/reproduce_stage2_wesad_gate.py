#!/usr/bin/env python3
"""Reproduce the frozen WESAD Stage 2 LOSO rows before Amusement scoring.

This is a gate-only script. It uses Baseline and Stress scored rows, compares
them with the saved Stage 2 WESAD predictions, and never scores Amusement.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


REPO = Path(__file__).resolve().parents[1]
GEN = REPO / "manifests" / "generated"
REPORTS = REPO / "reports" / "generated"
TOL = 1e-10
FEATURES = [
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


feature_rows = []
for row in read_csv(GEN / "STAGE1_COMMON_FEATURE_TABLE.csv"):
    if row["dataset"] != "WESAD":
        continue
    if row["scoring_included"] != "1" or row["condition"] not in {"baseline", "stress"}:
        continue
    if row["all_three_valid"] != "1":
        raise RuntimeError(f"WESAD primary row is not all-three-valid: {row['window_id']}")
    feature_rows.append(row)

saved_rows = [r for r in read_csv(REPORTS / "STAGE2_HELDOUT_PREDICTIONS.csv") if r["dataset"] == "WESAD"]
saved_by_id = {r["window_id"]: r for r in saved_rows}
if len(saved_by_id) != len(saved_rows):
    raise RuntimeError("saved WESAD Stage 2 predictions contain duplicate window IDs")

participants = sorted({r["participant"] for r in feature_rows})
reproduced = []
for heldout in participants:
    test = [r for r in feature_rows if r["participant"] == heldout]
    train = [r for r in feature_rows if r["participant"] != heldout]
    x_train = np.asarray([[float(r[c]) for c in FEATURES] for r in train], dtype=float)
    y_train = np.asarray([1 if r["condition"] == "stress" else 0 for r in train], dtype=int)
    x_test = np.asarray([[float(r[c]) for c in FEATURES] for r in test], dtype=float)
    y_test = np.asarray([1 if r["condition"] == "stress" else 0 for r in test], dtype=int)
    counts = {}
    for r in train:
        key = (r["participant"], r["condition"])
        counts[key] = counts.get(key, 0) + 1
    weights = np.asarray([1.0 / counts[(r["participant"], r["condition"])] for r in train], dtype=float)
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000,
                                            tol=1e-8, fit_intercept=True)),
    ])
    pipe.fit(x_train, y_train, classifier__sample_weight=weights)
    probabilities = pipe.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    fold_id = f"WESAD_LOSO_{heldout}"
    for row, true, probability, prediction in zip(test, y_test, probabilities, predictions):
        reproduced.append({
            "dataset": "WESAD", "participant": heldout, "fold_id": fold_id,
            "window_id": row["window_id"], "condition": row["condition"],
            "true_label": str(int(true)), "reproduced_probability": f"{probability:.12g}",
            "reproduced_prediction": str(int(prediction)), "threshold": "0.5",
        })

reproduced_by_id = {r["window_id"]: r for r in reproduced}
all_ids_match = set(reproduced_by_id) == set(saved_by_id)
comparison = []
for window_id in sorted(set(reproduced_by_id) | set(saved_by_id)):
    new = reproduced_by_id.get(window_id)
    old = saved_by_id.get(window_id)
    probability_delta = ""
    if new and old:
        probability_delta = f"{abs(float(new['reproduced_probability']) - float(old['stress_probability'])):.17g}"
    comparison.append({
        "window_id": window_id,
        "saved_present": int(old is not None), "reproduced_present": int(new is not None),
        "saved_participant": old["participant"] if old else "",
        "reproduced_participant": new["participant"] if new else "",
        "saved_fold_id": old["fold_id"] if old else "",
        "reproduced_fold_id": new["fold_id"] if new else "",
        "saved_condition": old["condition"] if old else "",
        "reproduced_condition": new["condition"] if new else "",
        "saved_true_label": old["true_label"] if old else "",
        "reproduced_true_label": new["true_label"] if new else "",
        "saved_probability": old["stress_probability"] if old else "",
        "reproduced_probability": new["reproduced_probability"] if new else "",
        "absolute_probability_difference": probability_delta,
        "saved_prediction": old["prediction"] if old else "",
        "reproduced_prediction": new["reproduced_prediction"] if new else "",
        "identity_match": int(bool(old and new and old["participant"] == new["participant"] and
                                    old["fold_id"] == new["fold_id"] and old["condition"] == new["condition"] and
                                    old["true_label"] == new["true_label"])),
        "prediction_match": int(bool(old and new and old["prediction"] == new["reproduced_prediction"])),
    })

numeric_diffs = [float(r["absolute_probability_difference"]) for r in comparison if r["absolute_probability_difference"]]
checks = {
    "saved_wesad_rows": len(saved_rows),
    "reproduced_wesad_rows": len(reproduced),
    "saved_unique_window_ids": len(saved_by_id) == len(saved_rows),
    "reproduced_unique_window_ids": len(reproduced_by_id) == len(reproduced),
    "row_id_sets_match": all_ids_match,
    "identity_fields_match": all(r["identity_match"] == 1 for r in comparison),
    "predictions_match": all(r["prediction_match"] == 1 for r in comparison),
    "maximum_absolute_probability_difference": max(numeric_diffs) if numeric_diffs else None,
    "probabilities_within_1e-10": bool(numeric_diffs) and max(numeric_diffs) <= TOL,
    "fold_count": len(participants),
    "training_data_datasets": ["WESAD"],
    "amusement_rows_used": 0,
    "target_data_used_for_fitting": False,
    "reproduction_gate": "BLOCKED",
    "tolerance": TOL,
    "hongn_accessed": False,
}
# Keep the gate expression explicit after collecting all checks.
checks["reproduction_gate"] = "PASS" if all([
    checks["saved_wesad_rows"] == 400,
    checks["reproduced_wesad_rows"] == 400,
    checks["saved_unique_window_ids"], checks["reproduced_unique_window_ids"],
    checks["row_id_sets_match"], checks["identity_fields_match"],
    checks["predictions_match"], checks["probabilities_within_1e-10"],
]) else "BLOCKED"

with (REPORTS / "STUDY2A_WESAD_STAGE2_REPRODUCTION.csv").open("w", newline="") as f:
    fields = list(comparison[0])
    writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(comparison)
(REPORTS / "STUDY2A_WESAD_STAGE2_REPRODUCTION_CHECKS.json").write_text(json.dumps(checks, indent=2) + "\n")
print(json.dumps(checks, indent=2))
