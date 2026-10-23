#!/usr/bin/env python3
"""Score the frozen WESAD Amusement challenge after the Stage 2 gate."""
from __future__ import annotations

import csv
import json
from collections import Counter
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
BOOTSTRAP_REPS = 10000
BOOTSTRAP_SEED = 2027
FEATURES = [
    f"{channel}_{stat}"
    for channel in ("eda", "temp")
    for stat in ("mean", "median", "std", "variance", "min", "max", "range",
                 "rms", "mean_abs", "first_diff_mean", "first_diff_std",
                 "first_diff_mean_abs")
] + ["hr_median_bpm"]


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def make_pipeline():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000,
                                            tol=1e-8, fit_intercept=True)),
    ])


def fit_fold(train):
    x = np.asarray([[float(r[c]) for c in FEATURES] for r in train], dtype=float)
    y = np.asarray([1 if r["condition"] == "stress" else 0 for r in train], dtype=int)
    counts = Counter((r["participant"], r["condition"]) for r in train)
    weights = np.asarray([1.0 / counts[(r["participant"], r["condition"])] for r in train], dtype=float)
    model = make_pipeline()
    model.fit(x, y, classifier__sample_weight=weights)
    return model


def bootstrap_mean(values):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, len(values), size=(BOOTSTRAP_REPS, len(values)))
    means = np.mean(values[draws], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(np.mean(values)), float(lo), float(hi)


feature_rows = read_csv(GEN / "STAGE1_COMMON_FEATURE_TABLE.csv")
primary = [r for r in feature_rows
           if r["dataset"] == "WESAD" and r["scoring_included"] == "1"
           and r["condition"] in {"baseline", "stress"}]
amusement = [r for r in feature_rows
             if r["dataset"] == "WESAD" and r["condition"] == "amusement"
             and r["all_three_valid"] == "1"]
frozen_ids = read_csv(REPORTS / "STUDY2A_WESAD_AMUSEMENT_WINDOW_IDS.csv")
order_rows = read_csv(REPORTS / "STUDY2A_WESAD_ORDER_PARTICIPANTS.csv")
order_by_participant = {r["participant"]: r for r in order_rows}
saved = [r for r in read_csv(REPORTS / "STAGE2_HELDOUT_PREDICTIONS.csv") if r["dataset"] == "WESAD"]
saved_by_id = {r["window_id"]: r for r in saved}

frozen_id_set = {r["window_id"] for r in frozen_ids}
amusement_id_set = {r["window_id"] for r in amusement}
participants = sorted({r["participant"] for r in amusement})
input_checks = {
    "amusement_ids_match_frozen_manifest": amusement_id_set == frozen_id_set,
    "amusement_ids_unique_and_count_90": len(amusement_id_set) == len(amusement) == 90,
    "amusement_participants_15": len(participants) == 15,
    "six_windows_per_participant": all(sum(r["participant"] == p for r in amusement) == 6 for p in participants),
    "order_rows_cover_amusement_participants": set(participants) == set(order_by_participant),
    "all_amusement_condition_pure": all(r["condition"] == "amusement" for r in amusement),
    "all_amusement_valid": all(r["all_three_valid"] == "1" for r in amusement),
    "all_amusement_non_primary_diagnostic": all(r["scoring_role"] == "non_primary_diagnostic" for r in amusement),
    "no_reserved_amusement_rows": not any(r["scoring_role"] == "calibration_baseline_reserved" for r in amusement),
    "amusement_windows_60_sec": all(abs(float(r["end_sec"]) - float(r["start_sec"]) - 60.0) < 1e-9 for r in amusement),
    "primary_rows_count_400": len(primary) == 400,
    "primary_contains_no_amusement": not any(r["condition"] == "amusement" for r in primary),
}
if not all(input_checks.values()):
    (REPORTS / "STUDY2A_WESAD_AMUSEMENT_INTEGRITY.json").write_text(json.dumps({
        "status": "BLOCKED_INPUT_INTEGRITY", "input_checks": input_checks,
        "amusement_rows_used_for_fitting": 0, "hongn_accessed": False}, indent=2) + "\n")
    raise SystemExit("Frozen Amusement input integrity failed; scoring stopped")

reproduced = []
amusement_predictions = []
for heldout in participants:
    test_primary = [r for r in primary if r["participant"] == heldout]
    train = [r for r in primary if r["participant"] != heldout]
    amusement_test = [r for r in amusement if r["participant"] == heldout]
    model = fit_fold(train)
    x_primary = np.asarray([[float(r[c]) for c in FEATURES] for r in test_primary], dtype=float)
    primary_prob = model.predict_proba(x_primary)[:, 1]
    for row, probability in zip(test_primary, primary_prob):
        reproduced.append({
            "window_id": row["window_id"], "participant": heldout,
            "fold_id": f"WESAD_LOSO_{heldout}", "condition": row["condition"],
            "true_label": str(1 if row["condition"] == "stress" else 0),
            "probability": float(probability),
        })
    x_amusement = np.asarray([[float(r[c]) for c in FEATURES] for r in amusement_test], dtype=float)
    amusement_prob = model.predict_proba(x_amusement)[:, 1]
    order = order_by_participant[heldout]
    for row, probability in zip(amusement_test, amusement_prob):
        amusement_predictions.append({
            "window_id": row["window_id"], "dataset": "WESAD", "participant": heldout,
            "fold_id": f"WESAD_LOSO_{heldout}", "protocol_version": order["protocol_version"],
            "condition": "amusement", "start_sec": row["start_sec"], "end_sec": row["end_sec"],
            "stress_probability": f"{probability:.12g}", "prediction": int(probability >= 0.5),
            "threshold": "0.5", "scoring_role": row["scoring_role"],
            "raw_source_paths": row["raw_source_paths"], "raw_source_sha256": row["raw_source_sha256"],
            "model_version": "STAGE2_FROZEN_WESAD_LOSO_REPRODUCED",
        })

reproduced_by_id = {r["window_id"]: r for r in reproduced}
reproduction_diffs = []
for window_id, old in saved_by_id.items():
    new = reproduced_by_id.get(window_id)
    reproduction_diffs.append(float("inf") if new is None else
                              abs(float(old["stress_probability"]) - new["probability"]))
reproduction_pass = (
    len(saved) == 400 and len(reproduced) == 400 and
    len(saved_by_id) == len(saved) and len(reproduced_by_id) == len(reproduced) and
    set(saved_by_id) == set(reproduced_by_id) and
    all(saved_by_id[k]["participant"] == reproduced_by_id[k]["participant"] and
        saved_by_id[k]["fold_id"] == reproduced_by_id[k]["fold_id"] and
        saved_by_id[k]["condition"] == reproduced_by_id[k]["condition"] and
        saved_by_id[k]["true_label"] == reproduced_by_id[k]["true_label"] and
        saved_by_id[k]["prediction"] == str(int(reproduced_by_id[k]["probability"] >= 0.5))
        for k in saved_by_id) and max(reproduction_diffs) <= TOL
)
if not reproduction_pass:
    (REPORTS / "STUDY2A_WESAD_AMUSEMENT_INTEGRITY.json").write_text(json.dumps({
        "status": "BLOCKED_REPRODUCTION", "input_checks": input_checks,
        "saved_rows": len(saved), "reproduced_rows": len(reproduced),
        "max_abs_probability_difference": max(reproduction_diffs),
        "tolerance": TOL, "amusement_rows_used_for_fitting": 0,
        "hongn_accessed": False}, indent=2) + "\n")
    raise SystemExit("Stage 2 reproduction gate failed; Amusement scoring stopped")

prob_fields = ["window_id", "dataset", "participant", "fold_id", "protocol_version", "condition",
               "start_sec", "end_sec", "stress_probability", "prediction", "threshold", "scoring_role",
               "raw_source_paths", "raw_source_sha256", "model_version"]
write_csv(REPORTS / "STUDY2A_WESAD_AMUSEMENT_PROBABILITIES.csv", amusement_predictions, prob_fields)

stress_by_participant = {}
for row in saved:
    stress_by_participant.setdefault(row["participant"], []).append(float(row["stress_probability"]))
amuse_by_participant = {}
for row in amusement_predictions:
    amuse_by_participant.setdefault(row["participant"], []).append(float(row["stress_probability"]))

contrast_rows = []
for participant in participants:
    stress_values = stress_by_participant[participant]
    amuse_values = amuse_by_participant[participant]
    stress_mean = float(np.mean(stress_values)); amuse_mean = float(np.mean(amuse_values))
    contrast_rows.append({
        "participant": participant, "protocol_version": order_by_participant[participant]["protocol_version"],
        "fold_id": f"WESAD_LOSO_{participant}", "posture": "unknown",
        "stress_window_count": len(stress_values), "amusement_window_count": len(amuse_values),
        "mean_stress_probability": f"{stress_mean:.12g}",
        "mean_amusement_probability": f"{amuse_mean:.12g}",
        "delta_stress_minus_amusement": f"{stress_mean - amuse_mean:.12g}",
    })
write_csv(REPORTS / "STUDY2A_WESAD_AMUSEMENT_PARTICIPANT_CONTRASTS.csv", contrast_rows, list(contrast_rows[0]))

summary_rows = []
for stratum, group in [("A", [r for r in contrast_rows if r["protocol_version"] == "A"]),
                       ("B", [r for r in contrast_rows if r["protocol_version"] == "B"]),
                       ("pooled", contrast_rows)]:
    deltas = [float(r["delta_stress_minus_amusement"]) for r in group]
    mean, lo, hi = bootstrap_mean(deltas)
    summary_rows.append({
        "stratum": stratum, "participants": len(group),
        "stress_windows": sum(int(r["stress_window_count"]) for r in group),
        "amusement_windows": sum(int(r["amusement_window_count"]) for r in group),
        "mean_delta_stress_minus_amusement": f"{mean:.12g}",
        "bootstrap_ci_2.5": f"{lo:.12g}", "bootstrap_ci_97.5": f"{hi:.12g}",
        "bootstrap_repetitions": BOOTSTRAP_REPS, "bootstrap_seed": BOOTSTRAP_SEED,
        "uncertainty_unit": "participants",
    })
write_csv(REPORTS / "STUDY2A_WESAD_AMUSEMENT_ORDER_SUMMARY.csv", summary_rows, list(summary_rows[0]))

integrity = {
    "status": "PASS", "input_checks": input_checks, "feature_columns": FEATURES,
    "stage2_saved_wesad_rows": len(saved), "stage2_reproduced_wesad_rows": len(reproduced),
    "reproduction_max_abs_probability_difference": max(reproduction_diffs),
    "reproduction_tolerance": TOL, "reproduction_gate_pass": True,
    "amusement_predictions_rows": len(amusement_predictions),
    "amusement_prediction_ids_unique": len({r["window_id"] for r in amusement_predictions}) == 90,
    "amusement_prediction_ids_match_frozen": {r["window_id"] for r in amusement_predictions} == frozen_id_set,
    "one_fold_per_amusement_row": len({(r["window_id"], r["fold_id"]) for r in amusement_predictions}) == 90,
    "one_participant_per_fold": len({(r["participant"], r["fold_id"]) for r in amusement_predictions}) == 15,
    "order_counts": dict(Counter(r["protocol_version"] for r in contrast_rows)),
    "amusement_rows_used_for_fitting": 0,
    "target_data_used_for_preprocessing_or_tuning": False,
    "threshold": 0.5, "bootstrap_repetitions": BOOTSTRAP_REPS,
    "bootstrap_seed": BOOTSTRAP_SEED, "hongn_accessed": False,
}
(REPORTS / "STUDY2A_WESAD_AMUSEMENT_INTEGRITY.json").write_text(json.dumps(integrity, indent=2) + "\n")
print(json.dumps(integrity, indent=2))
