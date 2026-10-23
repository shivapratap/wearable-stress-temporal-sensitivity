#!/usr/bin/env python3
"""Audit decomposition of the already-fitted Stage 4 time association.

This script does not fit a classifier, residualize data, or create predictions.
It reconstructs the exact Stage 4 training rows and weights, verifies the saved
weighted-OLS coefficients, and decomposes weighted Cov(feature, t_norm) by the
frozen primary condition label.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
GEN = REPO / "manifests" / "generated"
OUT = REPO / "reports" / "generated"
FEATURES = [
    f"{channel}_{stat}"
    for channel in ("eda", "temp")
    for stat in (
        "mean", "median", "std", "variance", "min", "max", "range", "rms",
        "mean_abs", "first_diff_mean", "first_diff_std", "first_diff_mean_abs",
    )
] + ["hr_median_bpm"]
DATASETS = ("WESAD", "Non-EEG")
TOL = 1e-10


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise RuntimeError(f"No rows to write: {path}")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(weights * values) / np.sum(weights))


def weighted_cov(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
    wx = weighted_mean(x, weights)
    wy = weighted_mean(y, weights)
    return float(np.sum(weights * (x - wx) * (y - wy)) / np.sum(weights))


def weighted_ols(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    design = np.column_stack([np.ones(len(x)), x])
    root_w = np.sqrt(weights)
    beta = np.linalg.lstsq(design * root_w[:, None], y * root_w, rcond=None)[0]
    return float(beta[0]), float(beta[1])


def main() -> None:
    feature_rows = read_csv(GEN / "STAGE1_COMMON_FEATURE_TABLE.csv")
    times = {r["window_id"]: r for r in read_csv(OUT / "STAGE3_TIME_VARIABLES.csv")}
    stage2 = {r["window_id"]: r for r in read_csv(OUT / "STAGE2_HELDOUT_PREDICTIONS.csv")}
    saved_coefs = read_csv(OUT / "STAGE4_NUISANCE_COEFFICIENTS.csv")
    saved_by_key = {(r["fold_id"], r["feature"]): r for r in saved_coefs}

    eligible = []
    for row in feature_rows:
        if row["scoring_included"] != "1" or row["all_three_valid"] != "1":
            continue
        wid = row["window_id"]
        if wid not in times or wid not in stage2:
            raise RuntimeError(f"Missing frozen Stage 3/Stage 2 row for {wid}")
        q = dict(row)
        q["t_norm"] = float(times[wid]["normalized_session_midpoint"])
        q["true_label"] = int(stage2[wid]["true_label"])
        eligible.append(q)

    decomposition = []
    checks = []
    for dataset in DATASETS:
        ds = [r for r in eligible if r["dataset"] == dataset]
        participants = sorted({r["participant"] for r in ds})
        for heldout in participants:
            train = [r for r in ds if r["participant"] != heldout]
            fold_id = f"{dataset}_LOSO_{heldout}"
            counts = defaultdict(int)
            for r in train:
                counts[r["participant"]] += 1
            weights = np.asarray([1.0 / counts[r["participant"]] for r in train], dtype=float)
            total_by_person = defaultdict(float)
            for r, w in zip(train, weights):
                total_by_person[r["participant"]] += float(w)
            coefficient_errors = []
            fold_max_reconciliation = 0.0
            for feature in FEATURES:
                t = np.asarray([r["t_norm"] for r in train], dtype=float)
                x = np.asarray([float(r[feature]) for r in train], dtype=float)
                total = weighted_cov(x, t, weights)
                labels = sorted({r["true_label"] for r in train})
                if labels != [0, 1]:
                    raise RuntimeError(f"Unexpected labels in {fold_id}: {labels}")
                total_weight = float(np.sum(weights))
                between = 0.0
                within = 0.0
                condition_rows = []
                for label in labels:
                    mask = np.asarray([r["true_label"] == label for r in train], dtype=bool)
                    wc = weights[mask]
                    xc = x[mask]
                    tc = t[mask]
                    group_weight = float(np.sum(wc) / total_weight)
                    mx = weighted_mean(xc, wc)
                    mt = weighted_mean(tc, wc)
                    between += group_weight * (mx - weighted_mean(x, weights)) * (mt - weighted_mean(t, weights))
                    within += group_weight * weighted_cov(xc, tc, wc)
                    condition_rows.append((label, len(xc), group_weight, mx, mt))
                error = total - between - within
                fold_max_reconciliation = max(fold_max_reconciliation, abs(error))
                b0, b1 = weighted_ols(t, x, weights)
                saved = saved_by_key.get((fold_id, feature))
                if saved is None:
                    raise RuntimeError(f"Missing saved coefficient for {fold_id}/{feature}")
                coefficient_errors.extend([
                    abs(b0 - float(saved["beta_0"])),
                    abs(b1 - float(saved["beta_1_per_normalized_session"])),
                ])
                decomposition.append({
                    "dataset": dataset,
                    "source_fold": fold_id,
                    "heldout_participant": heldout,
                    "feature": feature,
                    "n_training_windows": len(train),
                    "n_training_participants": len(participants) - 1,
                    "n_rest_windows": sum(r["true_label"] == 0 for r in train),
                    "n_stress_windows": sum(r["true_label"] == 1 for r in train),
                    "weighted_cov_feature_time": total,
                    "between_condition_covariance": between,
                    "within_condition_covariance": within,
                    "reconciliation_error": error,
                    "max_saved_coefficient_abs_error_for_fold": max(coefficient_errors),
                    "weight_rule": "1 / training-window-count-for-participant; each training participant totals weight 1",
                })
            checks.append({
                "dataset": dataset,
                "source_fold": fold_id,
                "heldout_participant": heldout,
                "training_windows": len(train),
                "training_participants": len(participants) - 1,
                "participant_total_weights_min": min(total_by_person.values()),
                "participant_total_weights_max": max(total_by_person.values()),
                "saved_coefficient_max_abs_error": max(coefficient_errors),
                "max_covariance_reconciliation_abs_error": fold_max_reconciliation,
                "within_tolerance": fold_max_reconciliation <= TOL,
                "saved_coefficients_reproduced": max(coefficient_errors) <= TOL,
                "condition_labels_used_only_for_decomposition": True,
                "new_nuisance_fit_or_prediction": False,
            })

    summary = []
    for dataset in DATASETS:
        for feature in FEATURES:
            rows = [r for r in decomposition if r["dataset"] == dataset and r["feature"] == feature]
            total = np.asarray([r["weighted_cov_feature_time"] for r in rows], dtype=float)
            between = np.asarray([r["between_condition_covariance"] for r in rows], dtype=float)
            within = np.asarray([r["within_condition_covariance"] for r in rows], dtype=float)
            denom = np.abs(between) + np.abs(within)
            shares = np.divide(np.abs(between), denom, out=np.full_like(denom, np.nan), where=denom > 0)
            summary.append({
                "dataset": dataset,
                "feature": feature,
                "source_folds_equal_heldout_participant_weight": len(rows),
                "mean_total_covariance": float(np.mean(total)),
                "median_total_covariance": float(np.median(total)),
                "mean_between_component": float(np.mean(between)),
                "median_between_component": float(np.median(between)),
                "mean_within_component": float(np.mean(within)),
                "median_within_component": float(np.median(within)),
                "mean_absolute_between_share": float(np.nanmean(shares)) if np.any(np.isfinite(shares)) else np.nan,
                "between_dominant_folds_abs": int(np.sum(np.abs(between) > np.abs(within))),
                "within_dominant_folds_abs": int(np.sum(np.abs(within) > np.abs(between))),
                "both_nonzero_folds": int(np.sum((np.abs(between) > TOL) & (np.abs(within) > TOL))),
                "max_reconciliation_abs_error": float(max(abs(r["reconciliation_error"]) for r in rows)),
            })

    write_csv(OUT / "STAGE4_TIME_COVARIANCE_DECOMPOSITION.csv", decomposition)
    write_csv(OUT / "STAGE4_TIME_COVARIANCE_SUMMARY.csv", summary)
    (OUT / "STAGE4_TIME_COVARIANCE_CHECKS.json").write_text(
        json.dumps({
            "eligible_windows": len(eligible),
            "datasets": {d: sum(r["dataset"] == d for r in eligible) for d in DATASETS},
            "folds": len(checks),
            "features": len(FEATURES),
            "tolerance": TOL,
            "checks": checks,
            "new_nuisance_fit_or_prediction": False,
            "formula": "Cov_w(X,T)=Cov_w(E[X|C],E[T|C])+E_w[Cov_w(X,T|C)]",
            "weighting": "Stage 4 exact nuisance weight: 1 / number of training windows for each participant; normalize only when forming covariance expectations",
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "eligible_windows": len(eligible),
        "folds": len(checks),
        "features": len(FEATURES),
        "max_reconciliation_abs_error": max(r["max_covariance_reconciliation_abs_error"] for r in checks),
        "max_saved_coefficient_abs_error": max(r["saved_coefficient_max_abs_error"] for r in checks),
    }, indent=2))


if __name__ == "__main__":
    main()
