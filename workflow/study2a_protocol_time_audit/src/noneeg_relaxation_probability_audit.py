#!/usr/bin/env python3
"""Frozen Non-EEG Relaxation 1--4 probability diagnostic.

The script first reconstructs the exact Stage 2 Non-EEG LOSO models and checks
all 139 saved primary probabilities, IDs, labels, and fold assignments. Only
after that gate passes does it apply those fold models to feature-valid
Relaxation 2--4 windows. Relaxation 1 probabilities come from the already
saved Stage 2 held-out predictions; no later relaxation window enters fitting.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
GEN = REPO / "manifests" / "generated"
OUT = REPO / "reports" / "generated"
FEATURES = [
    f"{ch}_{stat}"
    for ch in ("eda", "temp")
    for stat in (
        "mean", "median", "std", "variance", "min", "max", "range", "rms",
        "mean_abs", "first_diff_mean", "first_diff_std", "first_diff_mean_abs",
    )
] + ["hr_median_bpm"]
BLOCKS = ("Relax_1", "Relax_2", "Relax_3", "Relax_4")
BOOTSTRAP_REPS = 10000
BOOTSTRAP_SEED = 2027
REPRO_TOL = 1e-10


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


def fmt(value: float | int | None) -> str | int:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return ""
    return f"{value:.12g}" if isinstance(value, float) else value


def build_pipe() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=1.0, solver="lbfgs", max_iter=2000, tol=1e-8, fit_intercept=True,
        )),
    ])


def fit_stage2_model(train: list[dict[str, str]]) -> Pipeline:
    x = np.asarray([[float(r[f]) for f in FEATURES] for r in train], dtype=float)
    y = np.asarray([1 if r["condition"] == "cognitive_stress" else 0 for r in train], dtype=int)
    combo_counts: dict[tuple[str, str], int] = defaultdict(int)
    for r in train:
        combo_counts[(r["participant"], r["condition"])] += 1
    weights = np.asarray([
        1.0 / combo_counts[(r["participant"], r["condition"])] for r in train
    ], dtype=float)
    pipe = build_pipe()
    pipe.fit(x, y, classifier__sample_weight=weights)
    return pipe


def probabilities(pipe: Pipeline, rows: list[dict[str, str]]) -> np.ndarray:
    x = np.asarray([[float(r[f]) for f in FEATURES] for r in rows], dtype=float)
    return pipe.predict_proba(x)[:, 1]


def bootstrap_mean(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, len(values), size=(BOOTSTRAP_REPS, len(values)))
    means = np.mean(values[draws], axis=1)
    return float(np.mean(values)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    feature_rows = read_csv(GEN / "STAGE1_COMMON_FEATURE_TABLE.csv")
    saved = [r for r in read_csv(OUT / "STAGE2_HELDOUT_PREDICTIONS.csv") if r["dataset"] == "Non-EEG"]
    saved_by_id = {r["window_id"]: r for r in saved}
    if len(saved) != 139 or len(saved_by_id) != 139:
        raise RuntimeError("Stage 2 Non-EEG saved prediction count/uniqueness gate failed")

    primary = [
        r for r in feature_rows
        if r["dataset"] == "Non-EEG"
        and r["scoring_included"] == "1"
        and r["all_three_valid"] == "1"
        and r["condition"] in ("relaxation", "cognitive_stress")
    ]
    participants = sorted({r["participant"] for r in primary})
    if len(primary) != 139 or len(participants) != 20:
        raise RuntimeError(f"Unexpected primary Non-EEG rows: {len(primary)} / {len(participants)}")

    # Reconstruct each exact Stage 2 held-out fold and perform the integrity gate.
    reproduction_rows = []
    fold_models: dict[str, Pipeline] = {}
    for heldout in participants:
        test = [r for r in primary if r["participant"] == heldout]
        train = [r for r in primary if r["participant"] != heldout]
        fold_id = f"Non-EEG_LOSO_{heldout}"
        pipe = fit_stage2_model(train)
        fold_models[heldout] = pipe
        probs = probabilities(pipe, test)
        for row, prob in zip(test, probs):
            old = saved_by_id.get(row["window_id"])
            if old is None:
                raise RuntimeError(f"Saved Stage 2 prediction missing {row['window_id']}")
            reproduction_rows.append({
                "window_id": row["window_id"],
                "participant": heldout,
                "expected_fold_id": fold_id,
                "saved_fold_id": old["fold_id"],
                "saved_condition": old["condition"],
                "reconstructed_condition": row["condition"],
                "saved_true_label": int(old["true_label"]),
                "reconstructed_true_label": 1 if row["condition"] == "cognitive_stress" else 0,
                "saved_probability": float(old["stress_probability"]),
                "reconstructed_probability": float(prob),
                "absolute_probability_difference": abs(float(old["stress_probability"]) - float(prob)),
                "saved_prediction": int(old["prediction"]),
                "reconstructed_prediction": int(prob >= 0.5),
            })

    max_diff = max(r["absolute_probability_difference"] for r in reproduction_rows)
    bad = [
        r for r in reproduction_rows
        if r["saved_fold_id"] != r["expected_fold_id"]
        or r["saved_condition"] != r["reconstructed_condition"]
        or r["saved_true_label"] != r["reconstructed_true_label"]
        or r["saved_prediction"] != r["reconstructed_prediction"]
        or r["absolute_probability_difference"] > REPRO_TOL
    ]
    if bad:
        (OUT / "STAGE2_NONEEG_RELAXATION_REPRODUCTION_CHECK.json").write_text(json.dumps({
            "status": "BLOCKED",
            "reason": "Saved Stage 2 Non-EEG probabilities, row identities, or folds did not reproduce within tolerance.",
            "rows_checked": len(reproduction_rows),
            "max_absolute_probability_difference": max_diff,
            "tolerance": REPRO_TOL,
            "failed_rows": bad[:20],
        }, indent=2) + "\n", encoding="utf-8")
        raise RuntimeError("Stage 2 reproduction gate failed; no relaxation scoring was performed")

    # Feasibility inventory: preserve reserved Relax_1 windows but exclude them from scoring.
    noneeg_relax = [
        r for r in feature_rows
        if r["dataset"] == "Non-EEG" and r["block_id"] in BLOCKS
    ]
    count_rows = []
    for participant in sorted({r["participant"] for r in noneeg_relax}):
        for block in BLOCKS:
            q = [r for r in noneeg_relax if r["participant"] == participant and r["block_id"] == block]
            valid = [r for r in q if r["all_three_valid"] == "1"]
            reserved = sum(r["scoring_role"] == "calibration_baseline_reserved" for r in q)
            eligible = [r for r in valid if not (r["scoring_role"] == "calibration_baseline_reserved")]
            count_rows.append({
                "dataset": "Non-EEG", "participant": participant, "block_id": block,
                "manifest_windows": len(q), "all_three_valid_windows": len(valid),
                "reserved_windows": reserved, "eligible_diagnostic_windows": len(eligible),
                "excluded_invalid_or_reserved": len(q) - len(eligible),
                "invalid_windows": sum(r["all_three_valid"] != "1" for r in q),
                "exclusion_reasons": ";".join(sorted({
                    r["eda_exclusion_reason"] or r["temp_exclusion_reason"] or r["hr_exclusion_reason"]
                    for r in q if r["all_three_valid"] != "1"
                })),
            })

    diagnostic_rows = []
    # Relax_1 uses existing held-out probabilities only; reserved windows are excluded.
    for row in noneeg_relax:
        if row["scoring_role"] == "calibration_baseline_reserved" or row["all_three_valid"] != "1":
            continue
        block = row["block_id"]
        if block == "Relax_1":
            old = saved_by_id.get(row["window_id"])
            if old is None:
                raise RuntimeError(f"Eligible Relax_1 row missing saved Stage 2 probability: {row['window_id']}")
            prob = float(old["stress_probability"])
            source = "saved_stage2_heldout_probability"
            fold_id = old["fold_id"]
        else:
            participant = row["participant"]
            pipe = fold_models.get(participant)
            if pipe is None:
                raise RuntimeError(f"No frozen Stage 2 fold model reconstructed for {participant}")
            prob = float(probabilities(pipe, [row])[0])
            source = "reconstructed_stage2_loso_model_applied_to_nonprimary_window"
            fold_id = f"Non-EEG_LOSO_{participant}"
        diagnostic_rows.append({
            "dataset": "Non-EEG", "participant": row["participant"], "block_id": block,
            "window_id": row["window_id"], "scoring_role": row["scoring_role"],
            "n_features": len(FEATURES), "stress_probability": fmt(prob),
            "fixed_threshold": "0.5", "fixed_threshold_prediction": int(prob >= 0.5),
            "stage2_fold_id": fold_id, "probability_source": source,
        })

    block_summary = []
    for participant in participants:
        for block in BLOCKS:
            q = [r for r in diagnostic_rows if r["participant"] == participant and r["block_id"] == block]
            if not q:
                block_summary.append({"dataset": "Non-EEG", "participant": participant, "block_id": block, "n_windows": 0, "mean_probability": "", "median_probability": "", "sd_probability": "", "min_probability": "", "max_probability": "", "fixed_threshold_stress_fraction": "", "fixed_threshold_stress_windows": 0})
                continue
            p = np.asarray([float(r["stress_probability"]) for r in q], dtype=float)
            block_summary.append({
                "dataset": "Non-EEG", "participant": participant, "block_id": block,
                "n_windows": len(p), "mean_probability": fmt(float(np.mean(p))),
                "median_probability": fmt(float(np.median(p))), "sd_probability": fmt(float(np.std(p))),
                "min_probability": fmt(float(np.min(p))), "max_probability": fmt(float(np.max(p))),
                "fixed_threshold_stress_fraction": fmt(float(np.mean(p >= 0.5))),
                "fixed_threshold_stress_windows": int(np.sum(p >= 0.5)),
            })

    paired = []
    for participant in participants:
        for comparison in ("Relax_2", "Relax_3", "Relax_4"):
            a = next(r for r in block_summary if r["participant"] == participant and r["block_id"] == "Relax_1")
            b = next(r for r in block_summary if r["participant"] == participant and r["block_id"] == comparison)
            if not a["n_windows"] or not b["n_windows"]:
                continue
            paired.append({
                "participant": participant, "reference_block": "Relax_1", "comparison_block": comparison,
                "reference_n_windows": int(a["n_windows"]), "comparison_n_windows": int(b["n_windows"]),
                "reference_median_probability": float(a["median_probability"]),
                "comparison_median_probability": float(b["median_probability"]),
                "median_probability_difference": float(b["median_probability"]) - float(a["median_probability"]),
                "reference_mean_probability": float(a["mean_probability"]),
                "comparison_mean_probability": float(b["mean_probability"]),
                "mean_probability_difference": float(b["mean_probability"]) - float(a["mean_probability"]),
            })

    paired_summary = []
    for comparison in ("Relax_2", "Relax_3", "Relax_4"):
        q = [r for r in paired if r["comparison_block"] == comparison]
        med = np.asarray([r["median_probability_difference"] for r in q], dtype=float)
        mean = np.asarray([r["mean_probability_difference"] for r in q], dtype=float)
        med_mean, med_lo, med_hi = bootstrap_mean(med)
        mean_mean, mean_lo, mean_hi = bootstrap_mean(mean)
        paired_summary.append({
            "dataset": "Non-EEG", "reference_block": "Relax_1", "comparison_block": comparison,
            "participants": len(q), "median_difference_equal_participant_mean": fmt(med_mean),
            "median_difference_ci_2.5": fmt(med_lo), "median_difference_ci_97.5": fmt(med_hi),
            "mean_difference_equal_participant_mean": fmt(mean_mean),
            "mean_difference_ci_2.5": fmt(mean_lo), "mean_difference_ci_97.5": fmt(mean_hi),
            "bootstrap_replicates": BOOTSTRAP_REPS, "bootstrap_seed": BOOTSTRAP_SEED,
        })

    block_summary_overall = []
    for block in BLOCKS:
        q = [r for r in block_summary if r["block_id"] == block and int(r["n_windows"]) > 0]
        med = np.asarray([float(r["median_probability"]) for r in q], dtype=float)
        mean = np.asarray([float(r["mean_probability"]) for r in q], dtype=float)
        alarm = np.asarray([float(r["fixed_threshold_stress_fraction"]) for r in q], dtype=float)
        med_mean, med_lo, med_hi = bootstrap_mean(med)
        mean_mean, mean_lo, mean_hi = bootstrap_mean(mean)
        alarm_mean, alarm_lo, alarm_hi = bootstrap_mean(alarm)
        block_summary_overall.append({
            "dataset": "Non-EEG", "block_id": block, "participants": len(q),
            "participant_median_probability_mean": fmt(med_mean),
            "participant_median_probability_ci_2.5": fmt(med_lo),
            "participant_median_probability_ci_97.5": fmt(med_hi),
            "participant_mean_probability_mean": fmt(mean_mean),
            "participant_mean_probability_ci_2.5": fmt(mean_lo),
            "participant_mean_probability_ci_97.5": fmt(mean_hi),
            "participant_fixed_threshold_stress_fraction_mean": fmt(alarm_mean),
            "participant_fixed_threshold_stress_fraction_ci_2.5": fmt(alarm_lo),
            "participant_fixed_threshold_stress_fraction_ci_97.5": fmt(alarm_hi),
            "bootstrap_replicates": BOOTSTRAP_REPS, "bootstrap_seed": BOOTSTRAP_SEED,
        })

    write_csv(OUT / "STAGE2_NONEEG_RELAXATION_WINDOW_COUNTS.csv", count_rows)
    write_csv(OUT / "STAGE2_NONEEG_RELAXATION_PROBABILITIES.csv", diagnostic_rows)
    write_csv(OUT / "STAGE2_NONEEG_RELAXATION_PARTICIPANT_SUMMARIES.csv", block_summary)
    write_csv(OUT / "STAGE2_NONEEG_RELAXATION_PAIRED_SUMMARIES.csv", paired)
    write_csv(OUT / "STAGE2_NONEEG_RELAXATION_PAIRED_SUMMARY.csv", paired_summary)
    write_csv(OUT / "STAGE2_NONEEG_RELAXATION_BLOCK_SUMMARY.csv", block_summary_overall)
    write_csv(OUT / "STAGE2_NONEEG_RELAXATION_STAGE2_REPRODUCTION.csv", reproduction_rows)
    (OUT / "STAGE2_NONEEG_RELAXATION_REPRODUCTION_CHECK.json").write_text(json.dumps({
        "status": "PASS", "rows_checked": len(reproduction_rows), "unique_rows_checked": len({r["window_id"] for r in reproduction_rows}),
        "participants": len(participants), "folds": len(participants), "max_absolute_probability_difference": max_diff,
        "tolerance": REPRO_TOL, "row_id_match": True, "fold_assignment_match": True, "condition_and_label_match": True,
        "prediction_match": True, "relaxation_scoring_started_after_gate": True,
        "classifier_settings": "Stage 2 exact: median imputation, standardization, LogisticRegression(C=1, solver=lbfgs, max_iter=2000, tol=1e-8), threshold 0.5",
        "training_scope": "139 primary Non-EEG rows only; one held-out participant per fold",
        "relaxation_2_to_4_used_for_training": False, "relaxation_2_to_4_used_for_preprocessing": False,
        "relaxation_2_to_4_used_for_calibration": False,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "reproduction_status": "PASS", "primary_rows_reproduced": len(reproduction_rows),
        "max_probability_difference": max_diff, "relaxation_rows_scored": len(diagnostic_rows),
        "by_block": {b: sum(r["block_id"] == b for r in diagnostic_rows) for b in BLOCKS},
    }, indent=2))


if __name__ == "__main__":
    main()
