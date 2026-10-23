#!/usr/bin/env python3
"""Fixed within-dataset participant-wise LOSO for the frozen Stage 1 table."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
FEATURES = [
    f"{ch}_{stat}" for ch in ("eda", "temp")
    for stat in ("mean", "median", "std", "variance", "min", "max", "range", "rms", "mean_abs", "first_diff_mean", "first_diff_std", "first_diff_mean_abs")
] + ["hr_median_bpm"]
DATASET_RULES = {
    "WESAD": {"rest": "baseline", "stress": "stress"},
    "Non-EEG": {"rest": "relaxation", "stress": "cognitive_stress"},
}
BOOTSTRAP_REPS = 10000
BOOTSTRAP_SEED = 2027


def load_rows(path):
    rows = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["scoring_included"] != "1":
                continue
            if row["condition"] not in ("baseline", "stress", "relaxation", "cognitive_stress"):
                continue
            if row["all_three_valid"] != "1":
                raise RuntimeError(f"primary row is not all-three-valid: {row['window_id']}")
            rows.append(row)
    return rows


def participant_metrics(y, prob):
    pred = (prob >= 0.5).astype(int)
    pos = int(np.sum(y == 1)); neg = int(np.sum(y == 0))
    sensitivity = float(recall_score(y, pred, pos_label=1, zero_division=0)) if pos else np.nan
    specificity = float(recall_score(y, pred, pos_label=0, zero_division=0)) if neg else np.nan
    ba = float(balanced_accuracy_score(y, pred)) if pos and neg else np.nan
    auc = float(roc_auc_score(y, prob)) if pos and neg else np.nan
    return {"n_windows": len(y), "n_rest": neg, "n_stress": pos,
            "sensitivity": sensitivity, "specificity": specificity,
            "balanced_accuracy": ba, "auroc": auc}


def fmt(x):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.12g}"


def write_csv(path, rows, fields):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def run_dataset(dataset, rows):
    participants = sorted({r["participant"] for r in rows})
    rule = DATASET_RULES[dataset]
    for p in participants:
        classes = {r["condition"] for r in rows if r["participant"] == p}
        if set(rule.values()) - classes:
            raise RuntimeError(f"{dataset} {p} does not have both classes: {sorted(classes)}")
    pred_rows, metric_rows, fold_checks = [], [], []
    for fold_num, heldout in enumerate(participants, 1):
        test = [r for r in rows if r["participant"] == heldout]
        train = [r for r in rows if r["participant"] != heldout]
        train_people = {r["participant"] for r in train}
        if heldout in train_people or any(r["participant"] == heldout for r in train):
            raise AssertionError("held-out participant leaked into training")
        if any(r["participant"] != heldout for r in test):
            raise AssertionError("test fold contains another participant")
        x_train = np.asarray([[float(r[f]) for f in FEATURES] for r in train], dtype=float)
        y_train = np.asarray([1 if r["condition"] == rule["stress"] else 0 for r in train], dtype=int)
        x_test = np.asarray([[float(r[f]) for f in FEATURES] for r in test], dtype=float)
        y_test = np.asarray([1 if r["condition"] == rule["stress"] else 0 for r in test], dtype=int)
        combo_counts = {}
        for r in train:
            combo = (r["participant"], r["condition"])
            combo_counts[combo] = combo_counts.get(combo, 0) + 1
        weights = np.asarray([1.0 / combo_counts[(r["participant"], r["condition"])] for r in train], dtype=float)
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, tol=1e-8, fit_intercept=True))
        ])
        pipe.fit(x_train, y_train, classifier__sample_weight=weights)
        prob = pipe.predict_proba(x_test)[:, 1]
        pred = (prob >= 0.5).astype(int)
        fold_id = f"{dataset}_LOSO_{heldout}"
        for r, true, probability, prediction in zip(test, y_test, prob, pred):
            pred_rows.append({"dataset": dataset, "participant": heldout, "fold_id": fold_id,
                "window_id": r["window_id"], "condition": r["condition"],
                "true_label": int(true), "stress_probability": f"{probability:.12g}",
                "prediction": int(prediction), "threshold": "0.5"})
        m = participant_metrics(y_test, prob)
        metric_rows.append({"dataset": dataset, "participant": heldout, "fold_id": fold_id, **{k: fmt(v) if isinstance(v, float) else v for k, v in m.items()}, "undefined_metrics": ";".join(k for k in ("sensitivity", "specificity", "balanced_accuracy", "auroc") if isinstance(m[k], float) and np.isnan(m[k]))})
        fold_checks.append({"fold_id": fold_id, "heldout_participant": heldout, "train_participants": len(train_people), "train_windows": len(train), "test_windows": len(test), "train_test_participant_overlap": sorted(train_people & {heldout}), "sample_weight_rule": "each training participant-condition combination totals weight 1", "preprocessing_fit_scope": "training fold only", "feature_count": len(FEATURES)})
    return pred_rows, metric_rows, fold_checks


def bootstrap_summary(metric_rows, dataset):
    metrics = ["sensitivity", "specificity", "balanced_accuracy", "auroc"]
    out = []
    n = len(metric_rows); rng = np.random.default_rng(BOOTSTRAP_SEED)
    for metric in metrics:
        vals = np.asarray([float(r[metric]) for r in metric_rows if r[metric] != ""], dtype=float)
        undefined = n - len(vals)
        mean = float(np.mean(vals)) if len(vals) else np.nan
        if len(vals):
            draws = rng.integers(0, len(vals), size=(BOOTSTRAP_REPS, len(vals)))
            boot = np.mean(vals[draws], axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
        else:
            lo = hi = np.nan
        out.append({"dataset": dataset, "metric": metric, "participants": n, "undefined_participant_metrics": undefined, "equal_participant_mean": fmt(mean), "bootstrap_replicates": BOOTSTRAP_REPS, "bootstrap_seed": BOOTSTRAP_SEED, "ci_2.5": fmt(float(lo)), "ci_97.5": fmt(float(hi))})
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--features", type=Path, default=REPO / "manifests" / "generated" / "STAGE1_COMMON_FEATURE_TABLE.csv"); ap.add_argument("--out", type=Path, default=REPO / "reports" / "generated"); args = ap.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    all_rows = load_rows(args.features)
    all_pred, all_metrics, all_checks, summaries = [], [], [], []
    count_rows = []
    for dataset in ("WESAD", "Non-EEG"):
        rows = [r for r in all_rows if r["dataset"] == dataset]
        for p in sorted({r["participant"] for r in rows}):
            subset = [r for r in rows if r["participant"] == p]
            count_rows.append({"dataset": dataset, "participant": p, "rest_windows": sum(r["condition"] == DATASET_RULES[dataset]["rest"] for r in subset), "stress_windows": sum(r["condition"] == DATASET_RULES[dataset]["stress"] for r in subset), "total_windows": len(subset), "reserved_windows_used": 0})
        pred, metrics, checks = run_dataset(dataset, rows)
        all_pred += pred; all_metrics += metrics; all_checks += checks; summaries += bootstrap_summary(metrics, dataset)
    write_csv(args.out / "STAGE2_HELDOUT_PREDICTIONS.csv", all_pred, ["dataset", "participant", "fold_id", "window_id", "condition", "true_label", "stress_probability", "prediction", "threshold"])
    write_csv(args.out / "STAGE2_PER_PARTICIPANT_METRICS.csv", all_metrics, ["dataset", "participant", "fold_id", "n_windows", "n_rest", "n_stress", "sensitivity", "specificity", "balanced_accuracy", "auroc", "undefined_metrics"])
    write_csv(args.out / "STAGE2_SUMMARY_METRICS.csv", summaries, ["dataset", "metric", "participants", "undefined_participant_metrics", "equal_participant_mean", "bootstrap_replicates", "bootstrap_seed", "ci_2.5", "ci_97.5"])
    write_csv(args.out / "STAGE2_CLASS_COUNTS.csv", count_rows, ["dataset", "participant", "rest_windows", "stress_windows", "total_windows", "reserved_windows_used"])
    (args.out / "STAGE2_FOLD_ISOLATION_CHECKS.json").write_text(json.dumps({"checks": all_checks, "feature_columns": FEATURES, "classifier": "LogisticRegression(C=1, solver=lbfgs, max_iter=2000, tol=1e-8)", "preprocessing": "SimpleImputer(median) then StandardScaler, fit in each training fold", "threshold": 0.5, "sample_weight": "each training participant-condition combination totals weight 1", "random_train_test_split": False, "target_data_used_for_fitting": False}, indent=2) + "\n")
    print(json.dumps({"rows": len(all_rows), "predictions": len(all_pred), "participants": len(all_metrics), "datasets": {d: sum(r["dataset"] == d for r in all_metrics) for d in ("WESAD", "Non-EEG")}}, indent=2))


if __name__ == "__main__": main()
