#!/usr/bin/env python3
"""Frozen participant-wise Study 2E probes; no outcome-guided tuning."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, f1_score, mean_absolute_error, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr

PROJECT_ROOT = Path(os.environ["STUDY2A_NW_WORK"])

def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

ROOT = PROJECT_ROOT
OUT = ROOT / "data/study2e/probes"
REP = ROOT / "data/study2e/representations_v1"
COHORT = ROOT / "data/study2e/STUDY2E_PRIMARY_539_COHORT.csv"
S2A_MANIFEST = ROOT / "study2a_protocol_time_audit/manifests/generated/STAGE1_WINDOW_MANIFEST.csv"
TIME_TABLE = ROOT / "study2a_protocol_time_audit/reports/generated/STAGE3_TIME_VARIABLES.csv"
BOOT_REPS, BOOT_SEED = 10000, 2027
RIDGE_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)

ARMS = {
    "R2_eda": "normwear_eda_only.csv",
    "R2_eda_acc": "normwear_eda_acc.csv",
    "R1_native_eda": "r1_native_eda_only.csv",
    "R1_matched_eda": "r1_matched_eda_only.csv",
    "R3_native_eda": "r3_native_eda_only.csv",
    "R3_matched_eda": "r3_matched_eda_only.csv",
    "R1_native_eda_acc": "r1_native_eda_acc.csv",
    "R1_matched_eda_acc": "r1_matched_eda_acc.csv",
    "R3_native_eda_acc": "r3_native_eda_acc.csv",
    "R3_matched_eda_acc": "r3_matched_eda_acc.csv",
}


def read_table(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f: return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for row in rows:
            for field in row:
                if field not in fields: fields.append(field)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def key(r: dict[str, str]) -> str: return r["window_id"]


def participant_name(dataset: str, p: str) -> str: return p if dataset == "WESAD" else p.removeprefix("Subject")


def feature_cols(row: dict[str, str]) -> list[str]:
    meta = {"dataset", "subject_id", "session_id", "recording_id", "window_id", "condition_original", "condition_canonical", "condition_interval_id", "window_index_within_condition", "window_start_sec", "window_end_sec", "start_sample_primary", "end_sample_primary", "modality_sample_bounds", "source_files", "channel_configuration"}
    return [c for c in row if c not in meta]


def metrics_class(y: np.ndarray, prob: np.ndarray) -> dict[str, float]:
    pred = (prob >= 0.5).astype(int); pos = int((y == 1).sum()); neg = int((y == 0).sum())
    return {
        "n_windows": float(len(y)), "n_rest": float(neg), "n_stress": float(pos),
        "sensitivity": float(recall_score(y, pred, pos_label=1, zero_division=0)) if pos else np.nan,
        "specificity": float(recall_score(y, pred, pos_label=0, zero_division=0)) if neg else np.nan,
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)) if pos and neg else np.nan,
        "auroc": float(roc_auc_score(y, prob)) if pos and neg else np.nan,
    }


def weighted_class_pipe() -> Pipeline:
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("classifier", LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, tol=1e-8, fit_intercept=True))])


def equal_participant_class_weights(rows: list[dict], y: np.ndarray) -> np.ndarray:
    counts = Counter((r["participant"], r["condition"]) for r in rows)
    return np.asarray([1.0 / counts[(r["participant"], r["condition"])] for r in rows], float)


def bootstrap_summary(metric_rows: list[dict], metric_names: tuple[str, ...], prefix: str = "") -> list[dict]:
    rng = np.random.default_rng(BOOT_SEED); out = []
    for dataset in sorted({r["dataset"] for r in metric_rows}):
        sub = [r for r in metric_rows if r["dataset"] == dataset]
        for metric in metric_names:
            vals = np.asarray([float(r[metric]) for r in sub if str(r.get(metric, "")) not in ("", "nan") and np.isfinite(float(r[metric]))])
            if len(vals):
                draws = rng.integers(0, len(vals), size=(BOOT_REPS, len(vals))); means = vals[draws].mean(axis=1); lo, hi = np.percentile(means, [2.5, 97.5]); mean = float(vals.mean())
            else: mean = lo = hi = np.nan
            out.append({"dataset": dataset, "metric": prefix + metric, "participants": len(sub), "undefined_participant_metrics": len(sub) - len(vals), "equal_participant_mean": mean, "bootstrap_replicates": BOOT_REPS, "bootstrap_seed": BOOT_SEED, "ci_2.5": lo, "ci_97.5": hi})
    return out


def load_context() -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
    s2a = {r["window_id"]: r for r in read_csv(S2A_MANIFEST)}
    times = {r["window_id"]: r for r in read_csv(TIME_TABLE)}
    cohort = {r["study2a_window_id"]: r for r in read_csv(COHORT)}
    return s2a, times, cohort


def load_arm_data() -> dict[str, dict[str, np.ndarray]]:
    out = {}
    for arm, filename in ARMS.items():
        rows = read_table(REP / filename); cols = feature_cols(rows[0]); out[arm] = {r["window_id"]: np.asarray([float(r[c]) for c in cols], float) for r in rows}
    return out


def run_stress(arms, cohort_rows, arm_names):
    preds=[]; metrics=[]; checks=[]
    for dataset in ("WESAD", "Non-EEG"):
        data = [r for r in cohort_rows if r["dataset"] == dataset]; people = sorted({r["participant"] for r in data})
        for arm in arm_names:
            for held in people:
                test=[r for r in data if r["participant"]==held]; train=[r for r in data if r["participant"]!=held]
                ytr=np.asarray([int(r["true_label"]) for r in train]); yte=np.asarray([int(r["true_label"]) for r in test]); Xtr=np.vstack([arms[arm][r["study2e_window_id"]] for r in train]); Xte=np.vstack([arms[arm][r["study2e_window_id"]] for r in test]); w=equal_participant_class_weights(train,ytr)
                model=weighted_class_pipe(); model.fit(Xtr,ytr,classifier__sample_weight=w); prob=model.predict_proba(Xte)[:,1]; pred=(prob>=.5).astype(int); fold=f"{dataset}_LOSO_{held}"
                for r,yy,pp,pr in zip(test,yte,prob,pred): preds.append({"analysis":"stress","dataset":dataset,"arm":arm,"participant":held,"fold_id":fold,"study2a_window_id":r["study2a_window_id"],"study2e_window_id":r["study2e_window_id"],"true_label":int(yy),"probability":float(pp),"prediction":int(pr),"threshold":0.5})
                m=metrics_class(yte,prob); metrics.append({"analysis":"stress","dataset":dataset,"arm":arm,"participant":held,"fold_id":fold,**m,"undefined_metrics":";".join(k for k in ("sensitivity","specificity","balanced_accuracy","auroc") if not np.isfinite(m[k]))}); checks.append({"analysis":"stress","dataset":dataset,"arm":arm,"fold_id":fold,"heldout_participant":held,"train_participants":len(people)-1,"train_windows":len(train),"test_windows":len(test),"train_test_overlap":False,"preprocessing_fit_scope":"training participants only","feature_dimensions":int(Xtr.shape[1])})
    return preds, metrics, checks


def select_ridge_alpha(train_rows, Xmap, target_name):
    people=sorted({r["participant"] for r in train_rows}); splits=[set(people[i::5]) for i in range(5)]; best=None
    for alpha in RIDGE_GRID:
        vals=[]
        for valp in splits:
            val=[r for r in train_rows if r["participant"] in valp]; tr=[r for r in train_rows if r["participant"] not in valp]
            if not val or not tr: continue
            Xtr=np.vstack([Xmap[r["study2e_window_id"]] for r in tr]); ytr=np.asarray([float(r[target_name]) for r in tr]); Xv=np.vstack([Xmap[r["study2e_window_id"]] for r in val]); yv=np.asarray([float(r[target_name]) for r in val]); pipe=Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler()),("ridge",Ridge(alpha=alpha, solver="lsqr", tol=1e-4, max_iter=1000))]); pipe.fit(Xtr,ytr); vals.append(mean_absolute_error(yv,pipe.predict(Xv)))
        score=float(np.mean(vals)) if vals else np.inf; candidate=(score,alpha)
        if best is None or candidate < best: best=candidate
    return best[1]


def run_ridge_probe(name, rows, arms, arm_names, target_name, target_label):
    preds=[]; metrics=[]; checks=[]
    for dataset in sorted({r["dataset"] for r in rows}):
        data=[r for r in rows if r["dataset"]==dataset]; people=sorted({r["participant"] for r in data})
        for arm in arm_names:
            for held in people:
                test=[r for r in data if r["participant"]==held]; train=[r for r in data if r["participant"]!=held]; alpha=select_ridge_alpha(train,arms[arm],target_name); Xtr=np.vstack([arms[arm][r["study2e_window_id"]] for r in train]); ytr=np.asarray([float(r[target_name]) for r in train]); Xte=np.vstack([arms[arm][r["study2e_window_id"]] for r in test]); yte=np.asarray([float(r[target_name]) for r in test]); pipe=Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler()),("ridge",Ridge(alpha=alpha, solver="lsqr", tol=1e-4, max_iter=1000))]); pipe.fit(Xtr,ytr); pred=pipe.predict(Xte); baseline=float(np.mean(ytr)); fold=f"{dataset}_LOSO_{held}"; 
                for r,yy,pp in zip(test,yte,pred): preds.append({"analysis":name,"dataset":dataset,"arm":arm,"participant":held,"fold_id":fold,"study2e_window_id":r["study2e_window_id"],"target":target_label,"true_value":float(yy),"prediction":float(pp),"alpha":alpha,"baseline_prediction":baseline})
                rho=spearmanr(yte,pred).statistic if len(set(yte))>1 and len(set(pred))>1 else np.nan; m={"analysis":name,"dataset":dataset,"arm":arm,"participant":held,"fold_id":fold,"n_windows":len(test),"mae":mean_absolute_error(yte,pred),"baseline_mae":mean_absolute_error(yte,np.full(len(yte),baseline)),"mae_improvement":mean_absolute_error(yte,np.full(len(yte),baseline))-mean_absolute_error(yte,pred),"spearman":rho,"alpha":alpha}; metrics.append(m); checks.append({"analysis":name,"dataset":dataset,"arm":arm,"fold_id":fold,"heldout_participant":held,"train_participants":len(people)-1,"preprocessing_fit_scope":"training participants only","alpha_selection":"5-fold participant-grouped inner training split","feature_dimensions":int(Xtr.shape[1])})
    return preds,metrics,checks


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cohort_rows = read_csv(COHORT)
    if len(cohort_rows) != 539 or len({r["study2e_window_id"] for r in cohort_rows}) != 539:
        raise RuntimeError("primary cohort invalid")
    names = ("R2_eda", "R1_matched_eda", "R3_matched_eda", "R2_eda_acc", "R1_matched_eda_acc", "R3_matched_eda_acc")
    arms = {}
    for name in names:
        rows = read_table(REP / ARMS[name]); cols = feature_cols(rows[0])
        arms[name] = {r["window_id"]: np.asarray([float(r[c]) for c in cols], float) for r in rows}
    pred, metrics, checks = run_stress(arms, cohort_rows, names)
    write_csv(OUT / "stress_probe_predictions.csv", pred)
    write_csv(OUT / "stress_participant_metrics.csv", metrics)
    write_csv(OUT / "stress_fold_checks.csv", checks)

if __name__ == "__main__": main()
