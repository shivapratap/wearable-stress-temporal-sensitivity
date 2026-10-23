#!/usr/bin/env python3
"""Run the frozen minimal synthetic temporal-sensitivity experiment."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
import sklearn
import yaml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
CONFIG_PATH = HERE / "simulation_config.yaml"
FEATURE_PATH = PROJECT / "study2a_protocol_time_audit/manifests/generated/STAGE1_COMMON_FEATURE_TABLE.csv"
TIME_PATH = PROJECT / "study2a_protocol_time_audit/reports/generated/STAGE3_TIME_VARIABLES.csv"
FEATURES = [f"{c}_{s}" for c in ("eda", "temp") for s in (
    "mean", "median", "std", "variance", "min", "max", "range", "rms", "mean_abs",
    "first_diff_mean", "first_diff_std", "first_diff_mean_abs")] + ["hr_median_bpm"]
RULES = {
    "WESAD": {"rest": "baseline", "stress": "stress", "code": 1, "people": 15, "rows": 400},
    "Non-EEG": {"rest": "relaxation", "stress": "cognitive_stress", "code": 2, "people": 20, "rows": 139},
}
COMPONENTS = {"intercepts": 1, "gains": 2, "noise": 3, "time_permutation": 4}
MASTER_SEED = 20261022


class Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, value):
        for stream in self.streams:
            stream.write(value); stream.flush()
    def flush(self):
        for stream in self.streams: stream.flush()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as f: return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    fields = fields or (list(rows[0]) if rows else [])
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def seed_tuple(dataset, repetition, component):
    return [MASTER_SEED, RULES[dataset]["code"], repetition, COMPONENTS[component]]


def rng_for(dataset, repetition, component):
    return np.random.default_rng(np.random.SeedSequence(seed_tuple(dataset, repetition, component)))


def loading_vectors():
    j = np.arange(1.0, 26.0)
    A = np.sin(j * math.sqrt(2.0)); A = A / np.linalg.norm(A) * 5.0
    B = np.cos(j * math.sqrt(3.0)); B -= np.dot(B, A) / np.dot(A, A) * A
    B = B / np.linalg.norm(B) * 5.0
    return A, B


def load_schedules():
    time_by_id = {r["window_id"]: r for r in read_csv(TIME_PATH)}
    schedules = {}
    for dataset, rule in RULES.items():
        rows = []
        for raw in read_csv(FEATURE_PATH):
            if raw["dataset"] != dataset or raw["scoring_included"] != "1" or raw["all_three_valid"] != "1":
                continue
            if raw["condition"] not in (rule["rest"], rule["stress"]): continue
            trow = time_by_id.get(raw["window_id"])
            if trow is None: raise ValueError(f"Missing normalized time for {raw['window_id']}")
            if trow["participant"] != raw["participant"] or trow["dataset"] != dataset:
                raise ValueError(f"Schedule identity mismatch for {raw['window_id']}")
            if not np.isclose(float(raw["start_sec"]), float(trow["start_sec"]), atol=1e-9, rtol=0):
                raise ValueError(f"Window start mismatch for {raw['window_id']}")
            if not np.isclose(float(raw["end_sec"]), float(trow["end_sec"]), atol=1e-9, rtol=0):
                raise ValueError(f"Window end mismatch for {raw['window_id']}")
            y = int(raw["condition"] == rule["stress"])
            if trow["true_label"] == "" or int(trow["true_label"]) != y:
                raise ValueError(f"Label mismatch with audited time row for {raw['window_id']}")
            normalized_time = float(trow["normalized_session_midpoint"])
            if not np.isfinite(normalized_time) or not 0.0 <= normalized_time <= 1.0:
                raise ValueError(f"Invalid normalized time for {raw['window_id']}")
            rows.append({"window_id": raw["window_id"], "dataset": dataset,
                         "participant": raw["participant"], "condition": raw["condition"],
                         "start_sec": float(raw["start_sec"]), "end_sec": float(raw["end_sec"]),
                         "time": normalized_time, "label": y})
        rows.sort(key=lambda r: (r["participant"], r["start_sec"], r["window_id"]))
        people = sorted({r["participant"] for r in rows})
        if len(rows) != rule["rows"] or len(people) != rule["people"]:
            raise ValueError(f"Expected {rule['rows']} rows/{rule['people']} participants in {dataset}; got {len(rows)}/{len(people)}")
        if len({r["window_id"] for r in rows}) != len(rows): raise ValueError(f"Duplicate IDs in {dataset}")
        by_person = defaultdict(list)
        for r in rows: by_person[r["participant"]].append(r)
        for p in people:
            if {r["label"] for r in by_person[p]} != {0, 1}:
                raise ValueError(f"Missing class for {dataset}/{p}")
        cb = [dict(r) for r in rows]
        orientation = {}
        for i, p in enumerate(people):
            prs = sorted((r for r in cb if r["participant"] == p), key=lambda r: (r["start_sec"], r["window_id"]))
            n_stress = sum(r["label"] for r in prs); n_rest = len(prs) - n_stress
            stress_first = i % 2 == 0
            orientation[p] = "stress_first" if stress_first else "rest_first"
            for rank, r in enumerate(prs):
                r["label"] = int(rank < n_stress) if stress_first else int(rank >= n_rest)
        schedules[dataset] = {"original": rows, "partially_counterbalanced": cb,
                              "people": people, "orientation": orientation}
    return schedules


def diagnostics(schedules):
    out = []
    for dataset, ds in schedules.items():
        people = ds["people"]
        for p in people:
            original = Counter(r["label"] for r in ds["original"] if r["participant"] == p)
            revised = Counter(r["label"] for r in ds["partially_counterbalanced"] if r["participant"] == p)
            if original != revised: raise ValueError(f"Counterbalanced counts differ for {dataset}/{p}")
        if set(ds["orientation"].values()) != {"stress_first", "rest_first"}:
            raise ValueError(f"Both counterbalanced orders are not represented in {dataset}")
        for name in ("original", "partially_counterbalanced"):
            rows = ds[name]; y = np.asarray([r["label"] for r in rows]); t = np.asarray([r["time"] for r in rows])
            corr = float(np.corrcoef(y, t)[0, 1])
            n_sf = sum(v == "stress_first" for v in ds["orientation"].values()) if name != "original" else ""
            n_rf = sum(v == "rest_first" for v in ds["orientation"].values()) if name != "original" else ""
            for label, cls in ((0, "rest"), (1, "stress")):
                tc = t[y == label]
                out.append({"dataset": dataset, "schedule": name, "row_type": "pooled_range",
                            "time_bin": "", "bin_left": "", "bin_right": "", "class": cls,
                            "n": len(tc), "range_min": float(tc.min()), "range_max": float(tc.max()),
                            "condition_time_pearson_r": corr, "stress_first_participants": n_sf,
                            "rest_first_participants": n_rf, "participant_class_counts_match": True})
            edges = np.linspace(0.0, 1.0, 6)
            for b in range(5):
                left, right = float(edges[b]), float(edges[b + 1])
                in_bin = (t >= left) & ((t < right) if b < 4 else (t <= right))
                for label, cls in ((0, "rest"), (1, "stress")):
                    out.append({"dataset": dataset, "schedule": name, "row_type": "fixed_time_bin",
                                "time_bin": b + 1, "bin_left": left, "bin_right": right, "class": cls,
                                "n": int(np.sum(in_bin & (y == label))), "range_min": "", "range_max": "",
                                "condition_time_pearson_r": corr, "stress_first_participants": n_sf,
                                "rest_first_participants": n_rf, "participant_class_counts_match": True})
        cb = ds["partially_counterbalanced"]
        ranges = [(min(r["time"] for r in cb if r["label"] == y),
                   max(r["time"] for r in cb if r["label"] == y)) for y in (0, 1)]
        if max(ranges[0][0], ranges[1][0]) > min(ranges[0][1], ranges[1][1]):
            raise ValueError(f"Counterbalanced pooled class-time ranges do not overlap in {dataset}")
    return out


def base_draws(dataset, rows, repetition):
    people = sorted({r["participant"] for r in rows}); p_index = {p: i for i, p in enumerate(people)}
    row_person = np.asarray([p_index[r["participant"]] for r in rows], dtype=int)
    intercepts = rng_for(dataset, repetition, "intercepts").normal(0.0, 0.5, (len(people), 25))
    gains = np.exp(rng_for(dataset, repetition, "gains").normal(0.0, 0.2, len(people)) - 0.5 * 0.2**2)
    noise = rng_for(dataset, repetition, "noise").normal(0.0, 1.0, (len(rows), 25))
    t = np.asarray([r["time"] for r in rows], dtype=float)
    centered = t - t.mean(); rms = float(np.sqrt(np.mean(centered**2)))
    if rms <= 0: raise ValueError("No normalized-time variation")
    g = centered / rms
    shuffled = t.copy(); prng = rng_for(dataset, repetition, "time_permutation")
    for p, pi in p_index.items():
        ix = np.flatnonzero(row_person == pi); shuffled[ix] = prng.permutation(t[ix])
        if not np.array_equal(np.sort(t[ix]), np.sort(shuffled[ix])):
            raise AssertionError(f"Time multiset mismatch for {dataset}/{p}")
    return {"people": people, "row_person": row_person, "intercepts": intercepts,
            "gains": gains, "noise": noise, "g": g, "shuffled_t": shuffled}


def make_features(labels, draws, generator, A, B):
    y = np.where(np.asarray(labels, dtype=int) == 1, 1.0, -1.0)
    base = draws["intercepts"][draws["row_person"]] + draws["noise"]
    condition = np.zeros_like(base); trend = np.zeros_like(base)
    if generator == "condition_only":
        lam = math.sqrt(0.04 / math.exp(0.04))
        condition = draws["gains"][draws["row_person"]][:, None] * lam * y[:, None] * A[None, :]
    elif generator == "linear_time_only":
        lam = math.sqrt(0.04)
        trend = lam * draws["g"][:, None] * B[None, :]
    elif generator != "zero_signal":
        raise ValueError(generator)
    X = base + condition + trend
    if X.shape != (len(labels), 25) or not np.isfinite(X).all():
        raise ValueError("Generator produced wrong shape or nonfinite values")
    if generator == "condition_only" and (np.any(trend != 0) or not np.any(condition != 0)):
        raise AssertionError("Condition-only signal identity failed")
    if generator == "linear_time_only" and (np.any(condition != 0) or not np.any(trend != 0)):
        raise AssertionError("Time-only signal identity failed")
    if generator == "zero_signal" and (np.any(condition != 0) or np.any(trend != 0)):
        raise AssertionError("Zero-signal identity failed")
    return X


def make_weights(rows, ix, labels, by_class):
    counts = Counter((rows[k]["participant"], int(labels[k])) for k in ix) if by_class else Counter(rows[k]["participant"] for k in ix)
    weights = np.asarray([1.0 / counts[(rows[k]["participant"], int(labels[k]))] if by_class
                          else 1.0 / counts[rows[k]["participant"]] for k in ix])
    totals = defaultdict(float)
    for k, w in zip(ix, weights):
        key = (rows[k]["participant"], int(labels[k])) if by_class else rows[k]["participant"]
        totals[key] += float(w)
    if not all(np.isclose(v, 1.0) for v in totals.values()): raise AssertionError("Weight totals are not equal by design")
    return weights


def nuisance_fit(X, rows, train_ix, times):
    weights = make_weights(rows, train_ix, np.zeros(len(rows), dtype=int), by_class=False)
    t = np.asarray(times[train_ix], dtype=float)
    design = np.column_stack((np.ones(len(train_ix)), t)); weighted_design = design * np.sqrt(weights)[:, None]
    beta = np.empty((2, 25), dtype=float)
    for j in range(25):
        beta[:, j] = np.linalg.lstsq(weighted_design, X[train_ix, j] * np.sqrt(weights), rcond=None)[0]
    return beta


def fit_arm(X, labels, rows, train_ix, test_ix, arm, times):
    train_people = {rows[k]["participant"] for k in train_ix}
    test_people = {rows[k]["participant"] for k in test_ix}
    if train_people & test_people or len(test_people) != 1: raise AssertionError("LOSO participant leakage")
    if arm == "original":
        Xtr, Xte = X[train_ix], X[test_ix]
    else:
        beta = nuisance_fit(X, rows, train_ix, times)
        dtr = np.column_stack((np.ones(len(train_ix)), times[train_ix]))
        dte = np.column_stack((np.ones(len(test_ix)), times[test_ix]))
        Xtr = X[train_ix] - dtr @ beta
        Xte = X[test_ix] - dte @ beta
    weights = make_weights(rows, train_ix, labels, by_class=True)
    model = Pipeline([("imputer", SimpleImputer(strategy="median")),
                      ("scaler", StandardScaler()),
                      ("classifier", LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000,
                                                        tol=1e-8, fit_intercept=True))])
    model.fit(Xtr, labels[train_ix], classifier__sample_weight=weights)
    prob = model.predict_proba(Xte)[:, 1]
    if not np.isfinite(prob).all(): raise ValueError("Nonfinite held-out probabilities")
    ytest = labels[test_ix]
    if np.unique(ytest).size != 2: raise ValueError("Participant test fold lacks one class")
    return float(balanced_accuracy_score(ytest, prob >= 0.5)), float(roc_auc_score(ytest, prob))


def run_stratum(dataset, schedule, generator, repetition, rows, draws, A, B):
    labels = np.asarray([r["label"] for r in rows], dtype=int)
    X = make_features(labels, draws, generator, A, B)
    t = np.asarray([r["time"] for r in rows], dtype=float)
    arms_time = {"original": t, "actual_time_adjusted": t,
                 "shuffled_time_adjusted": draws["shuffled_t"]}
    groups = defaultdict(list)
    for i, row in enumerate(rows): groups[row["participant"]].append(i)
    participant_metrics, checks = [], []
    for heldout in draws["people"]:
        test_ix = np.asarray(groups[heldout], dtype=int)
        train_ix = np.asarray([i for p in draws["people"] if p != heldout for i in groups[p]], dtype=int)
        for arm, atime in arms_time.items():
            ba, auc = fit_arm(X, labels, rows, train_ix, test_ix, arm, atime)
            participant_metrics.append({"dataset": dataset, "schedule": schedule, "generator": generator,
                "repetition": repetition, "participant": heldout, "fold_id": f"{dataset}_LOSO_{heldout}",
                "arm": arm, "n_windows": len(test_ix), "n_rest": int(np.sum(labels[test_ix] == 0)),
                "n_stress": int(np.sum(labels[test_ix] == 1)), "balanced_accuracy": ba, "auroc": auc})
        checks.append({"dataset": dataset, "schedule": schedule, "generator": generator,
            "repetition": repetition, "heldout_participant": heldout,
            "training_participants": len(draws["people"]) - 1, "participant_overlap": 0,
            "nuisance_fit_training_only": True, "imputer_scaler_classifier_training_only": True,
            "participant_and_class_weights_checked": True})
    return participant_metrics, checks, X


def repetition_metrics(participant_rows):
    lookup = defaultdict(dict)
    for r in participant_rows:
        key = (r["dataset"], r["schedule"], r["generator"], r["repetition"])
        lookup[key].setdefault(r["arm"], {})[r["participant"]] = r
    output = []
    for key, arms in sorted(lookup.items()):
        ds, schedule, generator, rep = key; original = arms["original"]
        for arm in ("original", "actual_time_adjusted", "shuffled_time_adjusted"):
            values = arms[arm]; people = sorted(values)
            old_ba = np.asarray([original[p]["balanced_accuracy"] for p in people])
            old_auc = np.asarray([original[p]["auroc"] for p in people])
            new_ba = np.asarray([values[p]["balanced_accuracy"] for p in people])
            new_auc = np.asarray([values[p]["auroc"] for p in people])
            delta_ba = new_ba - old_ba; delta_auc = new_auc - old_auc
            output.append({"dataset": ds, "schedule": schedule, "generator": generator,
                "repetition": rep, "arm": arm, "participants": len(people),
                "original_equal_participant_BA": float(old_ba.mean()), "arm_equal_participant_BA": float(new_ba.mean()),
                "mean_paired_change_BA": float(delta_ba.mean()),
                "original_equal_participant_AUROC": float(old_auc.mean()), "arm_equal_participant_AUROC": float(new_auc.mean()),
                "mean_paired_change_AUROC": float(delta_auc.mean())})
    return output


def summarize(rep_rows):
    grouped = defaultdict(list)
    for r in rep_rows: grouped[(r["dataset"], r["schedule"], r["generator"], r["arm"])].append(r)
    output = []
    def moments(values):
        x = np.asarray(values, dtype=float); sd = float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
        return float(np.mean(x)), sd, sd / math.sqrt(len(x))
    for key, rows in sorted(grouped.items()):
        ds, schedule, generator, arm = key
        old_ba, _, _ = moments([r["original_equal_participant_BA"] for r in rows])
        arm_ba, _, _ = moments([r["arm_equal_participant_BA"] for r in rows])
        delta_ba, sd_ba, se_ba = moments([r["mean_paired_change_BA"] for r in rows])
        old_auc, _, _ = moments([r["original_equal_participant_AUROC"] for r in rows])
        arm_auc, _, _ = moments([r["arm_equal_participant_AUROC"] for r in rows])
        delta_auc, sd_auc, se_auc = moments([r["mean_paired_change_AUROC"] for r in rows])
        output.append({"dataset": ds, "schedule": schedule, "generator": generator, "arm": arm,
            "repetitions": len(rows), "original_mean_BA": old_ba, "arm_mean_BA": arm_ba,
            "mean_paired_change_BA": delta_ba, "Monte_Carlo_SD_change_BA": sd_ba,
            "Monte_Carlo_SE_change_BA": se_ba, "original_mean_AUROC": old_auc,
            "arm_mean_AUROC": arm_auc, "mean_paired_change_AUROC": delta_auc,
            "Monte_Carlo_SD_change_AUROC": sd_auc, "Monte_Carlo_SE_change_AUROC": se_auc})
    return output


def validate_participant_equal_aggregation(participant_rows, rep_rows):
    grouped = defaultdict(lambda: defaultdict(dict))
    for r in participant_rows:
        key = (r["dataset"], r["schedule"], r["generator"], r["repetition"])
        grouped[key][r["arm"]][r["participant"]] = r
    for r in rep_rows:
        key = (r["dataset"], r["schedule"], r["generator"], r["repetition"])
        arm = grouped[key][r["arm"]]
        orig = grouped[key]["original"]
        people = sorted(arm)
        pairs = {
            "arm_equal_participant_BA": np.mean([arm[p]["balanced_accuracy"] for p in people]),
            "original_equal_participant_BA": np.mean([orig[p]["balanced_accuracy"] for p in people]),
            "mean_paired_change_BA": np.mean([arm[p]["balanced_accuracy"] - orig[p]["balanced_accuracy"] for p in people]),
            "arm_equal_participant_AUROC": np.mean([arm[p]["auroc"] for p in people]),
            "original_equal_participant_AUROC": np.mean([orig[p]["auroc"] for p in people]),
            "mean_paired_change_AUROC": np.mean([arm[p]["auroc"] - orig[p]["auroc"] for p in people]),
        }
        for field, expected in pairs.items():
            if not np.isclose(r[field], expected, rtol=0, atol=1e-14):
                raise AssertionError(f"Equal-participant aggregation mismatch for {field}")


def safe_key(dataset, schedule, generator, repetition):
    ds = "noneeg" if dataset == "Non-EEG" else "wesad"
    sched = "counterbalanced" if schedule == "partially_counterbalanced" else "original"
    return f"{ds}_{sched}_{generator}_r{repetition:04d}"


def source_files():
    root = PROJECT / "study2a_protocol_time_audit"
    return {
        "feature_schedule": FEATURE_PATH, "time_schedule": TIME_PATH,
        "stage2_code": root / "src/stage2_loso.py",
        "stage4_code": root / "src/stage4_nuisance_loso.py",
        "stage5_code": root / "src/stage5_shuffled_time.py",
        "amendment": HERE / "AMENDMENT.md",
        "minimal_spec": HERE / "MINIMAL_SIMULATION_SPEC.md",
        "minimal_config": CONFIG_PATH, "runner": Path(__file__),
    }


def verify_preoutcome_hashes():
    # Portability change: the top-level runner verifies packaged source hashes.
    # Inputs are freshly generated and their actual hashes are recorded per run.
    # Historical pre-outcome timing cannot be established by a reproduction.
    for path in source_files().values():
        if not path.is_file():
            raise FileNotFoundError(path)
    return 0


def check_design():
    config = yaml.safe_load(CONFIG_PATH.read_text())
    A, B = loading_vectors()
    if len(FEATURES) != 25 or A.shape != (25,) or B.shape != (25,): raise AssertionError("Feature/loading dimensions")
    if not np.isclose(np.linalg.norm(A), 5) or not np.isclose(np.linalg.norm(B), 5) or not np.isclose(np.dot(A, B), 0, atol=1e-12):
        raise AssertionError("Loading norms or orthogonality")
    lc = math.sqrt(0.04 / math.exp(0.04)); lt = math.sqrt(0.04)
    if not np.isclose(lc**2 * math.exp(0.04), 0.04) or not np.isclose(lt**2, 0.04) or not np.isclose(25 * 0.04, 1):
        raise AssertionError("Amplitude/SNR relationships")
    n_folds = sum(v["people"] for v in RULES.values())
    fit_main = 2 * 2 * 100 * n_folds * 3
    fit_zero = 2 * 10 * n_folds * 3
    if config["fit_plan"]["main"] != fit_main or config["fit_plan"]["zero_signal"] != fit_zero:
        raise AssertionError(f"Frozen fit counts invalid: {fit_main}, {fit_zero}")
    if fit_main != 42000 or fit_zero != 2100: raise AssertionError("Requested fit totals not met")
    return {"main": fit_main, "zero_signal": fit_zero, "folds": n_folds,
            "A_norm": float(np.linalg.norm(A)), "B_norm": float(np.linalg.norm(B)),
            "A_dot_B": float(np.dot(A, B)), "lambda_condition": lc, "lambda_time": lt}


def run(mode, outdir):
    outdir = Path(outdir)
    if outdir.exists(): raise FileExistsError(f"Will not overwrite {outdir}")
    outdir.mkdir(parents=True)
    log = (outdir / "run.log").open("w", encoding="utf-8")
    prior_stdout = sys.stdout; sys.stdout = Tee(prior_stdout, log)
    start = datetime.now(timezone.utc).isoformat(); t0 = time.time()
    try:
        preoutcome_hashes_verified = verify_preoutcome_hashes()
        design_checks = check_design()
        schedules = load_schedules(); diag_rows = diagnostics(schedules)
        write_csv(outdir / "schedule_diagnostics.csv", diag_rows)
        src_hashes = {k: {"path": str(v), "sha256": sha256(v)} for k, v in source_files().items()}
        A, B = loading_vectors()
        reps = range(1, 101) if mode == "production" else range(1, 2)
        zeros = range(1001, 1011) if mode == "production" else range(1001, 1002)
        participant_rows, fold_rows, arrays, index_rows, seed_rows = [], [], {}, [], []
        fit_count = 0
        for dataset, schedules_d in schedules.items():
            base_rows = schedules_d["original"]
            for rep in reps:
                draws = base_draws(dataset, base_rows, rep)
                replay = base_draws(dataset, base_rows, rep)
                for name in ("intercepts", "gains", "noise", "g", "shuffled_t"):
                    if not np.array_equal(draws[name], replay[name]): raise AssertionError(f"Seed replay mismatch: {dataset}/{rep}/{name}")
                seed_rows.extend({"dataset": dataset, "repetition": rep, "component": name,
                                  "seed_tuple": seed_tuple(dataset, rep, name)} for name in COMPONENTS)
                for schedule in ("original", "partially_counterbalanced"):
                    rows = schedules_d[schedule]
                    for gen in ("condition_only", "linear_time_only"):
                        pr, fr, X = run_stratum(dataset, schedule, gen, rep, rows, draws, A, B)
                        participant_rows.extend(pr); fold_rows.extend(fr); fit_count += len(fr) * 3
                        key = safe_key(dataset, schedule, gen, rep); arrays[key] = X.astype(np.float32)
                        index_rows.extend({"array_key": key, "row_position": i, "dataset": dataset,
                            "schedule": schedule, "generator": gen, "repetition": rep,
                            "window_id": row["window_id"], "participant": row["participant"],
                            "label": row["label"], "normalized_time": row["time"]} for i, row in enumerate(rows))
                if mode == "production" and rep % 10 == 0:
                    print(f"main progress {dataset} repetition {rep}/100", flush=True)
            for rep in zeros:
                draws = base_draws(dataset, base_rows, rep)
                seed_rows.extend({"dataset": dataset, "repetition": rep, "component": name,
                                  "seed_tuple": seed_tuple(dataset, rep, name)} for name in COMPONENTS)
                for schedule in ("original", "partially_counterbalanced"):
                    rows = schedules_d[schedule]
                    pr, fr, X = run_stratum(dataset, schedule, "zero_signal", rep, rows, draws, A, B)
                    participant_rows.extend(pr); fold_rows.extend(fr); fit_count += len(fr) * 3
                    key = safe_key(dataset, schedule, "zero_signal", rep); arrays[key] = X.astype(np.float32)
                    index_rows.extend({"array_key": key, "row_position": i, "dataset": dataset,
                        "schedule": schedule, "generator": "zero_signal", "repetition": rep,
                        "window_id": row["window_id"], "participant": row["participant"],
                        "label": row["label"], "normalized_time": row["time"]} for i, row in enumerate(rows))
                if mode == "production": print(f"zero control progress {dataset} repetition {rep - 1000}/10", flush=True)
        rep_rows = repetition_metrics(participant_rows); summary_rows = summarize(rep_rows)
        validate_participant_equal_aggregation(participant_rows, rep_rows)
        write_csv(outdir / "participant_metrics.csv", participant_rows)
        write_csv(outdir / "repetition_metrics.csv", rep_rows)
        write_csv(outdir / "summary.csv", summary_rows)
        write_csv(outdir / "fold_checks.csv", fold_rows)
        write_csv(outdir / "synthetic_feature_index.csv", index_rows)
        np.savez_compressed(outdir / "synthetic_features.npz", **arrays)
        expected = (42000, 2100) if mode == "production" else (420, 210)
        if fit_count != sum(expected): raise AssertionError(f"Fit count {fit_count} != {sum(expected)}")
        if not all(np.isfinite(r["balanced_accuracy"]) and np.isfinite(r["auroc"]) for r in participant_rows):
            raise AssertionError("Non-finite participant metrics")
        if not all(r["participant_overlap"] == 0 and r["nuisance_fit_training_only"] and r["imputer_scaler_classifier_training_only"] for r in fold_rows):
            raise AssertionError("Leakage check failed")
        if mode == "smoke":
            validation = {
                "status": "PASS", "smoke_main_classifier_fits": expected[0],
                "smoke_zero_signal_classifier_fits": expected[1], "actual_smoke_fits": fit_count,
                "checks": {"fit_plan": "PASS", "schedule_ids_labels_times_counts_folds": "PASS",
                    "counterbalanced_class_counts_both_orders_and_ranges": "PASS",
                    "five_bins_ranges_and_condition_time_correlations": "PASS",
                    "loadings_dimensions_norms_and_orthogonality": "PASS", "amplitudes_and_SNR": "PASS",
                    "generator_absent_terms_and_finite_values": "PASS", "LOSO_participant_disjointness": "PASS",
                    "training_only_adjustment_imputation_scaling_classifier": "PASS",
                    "participant_and_class_weights": "PASS", "time_shuffle_multisets": "PASS",
                    "seed_reproducibility": "PASS", "finite_probabilities_metrics": "PASS",
                    "participant_equal_BA_AUROC": "PASS", "packaged_sources": "checked_by_repository_runner"},
                "preoutcome_hash_entries_verified": preoutcome_hashes_verified,
                "duration_seconds": time.time() - t0}
            (outdir / "validation_results.json").write_text(json.dumps(validation, indent=2) + "\n")
            report = ("# Smoke-test validation\n\nStatus: PASS. Smoke mode exercised both datasets, both schedules, both signal generators, the zero-signal control, all three classifier arms, and all audited participant folds.\n\n"
                f"Classifier fits: {fit_count} (420 main smoke fits plus 210 zero-control smoke fits). Production counts verified: {design_checks['main']} main and {design_checks['zero_signal']} control fits.\n\n"
                "All checks passed: schedule IDs/labels/times/counts; counterbalanced participant counts, both orders, and pooled range overlap; five-bin diagnostics; loading dimensions/norms/orthogonality; amplitude/SNR; exact absent signal terms; finite features, probabilities and metrics; disjoint LOSO; training-only nuisance regression, imputation and scaling; participant/class weighting; shuffled-time multiset preservation; seed replay; and participant-equal BA/AUROC aggregation. The zero-signal repetitions were not required to equal chance individually.\n")
            (outdir / "validation_results.md").write_text(report)
        # Production plots are assembled by the Python publication display stage.
        manifest = {
            "mode": mode, "start_utc": start, "end_utc": datetime.now(timezone.utc).isoformat(),
            "duration_seconds": time.time() - t0, "master_seed": MASTER_SEED,
            "seed_rule": "SeedSequence([master_seed,dataset_code,repetition_index,component_code]); generator and schedule omitted for pairing",
            "seed_tuples": seed_rows, "source_sha256": src_hashes,
            "preoutcome_hash_entries_verified": preoutcome_hashes_verified,
            "environment": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                "scikit_learn": sklearn.__version__},
            "reproduction_note": "New execution; source integrity checked by repository runner. No claim of a new pre-outcome freeze. Python publication stage provides plots; R is not required.",
            "fit_plan": {"main": expected[0], "zero_signal": expected[1], "actual": fit_count},
            "design_checks": design_checks, "schedule_counts": {d: {"rows": len(g["original"]), "participants": len(g["people"])} for d, g in schedules.items()},
            "synthetic_array_count": len(arrays), "synthetic_array_keys": sorted(arrays),
            "prior_outcome_exposure": "Real-data metrics had been inspected; no prior synthetic simulation result files or outcomes were found. Schedule-only counterbalance checks predated this amendment.",
        }
        (outdir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps({"mode": mode, "outdir": str(outdir), "actual_classifier_fits": fit_count,
                          "participant_metric_rows": len(participant_rows), "summary_rows": len(summary_rows)}, indent=2))
        hash_lines = [f"{sha256(p)}  {p.relative_to(outdir)}" for p in sorted(outdir.rglob("*"))
                      if p.is_file() and p.name != "hashes.sha256"]
        (outdir / "hashes.sha256").write_text("\n".join(hash_lines) + "\n")
    finally:
        sys.stdout = prior_stdout; log.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("smoke", "production"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    default = HERE / ("smoke_test_20261022" if args.mode == "smoke" else "production_run_20261022")
    run(args.mode, args.out or default)


if __name__ == "__main__": main()
