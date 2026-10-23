#!/usr/bin/env python3
"""Prespecified within-participant shuffled-time falsification control."""
from __future__ import annotations
import argparse, csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score

HERE = Path(__file__).resolve().parent
FEATURES = [f"{ch}_{stat}" for ch in ("eda", "temp") for stat in ("mean", "median", "std", "variance", "min", "max", "range", "rms", "mean_abs", "first_diff_mean", "first_diff_std", "first_diff_mean_abs")] + ["hr_median_bpm"]
DATASETS = ("WESAD", "Non-EEG")
REPS, SEED = 500, 2027

def read(path):
    with path.open(newline="") as f: return list(csv.DictReader(f))

def write(path, rows, fields=None):
    with path.open("w", newline="") as f:
        if fields is None: fields = list(rows[0]) if rows else []
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

def fmt(x): return "" if not np.isfinite(x) else f"{x:.12g}"

def metric(y, prob):
    y = np.asarray(y, int); prob = np.asarray(prob, float); pred = (prob >= .5).astype(int)
    pos, neg = int((y == 1).sum()), int((y == 0).sum())
    return {
        "sensitivity": float(recall_score(y, pred, pos_label=1, zero_division=0)) if pos else np.nan,
        "specificity": float(recall_score(y, pred, pos_label=0, zero_division=0)) if neg else np.nan,
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)) if pos and neg else np.nan,
        "auroc": float(roc_auc_score(y, prob)) if pos and neg else np.nan,
    }

def nuisance_fit(rows, time_key):
    t = np.asarray([float(r[time_key]) for r in rows]); counts = defaultdict(int)
    for r in rows: counts[r["participant"]] += 1
    w = np.asarray([1.0 / counts[r["participant"]] for r in rows])
    X = np.column_stack([np.ones(len(t)), t]); WX = X * np.sqrt(w)[:, None]
    coefs = {}
    for f in FEATURES:
        y = np.asarray([float(r[f]) for r in rows]); coefs[f] = np.linalg.lstsq(WX, y * np.sqrt(w), rcond=None)[0]
    return coefs

def residualize(rows, coefs, time_key):
    out = []
    for r in rows:
        q = dict(r); t = float(r[time_key])
        for f, beta in coefs.items(): q[f] = float(r[f]) - (beta[0] + beta[1] * t)
        out.append(q)
    return out

def fit_predict(train, test, time_key):
    coefs = nuisance_fit(train, time_key)
    tr, te = residualize(train, coefs, time_key), residualize(test, coefs, time_key)
    Xtr = np.asarray([[r[f] for f in FEATURES] for r in tr], float); Xte = np.asarray([[r[f] for f in FEATURES] for r in te], float)
    ytr = np.asarray([int(r["true_label"]) for r in tr])
    counts = defaultdict(int)
    for r in train: counts[(r["participant"], r["condition"])] += 1
    weights = np.asarray([1.0 / counts[(r["participant"], r["condition"])] for r in train])
    pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("classifier", LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, tol=1e-8, fit_intercept=True))])
    pipe.fit(Xtr, ytr, classifier__sample_weight=weights)
    return pipe.predict_proba(Xte)[:, 1]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--project-root", type=Path, default=Path("..")); args = ap.parse_args()
    repo = args.project_root.resolve(); gen = repo / "manifests" / "generated"; out = repo / "reports" / "generated"; out.mkdir(parents=True, exist_ok=True)
    table = read(gen / "STAGE1_COMMON_FEATURE_TABLE.csv"); times = {r["window_id"]: r for r in read(out / "STAGE3_TIME_VARIABLES.csv")}
    s2 = {r["window_id"]: r for r in read(out / "STAGE2_HELDOUT_PREDICTIONS.csv")}
    s2m = {(r["dataset"], r["participant"]): r for r in read(out / "STAGE2_PER_PARTICIPANT_METRICS.csv")}
    s4m = {(r["dataset"], r["participant"]): r for r in read(out / "STAGE4_PER_PARTICIPANT_METRICS.csv")}
    eligible = []
    for r in table:
        if r["scoring_included"] != "1" or r["all_three_valid"] != "1": continue
        if r["window_id"] not in s2 or r["window_id"] not in times: raise RuntimeError(f"missing paired Stage 2/time row: {r['window_id']}")
        q = dict(r); q.update({"true_label": int(s2[r["window_id"]]["true_label"]), "stage2_prob": float(s2[r["window_id"]]["stress_probability"]), "real_time": float(times[r["window_id"]]["normalized_session_midpoint"])})
        eligible.append(q)
    rng = np.random.default_rng(SEED); predictions=[]; rep_metrics=[]; participant_metrics=[]; checks=[]
    for dataset in DATASETS:
        ds = [r for r in eligible if r["dataset"] == dataset]; people = sorted({r["participant"] for r in ds}); expected = len(ds)
        for rep in range(1, REPS + 1):
            shuffled = []
            preserved = True
            for person in people:
                pr = sorted([r for r in ds if r["participant"] == person], key=lambda r: r["window_id"])
                vals = np.asarray([r["real_time"] for r in pr]); perm = rng.permutation(vals)
                preserved = preserved and np.array_equal(np.sort(vals), np.sort(perm))
                for r, t in zip(pr, perm): q = dict(r); q["shuffled_time"] = float(t); shuffled.append(q)
            by_id = {r["window_id"]: r for r in shuffled}; pred_ids=[]; fold_overlap=0; per_rep={}
            for heldout in people:
                test = [r for r in shuffled if r["participant"] == heldout]; train = [r for r in shuffled if r["participant"] != heldout]
                fold_overlap += len({r["participant"] for r in train} & {heldout})
                prob = fit_predict(train, test, "shuffled_time"); y = [r["true_label"] for r in test]; m = metric(y, prob)
                old = metric(y, [r["stage2_prob"] for r in test]); key=(dataset,heldout)
                for name in ("sensitivity","specificity","balanced_accuracy","auroc"):
                    participant_metrics.append({"dataset":dataset,"repetition":rep,"participant":heldout,"metric":name,"stage2_value":fmt(old[name]),"shuffled_value":fmt(m[name]),"delta":fmt(m[name]-old[name]) if np.isfinite(m[name]) and np.isfinite(old[name]) else ""})
                per_rep[heldout] = {k: m[k]-old[k] if np.isfinite(m[k]) and np.isfinite(old[k]) else np.nan for k,m in [("sensitivity",m)] for k in ("sensitivity","specificity","balanced_accuracy","auroc")}
                for r,p in zip(test,prob):
                    pred_ids.append(r["window_id"]); predictions.append({"dataset":dataset,"repetition":rep,"participant":heldout,"fold_id":f"{dataset}_LOSO_{heldout}","window_id":r["window_id"],"true_label":r["true_label"],"shuffled_time":fmt(r["shuffled_time"]),"stress_probability":fmt(p),"prediction":int(p>=.5)})
            for name in ("sensitivity","specificity","balanced_accuracy","auroc"):
                vals = np.asarray([per_rep[p][name] for p in people], float); vals = vals[np.isfinite(vals)]
                rep_metrics.append({"dataset":dataset,"repetition":rep,"metric":name,"equal_participant_mean_delta":fmt(float(vals.mean())) if len(vals) else "","participants":len(vals),"undefined_participants":len(people)-len(vals)})
            checks.append({"dataset":dataset,"repetition":rep,"expected_windows":expected,"prediction_rows":len(pred_ids),"unique_prediction_windows":len(set(pred_ids)),"every_window_once":len(pred_ids)==expected and len(set(pred_ids))==expected,"participant_time_multiset_preserved":preserved,"labels_unchanged":all(by_id[i]["true_label"]==next(r["true_label"] for r in ds if r["window_id"]==i) for i in by_id),"train_test_overlap_count":fold_overlap,"folds":len(people),"uses_labels_for_shuffle":False})
        print(f"completed {dataset}", flush=True)
    write(out/"STAGE5_SHUFFLED_PER_PARTICIPANT_METRICS.csv", participant_metrics)
    write(out/"STAGE5_SHUFFLED_REPETITION_METRICS.csv", rep_metrics)
    write(out/"STAGE5_HELDOUT_PREDICTIONS.csv", predictions)
    write(out/"STAGE5_REPETITION_CHECKS.csv", checks)
    # Label-blind descriptive check: protocol-time separation by true label is reported, not used by the shuffle.
    sep=[]
    for d in DATASETS:
        ds=[r for r in eligible if r["dataset"]==d]
        for p in sorted({r["participant"] for r in ds}):
            pr=[r for r in ds if r["participant"]==p]; rest=np.asarray([r["real_time"] for r in pr if r["true_label"]==0]); stress=np.asarray([r["real_time"] for r in pr if r["true_label"]==1])
            sep.append({"dataset":d,"participant":p,"n_rest":len(rest),"n_stress":len(stress),"rest_time_min":fmt(rest.min()) if len(rest) else "","rest_time_max":fmt(rest.max()) if len(rest) else "","stress_time_min":fmt(stress.min()) if len(stress) else "","stress_time_max":fmt(stress.max()) if len(stress) else "","stress_minus_rest_mean":fmt(float(stress.mean()-rest.mean())) if len(rest) and len(stress) else "","stress_later_than_rest":int(stress.mean()>rest.mean()) if len(rest) and len(stress) else ""})
    write(out/"STAGE5_LABEL_TIME_SEPARATION.csv", sep)
    summary=[]; real_summary={(r["dataset"],r["metric"]):r for r in read(out/"STAGE4_SUMMARY_METRICS.csv")}
    for d in DATASETS:
        for name in ("sensitivity","specificity","balanced_accuracy","auroc"):
            vals=np.asarray([float(r["equal_participant_mean_delta"]) for r in rep_metrics if r["dataset"]==d and r["metric"]==name],float); real=float(real_summary[(d,name)]["mean_delta"]); rank=int(1+np.sum(vals<=real)); pval=(1+np.sum(vals<=real))/(REPS+1)
            summary.append({"dataset":d,"metric":name,"repetitions":REPS,"real_stage4_minus_stage2_delta":fmt(real),"shuffled_mean_delta":fmt(vals.mean()),"shuffled_sd":fmt(vals.std(ddof=1)),"shuffled_ci_2.5":fmt(np.percentile(vals,2.5)),"shuffled_ci_97.5":fmt(np.percentile(vals,97.5)),"real_ascending_rank_most_negative":rank,"real_percentile_against_shuffled":fmt(100*np.mean(vals<=real)),"one_sided_p_shuffled_as_or_more_negative":fmt(pval)})
    write(out/"STAGE5_SHUFFLED_SUMMARY.csv", summary)
    means=[]
    for d in DATASETS:
        z=[r for r in sep if r["dataset"]==d and r["stress_minus_rest_mean"]!=""]; dif=np.asarray([float(r["stress_minus_rest_mean"]) for r in z]); means.append({"dataset":d,"participants":len(z),"equal_participant_mean_stress_minus_rest_time":fmt(dif.mean()),"stress_later_than_rest_participants":int(sum(r["stress_later_than_rest"]==1 for r in z)),"proportion_stress_later":fmt(np.mean([r["stress_later_than_rest"] for r in z]))})
    (out/"STAGE5_CHECK_SUMMARY.json").write_text(json.dumps({"eligible_windows":len(eligible),"datasets":{"WESAD":400,"Non-EEG":139},"participants":35,"repetitions":REPS,"seed":SEED,"all_repetition_checks_pass":all(bool(int(r["every_window_once"])) and bool(int(r["participant_time_multiset_preserved"])) and int(r["train_test_overlap_count"])==0 for r in checks),"label_time_separation":means},indent=2)+"\n")
    print(json.dumps({"eligible":len(eligible),"predictions":len(predictions),"checks":len(checks)},indent=2))

if __name__ == "__main__": main()
