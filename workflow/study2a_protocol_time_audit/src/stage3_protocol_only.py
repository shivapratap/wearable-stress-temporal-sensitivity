#!/usr/bin/env python3
"""Protocol-time-only label diagnostic for the frozen primary windows."""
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
RULES = {"WESAD": {"rest": "baseline", "stress": "stress"}, "Non-EEG": {"rest": "relaxation", "stress": "cognitive_stress"}}
METRICS = ("sensitivity", "specificity", "balanced_accuracy", "auroc")
BOOTSTRAP_REPS, BOOTSTRAP_SEED = 10000, 2027

def read(path):
    with path.open(newline="") as f: return list(csv.DictReader(f))

def write(path, rows, fields=None):
    with path.open("w", newline="") as f:
        if fields is None: fields = list(rows[0]) if rows else []
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

def fmt(x): return "" if not np.isfinite(x) else f"{x:.12g}"

def metrics(y, prob):
    y = np.asarray(y, int); prob = np.asarray(prob, float); pred = (prob >= 0.5).astype(int)
    pos, neg = int((y == 1).sum()), int((y == 0).sum())
    return {"n_windows": len(y), "n_rest": neg, "n_stress": pos,
            "sensitivity": recall_score(y, pred, pos_label=1, zero_division=0) if pos else np.nan,
            "specificity": recall_score(y, pred, pos_label=0, zero_division=0) if neg else np.nan,
            "balanced_accuracy": balanced_accuracy_score(y, pred) if pos and neg else np.nan,
            "auroc": roc_auc_score(y, prob) if pos and neg else np.nan}

def bootstrap(values, rng):
    values = np.asarray(values, float)
    if len(values) == 0: return np.nan, np.nan
    draws = rng.integers(0, len(values), size=(BOOTSTRAP_REPS, len(values)))
    means = values[draws].mean(axis=1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--project-root", type=Path, default=Path("..")); args = ap.parse_args()
    repo = args.project_root.resolve(); gen = repo / "manifests" / "generated"; out = repo / "reports" / "generated"; out.mkdir(parents=True, exist_ok=True)
    table = read(gen / "STAGE1_COMMON_FEATURE_TABLE.csv"); times = {r["window_id"]: r for r in read(out / "STAGE3_TIME_VARIABLES.csv")}; stage2 = {r["window_id"]: r for r in read(out / "STAGE2_HELDOUT_PREDICTIONS.csv")}; stage2m = {(r["dataset"], r["participant"]): r for r in read(out / "STAGE2_PER_PARTICIPANT_METRICS.csv")}
    eligible=[]
    for r in table:
        if r["scoring_included"] != "1" or r["all_three_valid"] != "1": continue
        if r["window_id"] not in times or r["window_id"] not in stage2: raise RuntimeError(f"missing time or Stage 2 row: {r['window_id']}")
        t = times[r["window_id"]]
        q = {"window_id":r["window_id"],"dataset":r["dataset"],"participant":r["participant"],"condition":r["condition"],"scoring_role":r["scoring_role"],"true_label":int(stage2[r["window_id"]]["true_label"]),"t_norm":float(t["normalized_session_midpoint"]),"stage2_probability":float(stage2[r["window_id"]]["stress_probability"]),"session_duration_sec":float(t["session_duration_sec"]),"midpoint_session_elapsed_sec":float(t["midpoint_session_elapsed_sec"])}
        eligible.append(q)
    if len(eligible) != 539: raise RuntimeError(f"expected 539 eligible windows, got {len(eligible)}")
    predictions=[]; per=[]; checks=[]; seen=[]; rng=np.random.default_rng(BOOTSTRAP_SEED)
    for dataset in ("WESAD", "Non-EEG"):
        rows=[r for r in eligible if r["dataset"]==dataset]; people=sorted({r["participant"] for r in rows})
        if len(rows) != (400 if dataset=="WESAD" else 139): raise RuntimeError(f"unexpected {dataset} row count")
        for heldout in people:
            test=[r for r in rows if r["participant"]==heldout]; train=[r for r in rows if r["participant"]!=heldout]
            overlap=sorted({r["participant"] for r in train}&{heldout});
            if overlap: raise RuntimeError(f"participant leakage in {dataset} {heldout}")
            Xtr=np.asarray([[r["t_norm"]] for r in train],float); Xte=np.asarray([[r["t_norm"]] for r in test],float); ytr=np.asarray([r["true_label"] for r in train],int); yte=np.asarray([r["true_label"] for r in test],int)
            counts={}
            for r in train: counts[(r["participant"],r["condition"])] = counts.get((r["participant"],r["condition"]),0)+1
            weights=np.asarray([1.0/counts[(r["participant"],r["condition"])] for r in train],float)
            pipe=Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler()),("classifier",LogisticRegression(C=1.0,solver="lbfgs",max_iter=2000,tol=1e-8,fit_intercept=True))])
            pipe.fit(Xtr,ytr,classifier__sample_weight=weights); prob=pipe.predict_proba(Xte)[:,1]; pred=(prob>=.5).astype(int); fold=f"{dataset}_LOSO_{heldout}"; seen.extend(r["window_id"] for r in test)
            for r,p,pr in zip(test,prob,pred): predictions.append({"dataset":dataset,"participant":heldout,"fold_id":fold,"window_id":r["window_id"],"condition":r["condition"],"true_label":r["true_label"],"normalized_session_midpoint":fmt(r["t_norm"]),"stress_probability":fmt(p),"prediction":int(pr),"threshold":"0.5"})
            m=metrics(yte,prob); old=metrics(yte,[r["stage2_probability"] for r in test]); row={"dataset":dataset,"participant":heldout,"fold_id":fold,**{k:(fmt(v) if isinstance(v,float) else v) for k,v in m.items()}}
            for k in METRICS: row[f"stage2_{k}"]=fmt(old[k]); row[f"delta_vs_stage2_{k}"]=fmt(m[k]-old[k]) if np.isfinite(m[k]) and np.isfinite(old[k]) else ""
            row["undefined_metrics"]=";".join(k for k in METRICS if not np.isfinite(m[k]) or not np.isfinite(old[k])); per.append(row)
            checks.append({"dataset":dataset,"fold_id":fold,"heldout_participant":heldout,"training_participants":len(people)-1,"train_windows":len(train),"test_windows":len(test),"train_test_participant_overlap":overlap,"predictor":"normalized_session_midpoint","predictor_uses_test_labels":False,"preprocessing_fit_scope":"training fold only","sample_weight_rule":"each training participant-class combination totals weight 1","reserved_windows_used":0,"stage2_settings_preserved":True})
    if len(predictions)!=539 or len(set(seen))!=539: raise RuntimeError(f"predictions do not cover all 539 windows exactly once: rows={len(predictions)} unique={len(set(seen))}")
    summaries=[]
    for dataset in ("WESAD","Non-EEG"):
        prs=[r for r in per if r["dataset"]==dataset]
        for metric in METRICS:
            vals=np.asarray([float(r[metric]) for r in prs if r[metric]!=""],float); old=np.asarray([float(r[f"stage2_{metric}"]) for r in prs if r[f"stage2_{metric}"]!=""],float)
            lo,hi=bootstrap(vals,rng); summaries.append({"dataset":dataset,"metric":metric,"participants":len(prs),"undefined_participant_metrics":len(prs)-len(vals),"time_only_equal_participant_mean":fmt(vals.mean()),"stage2_equal_participant_mean":fmt(old.mean()),"descriptive_difference_time_only_minus_stage2":fmt(vals.mean()-old.mean()),"bootstrap_replicates":BOOTSTRAP_REPS,"bootstrap_seed":BOOTSTRAP_SEED,"time_only_ci_2.5":fmt(lo),"time_only_ci_97.5":fmt(hi)})
    write(out/"STAGE3_PROTOCOL_ONLY_PREDICTIONS.csv",predictions); write(out/"STAGE3_PROTOCOL_ONLY_PER_PARTICIPANT_METRICS.csv",per); write(out/"STAGE3_PROTOCOL_ONLY_SUMMARY.csv",summaries); write(out/"STAGE3_PROTOCOL_ONLY_FOLD_CHECKS.csv",checks)
    (out/"STAGE3_PROTOCOL_ONLY_CHECKS.json").write_text(json.dumps({"eligible_windows":len(eligible),"predictions":len(predictions),"unique_prediction_windows":len(set(seen)),"datasets":{"WESAD":400,"Non-EEG":139},"folds":len(checks),"all_windows_exactly_once":len(predictions)==539 and len(set(seen))==539,"all_train_test_overlaps_empty":all(not r["train_test_participant_overlap"] for r in checks),"reserved_windows_used":0,"time_available_without_test_labels":True,"specification":"docs/STAGE3_PROTOCOL_ONLY_SPEC.md","classifier_settings":"Stage 2 fixed settings"},indent=2)+"\n")
    print(json.dumps({"eligible_windows":len(eligible),"predictions":len(predictions),"folds":len(checks)},indent=2))

if __name__=="__main__": main()
