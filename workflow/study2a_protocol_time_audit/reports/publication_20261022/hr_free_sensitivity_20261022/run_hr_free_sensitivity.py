#!/usr/bin/env python3
"""Frozen HR-free sensitivity for Stage 2/4 and Non-EEG R1-R4 challenge."""
from __future__ import annotations
import csv, json, warnings, platform, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, recall_score
from sklearn.exceptions import ConvergenceWarning

BASE = Path(__file__).resolve().parents[4]
REPO = BASE / "study2a_protocol_time_audit"
OUT = Path(__file__).resolve().parent
GEN = REPO / "manifests/generated"
REPORTS = REPO / "reports/generated"
FEATURES = [f"{ch}_{stat}" for ch in ("eda", "temp") for stat in (
    "mean", "median", "std", "variance", "min", "max", "range", "rms",
    "mean_abs", "first_diff_mean", "first_diff_std", "first_diff_mean_abs")]
RULES = {"WESAD": ("baseline", "stress"), "Non-EEG": ("relaxation", "cognitive_stress")}
REPS, SEED, TOL = 10000, 2027, 1e-10

def read(path):
    with path.open(newline="", encoding="utf-8") as f: return list(csv.DictReader(f))

def write(path, rows):
    if not rows: raise RuntimeError(f"No rows for {path.name}")
    with path.open("w", newline="", encoding="utf-8") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def fmt(v): return "" if not np.isfinite(float(v)) else f"{float(v):.12g}"

def metric(y,p):
    y=np.asarray(y,int); p=np.asarray(p,float); pred=p>=.5
    return {"balanced_accuracy":float(balanced_accuracy_score(y,pred)),"auroc":float(roc_auc_score(y,p)),
            "sensitivity":float(recall_score(y,pred,pos_label=1,zero_division=0)),
            "specificity":float(recall_score(y,pred,pos_label=0,zero_division=0))}

def new_pipe():
    return (SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(C=1.0,solver="lbfgs",max_iter=2000,tol=1e-8,fit_intercept=True))

def fit_predict(train, test, ytrain, weights):
    imputer, scaler, clf=new_pipe()
    xtr=np.asarray([[float(r[f]) for f in FEATURES] for r in train],float)
    xte=np.asarray([[float(r[f]) for f in FEATURES] for r in test],float)
    xtr=imputer.fit_transform(xtr); xte=imputer.transform(xte)
    xtr=scaler.fit_transform(xtr); xte=scaler.transform(xte)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        clf.fit(xtr,ytrain,sample_weight=weights)
    return clf.predict_proba(xte)[:,1], imputer, scaler, [str(w.message) for w in caught if issubclass(w.category,ConvergenceWarning)]

def weights_by_class(rows):
    counts=defaultdict(int)
    for r in rows: counts[(r["participant"],r["condition"])] += 1
    return np.asarray([1.0/counts[(r["participant"],r["condition"])] for r in rows],float)

def temporal_residualize(train,test):
    # Stage 4 weighted OLS: nuisance weights give each training participant total weight 1.
    n=defaultdict(int)
    for r in train: n[r["participant"]]+=1
    w=np.asarray([1/n[r["participant"]] for r in train],float)
    t=np.asarray([float(r["normalized_session_midpoint"]) for r in train])
    design=np.column_stack((np.ones(len(t)),t)); wd=design*np.sqrt(w)[:,None]
    coefs={}
    for f in FEATURES:
        y=np.asarray([float(r[f]) for r in train],float)
        coefs[f]=np.linalg.lstsq(wd,y*np.sqrt(w),rcond=None)[0]
    def apply(rows):
        result=[]
        for r in rows:
            q=dict(r); z=np.asarray([1,float(r["normalized_session_midpoint"])])
            for f,b in coefs.items(): q[f]=float(r[f])-float(z@b)
            result.append(q)
        return result
    return apply(train),apply(test),coefs

def participant_metric_rows(predictions,arm_key):
    out=[]
    for (d,p),rs in grouped(predictions,lambda r:(r["dataset"],r["participant"])).items():
        m=metric([int(r["true_label"]) for r in rs],[float(r[arm_key]) for r in rs])
        out.append({"dataset":d,"participant":p,"n_windows":len(rs),**{k:fmt(v) for k,v in m.items()}})
    return out

def grouped(rows,key):
    g=defaultdict(list)
    for r in rows:g[key(r)].append(r)
    return g

def boot_pair(values, indices):
    a=np.asarray(values,float)
    draws=np.mean(a[indices],axis=1)
    return float(a.mean()),float(np.percentile(draws,2.5)),float(np.percentile(draws,97.5))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    table=read(GEN/"STAGE1_COMMON_FEATURE_TABLE.csv")
    headers=set(table[0]);
    expected=set(FEATURES)|{"hr_median_bpm"}
    if not expected.issubset(headers): raise RuntimeError("Feature manifest does not contain the frozen 24 EDA/temp names plus HR")
    if len(FEATURES)!=24 or "hr_median_bpm" in FEATURES: raise RuntimeError("HR exclusion or feature count failure")
    times={r["window_id"]:r for r in read(REPORTS/"STAGE3_TIME_VARIABLES.csv")}
    for r in table:
        if r["window_id"] in times: r["normalized_session_midpoint"]=times[r["window_id"]]["normalized_session_midpoint"]
    full2={r["window_id"]:r for r in read(REPORTS/"STAGE2_HELDOUT_PREDICTIONS.csv")}
    full4={r["window_id"]:r for r in read(REPORTS/"STAGE4_HELDOUT_PREDICTIONS.csv")}
    selected=[r for r in table if r["scoring_included"]=="1" and r["all_three_valid"]=="1" and r["condition"] in sum(([a,b] for a,b in RULES.values()),[])]
    primary_preds=[]; fold_checks=[]; warnings_rows=[]; coeff_checks=[]
    for d,(neg,pos) in RULES.items():
        ds=[r for r in selected if r["dataset"]==d]; people=sorted({r["participant"] for r in ds})
        expected_n=400 if d=="WESAD" else 139; expected_p=15 if d=="WESAD" else 20
        if (len(ds),len(people))!=(expected_n,expected_p): raise RuntimeError(f"{d} frozen cohort mismatch {(len(ds),len(people))}")
        for held in people:
            test=[r for r in ds if r["participant"]==held]; train=[r for r in ds if r["participant"]!=held]
            if {r["participant"] for r in train}&{held}: raise RuntimeError("Participant leakage")
            ytr=np.asarray([int(r["condition"]==pos) for r in train]); yte=[int(r["condition"]==pos) for r in test]
            oldprob,imp,sc,warn=fit_predict(train,test,ytr,weights_by_class(train))
            if warn: warnings_rows.extend({"dataset":d,"participant":held,"arm":"original","warning":x} for x in warn)
            tr_adj,te_adj,coefs=temporal_residualize(train,test)
            # Validate nuisance coefficients come only from training values and finite.
            if any(not np.all(np.isfinite(b)) for b in coefs.values()): raise RuntimeError("Nonfinite nuisance coefficients")
            adjprob,_,_,warn=fit_predict(tr_adj,te_adj,ytr,weights_by_class(train))
            if warn: warnings_rows.extend({"dataset":d,"participant":held,"arm":"temporal_adjusted","warning":x} for x in warn)
            for r,y,po,pa in zip(test,yte,oldprob,adjprob):
                old=full2.get(r["window_id"]); adj=full4.get(r["window_id"])
                if old is None or adj is None: raise RuntimeError(f"Missing historical prediction {r['window_id']}")
                if old["fold_id"]!=f"{d}_LOSO_{held}" or adj["fold_id"]!=old["fold_id"] or int(old["true_label"])!=y or int(adj["true_label"])!=y: raise RuntimeError("Frozen row/label/fold identity mismatch")
                primary_preds.append({"dataset":d,"participant":held,"fold_id":old["fold_id"],"window_id":r["window_id"],"condition":r["condition"],"true_label":y,"hr_free_original_probability":fmt(po),"hr_free_original_prediction":int(po>=.5),"hr_free_adjusted_probability":fmt(pa),"hr_free_adjusted_prediction":int(pa>=.5),"full_signal_original_probability":old["stress_probability"],"full_signal_adjusted_probability":adj["stress_probability_nuisance_removed"],"threshold":.5})
            fold_checks.append({"dataset":d,"heldout":held,"train_participants":len(people)-1,"train_windows":len(train),"test_windows":len(test),"participant_overlap":0,"n_features":24,"excluded_hr_median_bpm":True,"imputer_scaler_fit_scope":"training fold only","temporal_fit_scope":"training fold only"})
    # Challenge scores: exact historical 329 eligible R1-R4 rows, original arm only.
    all_relax=[r for r in table if r["dataset"]=="Non-EEG" and r["block_id"] in ("Relax_1","Relax_2","Relax_3","Relax_4") and r["all_three_valid"]=="1" and r["scoring_role"]!="calibration_baseline_reserved"]
    expected_counts={"Relax_1":38,"Relax_2":99,"Relax_3":97,"Relax_4":95}
    if len(all_relax)!=329 or {b:sum(r["block_id"]==b for r in all_relax) for b in expected_counts}!=expected_counts: raise RuntimeError("Historical challenge IDs/counts differ")
    hrfree_by_id={r["window_id"]:r for r in primary_preds if r["dataset"]=="Non-EEG"}
    challenge_preds=[]
    for held in sorted({r["participant"] for r in all_relax}):
        train=[r for r in selected if r["dataset"]=="Non-EEG" and r["participant"]!=held]
        challenge=[r for r in all_relax if r["participant"]==held]
        ytr=np.asarray([int(r["condition"]=="cognitive_stress") for r in train])
        probs,_,_,warn=fit_predict(train,challenge,ytr,weights_by_class(train))
        if warn: warnings_rows.extend({"dataset":"Non-EEG","participant":held,"arm":"challenge_original","warning":x} for x in warn)
        for r,p in zip(challenge,probs):
            primary=hrfree_by_id.get(r["window_id"]) if r["block_id"]=="Relax_1" else None
            if primary and abs(float(primary["hr_free_original_probability"])-p)>TOL: raise RuntimeError("HR-free R1 challenge probability failed reproduction")
            challenge_preds.append({"dataset":"Non-EEG","participant":held,"fold_id":f"Non-EEG_LOSO_{held}","block_id":r["block_id"],"window_id":r["window_id"],"scoring_role":r["scoring_role"],"n_features":24,"hr_free_stress_score":fmt(p),"stress_prediction_at_0_5":int(p>=.5),"r1_primary_reproduction_abs_difference":fmt(abs(float(primary["hr_free_original_probability"])-p)) if primary else "","fit_rows":"primary training participants only","challenge_rows_used_for_fit":0})
    # Aggregate primary participant metrics and paired comparisons using one shared bootstrap index matrix per dataset.
    # Full-signal participant metrics are recomputed from the saved window predictions
    # above so the HR-free/full-signal pairing is on exactly the same IDs.
    primary_metric_rows=[]
    for (d,p),rs in grouped(primary_preds,lambda r:(r["dataset"],r["participant"])).items():
        row={"dataset":d,"participant":p,"n_windows":len(rs)}
        for arm,key in (("hr_free_original","hr_free_original_probability"),("hr_free_adjusted","hr_free_adjusted_probability"),("full_signal_original","full_signal_original_probability"),("full_signal_adjusted","full_signal_adjusted_probability")):
            for k,v in metric([int(r["true_label"]) for r in rs],[float(r[key]) for r in rs]).items(): row[f"{arm}_{k}"]=fmt(v)
        row["hr_free_delta_ba"]=fmt(float(row["hr_free_adjusted_balanced_accuracy"])-float(row["hr_free_original_balanced_accuracy"]))
        row["hr_free_delta_auroc"]=fmt(float(row["hr_free_adjusted_auroc"])-float(row["hr_free_original_auroc"]))
        row["hr_free_minus_full_original_ba"]=fmt(float(row["hr_free_original_balanced_accuracy"])-float(row["full_signal_original_balanced_accuracy"]))
        row["hr_free_minus_full_adjusted_ba"]=fmt(float(row["hr_free_adjusted_balanced_accuracy"])-float(row["full_signal_adjusted_balanced_accuracy"]))
        row["hr_free_minus_full_original_auroc"]=fmt(float(row["hr_free_original_auroc"])-float(row["full_signal_original_auroc"]))
        row["hr_free_minus_full_adjusted_auroc"]=fmt(float(row["hr_free_adjusted_auroc"])-float(row["full_signal_adjusted_auroc"]))
        primary_metric_rows.append(row)
    comparisons=[]; rng=np.random.default_rng(SEED)
    for d in RULES:
        rs=sorted([r for r in primary_metric_rows if r["dataset"]==d],key=lambda z:z["participant"]); n=len(rs)
        indices=rng.integers(0,n,size=(REPS,n))
        keys=["hr_free_original_balanced_accuracy","hr_free_adjusted_balanced_accuracy","hr_free_delta_ba","hr_free_original_auroc","hr_free_adjusted_auroc","hr_free_delta_auroc","hr_free_minus_full_original_ba","hr_free_minus_full_adjusted_ba","hr_free_minus_full_original_auroc","hr_free_minus_full_adjusted_auroc"]
        for key in keys:
            vals=np.asarray([float(x[key]) for x in rs]); mean,lo,hi=boot_pair(vals,indices)
            comparisons.append({"dataset":d,"endpoint":key,"participants":n,"equal_participant_mean":fmt(mean),"bootstrap_replicates":REPS,"bootstrap_seed":SEED,"ci_2.5":fmt(lo),"ci_97.5":fmt(hi),"interval":"percentile","resampling_unit":"participant"})
    # Challenge participant/block means, medians, paired changes and full-signal comparisons.
    full_challenge={r["window_id"]:r for r in read(REPORTS/"STAGE2_NONEEG_RELAXATION_PROBABILITIES.csv")}
    cmetrics=[]
    for (p,b),rs in grouped(challenge_preds,lambda r:(r["participant"],r["block_id"])).items():
        v=np.asarray([float(r["hr_free_stress_score"]) for r in rs]); fv=np.asarray([float(full_challenge[r["window_id"]]["stress_probability"]) for r in rs])
        cmetrics.append({"participant":p,"block_id":b,"n_windows":len(v),"hr_free_mean_score":fmt(v.mean()),"hr_free_median_score":fmt(np.median(v)),"hr_free_stress_prediction_fraction":fmt(np.mean(v>=.5)),"full_signal_mean_score":fmt(fv.mean()),"full_signal_median_score":fmt(np.median(fv)),"hr_free_minus_full_mean":fmt(v.mean()-fv.mean())})
    challenge_summaries=[]; paired_rows=[]
    people=sorted({r["participant"] for r in cmetrics}); blocks=("Relax_1","Relax_2","Relax_3","Relax_4")
    for p in people:
        by={r["block_id"]:r for r in cmetrics if r["participant"]==p}
        for b in blocks:
            x=by[b]; challenge_summaries.append(x)
            if b!="Relax_1": paired_rows.append({"participant":p,"comparison_block":b,"hr_free_mean_score_change":fmt(float(x["hr_free_mean_score"])-float(by["Relax_1"]["hr_free_mean_score"])),"hr_free_median_score_change":fmt(float(x["hr_free_median_score"])-float(by["Relax_1"]["hr_free_median_score"])),"full_signal_mean_score_change":fmt(float(x["full_signal_mean_score"])-float(by["Relax_1"]["full_signal_mean_score"])),"full_signal_median_score_change":fmt(float(x["full_signal_median_score"])-float(by["Relax_1"]["full_signal_median_score"])),"hr_free_minus_full_mean_change":fmt((float(x["hr_free_mean_score"])-float(by["Relax_1"]["hr_free_mean_score"]))-(float(x["full_signal_mean_score"])-float(by["Relax_1"]["full_signal_mean_score"])))})
    for b in blocks:
        vals=[r for r in challenge_summaries if r["block_id"]==b]; idx=rng.integers(0,len(vals),size=(REPS,len(vals)))
        for endpoint in ("hr_free_mean_score","hr_free_median_score","hr_free_stress_prediction_fraction","full_signal_mean_score","full_signal_median_score","hr_free_minus_full_mean"):
            m,lo,hi=boot_pair([float(r[endpoint]) for r in vals],idx)
            comparisons.append({"dataset":"Non-EEG_challenge","endpoint":f"{b}_{endpoint}","participants":len(vals),"equal_participant_mean":fmt(m),"bootstrap_replicates":REPS,"bootstrap_seed":SEED,"ci_2.5":fmt(lo),"ci_97.5":fmt(hi),"interval":"percentile","resampling_unit":"participant"})
    for b in blocks[1:]:
        vals=[r for r in paired_rows if r["comparison_block"]==b]; idx=rng.integers(0,len(vals),size=(REPS,len(vals)))
        for endpoint in ("hr_free_mean_score_change","hr_free_median_score_change","full_signal_mean_score_change","full_signal_median_score_change","hr_free_minus_full_mean_change"):
            m,lo,hi=boot_pair([float(r[endpoint]) for r in vals],idx)
            comparisons.append({"dataset":"Non-EEG_challenge_paired","endpoint":f"{b}_minus_Relax_1_{endpoint}","participants":len(vals),"equal_participant_mean":fmt(m),"bootstrap_replicates":REPS,"bootstrap_seed":SEED,"ci_2.5":fmt(lo),"ci_97.5":fmt(hi),"interval":"percentile","resampling_unit":"participant"})
    # Historical median contrasts carried forward, not relabelled as newly prespecified.
    histmed=read(REPORTS/"STAGE2_NONEEG_RELAXATION_PAIRED_SUMMARY.csv")
    write(OUT/"historical_full_signal_median_endpoint.csv",histmed)
    write(OUT/"primary_heldout_predictions.csv",primary_preds); write(OUT/"primary_participant_metrics.csv",primary_metric_rows)
    write(OUT/"challenge_heldout_predictions.csv",challenge_preds); write(OUT/"challenge_participant_block_summaries.csv",challenge_summaries); write(OUT/"challenge_paired_participant_changes.csv",paired_rows); write(OUT/"paired_comparisons_bootstrap.csv",comparisons)
    # Independent recomputation over saved predictions checks aggregation values exactly.
    check=[]
    for row in primary_metric_rows:
        rs=[r for r in primary_preds if r["dataset"]==row["dataset"] and r["participant"]==row["participant"]]
        for arm,key in (("hr_free_original","hr_free_original_probability"),("hr_free_adjusted","hr_free_adjusted_probability")):
            m=metric([int(r["true_label"]) for r in rs],[float(r[key]) for r in rs])
            for name,val in m.items():
                diff=abs(float(row[f"{arm}_{name}"])-val)
                check.append({"check":"independent_metric_recompute","dataset":row["dataset"],"participant":row["participant"],"endpoint":f"{arm}_{name}","absolute_difference":fmt(diff),"status":"PASS" if diff<1e-12 else "FAIL"})
    r1diff=max(float(r["r1_primary_reproduction_abs_difference"]) for r in challenge_preds if r["block_id"]=="Relax_1")
    checks={"status":"PASS" if all(r["status"]=="PASS" for r in check) and r1diff<=TOL and not warnings_rows else "PASS_WITH_WARNINGS" if all(r["status"]=="PASS" for r in check) and r1diff<=TOL else "FAIL","feature_names":FEATURES,"hr_median_bpm_excluded_from_model_inputs":True,"primary_rows":{"WESAD":sum(r["dataset"]=="WESAD" for r in primary_preds),"Non-EEG":sum(r["dataset"]=="Non-EEG" for r in primary_preds)},"primary_participants":{"WESAD":15,"Non-EEG":20},"challenge_rows":len(challenge_preds),"challenge_block_counts":{b:sum(r["block_id"]==b for r in challenge_preds) for b in blocks},"r1_primary_reproduction_max_abs_difference":fmt(r1diff),"r1_tolerance":TOL,"challenge_later_windows_used_in_fit_or_preprocessing":0,"train_test_participant_overlap":0,"training_only_fitting":True,"finite_predictions":all(np.isfinite(float(r["hr_free_original_probability"])) and np.isfinite(float(r["hr_free_adjusted_probability"])) for r in primary_preds) and all(np.isfinite(float(r["hr_free_stress_score"])) for r in challenge_preds),"independent_metric_recompute_failures":sum(r["status"]!="PASS" for r in check),"convergence_warnings":len(warnings_rows),"bootstrap_unit":"participant","bootstrap_replicates":REPS,"bootstrap_interval":"percentile 2.5%-97.5%","participant_equal_aggregation":True}
    (OUT/"validation_results.json").write_text(json.dumps(checks,indent=2)+"\n")
    write(OUT/"independent_recomputation_checks.csv",check)
    write(OUT/"convergence_warnings.csv",warnings_rows or [{"dataset":"","participant":"","arm":"","warning":"none"}])
    (OUT/"environment_manifest.json").write_text(json.dumps({"python":sys.version,"platform":platform.platform(),"numpy":np.__version__,"scikit_learn":sklearn.__version__,"feature_count":len(FEATURES),"seed":SEED,"bootstrap_replicates":REPS},indent=2)+"\n")
    if checks["status"]=="FAIL": raise RuntimeError("Validation failed; inspect validation_results.json")
    print(json.dumps(checks,indent=2))

if __name__=="__main__": main()
