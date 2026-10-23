#!/usr/bin/env python3
"""Conventional source-only transfer for the frozen HR-plus-temperature set."""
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
FEATURES = [f"temp_{s}" for s in ("mean", "median", "std", "variance", "min", "max", "range", "rms", "mean_abs", "first_diff_mean", "first_diff_std", "first_diff_mean_abs")] + ["hr_median_bpm"]
DATASETS = ("WESAD", "Non-EEG")
RULES = {"WESAD": {"rest": "baseline", "stress": "stress"}, "Non-EEG": {"rest": "relaxation", "stress": "cognitive_stress"}}
METRICS = ("sensitivity", "specificity", "balanced_accuracy", "auroc")
BOOTSTRAP_REPS, BOOTSTRAP_SEED = 10000, 2027

def read(path):
    with path.open(newline="") as f: return list(csv.DictReader(f))

def write(path, rows, fields=None):
    with path.open("w", newline="") as f:
        if fields is None: fields = list(rows[0]) if rows else []
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def fmt(x): return "" if not np.isfinite(x) else f"{x:.12g}"

def metrics(y, prob):
    y=np.asarray(y,int); prob=np.asarray(prob,float); pred=(prob>=.5).astype(int); pos=int((y==1).sum()); neg=int((y==0).sum())
    return {"n_windows":len(y),"n_rest":neg,"n_stress":pos,"sensitivity":recall_score(y,pred,pos_label=1,zero_division=0) if pos else np.nan,"specificity":recall_score(y,pred,pos_label=0,zero_division=0) if neg else np.nan,"balanced_accuracy":balanced_accuracy_score(y,pred) if pos and neg else np.nan,"auroc":roc_auc_score(y,prob) if pos and neg else np.nan}

def bootstrap(vals, rng):
    vals=np.asarray(vals,float)
    if not len(vals): return np.nan,np.nan
    draw=rng.integers(0,len(vals),size=(BOOTSTRAP_REPS,len(vals))); means=vals[draw].mean(axis=1)
    return np.percentile(means,2.5),np.percentile(means,97.5)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--project-root",type=Path,default=Path("..")); args=ap.parse_args()
    repo=args.project_root.resolve(); gen=repo/"manifests"/"generated"; out=repo/"reports"/"generated"; out.mkdir(parents=True,exist_ok=True)
    table=read(gen/"STAGE1_COMMON_FEATURE_TABLE.csv"); s2={r["window_id"]:r for r in read(out/"STAGE2_HELDOUT_PREDICTIONS.csv")}
    eligible=[]
    for r in table:
        if r["scoring_included"]!="1" or r["all_three_valid"]!="1": continue
        if any(r[f]=="" for f in FEATURES): raise RuntimeError(f"missing frozen HR/temp feature in {r['window_id']}")
        if r["window_id"] not in s2: raise RuntimeError(f"missing Stage 2 label for {r['window_id']}")
        q=dict(r); q["true_label"]=int(s2[r["window_id"]]["true_label"]); eligible.append(q)
    if len(eligible)!=539: raise RuntimeError(f"expected 539 eligible rows, got {len(eligible)}")
    by_dataset={d:[r for r in eligible if r["dataset"]==d] for d in DATASETS}; predictions=[]; per=[]; checks=[]; rng=np.random.default_rng(BOOTSTRAP_SEED)
    for source,target in (("WESAD","Non-EEG"),("Non-EEG","WESAD")):
        train=by_dataset[source]; test=by_dataset[target]; source_people=sorted({r["participant"] for r in train}); target_people=sorted({r["participant"] for r in test})
        Xtr=np.asarray([[float(r[f]) if r[f]!="" else np.nan for f in FEATURES] for r in train],float); Xte=np.asarray([[float(r[f]) if r[f]!="" else np.nan for f in FEATURES] for r in test],float); ytr=np.asarray([r["true_label"] for r in train],int); yte=np.asarray([r["true_label"] for r in test],int)
        counts={}
        for r in train: counts[(r["participant"],r["condition"])] = counts.get((r["participant"],r["condition"]),0)+1
        weights=np.asarray([1.0/counts[(r["participant"],r["condition"])] for r in train],float)
        pipe=Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler()),("classifier",LogisticRegression(C=1.0,solver="lbfgs",max_iter=2000,tol=1e-8,fit_intercept=True))])
        pipe.fit(Xtr,ytr,classifier__sample_weight=weights); prob=pipe.predict_proba(Xte)[:,1]; pred=(prob>=.5).astype(int)
        source_classes={r["condition"] for r in train}; target_classes={r["condition"] for r in test}
        checks.append({"direction":f"{source}_to_{target}","source_dataset":source,"target_dataset":target,"source_participants":len(source_people),"target_participants":len(target_people),"source_windows":len(train),"target_windows":len(test),"feature_columns":";".join(FEATURES),"source_only_imputation":True,"source_only_standardization":True,"target_features_used_for_fitting":False,"target_labels_used_for_fitting_or_selection":False,"source_participant_class_weight_rule":"each source participant-class combination totals weight 1","reserved_windows_used":0,"target_hr_alignment_convention":"Non-EEG same-start unverified when Non-EEG is target or source","source_classes":";".join(sorted(source_classes)),"target_classes":";".join(sorted(target_classes))})
        offset=0
        for person in target_people:
            idx=[i for i,r in enumerate(test) if r["participant"]==person]; yp=yte[idx]; pp=prob[idx]; m=metrics(yp,pp); row={"direction":f"{source}_to_{target}","source_dataset":source,"target_dataset":target,"participant":person,**{k:(fmt(v) if isinstance(v,float) else v) for k,v in m.items()}}
            for k in METRICS: row["undefined_metrics"]=";".join(k for k in METRICS if not np.isfinite(m[k]));
            per.append(row)
        for r,p,pr in zip(test,prob,pred): predictions.append({"direction":f"{source}_to_{target}","source_dataset":source,"target_dataset":target,"target_participant":r["participant"],"window_id":r["window_id"],"condition":r["condition"],"true_label":r["true_label"],"stress_probability":fmt(p),"prediction":int(pr),"threshold":"0.5"})
    summaries=[]
    for direction in ("WESAD_to_Non-EEG","Non-EEG_to_WESAD"):
        prs=[r for r in per if r["direction"]==direction]
        for metric in METRICS:
            vals=np.asarray([float(r[metric]) for r in prs if r[metric]!=""],float); lo,hi=bootstrap(vals,rng); summaries.append({"direction":direction,"metric":metric,"target_participants":len(prs),"undefined_participant_metrics":len(prs)-len(vals),"equal_participant_mean":fmt(vals.mean()),"bootstrap_replicates":BOOTSTRAP_REPS,"bootstrap_seed":BOOTSTRAP_SEED,"ci_2.5":fmt(lo),"ci_97.5":fmt(hi)})
    comp=[]
    for metric in METRICS:
        a=next(r for r in summaries if r["direction"]=="WESAD_to_Non-EEG" and r["metric"]==metric); b=next(r for r in summaries if r["direction"]=="Non-EEG_to_WESAD" and r["metric"]==metric)
        comp.append({"metric":metric,"wesad_to_noneeg_mean":a["equal_participant_mean"],"noneeg_to_wesad_mean":b["equal_participant_mean"],"directional_difference_wesad_to_noneeg_minus_noneeg_to_wesad":fmt(float(a["equal_participant_mean"])-float(b["equal_participant_mean"]))})
    write(out/"STAGE6_HR_TEMP_TRANSFER_PREDICTIONS.csv",predictions); write(out/"STAGE6_HR_TEMP_TRANSFER_PER_PARTICIPANT_METRICS.csv",per); write(out/"STAGE6_HR_TEMP_TRANSFER_SUMMARY.csv",summaries); write(out/"STAGE6_HR_TEMP_TRANSFER_FOLD_CHECKS.csv",checks); write(out/"STAGE6_HR_TEMP_TRANSFER_DIRECTIONAL_COMPARISON.csv",comp)
    (out/"STAGE6_HR_TEMP_TRANSFER_INPUT_CHECKS.json").write_text(json.dumps({"eligible_windows":len(eligible),"dataset_windows":{"WESAD":len(by_dataset["WESAD"]),"Non-EEG":len(by_dataset["Non-EEG"])},"feature_count":len(FEATURES),"feature_columns":FEATURES,"temperature_units":"degC in both source headers/documentation","hr_units":"bpm in both datasets","wesad_hr_path":"wrist BVP -> frozen peak/IBI median HR","noneeg_hr_path":"recorded SpO2HR 1-Hz HR -> frozen median HR","noneeg_hr_alignment":"same-start zero-offset convention, explicitly unverified","predictions":len(predictions),"target_window_predictions_exact":len(predictions)==539,"source_only_preprocessing":True,"target_labels_used_for_fitting_or_selection":False,"eda_included":False,"strict_three_signal_transfer":False},indent=2)+"\n")
    print(json.dumps({"predictions":len(predictions),"per_participant_rows":len(per),"summary_rows":len(summaries)},indent=2))

if __name__=="__main__": main()
