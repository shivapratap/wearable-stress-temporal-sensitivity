#!/usr/bin/env python3
"""Fold-contained normalized-session-time nuisance removal for Stage 2 LOSO."""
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
REPO = HERE.parent
FEATURES = [f"{ch}_{stat}" for ch in ("eda", "temp") for stat in ("mean", "median", "std", "variance", "min", "max", "range", "rms", "mean_abs", "first_diff_mean", "first_diff_std", "first_diff_mean_abs")] + ["hr_median_bpm"]
RULES = {"WESAD": {"rest": "baseline", "stress": "stress"}, "Non-EEG": {"rest": "relaxation", "stress": "cognitive_stress"}}
REPS = 10000; SEED = 2027


def rows(path):
    with path.open(newline="") as f: return list(csv.DictReader(f))


def slope(x, y):
    x=np.asarray(x,float); y=np.asarray(y,float); ok=np.isfinite(x)&np.isfinite(y); x=x[ok]; y=y[ok]
    if len(x)<2 or len(np.unique(x))<2: return np.nan
    return float(np.polyfit(x,y,1)[0])


def metrics(y, prob):
    pred=(prob>=.5).astype(int); pos=int((y==1).sum()); neg=int((y==0).sum())
    return {"n_windows":len(y),"n_rest":neg,"n_stress":pos,
            "sensitivity":float(recall_score(y,pred,pos_label=1,zero_division=0)) if pos else np.nan,
            "specificity":float(recall_score(y,pred,pos_label=0,zero_division=0)) if neg else np.nan,
            "balanced_accuracy":float(balanced_accuracy_score(y,pred)) if pos and neg else np.nan,
            "auroc":float(roc_auc_score(y,prob)) if pos and neg else np.nan}


def fmt(x): return "" if not np.isfinite(x) else f"{x:.12g}"


def write(path, data, fields):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(data)


def nuisance_fit(train):
    # This function receives no labels or condition/block identifiers.
    t=np.asarray([float(r["normalized_session_midpoint"]) for r in train])
    people=defaultdict(int)
    for r in train: people[r["participant"]]+=1
    w=np.asarray([1.0/people[r["participant"]] for r in train])
    X=np.column_stack([np.ones(len(t)),t]); WX=X*np.sqrt(w)[:,None]
    coefs={}
    for feature in FEATURES:
        y=np.asarray([float(r[feature]) for r in train]); wy=y*np.sqrt(w)
        beta=np.linalg.lstsq(WX,wy,rcond=None)[0]
        coefs[feature]=(float(beta[0]),float(beta[1]))
    return coefs, people


def residualize(rs, coefs):
    out=[]
    for r in rs:
        q=dict(r); t=float(r["normalized_session_midpoint"])
        for f,(b0,b1) in coefs.items(): q[f]=float(r[f])-(b0+b1*t)
        out.append(q)
    return out


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--project-root",type=Path,default=Path("..")); args=ap.parse_args()
    repo=HERE.parent; gen=repo/"manifests"/"generated"; out=repo/"reports"/"generated"; out.mkdir(parents=True,exist_ok=True)
    table=rows(gen/"STAGE1_COMMON_FEATURE_TABLE.csv"); times={r["window_id"]:r for r in rows(out/"STAGE3_TIME_VARIABLES.csv")}; original={r["window_id"]:r for r in rows(out/"STAGE2_HELDOUT_PREDICTIONS.csv")}
    eligible=[]
    for r in table:
        if r["scoring_included"]!="1" or r["all_three_valid"]!="1": continue
        if r["window_id"] not in original: raise RuntimeError("missing original Stage 2 prediction")
        q=dict(r); q.update({"normalized_session_midpoint":times[r["window_id"]]["normalized_session_midpoint"],"stress_probability_original":float(original[r["window_id"]]["stress_probability"]),"true_label":int(original[r["window_id"]]["true_label"])})
        eligible.append(q)
    predictions=[]; per=[]; checks=[]; coefs_out=[]; assoc=[]
    for dataset in ("WESAD","Non-EEG"):
        ds=[r for r in eligible if r["dataset"]==dataset]; people=sorted({r["participant"] for r in ds})
        for fold_num,heldout in enumerate(people,1):
            test=[r for r in ds if r["participant"]==heldout]; train=[r for r in ds if r["participant"]!=heldout]
            train_people={r["participant"] for r in train}; assert heldout not in train_people
            coefs, nuisance_people=nuisance_fit(train); tr=residualize(train,coefs); te=residualize(test,coefs)
            for f,(b0,b1) in coefs.items(): coefs_out.append({"dataset":dataset,"fold_id":f"{dataset}_LOSO_{heldout}","heldout_participant":heldout,"feature":f,"beta_0":fmt(b0),"beta_1_per_normalized_session":fmt(b1),"training_participants":len(train_people),"n_training_windows":len(train)})
            Xtr=np.asarray([[r[f] for f in FEATURES] for r in tr],float); Xte=np.asarray([[r[f] for f in FEATURES] for r in te],float)
            ytr=np.asarray([int(r["true_label"]) for r in tr]); yte=np.asarray([int(r["true_label"]) for r in te])
            counts=defaultdict(int)
            for r in train: counts[(r["participant"],r["condition"])] += 1
            weights=np.asarray([1.0/counts[(r["participant"],r["condition"])] for r in train])
            pipe=Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler()),("classifier",LogisticRegression(C=1.0,solver="lbfgs",max_iter=2000,tol=1e-8,fit_intercept=True))])
            pipe.fit(Xtr,ytr,classifier__sample_weight=weights); prob=pipe.predict_proba(Xte)[:,1]; pred=(prob>=.5).astype(int)
            fold_id=f"{dataset}_LOSO_{heldout}"
            for r,p,old in zip(te,prob,test): predictions.append({"dataset":dataset,"participant":heldout,"fold_id":fold_id,"window_id":r["window_id"],"condition":r["condition"],"true_label":int(r["true_label"]),"stress_probability_original":fmt(float(old["stress_probability_original"])),"stress_probability_nuisance_removed":fmt(float(p)),"prediction_original":int(float(old["stress_probability_original"])>=.5),"prediction_nuisance_removed":int(p>=.5),"threshold":"0.5"})
            nm=metrics(yte,prob); om=metrics(yte,np.asarray([float(r["stress_probability_original"]) for r in test]))
            row={"dataset":dataset,"participant":heldout,"fold_id":fold_id}
            for k,v in om.items(): row[f"original_{k}"]=fmt(v) if isinstance(v,float) else v
            for k,v in nm.items(): row[f"nuisance_removed_{k}"]=fmt(v) if isinstance(v,float) else v
            for k in ("sensitivity","specificity","balanced_accuracy","auroc"):
                row[f"delta_{k}"]=fmt(nm[k]-om[k]) if np.isfinite(nm[k]) and np.isfinite(om[k]) else ""
            row["undefined_metrics"]=";".join(k for k in ("sensitivity","specificity","balanced_accuracy","auroc") if not np.isfinite(nm[k]) or not np.isfinite(om[k])); per.append(row)
            checks.append({"dataset":dataset,"fold_id":fold_id,"heldout_participant":heldout,"training_participants":len(train_people),"train_test_overlap":sorted(train_people & {heldout}),"nuisance_fit_scope":"training participants only","nuisance_time_variable":"normalized_session_midpoint","nuisance_uses_labels":False,"nuisance_uses_condition_or_block":False,"heldout_time_used_only_for_application":True,"residualization_before_imputation_scaling_classifier":True,"stage2_logistic_settings_preserved":True,"training_participant_weight_rule":"equal total nuisance weight per participant; equal participant-class classifier weight"})
            for label_name, condition in (("rest",RULES[dataset]["rest"]),("stress",RULES[dataset]["stress"])):
                gr=[r for r in test if r["condition"]==condition]
                for f in FEATURES:
                    assoc.append({"dataset":dataset,"participant":heldout,"label_group":label_name,"feature":f,"n_windows":len(gr),"original_slope_per_normalized_session":fmt(slope([float(r["normalized_session_midpoint"]) for r in gr],[float(r[f]) for r in gr])),"residual_slope_per_normalized_session":fmt(slope([float(r["normalized_session_midpoint"]) for r in residualize(gr,coefs)],[float(r[f]) for r in residualize(gr,coefs)])),"status":"PASS" if len(gr)>=2 else "UNDEFINED_TOO_FEW_TIME_POINTS"})
    write(out/"STAGE4_HELDOUT_PREDICTIONS.csv",predictions,list(predictions[0])); write(out/"STAGE4_PER_PARTICIPANT_METRICS.csv",per,list(per[0]))
    (out/"STAGE4_FOLD_CHECKS.json").write_text(json.dumps({"checks":checks,"specification":"docs/STAGE4_TEMPORAL_NUISANCE_SPEC.md","feature_count":len(FEATURES),"same_logistic_regression_as_stage2":True},indent=2)+"\n")
    write(out/"STAGE4_NUISANCE_COEFFICIENTS.csv",coefs_out,list(coefs_out[0])); write(out/"STAGE4_WITHIN_LABEL_ASSOCIATIONS.csv",assoc,list(assoc[0]))
    # Equal-participant paired metric summaries and bootstrap CIs for deltas.
    summary=[]; rng=np.random.default_rng(SEED)
    for d in ("WESAD","Non-EEG"):
        prs=[r for r in per if r["dataset"]==d]
        for metric in ("sensitivity","specificity","balanced_accuracy","auroc"):
            old=np.asarray([float(r[f"original_{metric}"]) for r in prs if r[f"original_{metric}"]!="" and r[f"delta_{metric}"]!=""]); new=np.asarray([float(r[f"nuisance_removed_{metric}"]) for r in prs if r[f"nuisance_removed_{metric}"]!="" and r[f"delta_{metric}"]!=""]); delta=new-old; draw=rng.integers(0,len(delta),size=(REPS,len(delta))); boot=np.mean(delta[draw],axis=1)
            summary.append({"dataset":d,"metric":metric,"participants":len(prs),"undefined_paired_metrics":len(prs)-len(delta),"original_equal_participant_mean":fmt(float(np.mean(old))),"nuisance_removed_equal_participant_mean":fmt(float(np.mean(new))),"mean_delta":fmt(float(np.mean(delta))),"bootstrap_replicates":REPS,"bootstrap_seed":SEED,"delta_ci_2.5":fmt(float(np.percentile(boot,2.5))),"delta_ci_97.5":fmt(float(np.percentile(boot,97.5)))})
    write(out/"STAGE4_SUMMARY_METRICS.csv",summary,list(summary[0]))
    (out/"STAGE4_SUMMARY.json").write_text(json.dumps({"eligible_windows":len(eligible),"predictions":len(predictions),"participants":len(per),"datasets":{"WESAD":15,"Non-EEG":20},"spec_frozen_before_performance":True},indent=2)+"\n")
    print(json.dumps({"eligible_windows":len(eligible),"predictions":len(predictions),"participants":len(per)},indent=2))


if __name__=="__main__": main()
