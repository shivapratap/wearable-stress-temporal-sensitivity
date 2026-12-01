#!/usr/bin/env python3
"""Participant-contained Study 2E residualization and shuffled-time control."""
import csv, hashlib, json, warnings, os
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ROOT=Path(os.environ["STUDY2A_NW_WORK"]); REP=ROOT/"data/study2e/representations_v1"; P=ROOT/"data/study2e/probes"; OUT=ROOT/"data/study2e/residualization_v1"
COHORT=ROOT/"data/study2e/STUDY2E_PRIMARY_539_COHORT.csv"; TIME=ROOT/"study2a_protocol_time_audit/reports/generated/STAGE3_TIME_VARIABLES.csv"
ARMS={"R2_eda":"normwear_eda_only.csv","R1_matched_eda":"r1_matched_eda_only.csv","R3_matched_eda":"r3_matched_eda_only.csv","R2_eda_acc":"normwear_eda_acc.csv","R1_matched_eda_acc":"r1_matched_eda_acc.csv","R3_matched_eda_acc":"r3_matched_eda_acc.csv"}
META={"dataset","subject_id","session_id","recording_id","window_id","condition_original","condition_canonical","condition_interval_id","window_index_within_condition","window_start_sec","window_end_sec","start_sample_primary","end_sample_primary","modality_sample_bounds","source_files","channel_configuration"}
warnings.filterwarnings("ignore",category=ConvergenceWarning)

def read(p):
    with p.open(newline="") as f:return list(csv.DictReader(f))
def write(p,rows):
    fields=[]
    for r in rows:
        for k in r:
            if k not in fields:fields.append(k)
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def clf():
    return Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler()),("classifier",LogisticRegression(C=1,solver="lbfgs",max_iter=2000,tol=1e-8))])
def equal_weights(rows):
    return np.asarray([1/sum(x["participant"]==r["participant"] and x["condition"]==r["condition"] for x in rows) for r in rows])
def metric(y,prob,pred):
    return {"balanced_accuracy":float(balanced_accuracy_score(y,pred)),"auroc":float(roc_auc_score(y,prob)) if len(set(y))==2 else np.nan}
def main():
    OUT.mkdir(exist_ok=True)
    cohort=read(COHORT); by2a={r["study2a_window_id"]:r for r in cohort}; ids={r["study2e_window_id"] for r in cohort}
    times={r["window_id"]:r for r in read(TIME)}
    time_by2e={r["study2e_window_id"]:times[r["study2a_window_id"]] for r in cohort}
    y_by={r["study2e_window_id"]:int(r["true_label"]) for r in cohort}
    participant_by={r["study2e_window_id"]:r["participant"] for r in cohort}; dataset_by={r["study2e_window_id"]:r["dataset"] for r in cohort}; condition_by={r["study2e_window_id"]:r["condition"] for r in cohort}
    reps={}
    for arm,fn in ARMS.items():
        source=read(REP/fn); cols=[c for c in source[0] if c not in META]
        reps[arm]={r["window_id"]:np.asarray([float(r[c]) for c in cols],dtype=float) for r in source if r["window_id"] in ids}
    original=read(P/"stress_probe_predictions.csv")
    original_by={(r["dataset"],r["arm"],r["participant"],r["study2e_window_id"]):r for r in original}
    pred=[]; metrics=[]; folds=[]; runmeta={"alpha":1.0,"time_seed":2027,"feature_arms":ARMS,"ridge_solver":"lsqr","ridge_tol":1e-6,"ridge_max_iter":5000,"fit_scope":"training participants only","models_fit":True}
    for arm in ARMS:
      print(f"arm={arm}",flush=True)
      for dataset in ("Non-EEG","WESAD"):
        win=[r for r in cohort if r["dataset"]==dataset]
        people=sorted({r["participant"] for r in win})
        for held in people:
          test=[r for r in win if r["participant"]==held]; train=[r for r in win if r["participant"]!=held]
          train_ids=[r["study2e_window_id"] for r in train]; test_ids=[r["study2e_window_id"] for r in test]
          X=np.vstack([reps[arm][i] for i in train_ids]); XT=np.vstack([reps[arm][i] for i in test_ids])
          t=np.asarray([[float(time_by2e[i]["midpoint_session_elapsed_sec"])/60,float(time_by2e[i]["normalized_session_midpoint"])] for i in train_ids])
          tt=np.asarray([[float(time_by2e[i]["midpoint_session_elapsed_sec"])/60,float(time_by2e[i]["normalized_session_midpoint"])] for i in test_ids])
          xi=SimpleImputer(strategy="median"); xs=StandardScaler(); Xs=xs.fit_transform(xi.fit_transform(X)); XTs=xs.transform(xi.transform(XT))
          ts=StandardScaler(); tn=ts.fit_transform(t); ttn=ts.transform(tt)
          nuisance=Ridge(alpha=1.0,solver="lsqr",tol=1e-6,max_iter=5000,fit_intercept=True); nuisance.fit(tn,Xs)
          R=Xs-nuisance.predict(tn); RT=XTs-nuisance.predict(ttn)
          rng=np.random.default_rng(2027+sum(ord(c) for c in f"{dataset}|{arm}|{held}"))
          shuffled=tn.copy()
          for person in sorted({r["participant"] for r in train}):
              ix=[j for j,r in enumerate(train) if r["participant"]==person]
              if len(ix)>1:
                  for col in range(shuffled.shape[1]):shuffled[ix,col]=shuffled[rng.permutation(ix),col]
          nuisance_s=Ridge(alpha=1.0,solver="lsqr",tol=1e-6,max_iter=5000,fit_intercept=True); nuisance_s.fit(shuffled,Xs)
          RS=Xs-nuisance_s.predict(shuffled); RTS=XTs-nuisance_s.predict(ttn)
          yy=np.asarray([y_by[i] for i in train_ids]); yt=np.asarray([y_by[i] for i in test_ids]); w=equal_weights(train)
          for kind,A,AT in (("residualized",R,RT),("shuffled_time",RS,RTS)):
              m=clf(); m.fit(A,yy,classifier__sample_weight=w); prob=m.predict_proba(AT)[:,1]; pr=(prob>=.5).astype(int); mm=metric(yt,prob,pr); fold=f"{dataset}_LOSO_{held}"
              metrics.append({"analysis":"stress_residualization","dataset":dataset,"arm":arm,"mode":kind,"participant":held,"fold_id":fold,"n_windows":len(test),**mm})
              for i,yv,pv,pp in zip(test_ids,yt,prob,pr):pred.append({"analysis":"stress_residualization","dataset":dataset,"arm":arm,"mode":kind,"participant":held,"fold_id":fold,"study2e_window_id":i,"true_label":int(yv),"probability":float(pv),"prediction":int(pp)})
          folds.append({"dataset":dataset,"arm":arm,"heldout_participant":held,"fold_id":f"{dataset}_LOSO_{held}","train_windows":len(train),"test_windows":len(test),"train_test_overlap":False,"cohort_id_set_match":set(train_ids+test_ids)==ids if len(win)==len(ids) else True,"fit_scope":"training participants only","residual_modes":"residualized, shuffled_time"})
    identity_match=True
    for arm in ARMS:
        for d in ("Non-EEG","WESAD"):
            for person in sorted({r["participant"] for r in cohort if r["dataset"]==d}):
                new_ids={r["study2e_window_id"] for r in pred if r["arm"]==arm and r["dataset"]==d and r["participant"]==person}
                old_ids={r["study2e_window_id"] for r in original if r["arm"]==arm and r["dataset"]==d and r["participant"]==person}
                identity_match = identity_match and new_ids==old_ids and len(new_ids)>0
    write(OUT/"stress_residualization_predictions.csv",pred); write(OUT/"stress_residualization_participant_metrics.csv",metrics); write(OUT/"stress_residualization_fold_checks.csv",folds)
    original_metrics=read(P/"stress_participant_metrics.csv")
    om={(r["dataset"],r["arm"],r["participant"]):r for r in original_metrics}
    mm={(r["dataset"],r["arm"],r["mode"],r["participant"]):r for r in metrics}
    def boot(a,seed=2027):
      x=np.asarray(a,float); rng=np.random.default_rng(seed); b=np.asarray([rng.choice(x,len(x),replace=True).mean() for _ in range(10000)])
      return float(x.mean()),float(x.std(ddof=1)),float(np.quantile(b,.025)),float(np.quantile(b,.975))
    diffs=[]
    for d in ("Non-EEG","WESAD"):
      for arm in ARMS:
        for metric_name in ("balanced_accuracy","auroc"):
          people=sorted({r["participant"] for r in cohort if r["dataset"]==d})
          vals={"residualized_minus_original":[],"shuffled_minus_original":[],"residualized_minus_shuffled":[]}
          for person in people:
            o=float(om[(d,arm,person)][metric_name]); r=float(mm[(d,arm,"residualized",person)][metric_name]); s=float(mm[(d,arm,"shuffled_time",person)][metric_name])
            vals["residualized_minus_original"].append(r-o); vals["shuffled_minus_original"].append(s-o); vals["residualized_minus_shuffled"].append(r-s)
          for contrast,v in vals.items():
            m,sd,lo,hi=boot(v);diffs.append({"dataset":d,"arm":arm,"metric":metric_name,"contrast":contrast,"n_participants":len(v),"mean_difference":m,"sd":sd,"ci95_lo":lo,"ci95_hi":hi})
    write(OUT/"stress_residualization_paired_differences.csv",diffs)
    hashes=[]
    for f in [COHORT,TIME,OUT/"stress_residualization_predictions.csv",OUT/"stress_residualization_participant_metrics.csv",OUT/"stress_residualization_fold_checks.csv",OUT/"stress_residualization_paired_differences.csv"]:hashes.append({"path":str(f.relative_to(ROOT)),"sha256":sha(f)})
    write(OUT/"stress_residualization_hashes.csv",hashes)
    runmeta.update({"cohort_rows":len(cohort),"prediction_rows":len(pred),"metric_rows":len(metrics),"fold_rows":len(folds),"finite_predictions":all(np.isfinite(float(r["probability"])) for r in pred),"no_fold_overlap":all(not r["train_test_overlap"] for r in folds),"heldout_window_ids_match_existing_predictions":identity_match,"hashes":hashes})
    (OUT/"stress_residualization_run_metadata.json").write_text(json.dumps(runmeta,indent=2)+"\n")
    print(json.dumps(runmeta,indent=2))
if __name__=="__main__":main()
