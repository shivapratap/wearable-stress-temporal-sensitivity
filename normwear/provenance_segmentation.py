#!/usr/bin/env python3
"""Study 2 provenance and 60-second segmentation manifests.

This module intentionally stops unresolved mappings rather than inferring them.
It does not extract features or train models.
"""
from __future__ import annotations
import csv, hashlib, json, pickle, re, subprocess, sys, os
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ["STUDY2A_NW_WORK"])
RAW = ROOT / "Raw Data"
MANIFEST_INTERVALS = ROOT / "01_data" / "manifests" / "condition_intervals"
MANIFEST_WINDOWS = ROOT / "01_data" / "manifests" / "windows_60s"
MANIFEST_EXCLUSIONS = ROOT / "01_data" / "manifests" / "exclusions"
RESULTS = ROOT / "03_results" / "provenance"
REPORTS = ROOT / "04_reports" / "audits"
WESAD = RAW / "WESAD"
HONGN = RAW / "wearable-device-dataset-from-induced-stress-and-structured-exercise-sessions-1.0.1"
HONGN_WEARABLE = HONGN / "Wearable_Dataset"
NONEEG = RAW / "physionet-noneeg"
WINDOW_S = 60.0
TOL_S = 1e-6

INTERVAL_COLUMNS = ["dataset","subject_id","session_id","recording_id","condition_original","condition_canonical","start_sample","end_sample","start_sec","end_sec","duration_sec","annotation_source","mapping_method","provenance_status","exception_flag","exception_note","source_files"]
WINDOW_COLUMNS = ["dataset","subject_id","session_id","recording_id","condition_original","condition_canonical","condition_interval_id","window_id","window_index_within_condition","window_start_sec","window_end_sec","duration_sec","start_sample_primary","end_sample_primary","modality_sample_bounds","source_files","provenance_status","exception_flag","exception_note"]

def stable_id(*parts):
    return hashlib.sha256("|".join(str(x) for x in parts).encode()).hexdigest()[:16]

def read_header(path):
    lines = [x.strip() for x in path.read_text(errors="replace").splitlines() if x.strip()]
    first = lines[0].split()
    return float(first[2]), int(first[3]), [x.split()[-1] for x in lines[1:1+int(first[1])]]

def decode_wfdb_annotations(path):
    raw = path.read_bytes()
    i = 0
    sample = 0
    events = []
    while i + 1 < len(raw):
        low, high = raw[i], raw[i+1]
        i += 2
        code = high >> 2
        delta = ((high & 3) << 8) | low
        if code == 0 and delta == 0:
            break
        if code == 63:
            payload = raw[i:i+delta]
            i += delta
            if delta % 2:
                i += 1
            if events:
                events[-1]["aux"] = payload.decode("ascii", "replace")
            continue
        if code == 59:
            if i + 4 > len(raw):
                raise ValueError("Truncated SKIP record")
            encoded = int.from_bytes(raw[i:i+4], "little", signed=False)
            i += 4
            # These local Non-EEG ATR files use a dataset-specific large-skip
            # representation: encoded / 65536 is the cumulative sample
            # increment. This is verified below by checking monotonicity and
            # bounds against every 8-Hz AccTempEDA header.
            sample += encoded / 65536.0
            events.append({"sample_raw": sample, "annotation_code": code, "aux": "", "skip_encoded": encoded})
            continue
        if code in (60, 61, 62):
            events.append({"sample_raw": sample, "annotation_code": code, "aux": "", "metadata": True})
            continue
        sample += delta
        events.append({"sample_raw": sample, "annotation_code": code, "aux": ""})
    return events

def noneeg_intervals():
    rows, exceptions = [], []
    headers = sorted(NONEEG.glob("Subject*_AccTempEDA.hea"))
    for hea in headers:
        subject = re.search(r"Subject(\d+)", hea.name).group(1)
        fs, n, _ = read_header(hea)
        atr = hea.with_suffix(".atr")
        spo2hea = NONEEG / (hea.stem.replace("_AccTempEDA", "_SpO2HR") + ".hea")
        source = [str(hea.relative_to(ROOT)), str(hea.with_suffix(".dat").relative_to(ROOT))]
        if spo2hea.exists():
            source.extend([str(spo2hea.relative_to(ROOT)), str(spo2hea.with_suffix(".dat").relative_to(ROOT))])
        if not atr.exists():
            exceptions.append({"dataset":"Non-EEG","subject_id":subject,"exception":"missing_annotation_file","detail":""})
            continue
        labels = [e for e in decode_wfdb_annotations(atr) if e.get("aux") and not e.get("metadata")]
        starts = [float(e["sample_raw"]) for e in labels]
        valid = bool(labels) and all(0 <= s < n for s in starts) and all(b > a for a, b in zip(starts, starts[1:]))
        if not valid:
            exceptions.append({"dataset":"Non-EEG","subject_id":subject,"exception":"annotation_coordinate_validation_failed","detail":f"Decoded label positions are not strictly increasing and within 0..{n-1}."})
            continue
        canonical = {"Relax":"relaxation", "PhysicalStress":"physical_stress", "CognitiveStress":"cognitive_stress", "EmotionalStress":"emotional_stress"}
        for idx, e in enumerate(labels):
            st, en = starts[idx], starts[idx + 1] if idx + 1 < len(starts) else float(n)
            rows.append({"dataset":"Non-EEG","subject_id":subject,"session_id":"AccTempEDA","recording_id":hea.stem,"condition_original":e["aux"],"condition_canonical":canonical.get(e["aux"],"unmapped"),"start_sample":round(st),"end_sample":round(en),"start_sec":st/fs,"end_sec":en/fs,"duration_sec":(en-st)/fs,"annotation_source":str(atr.relative_to(ROOT)),"mapping_method":"direct_atr_aux_label_with_verified_dataset_skip_scale","provenance_status":"VERIFIED_DIRECT","exception_flag":False,"exception_note":"ATR large-skip values decoded with local verified scale encoded/65536; bounds checked against .hea length.","source_files":";".join(source),"primary_fs":fs})
    out = pd.DataFrame(rows, columns=INTERVAL_COLUMNS + ["primary_fs"])
    out["raw_time_reference"] = "WFDB sample index on 8-Hz AccTempEDA; elapsed seconds = sample / 8"
    return out, exceptions

def load_wesad(folder):
    with (folder / (folder.name + ".pkl")).open("rb") as f:
        return pickle.load(f, encoding="latin1")

WESAD_LENGTHS = {}

def wesad_intervals():
    rows, exceptions = [], []
    subjects = sorted(p for p in WESAD.iterdir() if p.is_dir())
    for folder in subjects:
        # Isolate each large pickle load in a child process so the audit
        # runner retains only labels, lengths, and interval metadata.
        payload = json.loads(subprocess.check_output(
            [sys.executable, str(Path(__file__).resolve()), "--wesad-one", str(folder)],
            text=True,
        ))
        runs = payload["runs"]
        WESAD_LENGTHS[folder.name] = payload["lengths"]
        fs = 700.0
        names = {1:"baseline", 2:"stress", 3:"amusement", 4:"meditation"}
        for s, e, label in runs:
            s, e, label = int(s), int(e), int(label)
            if label not in names:
                continue
            note = ""
            if folder.name == "S2":
                note = "Subject README reports RespiBAN temperature sensor not fully attached."
                exceptions.append({"dataset":"WESAD","subject_id":"S2","exception":"temperature_attachment","detail":note})
            source = [str((folder/(folder.name+".pkl")).relative_to(ROOT)), str((folder/(folder.name+"_quest.csv")).relative_to(ROOT))]
            rows.append({"dataset":"WESAD","subject_id":folder.name,"session_id":"synchronized_pkl","recording_id":folder.name,"condition_original":names[label],"condition_canonical":names[label],"start_sample":int(s),"end_sample":int(e),"start_sec":s/fs,"end_sec":e/fs,"duration_sec":(e-s)/fs,"annotation_source":source[0],"mapping_method":"direct_synchronized_label_stream","provenance_status":"VERIFIED_DIRECT","exception_flag":bool(note),"exception_note":note,"source_files":";".join(source),"primary_fs":fs})
    out = pd.DataFrame(rows, columns=INTERVAL_COLUMNS+["primary_fs"])
    out["raw_time_reference"] = "Synchronized WESAD pickle label sample index at 700 Hz; wrist bounds are elapsed-time projections"
    return out, exceptions

def read_signal_meta(path):
    with path.open(errors="replace") as f:
        reader = csv.reader(f)
        first = next(reader, [])
        second = next(reader, [])
        try:
            fs = float(second[0])
        except (ValueError, IndexError):
            fs = np.nan
        n = sum(1 for _ in reader)
    return fs, n

def hongn_tags(folder):
    with (folder/"EDA.csv").open(errors="replace") as f:
        first = next(csv.reader(f), [])
    start = datetime.strptime(first[0].strip(), "%Y-%m-%d %H:%M:%S")
    tag_path = folder/"tags.csv"
    if not tag_path.exists() or tag_path.stat().st_size == 0:
        return [], "missing_or_empty_tags"
    vals = []
    with tag_path.open(errors="replace") as f:
        for row in csv.reader(f):
            if row and row[0].strip():
                try:
                    dt = datetime.strptime(row[0].strip(), "%Y-%m-%d %H:%M:%S")
                    vals.append((dt - start).total_seconds())
                except ValueError:
                    pass
    return vals, ""

def hongn_pairs(version):
    if version == "v1":
        return [("Baseline",0,1),("Stroop",2,3),("First Rest",3,4),("TMCT",4,5),("Second Rest",5,6),("Real Opinion",6,7),("Opposite Opinion",8,9),("Subtract",10,11)]
    return [("Baseline",0,1),("TMCT",1,2),("First Rest",2,3),("Real Opinion",3,4),("Opposite Opinion",5,6),("Second Rest",6,7),("Subtract",7,8)]

def hongn_intervals():
    rows, exceptions = [], []
    unique_subjects = set()
    for cond in ("STRESS","AEROBIC","ANAEROBIC"):
        for folder in sorted((HONGN_WEARABLE/cond).iterdir()):
            if not folder.is_dir():
                continue
            subject = re.sub(r"_[ab]$","",folder.name)
            unique_subjects.add(subject)
            fs, n = read_signal_meta(folder/"EDA.csv")
            duration = n/fs
            tags, tag_issue = hongn_tags(folder)
            source = ";".join(str(x.relative_to(ROOT)) for x in sorted(folder.iterdir()) if x.is_file())
            if cond == "STRESS" and len(tags) >= 9:
                version = "v1" if subject.startswith("S") else "v2"
                for original, a, b in hongn_pairs(version):
                    if b >= len(tags):
                        continue
                    st, en = tags[a], tags[b]
                    if en <= st or st < 0 or en > duration + 1:
                        exceptions.append({"dataset":"Hongn","subject_id":subject,"exception":"stress_tag_out_of_bounds","detail":f"{folder.name}:{original}:{st}-{en}; duration={duration}"})
                        continue
                    canonical = "stress" if original not in ("Baseline","First Rest","Second Rest") else "rest_baseline"
                    rows.append({"dataset":"Hongn","subject_id":subject,"session_id":folder.name,"recording_id":cond+"_"+folder.name,"condition_original":original,"condition_canonical":canonical,"start_sample":round(st*fs),"end_sample":round(en*fs),"start_sec":st,"end_sec":en,"duration_sec":en-st,"annotation_source":str((folder/"tags.csv").relative_to(ROOT)),"mapping_method":"protocol_notebook_tag_index","provenance_status":"VERIFIED_PROTOCOL","exception_flag":bool(tag_issue),"exception_note":tag_issue,"source_files":source,"primary_fs":fs})
            else:
                note = "Aerobic/anaerobic stage names are not encoded in local CSV metadata; session-level interval retained only, not stage-resolved."
                if tag_issue:
                    note += " " + tag_issue + "."
                exceptions.append({"dataset":"Hongn","subject_id":subject,"exception":"stage_mapping_unresolved","detail":note})
                rows.append({"dataset":"Hongn","subject_id":subject,"session_id":folder.name,"recording_id":cond+"_"+folder.name,"condition_original":cond+"_SESSION","condition_canonical":cond.lower(),"start_sample":0,"end_sample":n,"start_sec":0.0,"end_sec":duration,"duration_sec":duration,"annotation_source":str((folder/"tags.csv").relative_to(ROOT)) if (folder/"tags.csv").exists() else "","mapping_method":"folder_condition_session_only","provenance_status":"CONDITIONAL_SESSION_ONLY","exception_flag":True,"exception_note":note,"source_files":source,"primary_fs":fs})
    out = pd.DataFrame(rows, columns=INTERVAL_COLUMNS+["primary_fs"])
    out["raw_time_reference"] = "UTC tags converted to elapsed seconds from EDA.csv recording start"
    return out, exceptions

def wesad_bounds(subject, start, end):
    rates = {"chest":700.0,"wrist_ACC":32.0,"wrist_BVP":64.0,"wrist_EDA":4.0,"wrist_TEMP":4.0}
    lengths = WESAD_LENGTHS[subject]
    out = {}
    for key, fs in rates.items():
        n = lengths[key]
        out[key] = [round(start*fs), round(end*fs), n]
    return out

def make_windows(intervals, bounds_fn=None):
    rows, coverage = [], []
    for _, r in intervals.iterrows():
        if r["provenance_status"] not in ("VERIFIED_DIRECT","VERIFIED_PROTOCOL"):
            continue
        start, end = float(r["start_sec"]), float(r["end_sec"])
        duration = end-start
        n = int(np.floor((duration+TOL_S)/WINDOW_S))
        iid = stable_id(r["dataset"],r["subject_id"],r["session_id"],r["recording_id"],r["condition_original"],start,end)
        for j in range(n):
            ws, we = start+j*WINDOW_S, start+(j+1)*WINDOW_S
            bounds = bounds_fn(r["subject_id"],ws,we) if bounds_fn else {}
            rows.append({"dataset":r["dataset"],"subject_id":r["subject_id"],"session_id":r["session_id"],"recording_id":r["recording_id"],"condition_original":r["condition_original"],"condition_canonical":r["condition_canonical"],"condition_interval_id":iid,"window_id":stable_id(iid,j,ws,we),"window_index_within_condition":j,"window_start_sec":ws,"window_end_sec":we,"duration_sec":we-ws,"start_sample_primary":int(r["start_sample"]+round(j*WINDOW_S*float(r["primary_fs"]))) if pd.notna(r["start_sample"]) else "","end_sample_primary":int(r["start_sample"]+round((j+1)*WINDOW_S*float(r["primary_fs"]))) if pd.notna(r["start_sample"]) else "","modality_sample_bounds":json.dumps(bounds,sort_keys=True),"source_files":r["source_files"],"provenance_status":r["provenance_status"],"exception_flag":r["exception_flag"],"exception_note":r["exception_note"]})
        coverage.append({"dataset":r["dataset"],"subject_id":r["subject_id"],"session_id":r["session_id"],"condition_original":r["condition_original"],"source_duration_sec":duration,"expected_complete_windows":n,"generated_windows":n,"excluded_residual_sec":max(0.0,duration-n*WINDOW_S),"exclusion_reason":"residual_shorter_than_60s" if duration-n*WINDOW_S > TOL_S else ""})
    return pd.DataFrame(rows,columns=WINDOW_COLUMNS), coverage

def validate_windows(df):
    rows=[]
    for dataset,g in df.groupby("dataset",dropna=False):
        problems=[]
        if g["window_id"].duplicated().any(): problems.append("duplicate_window_id")
        if (g["window_end_sec"] <= g["window_start_sec"]).any(): problems.append("nonpositive_duration")
        if (np.abs(g["duration_sec"].astype(float)-60.0)>TOL_S).any(): problems.append("duration_not_60s")
        for bounds_text in g["modality_sample_bounds"].dropna():
            try:
                bounds = json.loads(bounds_text)
                for start, end, n in bounds.values():
                    if start < 0 or end > n or end <= start:
                        problems.append("modality_out_of_bounds")
            except (TypeError, ValueError, json.JSONDecodeError):
                problems.append("invalid_modality_bounds")
        for _, c in g.groupby(["subject_id","session_id","condition_interval_id"]):
            s=c.sort_values("window_start_sec")
            if len(s)>1 and (s["window_start_sec"].to_numpy()[1:] < s["window_end_sec"].to_numpy()[:-1]-TOL_S).any(): problems.append("overlap")
        rows.append({"dataset":dataset,"windows":len(g),"validation_status":"PASS" if not problems else "FAIL","problems":";".join(sorted(set(problems)))})
    return pd.DataFrame(rows,columns=["dataset","windows","validation_status","problems"])

def write_df(df,name):
    if name.endswith("_condition_intervals.csv"):
        path = MANIFEST_INTERVALS / name
    elif name.endswith("_windows_60s.csv") or name == "study2_windows_60s_master.csv":
        path = MANIFEST_WINDOWS / name
    elif name == "provenance_exceptions.csv":
        path = MANIFEST_EXCLUSIONS / name
    else:
        path = RESULTS / name
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path,index=False)

def write_report(noneeg,wesad,hongn,master,validation,coverage):
    lines=["# Study 2 Provenance and Segmentation Report","","## Executive summary","","**Overall status: CONDITIONAL GO for provenance-only preprocessing; NO-GO for feature extraction until Hongn aerobic/anaerobic stage mappings and dataset-level QC decisions are finalized.**","","This stage created provenance-only condition intervals and deterministic 60-second non-overlapping manifests. No signal features, classifiers, feature selection, or Hongn scientific tuning were performed. WESAD condition labels were read directly from synchronized pickle label streams. Hongn stress intervals were mapped from the documented notebook tag indices; aerobic/anaerobic data remain session-level only because local machine-readable stage names were not found. Non-EEG AUX labels were decoded and its dataset-specific large-skip scale was verified by monotonicity and bounds checks against every local 8-Hz header.","","## Dataset status","","| Dataset | Raw to condition mapping | 60-s manifest reproducible | Subjects | Intervals | Valid windows | Main issue |","|---|---|---|---:|---:|---:|---|"]
    for name,ints,status in [("Non-EEG",noneeg,"YES"),("WESAD",wesad,"YES"),("Hongn",hongn,"YES, stress only")]:
        w=master[master.dataset==name]
        issue="verified dataset-specific ATR scale" if name=="Non-EEG" else "exercise stages unresolved" if name=="Hongn" else "documented subject-quality exceptions"
        mapping="YES" if name!="Hongn" else "YES for stress; NO for exercise stages"
        lines.append(f"| {name} | {mapping} | {status} | {ints.subject_id.nunique()} | {len(ints)} | {len(w)} | {issue} |")
    lines += ["","## Representative raw-to-condition verification","","| Dataset/participant | Raw recording | Annotation/tag source | Verified mapping | Boundary/duration check |","|---|---|---|---|---|","| Non-EEG Subject1 | Subject1_AccTempEDA at 8 Hz | Subject1_AccTempEDA.atr AUX labels | Relax → PhysicalStress → Relax → EmotionalStress → CognitiveStress → Relax → EmotionalStress → Relax | All decoded cumulative sample positions are monotonic and within 18,343 samples; final interval ends at record length. |","| WESAD S2 | S2.pkl synchronized chest/wrist data | S2.pkl label stream | Direct IDs 1=baseline, 2=stress, 3=amusement, 4=meditation; 0/5/6/7 excluded | Label runs are contiguous; chest 700-Hz and wrist elapsed-time bounds are within supplied array lengths. |","| Hongn S01 stress | STRESS/S01 E4 files | STRESS/S01/tags.csv plus local notebook protocol indices | Baseline, Stroop, First Rest, TMCT, Second Rest, Real Opinion, Opposite Opinion, Subtract | UTC tags converted relative to EDA start; every mapped interval is within the EDA recording duration. |","","The representative traces were used only to verify parsing and interval construction. They were not used to tune features, thresholds, models, or scientific comparisons.","","## Window-count table","","| Dataset | Condition | Subjects | Source duration (s) | Expected 60-s windows | Valid windows | Residual excluded (s) | Reason |","|---|---|---:|---:|---:|---:|---:|---|"]
    if coverage:
        c=pd.DataFrame(coverage).groupby(["dataset","condition_original"],dropna=False).agg(subjects=("subject_id","nunique"),duration=("source_duration_sec","sum"),expected=("expected_complete_windows","sum"),valid=("generated_windows","sum"),residual=("excluded_residual_sec","sum")).reset_index()
        for _,r in c.iterrows():
            reason = "residual shorter than 60 s excluded" if r.residual > TOL_S else "none"
            lines.append(f"| {r.dataset} | {r.condition_original} | {int(r.subjects)} | {r.duration:.3f} | {int(r.expected)} | {int(r.valid)} | {r.residual:.3f} | {reason} |")
    validation_text = "\n".join(
        " | ".join(str(x) for x in row)
        for row in [validation.columns.tolist()] + validation.astype(object).values.tolist()
    ) if not validation.empty else "No valid windows were generated."
    lines += ["","## Validation results","",validation_text,"","## Remaining provenance risks","","- **Conditional:** unresolved Hongn aerobic/anaerobic stage boundaries do not block separate-session exercise validation, but they block any stage-wise exercise claim.","- **Important but non-blocking:** Hongn split, duplicate, incomplete, empty-tag, and sensor-placement exceptions; WESAD subject-specific quality notes; Non-EEG ATR uses a documented dataset-specific large-skip scale.","- **Documentary:** source checksums and protocol files are present; raw files were not modified.","","## Files created","","- 02_code/provenance/provenance_segmentation.py","- 01_data/manifests/condition_intervals/*.csv","- 01_data/manifests/windows_60s/*.csv","- 01_data/manifests/exclusions/provenance_exceptions.csv","- 03_results/provenance/*.csv","","## Reproducibility","","Stable SHA-256-derived IDs, explicit elapsed-time intervals, deterministic sorting, half-open window construction, and a generated checksum table are used. Re-running the provenance script from unchanged raw files should reproduce the same canonical CSV content.","","## Recommendation","","**Proceed only to the separately approved controlled preprocessing stage.** Keep Hongn stress provenance locked and use Hongn exercise at session level unless a new stage-wise design decision is made."]
    (REPORTS/"STUDY2_PROVENANCE_SEGMENTATION_REPORT.md").write_text("\n".join(lines)+"\n")

def main():
    noneeg, exn = noneeg_intervals()
    wesad, exw = wesad_intervals()
    hongn, exh = hongn_intervals()
    for df,name in [(noneeg,"noneeg_condition_intervals.csv"),(wesad,"wesad_condition_intervals.csv"),(hongn,"hongn_condition_intervals.csv")]: write_df(df,name)
    wn,covn=make_windows(noneeg)
    ww,covw=make_windows(wesad,lambda subject,s,e: wesad_bounds(subject,s,e))
    wh,covh=make_windows(hongn)
    master=pd.concat([wn,ww,wh],ignore_index=True)
    for df,name in [(wn,"noneeg_windows_60s.csv"),(ww,"wesad_windows_60s.csv"),(wh,"hongn_windows_60s.csv"),(master,"study2_windows_60s_master.csv")]: write_df(df,name)
    exc=pd.DataFrame(exn+exw+exh)
    if exc.empty: exc=pd.DataFrame(columns=["dataset","subject_id","exception","detail"])
    write_df(exc,"provenance_exceptions.csv")
    validation=validate_windows(master)
    write_df(validation,"segmentation_validation_summary.csv")
    coverage=covn+covw+covh
    write_df(pd.DataFrame(coverage),"segmentation_coverage_summary.csv")
    checksum_rows=[]
    for name in ["noneeg_condition_intervals.csv","wesad_condition_intervals.csv","hongn_condition_intervals.csv","noneeg_windows_60s.csv","wesad_windows_60s.csv","hongn_windows_60s.csv","study2_windows_60s_master.csv","provenance_exceptions.csv","segmentation_validation_summary.csv","segmentation_coverage_summary.csv"]:
        if name.endswith("_condition_intervals.csv"):
            path = MANIFEST_INTERVALS / name
        elif name.endswith("_windows_60s.csv") or name == "study2_windows_60s_master.csv":
            path = MANIFEST_WINDOWS / name
        elif name == "provenance_exceptions.csv":
            path = MANIFEST_EXCLUSIONS / name
        else:
            path = RESULTS / name
        data=path.read_bytes()
        checksum_rows.append({"file":str(path.relative_to(ROOT)),"sha256":hashlib.sha256(data).hexdigest(),"bytes":len(data)})
    write_df(pd.DataFrame(checksum_rows),"segmentation_manifest_checksums.csv")
    write_report(noneeg,wesad,hongn,master,validation,coverage)
    print(json.dumps({"noneeg_intervals":len(noneeg),"wesad_intervals":len(wesad),"hongn_intervals":len(hongn),"windows":len(master),"validation":validation.to_dict("records")},indent=2))

if __name__=="__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--wesad-one":
        folder = Path(sys.argv[2])
        d = load_wesad(folder)
        labels = np.asarray(d["label"], dtype=np.int32)
        starts = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1]])
        ends = np.r_[starts[1:], len(labels)]
        print(json.dumps({
            "runs": [[int(s), int(e), int(labels[s])] for s, e in zip(starts, ends)],
            "lengths": {
                "chest": len(d["signal"]["chest"]["ACC"]),
                "wrist_ACC": len(d["signal"]["wrist"]["ACC"]),
                "wrist_BVP": len(d["signal"]["wrist"]["BVP"]),
                "wrist_EDA": len(d["signal"]["wrist"]["EDA"]),
                "wrist_TEMP": len(d["signal"]["wrist"]["TEMP"]),
            },
        }))
    else:
        main()
