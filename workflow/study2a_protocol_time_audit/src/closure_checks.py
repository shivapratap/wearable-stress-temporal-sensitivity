#!/usr/bin/env python3
"""Stage 0 closure checks; raw labels/annotations only, no windows or features."""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit_stage0 as a

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=Path, default=Path(".."))
    root = ap.parse_args().project_root.resolve()
    repo = HERE.parents[0]; wesad = root / "Raw Data" / "WESAD"; noneeg = root / "Raw Data" / "physionet-noneeg"
    rows, issues = [], []
    for folder in sorted(x for x in wesad.iterdir() if x.is_dir() and x.name.startswith("S")):
        meta = a.wesad_one(folder / f"{folder.name}.pkl")
        runs = [(s / 700, e / 700, a.WESAD_LABELS.get(code, f"unmapped_{code}")) for s, e, code in meta["label_runs"]]
        sensors = meta["arrays"]
        duration = {k: v["shape"][0] / ({"signal.chest":700,"signal.wrist.ACC":32,"signal.wrist.BVP":64,"signal.wrist.EDA":4,"signal.wrist.TEMP":4}.get(k, 700)) for k,v in sensors.items() if isinstance(v.get("shape"), list) and v["shape"]}
        for label in ("baseline", "stress"):
            hits = [(s,e) for s,e,x in runs if x == label]
            status = "PASS" if len(hits) == 1 and hits[0][1] <= min(duration.values()) + 1e-9 else "BLOCKED"
            if len(hits) != 1: issues.append(f"{folder.name}: expected one raw {label} interval, found {len(hits)}")
            if hits and hits[0][1] > min(duration.values()) + 1e-9: issues.append(f"{folder.name}: {label} exceeds a raw sensor duration")
            s,e = hits[0] if hits else ("", "")
            rows.append({"dataset":"WESAD","participant":folder.name,"primary_condition":label,"start_sec":s,"end_sec":e,"duration_sec":(e-s if hits else ""),"sensor_alignment":status,"missing_or_ambiguous":"" if hits and len(hits)==1 else "missing_or_ambiguous_label","note":"raw synchronized 700-Hz label stream; no boundary repair"})
    for hea in sorted(noneeg.glob("Subject*_AccTempEDA.hea")):
        sid = hea.stem.replace("Subject", "").replace("_AccTempEDA", "")
        fs,n,_ = a.header(hea); events = [(s,lab) for s,lab,_ in a.decode_atr(hea.with_suffix(".atr")) if lab]
        intervals=[]
        for i,(s,lab) in enumerate(events): intervals.append((s/fs,(events[i+1][0]/fs if i+1<len(events) else n/fs), a.NONEEG_LABELS.get(lab,"unmapped"), lab))
        relax=[x for x in intervals if x[2]=="relaxation"]; cog=[x for x in intervals if x[2]=="cognitive_stress"]
        for condition,hits in (("relaxation_1",relax[:1]),("cognitive_stress",cog)):
            valid = len(hits)==1 and hits[0][1] <= n/fs + 1e-9
            if not valid: issues.append(f"Subject{sid}: {condition} missing, ambiguous, or out of AccTempEDA bounds")
            s,e = hits[0][0:2] if hits else ("","")
            rows.append({"dataset":"Non-EEG","participant":f"Subject{sid}","primary_condition":condition,"start_sec":s,"end_sec":e,"duration_sec":(e-s if hits else ""),"sensor_alignment":"PASS" if valid else "BLOCKED","missing_or_ambiguous":"" if valid else "missing_or_ambiguous_label","note":"raw AccTempEDA .atr AUX annotation; first Relax label is Relaxation 1; no boundary repair"})
    out = repo / "reports" / "generated"; out.mkdir(parents=True, exist_ok=True)
    fields = ["dataset","participant","primary_condition","start_sec","end_sec","duration_sec","sensor_alignment","missing_or_ambiguous","note"]
    with (out/"STAGE0_PRIMARY_INTERVAL_CHECKS.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    (out/"STAGE0_CLOSURE_CHECKS.json").write_text(json.dumps({"overall":"PASS" if not issues else "BLOCKED","rows":len(rows),"issues":issues,"coordinate":"raw elapsed seconds from each recording start; WESAD label index/700, Non-EEG AccTempEDA sample/8","windows_created":False,"features_created":False,"classifiers_run":False,"hongn_accessed":False},indent=2))
    print(json.dumps({"overall":"PASS" if not issues else "BLOCKED","rows":len(rows),"issues":issues},indent=2))

if __name__ == "__main__": main()
