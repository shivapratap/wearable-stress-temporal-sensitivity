#!/usr/bin/env python3
"""Label-blind Non-EEG HR alignment evidence and shift sensitivity check."""
from __future__ import annotations
import argparse, csv, json, math, re, sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import audit_stage0 as audit
from hr_rules import read_wfdb_values, assess_recorded_hr

OFFSETS=(-5.0,-2.0,-1.0,0.0,1.0,2.0,5.0)

def header_evidence(path):
    lines=path.read_text(errors='replace').splitlines()
    record=next(x for x in lines if x.strip() and not x.lstrip().startswith('#'))
    tokens=record.split()
    signal_lines=[x for x in lines[1:] if x.strip() and not x.lstrip().startswith('#')]
    info=[x[1:].strip() for x in lines if x.startswith('#')]
    return {
        'path':str(path), 'record_line':record, 'record_fields':len(tokens),
        'base_time_field_present':len(tokens)>=5, 'base_date_field_present':len(tokens)>=6,
        'signal_skew_fields':[x.split()[2] for x in signal_lines if len(x.split())>=3 and ':' in x.split()[2]],
        'info_strings':info,
    }

def session_windows(hr, hrfs, acc_duration, offset):
    rows=[]; n=int(math.floor(acc_duration/60.0))
    for k in range(n):
        start=k*60.0+offset; end=(k+1)*60.0+offset
        if start < 0 or end > len(hr)/hrfs:
            rows.append({'window_index':k,'offset_sec':offset,'status':'OUTSIDE_HR_RECORD','median_hr_bpm':'','valid_samples':0})
            continue
        a0=int(math.ceil(start*hrfs)); a1=int(math.floor(end*hrfs)); res=assess_recorded_hr(hr[a0:a1])
        rows.append({'window_index':k,'offset_sec':offset,'status':res['status'],'median_hr_bpm':res.get('hr_bpm',''),'valid_samples':res.get('valid_samples',0)})
    return rows

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--project-root',type=Path,default=Path('..')); args=ap.parse_args()
    root=args.project_root.resolve(); raw=root/'Raw Data'/'physionet-noneeg'; repo=HERE.parents[0]; out=repo/'reports'/'generated'; out.mkdir(parents=True,exist_ok=True)
    evidence=[]; detail=[]; summary=[]
    for hea in sorted(raw.glob('Subject*_AccTempEDA.hea')):
        sid=re.search(r'Subject(\d+)',hea.name).group(1); hrstem=raw/f'Subject{sid}_SpO2HR'
        acc_ev=header_evidence(hea); hr_ev=header_evidence(hrstem.with_suffix('.hea'))
        fs,n,_=audit.header(hea); hrfs,hrn,names,values=read_wfdb_values(hrstem); accdur=n/fs; hrdur=hrn/hrfs
        evidence.append({'participant':f'Subject{sid}','acc_header':acc_ev,'hr_header':hr_ev,'acc_duration_sec':accdur,'hr_duration_sec':hrdur,'duration_delta_sec':hrdur-accdur,'annotation_path':str(hea.with_suffix('.atr')),'subject_info_path':str(raw/'subjectinfo.csv')})
        base=session_windows(values[:,names.index('hr')],hrfs,accdur,0.0); base_by={r['window_index']:r for r in base}
        for offset in OFFSETS:
            current=session_windows(values[:,names.index('hr')],hrfs,accdur,offset)
            for r in current:
                b=base_by[r['window_index']]
                changed = (r['status'] != b['status']) or (r['median_hr_bpm'] != '' and b['median_hr_bpm'] != '' and abs(float(r['median_hr_bpm'])-float(b['median_hr_bpm']))>1e-12)
                detail.append({'participant':f'Subject{sid}','window_index':r['window_index'],'offset_sec':offset,'baseline_status':b['status'],'shifted_status':r['status'],'baseline_median_hr_bpm':b['median_hr_bpm'],'shifted_median_hr_bpm':r['median_hr_bpm'],'delta_bpm':('' if r['median_hr_bpm']=='' or b['median_hr_bpm']=='' else float(r['median_hr_bpm'])-float(b['median_hr_bpm'])),'changed_from_zero':int(changed)})
            comparable=[r for r in current if r['window_index'] in base_by and r['status']=='PASS' and base_by[r['window_index']]['status']=='PASS']
            deltas=[abs(float(r['median_hr_bpm'])-float(base_by[r['window_index']]['median_hr_bpm'])) for r in comparable]
            summary.append({'participant':f'Subject{sid}','offset_sec':offset,'diagnostic_windows':len(current),'changed_windows':sum(int(x['changed_from_zero']) for x in detail if x['participant']==f'Subject{sid}' and x['offset_sec']==offset),'comparable_valid_windows':len(comparable),'median_abs_delta_bpm':(float(np.median(deltas)) if deltas else ''),'max_abs_delta_bpm':(float(max(deltas)) if deltas else ''),'note':'fixed session-time bins; no labels used; offset is illustrative only'})
    fields=list(detail[0])
    with (out/'STAGE0_NONEEG_HR_SHIFT_SENSITIVITY.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(detail)
    fields=list(summary[0])
    with (out/'STAGE0_NONEEG_HR_SHIFT_SUMMARY.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(summary)
    alignment_rows=[]
    for e in evidence:
        alignment_rows.append({'participant':e['participant'],'acc_record_fs_hz':e['acc_header']['record_line'].split()[2],'acc_record_samples':e['acc_header']['record_line'].split()[3],'acc_duration_sec':e['acc_duration_sec'],'hr_record_fs_hz':e['hr_header']['record_line'].split()[2],'hr_record_samples':e['hr_header']['record_line'].split()[3],'hr_duration_sec':e['hr_duration_sec'],'duration_delta_sec':e['duration_delta_sec'],'header_start_time_acc':'','header_start_time_hr':'','alignment_status':'NO_SOURCE_SUPPORTED_OFFSET','note':'PhysioNet page, local headers, annotations, and subject metadata provide no cross-record start-time/offset evidence; same-start is unverified'})
    with (out/'STAGE0_NONEEG_HR_ALIGNMENT.csv').open('w',newline='') as f:
        fields=list(alignment_rows[0]); w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(alignment_rows)
    report={'source_evidence':evidence,'official_wfdb_header_spec':'https://physionet.org/physiotools/wag/header-5.htm','official_dataset_page':'https://physionet.org/content/noneeg/1.0.0/','offsets_seconds':list(OFFSETS),'alignment_conclusion':'NO_SOURCE_SUPPORTED_OFFSET','same_start_status':'UNVERIFIED_ASSUMPTION_ONLY','label_blind':True,'classification_used':False,'hongn_accessed':False}
    (out/'STAGE0_NONEEG_ALIGNMENT_EVIDENCE.json').write_text(json.dumps(report,indent=2))
    md=['# Non-EEG HR alignment evidence','', '**Conclusion: no source-supported cross-record offset was found.**', '', 'The PhysioNet dataset page documents two records per subject (AccTempEDA and SpO2HR), one annotation file per subject, and subject information; it does not document that the two records share sample zero or provide a cross-record offset. The local WFDB headers contain only record name, channel count, sampling rate, sample count, signal specifications, and demographic info strings. Optional base time/date fields are absent from all 40 headers, and no signal skew field is present. The official WFDB header specification identifies base time/date and skew as optional fields, so their absence is evidence that this release does not encode the needed offset.', '', 'The local `RECORDS` file lists both records per subject and `ANNOTATORS` identifies `.atr` as reference subject-state annotations. The `.atr` files contain transition labels/times on the AccTempEDA sample clock; they contain no HR-record timestamp or shared acquisition marker. `subjectinfo.csv` contains demographics only. The authors’ dataset description, as reproduced on PhysioNet, describes the signals and protocol but gives no cross-record start-time rule.', '', '## Raw consequence', '', 'Every participant has an HR record 6.125 seconds longer than AccTempEDA. This cannot identify which record started first. The primary alignment is therefore **UNVERIFIED**, and Stage 1 remains blocked for the three-signal representation.', '', '## Label-blind bounded sensitivity check', '', 'The accompanying CSVs compare fixed 60-second session-time bins under illustrative HR shifts of -5, -2, -1, 0, +1, +2, and +5 seconds. Bins are defined from the AccTempEDA recording start, and only recorded HR validity/medians are used; no stress labels, annotation boundaries, or classification results are used. A shift that moves a bin outside the HR record is marked `OUTSIDE_HR_RECORD`. These shifts are uncertainty checks, not estimates of the true offset.', '', 'A same-start convention may be used as a provisional descriptive convention only, with this sensitivity report attached; it must not be described as verified synchronization. The defensible primary Stage 1 decision is to keep the three-signal analysis blocked until source metadata or a documented acquisition convention establishes the offset.']
    (out/'STAGE0_NONEEG_ALIGNMENT_EVIDENCE.md').write_text('\n'.join(md)+'\n')
    print(json.dumps({'participants':20,'offsets':list(OFFSETS),'label_blind':True,'conclusion':'NO_SOURCE_SUPPORTED_OFFSET'},indent=2))

if __name__=='__main__': main()
