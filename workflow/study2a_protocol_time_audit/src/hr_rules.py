#!/usr/bin/env python3
"""Frozen, label-independent HR rules for Stage 0 quality auditing.

This module creates only QA summaries. It does not create the Stage 1 feature
table or any analysis-window manifest.
"""
from __future__ import annotations
import argparse, csv, json, math, struct, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit_stage0 as audit

FS_BVP = 64.0
LOW_HZ, HIGH_HZ = 0.5, 4.0
MIN_BPM, MAX_BPM = 30.0, 220.0
MIN_IBI, MAX_IBI = 60.0 / MAX_BPM, 60.0 / MIN_BPM
MIN_USABLE_SECONDS = 45.0
MIN_INTERVALS = 8
MIN_HR_SAMPLES = 45
RESERVED_CALIBRATION_WINDOWS = 3

class RuleError(ValueError): pass

def _poly_eval(coeffs, z):
    out = 0j
    for c in coeffs: out = out * z + c
    return out

def butter_bandpass_zeros_poles(fs=FS_BVP, order=3, low=LOW_HZ, high=HIGH_HZ):
    """Digital Butterworth band-pass design using only NumPy."""
    if not (0 < low < high < fs / 2): raise RuleError("invalid band-pass frequencies")
    w1, w2 = 2 * math.pi * low, 2 * math.pi * high
    bw, w0 = w2 - w1, math.sqrt(w1 * w2)
    poles = []
    for k in range(order):
        p = -math.sin(math.pi * (2 * k + 1) / (2 * order)) + 1j * math.cos(math.pi * (2 * k + 1) / (2 * order))
        roots = np.roots([1.0, -bw * p, w0 * w0])
        poles.extend(roots.tolist())
    # n zeros at s=0 and n zeros at infinity become z=+1 and z=-1.
    analog_zeros = [0j] * order
    digital_zeros = [(2 * fs + z) / (2 * fs - z) for z in analog_zeros] + [-1.0 + 0j] * order
    digital_poles = [(2 * fs + p) / (2 * fs - p) for p in poles]
    b = np.real_if_close(np.poly(digital_zeros)).astype(float)
    a = np.real_if_close(np.poly(digital_poles)).astype(float)
    center = 2 * math.pi * math.sqrt(low * high) / fs
    z = complex(math.cos(center), math.sin(center))
    gain = abs(_poly_eval(a, z) / _poly_eval(b, z))
    return b * gain, a

def _lfilter(b, a, x):
    y = np.zeros_like(x, dtype=float)
    a0 = a[0]
    for i in range(len(x)):
        value = b[0] * x[i]
        for j in range(1, min(len(b), i + 1)): value += b[j] * x[i - j]
        for j in range(1, min(len(a), i + 1)): value -= a[j] * y[i - j]
        y[i] = value / a0
    return y

def zero_phase_bandpass(x, fs=FS_BVP):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or len(x) < 128: raise RuleError("BVP segment is too short for zero-phase edge padding")
    if not np.all(np.isfinite(x)): raise RuleError("BVP contains non-finite samples")
    b, a = butter_bandpass_zeros_poles(fs)
    pad = min(3 * max(len(a), len(b)), len(x) - 1)
    if len(x) <= 2 * pad + 1: raise RuleError("BVP segment is too short after edge-padding requirement")
    left = 2 * x[0] - x[1:pad+1][::-1]
    right = 2 * x[-1] - x[-pad-1:-1][::-1]
    padded = np.concatenate([left, x, right])
    forward = _lfilter(b, a, padded)
    reverse = _lfilter(b, a, forward[::-1])[::-1]
    return reverse[pad:-pad]

def _mad(x): return float(np.median(np.abs(x - np.median(x))))

def _prominence(x, i):
    peak = x[i]
    left = i
    while left > 0 and x[left - 1] <= peak: left -= 1
    right = i
    while right + 1 < len(x) and x[right + 1] <= peak: right += 1
    return float(peak - max(np.min(x[left:i+1]), np.min(x[i:right+1])))

def detect_peaks(filtered, fs=FS_BVP):
    x = np.asarray(filtered, dtype=float)
    candidate = [i for i in range(1, len(x)-1) if x[i] > x[i-1] and x[i] >= x[i+1]]
    threshold = max(0.5 * _mad(x), 0.1 * (float(np.percentile(x, 75)) - float(np.percentile(x, 25))))
    candidate = [i for i in candidate if _prominence(x, i) >= threshold]
    distance = int(math.ceil(MIN_IBI * fs))
    accepted = []
    for i in sorted(candidate, key=lambda j: x[j], reverse=True):
        if all(abs(i - j) >= distance for j in accepted): accepted.append(i)
    return np.array(sorted(accepted), dtype=int), threshold

def assess_bvp_segment(segment, fs=FS_BVP):
    try: filtered = zero_phase_bandpass(segment, fs)
    except RuleError as exc: return {"status":"HR_INVALID_POOR_BVP", "hr_bpm":"", "accepted_intervals":0, "usable_seconds":0.0, "reason":str(exc)}
    peaks, threshold = detect_peaks(filtered, fs)
    ibis = np.diff(peaks) / fs
    valid = ibis[(ibis >= MIN_IBI) & (ibis <= MAX_IBI)]
    usable = float(np.sum(valid))
    if len(valid) < MIN_INTERVALS or usable < MIN_USABLE_SECONDS:
        return {"status":"HR_INVALID_POOR_BVP", "hr_bpm":"", "accepted_intervals":int(len(valid)), "usable_seconds":usable, "peak_count":int(len(peaks)), "prominence_threshold":threshold, "reason":"fewer than 8 accepted intervals or fewer than 45 seconds of accepted IBI coverage"}
    return {"status":"PASS", "hr_bpm":float(np.median(60.0 / valid)), "accepted_intervals":int(len(valid)), "usable_seconds":usable, "peak_count":int(len(peaks)), "prominence_threshold":threshold, "reason":""}

def assess_recorded_hr(values):
    values = np.asarray(values, dtype=float)
    valid = values[np.isfinite(values) & (values >= MIN_BPM) & (values <= MAX_BPM)]
    if len(valid) < MIN_HR_SAMPLES:
        return {"status":"HR_INVALID_MISSING_OR_IMPLAUSIBLE", "hr_bpm":"", "valid_samples":int(len(valid)), "reason":"fewer than 45 valid 1-Hz HR samples"}
    return {"status":"PASS", "hr_bpm":float(np.median(valid)), "valid_samples":int(len(valid)), "reason":""}

def read_wfdb_values(stem):
    fs, n, names = audit.header(stem.with_suffix(".hea"))
    lines = stem.with_suffix(".hea").read_text(errors="replace").splitlines()
    gains, baselines = [], []
    for line in lines[1:1+len(names)]:
        token = line.split()[2]
        gain, base = token.split("(")
        gains.append(float(gain)); baselines.append(float(base.split(")", 1)[0]))
    raw = np.fromfile(stem.with_suffix(".dat"), dtype="<i2").reshape(n, len(names))
    values = (raw - np.asarray(baselines)[None, :]) / np.asarray(gains)[None, :]
    return fs, n, names, values

def load_wesad_bvp(path):
    with path.open("rb") as f: obj = audit.MetaUnpickler(f, encoding="latin1").load()
    arrays = {k: v for k, v in audit.walk(obj)}
    arr = arrays[".signal.wrist.BVP"]
    if arr.raw is None: raise RuleError("BVP payload was not retained")
    bvp = np.frombuffer(arr.raw, dtype="<f8", count=arr.shape[0]).astype(float)
    label = arrays[".label"]
    vals = struct.unpack("<" + "i" * (len(label.raw) // 4), label.raw)
    runs, start = [], 0
    for i in range(1, len(vals) + 1):
        if i == len(vals) or vals[i] != vals[start]:
            runs.append((start, i, int(vals[start]))); start = i
    return bvp, runs

def synthetic_tests():
    t = np.arange(0, 60, 1/FS_BVP)
    tests = []
    for bpm in (60.0, 90.0):
        x = np.sin(2*np.pi*(bpm/60.0)*t) + 0.05*np.sin(2*np.pi*0.2*t)
        got = assess_bvp_segment(x)
        tests.append({"test":f"synthetic_{int(bpm)}bpm", "pass":got["status"]=="PASS" and abs(got["hr_bpm"]-bpm)<2.0, "result":got})
    x = np.sin(2*np.pi*t)
    x[int(20*FS_BVP):int(40*FS_BVP)] = 0
    got = assess_bvp_segment(x)
    tests.append({"test":"synthetic_rejected_gap", "pass":got["status"]!="PASS" and got["usable_seconds"] < 45, "result":got})
    try: zero_phase_bandpass(np.ones(100)); edge_pass = False
    except RuleError: edge_pass = True
    tests.append({"test":"short_segment_edge_guard", "pass":edge_pass})
    got = assess_recorded_hr(np.r_[np.full(45, 70.0), np.full(15, 250.0)])
    tests.append({"test":"recorded_hr_45_valid_samples", "pass":got["status"]=="PASS" and got["hr_bpm"]==70.0, "result":got})
    got = assess_recorded_hr(np.r_[np.full(44, 70.0), np.full(16, 250.0)])
    tests.append({"test":"recorded_hr_44_valid_samples", "pass":got["status"]!="PASS", "result":got})
    return tests

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--project-root",type=Path,default=Path("..")); args=ap.parse_args()
    root=args.project_root.resolve(); repo=HERE.parents[0]; tests=synthetic_tests(); rows=[]; alignment=[]
    for folder in sorted(x for x in (root/'Raw Data'/'WESAD').iterdir() if x.is_dir() and x.name.startswith('S')):
        bvp, runs=load_wesad_bvp(folder/(folder.name+'.pkl'))
        for start,end,code in runs:
            label=audit.WESAD_LABELS.get(code)
            if label not in ('baseline','stress'): continue
            s,e=int(start),int(end); total=max(0,(e-s)//int(60*700.0)); reserved=RESERVED_CALIBRATION_WINDOWS if label == 'baseline' else 0; scored=max(0,total-reserved); valid=0; reasons={}
            start_bvp = int(round((s / 700.0) * FS_BVP))
            for j in range(reserved,total):
                res=assess_bvp_segment(bvp[start_bvp+int(j*60*FS_BVP):start_bvp+int((j+1)*60*FS_BVP)])
                if res['status']=='PASS': valid+=1
                else: reasons[res['status']]=reasons.get(res['status'],0)+1
            rows.append({'dataset':'WESAD','participant':folder.name,'condition':label,'total_qa_segments':total,'reserved_calibration_segments':reserved,'scored_qa_segments':scored,'usable_scored_hr_segments':valid,'hr_status':'PASS' if valid>=1 else 'BLOCKED_NO_VALID_SCORED_WINDOW','invalid_reasons':json.dumps(reasons,sort_keys=True),'rule':'BVP 64 Hz; median HR bpm; no label tuning'})
    for hea in sorted((root/'Raw Data'/'physionet-noneeg').glob('Subject*_AccTempEDA.hea')):
        sid=hea.stem.replace('Subject','').replace('_AccTempEDA',''); fs,n,_=audit.header(hea); hrstem=hea.parent/f'Subject{sid}_SpO2HR'; hrfs,hrn,names,values=read_wfdb_values(hrstem)
        events=[(s,lab) for s,lab,_ in audit.decode_atr(hea.with_suffix('.atr')) if lab]; intervals=[]
        for i,(s,lab) in enumerate(events): intervals.append((s/fs,(events[i+1][0]/fs if i+1<len(events) else n/fs),audit.NONEEG_LABELS.get(lab)))
        for condition,hit in [('relaxation_1',next((x for x in intervals if x[2]=='relaxation'),None)),('cognitive_stress',next((x for x in intervals if x[2]=='cognitive_stress'),None))]:
            total=valid=0; reasons={}; reserved=RESERVED_CALIBRATION_WINDOWS if condition == 'relaxation_1' else 0
            if hit:
                start,end,_=hit; total=int((end-start)//60); scored=max(0,total-reserved)
                for j in range(reserved,total):
                    a0=int(math.floor((start+j*60)*hrfs)); a1=int(math.floor((start+(j+1)*60)*hrfs)); res=assess_recorded_hr(values[a0:a1, names.index('hr')])
                    if res['status']=='PASS': valid+=1
                    else: reasons[res['status']]=reasons.get(res['status'],0)+1
            else: scored=0
            rows.append({'dataset':'Non-EEG','participant':f'Subject{sid}','condition':condition,'total_qa_segments':total,'reserved_calibration_segments':reserved,'scored_qa_segments':scored,'usable_scored_hr_segments':valid,'hr_status':'PASS' if valid>=1 else 'BLOCKED_NO_VALID_SCORED_WINDOW','invalid_reasons':json.dumps(reasons,sort_keys=True),'rule':'recorded HR 1 Hz; median HR bpm; 30-220 bpm; >=45 valid samples'})
        accdur=n/fs; hrdur=hrn/hrfs
        alignment.append({'participant':f'Subject{sid}','acc_record_fs_hz':fs,'acc_record_samples':n,'acc_duration_sec':accdur,'hr_record_fs_hz':hrfs,'hr_record_samples':hrn,'hr_duration_sec':hrdur,'duration_delta_sec':hrdur-accdur,'header_start_time_acc':'','header_start_time_hr':'','alignment_status':'UNRESOLVED_NO_HEADER_START_TIME','note':'WFDB headers contain no absolute start-time field; relative zero alignment cannot be independently verified'})
    out=repo/'reports'/'generated'; out.mkdir(parents=True,exist_ok=True)
    with (out/'STAGE0_HR_AVAILABILITY.csv').open('w',newline='') as f:
        fields=list(rows[0]); w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    elig=[]
    for ds, rest, stress in [('WESAD','baseline','stress'),('Non-EEG','relaxation_1','cognitive_stress')]:
        for pid in sorted({r['participant'] for r in rows if r['dataset']==ds}):
            rr=next(r for r in rows if r['dataset']==ds and r['participant']==pid and r['condition']==rest); ss=next(r for r in rows if r['dataset']==ds and r['participant']==pid and r['condition']==stress)
            elig.append({'dataset':ds,'participant':pid,'rest_condition':rest,'rest_scored_valid_windows':rr['usable_scored_hr_segments'],'stress_condition':stress,'stress_scored_valid_windows':ss['usable_scored_hr_segments'],'retain_both_classes':str(int(rr['hr_status']=='PASS' and ss['hr_status']=='PASS')),'eligibility_rule':'>=1 valid scored window in each primary class'})
    with (out/'STAGE0_HR_PARTICIPANT_ELIGIBILITY.csv').open('w',newline='') as f:
        fields=list(elig[0]); w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(elig)
    with (out/'STAGE0_NONEEG_HR_ALIGNMENT.csv').open('w',newline='') as f:
        fields=list(alignment[0]); w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(alignment)
    summary={'synthetic_tests':tests,'all_synthetic_tests_pass':all(x['pass'] for x in tests),'availability_rows':len(rows),'participant_eligibility_rows':len(elig),'participants_retain_both_classes':sum(x['retain_both_classes']=='1' for x in elig),'noneeg_alignment_rows':len(alignment),'noneeg_alignment_status':'UNRESOLVED_NO_HEADER_START_TIME','qa_only':True,'windows_created':False,'features_created':False,'classifiers_run':False,'hongn_accessed':False}
    (out/'STAGE0_HR_GATE.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
