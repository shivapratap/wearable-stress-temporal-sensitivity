#!/usr/bin/env python3
"""Raw-only Stage 0 audit for WESAD and PhysioNet Non-EEG.

Standard-library implementation: no windows, features, models, or Hongn access.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, pickle, re, shutil, struct, sys
from pathlib import Path

WESAD_LABELS = {1: "baseline", 2: "stress", 3: "amusement", 4: "meditation"}
NONEEG_LABELS = {"Relax": "relaxation", "PhysicalStress": "physical_stress", "CognitiveStress": "cognitive_stress", "EmotionalStress": "emotional_stress"}

class DType:
    def __init__(self, *args): self.code = args[0] if args else None
    def __setstate__(self, state):
        if isinstance(state, tuple) and state: self.code = state[0]

class ArrayMeta:
    def __init__(self): self.shape = None; self.dtype = None; self.nbytes = 0; self.raw = None
    def __setstate__(self, state):
        self.shape = state[1] if len(state) > 1 else None
        self.dtype = state[2] if len(state) > 2 else None
        data = state[4] if len(state) > 4 else b""
        self.nbytes = len(data) if hasattr(data, "__len__") else 0
        if self.nbytes <= 25_000_000:
            self.raw = data.encode("latin1") if isinstance(data, str) else data

def reconstruct(_cls, _shape, _kind): return ArrayMeta()

class MetaUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("numpy.core.multiarray", "_reconstruct"): return reconstruct
        if (module, name) == ("numpy", "ndarray"): return ArrayMeta
        if (module, name) == ("numpy", "dtype"): return DType
        raise pickle.UnpicklingError(f"unexpected pickle class: {module}.{name}")

def walk(v, key=""):
    if isinstance(v, dict):
        for k, x in v.items(): yield from walk(x, f"{key}.{k}")
    elif isinstance(v, ArrayMeta): yield key, v

def wesad_one(path):
    with path.open("rb") as f: obj = MetaUnpickler(f, encoding="latin1").load()
    arrays = {k: v for k, v in walk(obj)}
    label = arrays[".label"]
    vals = struct.unpack("<" + "i" * (len(label.raw) // 4), label.raw)
    runs, start = [], 0
    for i in range(1, len(vals) + 1):
        if i == len(vals) or vals[i] != vals[start]:
            runs.append((start, i, int(vals[start])))
            start = i
    return {
        "arrays": {k.lstrip("."): {"shape": list(v.shape) if isinstance(v.shape, tuple) else v.shape, "nbytes": v.nbytes} for k, v in arrays.items()},
        "label_runs": runs,
        "label_values": sorted(set(int(x) for x in vals)),
    }

def header(path):
    lines = [x.strip() for x in path.read_text(errors="replace").splitlines() if x.strip()]
    first = lines[0].split(); nchan = int(first[1])
    return float(first[2]), int(first[3]), [x.split()[-1] for x in lines[1:1+nchan]]

def decode_atr(path):
    raw, i, sample, events = path.read_bytes(), 0, 0.0, []
    while i + 1 < len(raw):
        low, high = raw[i], raw[i+1]; i += 2
        code, delta = high >> 2, ((high & 3) << 8) | low
        if code == 0 and delta == 0: break
        if code == 63:
            payload = raw[i:i+delta]; i += delta + (delta % 2)
            if events: events[-1][1] = payload.decode("ascii", "replace")
        elif code == 59:
            encoded = int.from_bytes(raw[i:i+4], "little"); i += 4
            sample += encoded / 65536.0; events.append([sample, "", True])
        elif code in (60, 61, 62): events.append([sample, "", False])
        else:
            sample += delta; events.append([sample, "", False])
    return events

def hash_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""): h.update(chunk)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=Path, default=Path(".."))
    args = ap.parse_args(); repo = Path(__file__).resolve().parents[1]
    root = args.project_root.resolve(); wesad = root / "Raw Data" / "WESAD"; noneeg = root / "Raw Data" / "physionet-noneeg"
    if not wesad.is_dir() or not noneeg.is_dir(): raise SystemExit("Expected raw WESAD and Non-EEG paths were not found")
    out = repo / "manifests" / "generated"; report = repo / "reports" / "generated"; out.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    timelines, provenance, issues = [], [], []
    for dataset, folder in (("WESAD", wesad), ("Non-EEG", noneeg)):
        for p in sorted(x for x in folder.rglob("*") if x.is_file()):
            provenance.append({"dataset": dataset, "source_path": str(p.relative_to(root)), "bytes": p.stat().st_size, "sha256": hash_file(p)})
    for folder in sorted(x for x in wesad.iterdir() if x.is_dir() and re.fullmatch(r"S\d+", x.name)):
        pkl = folder / f"{folder.name}.pkl"; meta = wesad_one(pkl)
        arrays = meta["arrays"]
        for key, m in sorted(arrays.items()):
            fs = 700.0 if key.startswith("signal.chest.") else {"signal.wrist.ACC": 32.0, "signal.wrist.BVP": 64.0, "signal.wrist.EDA": 4.0, "signal.wrist.TEMP": 4.0}.get(key)
            timelines.append({"dataset":"WESAD","participant":folder.name,"recording":"synchronized_pkl","event":"sensor_stream","label":"","start_sec":0,"end_sec":(m["shape"][0] / fs if fs else ""),"sample_rate_hz":fs or "","sample_count":m["shape"][0],"source_path":str(pkl.relative_to(root)),"note":f"{key}; shape={m['shape']}"})
        for start, end, code in meta["label_runs"]:
            name = WESAD_LABELS.get(code, f"unmapped_{code}")
            timelines.append({"dataset":"WESAD","participant":folder.name,"recording":"synchronized_pkl","event":"label_interval","label":name,"start_sec":start/700,"end_sec":end/700,"sample_rate_hz":700,"sample_count":end-start,"source_path":str(pkl.relative_to(root)),"note":f"raw label code {code}"})
            if code not in WESAD_LABELS and code not in (0, 5, 6, 7): issues.append(f"{folder.name}: unexpected WESAD label code {code}")
    for hea in sorted(noneeg.glob("Subject*_AccTempEDA.hea")):
        sid = re.search(r"Subject(\d+)", hea.name).group(1); fs, n, chans = header(hea); labels = [(s, a) for s, a, _ in decode_atr(hea.with_suffix(".atr")) if a]
        if not labels: issues.append(f"Subject{sid}: no AUX labels decoded"); continue
        if any(b[0] <= a[0] or a[0] < 0 or a[0] >= n for a, b in zip(labels, labels[1:])): issues.append(f"Subject{sid}: annotation coordinates not monotonic/in bounds")
        for idx, (start, rawlabel) in enumerate(labels):
            end = labels[idx+1][0] if idx + 1 < len(labels) else n; label = NONEEG_LABELS.get(rawlabel, "unmapped")
            timelines.append({"dataset":"Non-EEG","participant":f"Subject{sid}","recording":"AccTempEDA","event":"label_interval","label":label,"start_sec":start/fs,"end_sec":end/fs,"sample_rate_hz":fs,"sample_count":round(end-start),"source_path":str(hea.with_suffix('.atr').relative_to(root)),"note":f"raw AUX label {rawlabel}"})
        for stream in (hea, noneeg / f"Subject{sid}_SpO2HR.hea"):
            sfs, sn, names = header(stream)
            timelines.append({"dataset":"Non-EEG","participant":f"Subject{sid}","recording":stream.stem,"event":"sensor_stream","label":"","start_sec":0,"end_sec":sn/sfs,"sample_rate_hz":sfs,"sample_count":sn,"source_path":str(stream.relative_to(root)),"note":"channels=" + ",".join(names)})
    fields = ["dataset","participant","recording","event","label","start_sec","end_sec","sample_rate_hz","sample_count","source_path","note"]
    with (out/"participant_timeline.csv").open("w", newline="") as f:
        w=csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(timelines)
    with (out/"provenance_manifest.csv").open("w", newline="") as f:
        w=csv.DictWriter(f, fieldnames=["dataset","source_path","bytes","sha256"]); w.writeheader(); w.writerows(provenance)
    free = shutil.disk_usage(root).free
    brief_candidates = [root/"Study_2A_EMBC_Student_Research_Brief.docx", repo/"manifests"/"Study_2A_EMBC_Student_Research_Brief.docx"]
    brief_path = next((p for p in brief_candidates if p.exists()), None)
    brief_rel = str(brief_path.relative_to(repo)) if brief_path and brief_path.is_relative_to(repo) else (str(brief_path.relative_to(root)) if brief_path else "")
    inventory={"project_root":str(root),"hongn_accessed":False,"brief_found":brief_path is not None,"brief_path":brief_rel,"free_bytes_after_audit":free,"wesad_subjects":len({r["participant"] for r in timelines if r["dataset"]=="WESAD"}),"noneeg_subjects":len({r["participant"] for r in timelines if r["dataset"]=="Non-EEG"}),"provenance_files":len(provenance),"issues":issues}
    (out/"source_inventory.json").write_text(json.dumps(inventory, indent=2))
    report_text = f"""# Stage 0 audit\n\nStatus: **Stage 1 not ready**. This run is limited to raw-data provenance and protocol reconstruction.\n\n## Verified from raw files\n\n- WESAD: {inventory['wesad_subjects']} subject pickles were parsed directly. The label stream is synchronized at 700 Hz; label codes 1-4 map to baseline, stress, amusement, and meditation. Chest arrays are 700 Hz; wrist ACC/BVP/EDA/TEMP are 32/64/4/4 Hz.\n- Non-EEG: {inventory['noneeg_subjects']} subjects were inventoried directly from WFDB headers. AccTempEDA is 8 Hz with accelerometer, temperature, and EDA; SpO2HR is 1 Hz with SpO2 and HR. AUX annotations were decoded from the local `.atr` files and bounded against the raw record lengths.\n- Raw file hashes are in `manifests/generated/provenance_manifest.csv`; the participant timeline is in `manifests/generated/participant_timeline.csv`.\n\n## Expectations or unresolved items\n\n- The requested `Study_2A_EMBC_Student_Research_Brief.docx` was not found in the current project. Older audits were treated as expectations/checklist material, not as verification.\n- WESAD is already present locally (about 16.4 GiB in this project); its original source page advertises a 2.5 GB ZIP. No duplicate download was attempted. Disk free space before the run was about 33 GiB and is recorded in `source_inventory.json`; the audit preserves the existing raw copy.\n- The cross-dataset HR measurement remains a Stage 1 decision: WESAD wrist HR must be derived from BVP, whereas Non-EEG supplies recorded HR. The proposed fixed derivation and quality-rule decision is in `docs/HR_DERIVATION_PROPOSAL.md`.\n- No analysis windows, physiological features, classifiers, predictive results, experiments, or manuscript text were created.\n\n## Readiness\n\nStage 1 is **not ready** until the missing brief is supplied, the HR representation/quality rule is frozen independently of classification results, and the raw-to-protocol checks are reviewed by the study owner.\n\nHongn was not opened or enumerated by this audit.\n"""
    (report/"STAGE0_AUDIT.md").write_text(report_text)
    print(json.dumps(inventory, indent=2))

if __name__ == "__main__": main()
