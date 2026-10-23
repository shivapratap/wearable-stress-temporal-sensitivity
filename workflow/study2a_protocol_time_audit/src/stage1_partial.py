#!/usr/bin/env python3
"""Build the alignment-independent Stage 1 window/EDA/temperature audit.

This script reads only original WESAD pickles and PhysioNet Non-EEG WFDB
records.  It intentionally does not read or insert HR, create a common HR
table, fit models, or use condition labels for any alignment decision.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, struct, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit_stage0 as audit
from hr_rules import read_wfdb_values

WINDOW_SEC = 60.0
RESERVED = 3
MIN_FINITE_FRACTION = 0.90

WESAD_FS = {"eda": 4.0, "temp": 4.0}
NONEEG_FS = {"eda": 8.0, "temp": 8.0}

FIELDS = [
    "window_id", "dataset", "participant", "block_id", "condition",
    "scoring_role", "start_sec", "end_sec", "source_interval_start_sec",
    "source_interval_end_sec", "annotation_fs_hz", "sensor_fs_hz",
    "annotation_start_sample", "annotation_end_sample", "sensor_start_sample",
    "sensor_end_sample",
]


def sha_id(*parts):
    return hashlib.sha256("|".join(str(x) for x in parts).encode()).hexdigest()[:20]


def load_wesad_arrays(path):
    with path.open("rb") as f:
        obj = audit.MetaUnpickler(f, encoding="latin1").load()
    arrays = {k: v for k, v in audit.walk(obj)}
    def arr(key, dtype="<f8"):
        x = arrays[key]
        if x.raw is None:
            raise RuntimeError(f"payload not retained for {key}")
        return np.frombuffer(x.raw, dtype=dtype, count=x.shape[0]).astype(float)
    label = arrays[".label"]
    labels = struct.unpack("<" + "i" * (len(label.raw) // 4), label.raw)
    runs, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            runs.append((start / 700.0, i / 700.0, int(labels[start])))
            start = i
    return arr(".signal.wrist.EDA"), arr(".signal.wrist.TEMP"), runs


def noneeg_intervals(folder, sid):
    hea = folder / f"Subject{sid}_AccTempEDA.hea"
    fs, n, _ = audit.header(hea)
    events = [(s / fs, label) for s, label, _ in audit.decode_atr(hea.with_suffix(".atr")) if label]
    out = []
    for i, (start, raw_label) in enumerate(events):
        end = events[i + 1][0] if i + 1 < len(events) else n / fs
        out.append((start, end, raw_label))
    return out


def condition_records(dataset, participant, intervals):
    occurrence = Counter()
    for start, end, raw in intervals:
        if dataset == "WESAD":
            condition = audit.WESAD_LABELS.get(raw, f"unmapped_{raw}")
            fs = 700.0
        else:
            condition = audit.NONEEG_LABELS.get(raw, "unmapped")
            fs = 8.0
        occurrence[condition] += 1
        if dataset == "WESAD":
            block = f"{condition}_{occurrence[condition]}"
        else:
            # Preserve protocol order; repeated Relax blocks remain distinct.
            block = f"{raw}_{occurrence[condition]}"
        yield {"start": start, "end": end, "raw": raw, "condition": condition,
               "block_id": block, "fs": fs}


def role(dataset, condition, j, block_id):
    if dataset == "WESAD" and condition == "baseline":
        return "calibration_baseline_reserved" if j < RESERVED else "primary_rest_scored"
    if dataset == "WESAD" and condition == "stress":
        return "primary_stress_scored"
    if dataset == "Non-EEG" and block_id == "Relax_1" and j < RESERVED:
        return "calibration_baseline_reserved"
    if dataset == "Non-EEG" and block_id == "Relax_1":
        return "primary_rest_scored"
    if dataset == "Non-EEG" and condition == "relaxation":
        return "recovery_diagnostic"
    if dataset == "Non-EEG" and condition == "cognitive_stress":
        return "primary_stress_scored"
    return "non_primary_diagnostic"


def build_windows(dataset, participant, intervals):
    windows, exclusions = [], []
    for rec in condition_records(dataset, participant, intervals):
        duration = rec["end"] - rec["start"]
        total = int(math.floor((duration + 1e-9) / WINDOW_SEC))
        for j in range(total):
            start = rec["start"] + j * WINDOW_SEC
            end = start + WINDOW_SEC
            r = role(dataset, rec["condition"], j, rec["block_id"])
            row = {
                "window_id": sha_id(dataset, participant, rec["block_id"], rec["condition"],
                                     f"{start:.9f}", f"{end:.9f}", r),
                "dataset": dataset, "participant": participant,
                "block_id": rec["block_id"], "condition": rec["condition"],
                "scoring_role": r, "start_sec": f"{start:.9f}", "end_sec": f"{end:.9f}",
                "source_interval_start_sec": f"{rec['start']:.9f}",
                "source_interval_end_sec": f"{rec['end']:.9f}",
                "annotation_fs_hz": f"{rec['fs']:.6f}",
                "sensor_fs_hz": f"{(4.0 if dataset == 'WESAD' else 8.0):.6f}",
                "annotation_start_sample": str(int(round(start * rec["fs"]))),
                "annotation_end_sample": str(int(round(end * rec["fs"]))),
                "sensor_start_sample": str(int(round(start * (4.0 if dataset == 'WESAD' else 8.0)))),
                "sensor_end_sample": str(int(round(end * (4.0 if dataset == 'WESAD' else 8.0)))),
            }
            windows.append(row)
        tail = duration - total * WINDOW_SEC
        if tail > 1e-6:
            exclusions.append({"dataset": dataset, "participant": participant,
                "block_id": rec["block_id"], "condition": rec["condition"],
                "interval_start_sec": f"{rec['start']:.9f}",
                "interval_end_sec": f"{rec['end']:.9f}",
                "tail_sec": f"{tail:.9f}", "reason": "INCOMPLETE_TAIL",
                "complete_windows": str(total)})
        if total == 0:
            exclusions.append({"dataset": dataset, "participant": participant,
                "block_id": rec["block_id"], "condition": rec["condition"],
                "interval_start_sec": f"{rec['start']:.9f}",
                "interval_end_sec": f"{rec['end']:.9f}",
                "tail_sec": f"{duration:.9f}", "reason": "NO_COMPLETE_60S_WINDOW",
                "complete_windows": "0"})
    return windows, exclusions


def channel_features(x, fs):
    finite = np.asarray(x, dtype=float)[np.isfinite(x)]
    if len(finite) == 0:
        return {}
    d = np.diff(finite)
    # First-difference features are derivatives with respect to time, not
    # per-native-sample increments.  Multiplication by fs gives units per s
    # for both the 4-Hz WESAD and 8-Hz Non-EEG streams.
    derivative = fs * d
    return {
        "mean": float(np.mean(finite)), "median": float(np.median(finite)),
        "std": float(np.std(finite, ddof=0)), "variance": float(np.var(finite, ddof=0)),
        "min": float(np.min(finite)), "max": float(np.max(finite)),
        "range": float(np.max(finite) - np.min(finite)),
        "rms": float(np.sqrt(np.mean(finite ** 2))),
        "mean_abs": float(np.mean(np.abs(finite))),
        "first_diff_mean": float(np.mean(derivative)) if len(derivative) else float("nan"),
        "first_diff_std": float(np.std(derivative, ddof=0)) if len(derivative) else float("nan"),
        "first_diff_mean_abs": float(np.mean(np.abs(derivative))) if len(derivative) else float("nan"),
    }


def extract_for_window(row, eda, temp, fs):
    s = int(round(float(row["start_sec"]) * fs)); e = int(round(float(row["end_sec"]) * fs))
    result = {"window_id": row["window_id"], "dataset": row["dataset"],
              "participant": row["participant"], "block_id": row["block_id"],
              "condition": row["condition"], "scoring_role": row["scoring_role"],
              "start_sec": row["start_sec"], "end_sec": row["end_sec"],
              "eda_sample_count": str(max(0, e - s)), "temp_sample_count": str(max(0, e - s)),
              "feature_status": "PASS", "feature_exclusion_reason": ""}
    for name, signal in (("eda", eda), ("temp", temp)):
        segment = np.asarray(signal[s:e], dtype=float)
        finite_fraction = float(np.isfinite(segment).mean()) if len(segment) else 0.0
        result[f"{name}_finite_fraction"] = f"{finite_fraction:.6f}"
        if len(segment) != int(round(WINDOW_SEC * fs)):
            result["feature_status"] = "EXCLUDED"
            result["feature_exclusion_reason"] = f"{name.upper()}_INCOMPLETE_SAMPLE_SLICE"
            continue
        if finite_fraction < MIN_FINITE_FRACTION or np.isfinite(segment).sum() < 2:
            result["feature_status"] = "EXCLUDED"
            result["feature_exclusion_reason"] = f"{name.upper()}_MISSING_OR_NONFINITE"
            continue
        for key, value in channel_features(segment, fs).items():
            result[f"{name}_{key}"] = f"{value:.12g}"
    return result


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--project-root", type=Path, default=Path("..")); args = ap.parse_args()
    root = args.project_root.resolve(); repo = HERE.parent
    wesad = root / "Raw Data" / "WESAD"; noneeg = root / "Raw Data" / "physionet-noneeg"
    out = repo / "manifests" / "generated"; report = repo / "reports" / "generated"
    windows, exclusions, features, representative = [], [], [], []
    arithmetic = []
    for folder in sorted(x for x in wesad.iterdir() if x.is_dir() and x.name.startswith("S")):
        eda, temp, intervals = load_wesad_arrays(folder / f"{folder.name}.pkl")
        ws, ex = build_windows("WESAD", folder.name, intervals); windows += ws; exclusions += ex
        for w in ws:
            f = extract_for_window(w, eda, temp, WESAD_FS["eda"]); features.append(f)
            if w["participant"] == "S2" and w["condition"] == "baseline" and w["scoring_role"] == "primary_rest_scored" and not representative:
                s4, e4 = int(float(w["start_sec"])*4), int(float(w["end_sec"])*4)
                direct_eda = eda[s4:e4]
                representative.append({"dataset": "WESAD", "participant": "S2", "window_id": w["window_id"],
                    "boundary_sample_start": int(round(float(w["start_sec"]) * 4)),
                    "boundary_sample_end": int(round(float(w["end_sec"]) * 4)),
                    "direct_formula_recomputed": True,
                    "eda_mean_matches": abs(float(f["eda_mean"]) - float(np.mean(direct_eda))) < 1e-9,
                    "eda_first_diff_per_second_matches": abs(float(f["eda_first_diff_mean"]) - float(np.mean(4.0*np.diff(direct_eda)))) < 1e-12})
    for hea in sorted(noneeg.glob("Subject*_AccTempEDA.hea")):
        sid = hea.stem.replace("Subject", "").replace("_AccTempEDA", ""); participant = f"Subject{sid}"
        fs, _, names, values = read_wfdb_values(hea.with_suffix(""))
        eda = values[:, names.index("EDA")]; temp = values[:, names.index("temp")]
        ws, ex = build_windows("Non-EEG", participant, noneeg_intervals(noneeg, sid)); windows += ws; exclusions += ex
        for w in ws:
            f = extract_for_window(w, eda, temp, fs); features.append(f)
            if participant == "Subject1" and w["condition"] == "relaxation" and w["scoring_role"] == "recovery_diagnostic" and len(representative) < 2:
                s = int(round(float(w["start_sec"]) * fs)); e = int(round(float(w["end_sec"]) * fs))
                direct_eda = eda[s:e]
                representative.append({"dataset": "Non-EEG", "participant": participant, "window_id": w["window_id"],
                    "boundary_sample_start": s, "boundary_sample_end": e,
                    "direct_formula_recomputed": True,
                    "eda_mean_matches": abs(float(f["eda_mean"]) - float(np.mean(direct_eda))) < 1e-9,
                    "eda_first_diff_per_second_matches": abs(float(f["eda_first_diff_mean"]) - float(np.mean(fs*np.diff(direct_eda)))) < 1e-12})
        for rec in noneeg_intervals(noneeg, sid):
            if rec[2] == "Relax":
                duration = rec[1] - rec[0]; total = int(math.floor((duration + 1e-9) / 60))
                arithmetic.append({"dataset": "Non-EEG", "participant": participant,
                    "relax1_duration_sec": f"{duration:.6f}", "total_complete_60s": total,
                    "reserved_windows": min(RESERVED, total), "scored_windows": max(0, total - RESERVED),
                    "remainder_sec": f"{duration - total*60:.6f}"})
                break
    write_csv(out / "STAGE1_WINDOW_MANIFEST.csv", windows, FIELDS)
    write_csv(out / "STAGE1_WINDOW_EXCLUSIONS.csv", exclusions,
              ["dataset", "participant", "block_id", "condition", "interval_start_sec", "interval_end_sec", "tail_sec", "reason", "complete_windows"])
    feature_fields = ["window_id", "dataset", "participant", "block_id", "condition", "scoring_role", "start_sec", "end_sec", "eda_sample_count", "temp_sample_count", "eda_finite_fraction", "temp_finite_fraction", "feature_status", "feature_exclusion_reason"]
    for c in ("eda", "temp"):
        for stat in ("mean", "median", "std", "variance", "min", "max", "range", "rms", "mean_abs", "first_diff_mean", "first_diff_std", "first_diff_mean_abs"):
            feature_fields.append(f"{c}_{stat}")
    write_csv(out / "STAGE1_EDA_TEMP_FEATURES_PARTIAL.csv", features, feature_fields)
    counts = Counter((r["dataset"], r["participant"], r["condition"], r["scoring_role"]) for r in windows)
    valid = Counter((r["dataset"], r["participant"], r["condition"], r["scoring_role"]) for r in features if r["feature_status"] == "PASS")
    count_rows = []
    for key in sorted(counts):
        count_rows.append(dict(zip(["dataset", "participant", "condition", "scoring_role"], key),
            manifest_windows=counts[key], feature_eligible_windows=valid[key],
            excluded_for_signal_quality=counts[key] - valid[key]))
    write_csv(out / "STAGE1_WINDOW_COUNTS.csv", count_rows,
              ["dataset", "participant", "condition", "scoring_role", "manifest_windows", "feature_eligible_windows", "excluded_for_signal_quality"])
    write_csv(out / "STAGE0_NONEEG_RELAX1_ARITHMETIC.csv", arithmetic,
              ["dataset", "participant", "relax1_duration_sec", "total_complete_60s", "reserved_windows", "scored_windows", "remainder_sec"])
    (report / "STAGE1_REPRESENTATIVE_CHECKS.json").write_text(json.dumps({"checks": representative, "hr_included": False}, indent=2) + "\n")
    summary = {"manifest_windows": len(windows), "exclusion_records": len(exclusions), "feature_rows": len(features),
               "feature_pass": sum(r["feature_status"] == "PASS" for r in features),
               "datasets": Counter(r["dataset"] for r in windows),
               "relax1_total": sum(r["total_complete_60s"] for r in arithmetic),
               "relax1_reserved": sum(r["reserved_windows"] for r in arithmetic),
               "relax1_scored": sum(r["scored_windows"] for r in arithmetic)}
    (report / "STAGE1_PARTIAL_SUMMARY.json").write_text(json.dumps(summary, indent=2, default=dict) + "\n")
    print(json.dumps(summary, indent=2, default=dict))


if __name__ == "__main__": main()
