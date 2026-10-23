#!/usr/bin/env python3
"""Complete the frozen three-signal Stage 1 table and label-blind HR audit.

The Non-EEG HR convention is explicitly same-start and unverified.  This
script never estimates an offset, changes thresholds, or uses stress labels to
select one.  It writes one HR scalar only: median HR in bpm.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, re, struct, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit_stage0 as audit
from hr_rules import assess_bvp_segment, assess_recorded_hr, read_wfdb_values

OFFSETS = (-5.0, -2.0, -1.0, 1.0, 2.0, 5.0)
PRIMARY_ROLES = {"primary_rest_scored", "primary_stress_scored"}


def load_wesad(path):
    with path.open("rb") as f:
        obj = audit.MetaUnpickler(f, encoding="latin1").load()
    arrays = {k: v for k, v in audit.walk(obj)}
    def arr(key):
        x = arrays[key]
        if x.raw is None: raise RuntimeError(f"raw payload unavailable: {key}")
        return np.frombuffer(x.raw, dtype="<f8", count=x.shape[0]).astype(float)
    return arr(".signal.wrist.EDA"), arr(".signal.wrist.TEMP"), arr(".signal.wrist.BVP")


def hr_for_row(hr, fs, start, end, shift=0.0):
    """Apply the frozen recorded-HR rule to a session-time window."""
    a = int(math.ceil((start + shift) * fs - 1e-12))
    b = int(math.floor((end + shift) * fs + 1e-12))
    if a < 0 or b > len(hr) or b <= a:
        return {"status": "HR_INVALID_OUTSIDE_RECORD", "hr_bpm": "", "valid_samples": 0,
                "reason": "shifted window is outside the raw SpO2HR record"}
    return assess_recorded_hr(hr[a:b])


def source_meta(paths, root):
    paths = [Path(p) for p in paths]
    return ";".join(str(p.relative_to(root)) for p in paths), ";".join(audit.hash_file(p) for p in paths)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--project-root", type=Path, default=Path("..")); args = ap.parse_args()
    root = args.project_root.resolve(); repo = HERE.parent; gen = repo / "manifests" / "generated"; reports = repo / "reports" / "generated"
    manifest = list(csv.DictReader((gen / "STAGE1_WINDOW_MANIFEST.csv").open()))
    partial = {r["window_id"]: r for r in csv.DictReader((gen / "STAGE1_EDA_TEMP_FEATURES_PARTIAL.csv").open())}
    raw_w = root / "Raw Data" / "WESAD"; raw_n = root / "Raw Data" / "physionet-noneeg"
    grouped = defaultdict(list)
    for r in manifest: grouped[(r["dataset"], r["participant"])].append(r)
    signals = {}; provenance = {}
    for (dataset, participant), rows in grouped.items():
        if dataset == "WESAD":
            p = raw_w / participant / f"{participant}.pkl"; eda, temp, bvp = load_wesad(p)
            signals[(dataset, participant)] = (eda, temp, bvp, 64.0)
            provenance[(dataset, participant)] = source_meta([p], root)
        else:
            sid = participant.replace("Subject", ""); acc = raw_n / f"Subject{sid}_AccTempEDA"; hrstem = raw_n / f"Subject{sid}_SpO2HR"
            fs, _, names, values = read_wfdb_values(acc); hfs, _, hnames, hvalues = read_wfdb_values(hrstem)
            signals[(dataset, participant)] = (values[:, names.index("EDA")], values[:, names.index("temp")], hvalues[:, hnames.index("hr")], hfs)
            provenance[(dataset, participant)] = source_meta([acc.with_suffix(".hea"), acc.with_suffix(".dat"), acc.with_suffix(".atr"), hrstem.with_suffix(".hea"), hrstem.with_suffix(".dat")], root)

    table = []; primary_rows = []; rep = []
    for row in manifest:
        key = (row["dataset"], row["participant"]); eda, temp, hr, hrfs = signals[key]
        base = partial[row["window_id"]]
        start, end = float(row["start_sec"]), float(row["end_sec"])
        if row["dataset"] == "WESAD":
            s, e = int(round(start * 64.0)), int(round(end * 64.0)); h = assess_bvp_segment(hr[s:e], 64.0)
            h_reason = h.get("reason", "")
        else:
            h = hr_for_row(hr, hrfs, start, end, 0.0); h_reason = h.get("reason", "")
        eda_ok = base.get("feature_status") == "PASS" and base.get("eda_mean", "") != ""
        temp_ok = base.get("feature_status") == "PASS" and base.get("temp_mean", "") != ""
        hr_ok = h.get("status") == "PASS"
        score_ok = row["scoring_role"] in PRIMARY_ROLES
        source_paths, source_hashes = provenance[key]
        out = {"window_id": row["window_id"], "dataset": row["dataset"], "participant": row["participant"],
               "block_id": row["block_id"], "condition": row["condition"], "scoring_role": row["scoring_role"],
               "start_sec": row["start_sec"], "end_sec": row["end_sec"], "scoring_included": int(score_ok),
               "eda_valid": int(eda_ok), "temp_valid": int(temp_ok), "hr_valid": int(hr_ok),
               "all_three_valid": int(eda_ok and temp_ok and hr_ok),
               "eda_exclusion_reason": "" if eda_ok else "EDA_MISSING_OR_QUALITY_FAILURE",
               "temp_exclusion_reason": "" if temp_ok else "TEMP_MISSING_OR_QUALITY_FAILURE",
               "hr_exclusion_reason": "" if hr_ok else h_reason,
               "hr_median_bpm": (f"{float(h['hr_bpm']):.12g}" if hr_ok else ""),
               "hr_alignment_convention": ("NATIVE_WESAD_ELAPSED_TIME" if row["dataset"] == "WESAD" else "NONEEG_SAME_START_UNVERIFIED"),
               "hr_alignment_shift_sec": "0", "raw_source_paths": source_paths, "raw_source_sha256": source_hashes}
        for channel in ("eda", "temp"):
            for stat in ("mean", "median", "std", "variance", "min", "max", "range", "rms", "mean_abs", "first_diff_mean", "first_diff_std", "first_diff_mean_abs"):
                out[f"{channel}_{stat}"] = base.get(f"{channel}_{stat}", "")
        table.append(out)
        if score_ok: primary_rows.append(out)
        if row["dataset"] == "WESAD" and row["participant"] == "S2" and row["condition"] == "baseline" and row["scoring_role"] == "primary_rest_scored" and not rep:
            rep.append({"dataset": "WESAD", "participant": "S2", "window_id": row["window_id"], "hr_status": h["status"], "hr_median_bpm": out["hr_median_bpm"], "raw_recomputed": True, "rule": "src/hr_rules.py assess_bvp_segment"})
        if row["dataset"] == "Non-EEG" and row["participant"] == "Subject1" and row["condition"] == "cognitive_stress" and row["scoring_role"] == "primary_stress_scored" and len(rep) == 1:
            rep.append({"dataset": "Non-EEG", "participant": "Subject1", "window_id": row["window_id"], "hr_status": h["status"], "hr_median_bpm": out["hr_median_bpm"], "raw_recomputed": True, "rule": "src/hr_rules.py assess_recorded_hr; same-start shift 0"})

    fields = list(table[0])
    with (gen / "STAGE1_COMMON_FEATURE_TABLE.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(table)

    # Participant/condition audit: primary rows only; reserved rows never enter.
    pc = defaultdict(list)
    for r in primary_rows: pc[(r["dataset"], r["participant"], r["condition"])].append(r)
    audit_rows = []
    for key in sorted(pc):
        rs = pc[key]; valid = [r for r in rs if r["all_three_valid"] == 1]
        audit_rows.append({"dataset": key[0], "participant": key[1], "condition": key[2], "primary_scored_windows": len(rs), "all_three_valid_windows": len(valid), "invalid_eda_windows": sum(r["eda_valid"] == 0 for r in rs), "invalid_temp_windows": sum(r["temp_valid"] == 0 for r in rs), "invalid_hr_windows": sum(r["hr_valid"] == 0 for r in rs), "eligibility_reason": "PASS" if valid else "NO_ALL_THREE_VALID_WINDOW"})
    with (reports / "STAGE1_PRIMARY_THREE_SIGNAL_AUDIT.csv").open("w", newline="") as f:
        fields = list(audit_rows[0]); w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(audit_rows)

    # Fixed, label-blind Non-EEG sensitivity around same-start. Only primary scored rows.
    shift_rows = []
    for r in primary_rows:
        if r["dataset"] != "Non-EEG": continue
        sid = r["participant"].replace("Subject", ""); stem = raw_n / f"Subject{sid}_SpO2HR"; hfs, _, names, vals = read_wfdb_values(stem); hr = vals[:, names.index("hr")]
        start, end = float(r["start_sec"]), float(r["end_sec"]); base_valid = bool(r["hr_valid"]); base_value = float(r["hr_median_bpm"]) if base_valid else None
        for shift in OFFSETS:
            h = hr_for_row(hr, hfs, start, end, shift); cur_valid = h.get("status") == "PASS"; cur_value = float(h["hr_bpm"]) if cur_valid else None
            value_changed = base_valid and cur_valid and abs(cur_value - base_value) > 1e-12
            shift_rows.append({"window_id": r["window_id"], "participant": r["participant"], "condition": r["condition"], "scoring_role": r["scoring_role"], "start_sec": r["start_sec"], "offset_sec": shift, "baseline_status": "PASS" if base_valid else r["hr_exclusion_reason"], "shifted_status": h.get("status", ""), "baseline_median_hr_bpm": (f"{base_value:.12g}" if base_valid else ""), "shifted_median_hr_bpm": (f"{cur_value:.12g}" if cur_valid else ""), "absolute_change_bpm": (f"{abs(cur_value-base_value):.12g}" if value_changed else ""), "changed_hr_value": int(value_changed), "changed_validity": int(base_valid != cur_valid), "shifted_eligibility": int(r["eda_valid"] and r["temp_valid"] and cur_valid), "reason": h.get("reason", "")})
    with (reports / "STAGE1_NONEEG_HR_SHIFT_SENSITIVITY.csv").open("w", newline="") as f:
        fields = list(shift_rows[0]); w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(shift_rows)
    sum_rows = []
    for shift in OFFSETS:
        rs = [r for r in shift_rows if float(r["offset_sec"]) == shift]
        affected = sorted({r["participant"] for r in rs if r["changed_hr_value"] or r["changed_validity"]})
        absvals = [float(r["absolute_change_bpm"]) for r in rs if r["absolute_change_bpm"]]
        # A participant is eligible if it retains >=1 valid scored window in both primary classes.
        elig = defaultdict(lambda: defaultdict(int))
        for r in rs:
            if int(r["shifted_eligibility"]) and int(r["shifted_status"] == "PASS"): elig[r["participant"]][r["condition"]] += 1
        retained = sorted(p for p, d in elig.items() if all(v > 0 for v in d.values()))
        sum_rows.append({"offset_sec": shift, "primary_scored_windows": len(rs), "changed_hr_values": sum(int(r["changed_hr_value"]) for r in rs), "changed_validity": sum(int(r["changed_validity"]) for r in rs), "participants_affected": len(affected), "affected_participant_ids": ";".join(affected), "median_absolute_change_bpm": (f"{float(np.median(absvals)):.12g}" if absvals else ""), "max_absolute_change_bpm": (f"{max(absvals):.12g}" if absvals else ""), "participants_retaining_both_classes": len(retained), "note": "fixed label-blind illustrative shift; not an offset estimate"})
    with (reports / "STAGE1_NONEEG_HR_SHIFT_SUMMARY.csv").open("w", newline="") as f:
        fields = list(sum_rows[0]); w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(sum_rows)
    (reports / "STAGE1_REPRESENTATIVE_HR_CHECKS.json").write_text(json.dumps({"checks": rep, "hr_feature_count": 1, "hr_feature": "median_hr_bpm", "noneeg_same_start_unverified": True}, indent=2) + "\n")
    stats = {"all_manifest_windows": len(table), "all_three_valid_windows": sum(r["all_three_valid"] for r in table), "primary_scored_windows": len(primary_rows), "primary_all_three_valid": sum(r["all_three_valid"] for r in primary_rows), "noneeg_primary_scored": len(shift_rows) // len(OFFSETS), "noneeg_shift_offsets": list(OFFSETS), "hongn_accessed": False}
    (reports / "STAGE1_THREE_SIGNAL_SUMMARY.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__": main()
