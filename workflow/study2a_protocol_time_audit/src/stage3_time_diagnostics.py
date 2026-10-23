#!/usr/bin/env python3
"""Label-stratified protocol-time diagnostics; no classifier is fit here."""
from __future__ import annotations
import argparse, csv, json, math, re
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
FEATURES = [f"{ch}_{stat}" for ch in ("eda", "temp") for stat in ("mean", "median", "std", "variance", "min", "max", "range", "rms", "mean_abs", "first_diff_mean", "first_diff_std", "first_diff_mean_abs")] + ["hr_median_bpm"]
PREDICTORS = FEATURES + ["stress_probability"]
PRIMARY = {
    "WESAD": {"rest": "baseline", "stress": "stress"},
    "Non-EEG": {"rest": "relaxation", "stress": "cognitive_stress"},
}


def read_csv(path):
    with path.open(newline="") as f: return list(csv.DictReader(f))


def block_order(dataset, block):
    m = re.search(r"_(\d+)$", block)
    return int(m.group(1)) if m else 1


def rank_slope(x, y):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 2 or len(np.unique(x)) < 2: return np.nan
    return float(np.polyfit(x, y, 1)[0])


def fmt(x): return "" if not np.isfinite(x) else f"{x:.12g}"


def write(path, rows, fields):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--project-root", type=Path, default=Path("..")); args = ap.parse_args()
    repo = HERE.parent; gen = repo / "manifests" / "generated"; out = repo / "reports" / "generated"; out.mkdir(parents=True, exist_ok=True)
    features = read_csv(gen / "STAGE1_COMMON_FEATURE_TABLE.csv"); manifest = {r["window_id"]: r for r in read_csv(gen / "STAGE1_WINDOW_MANIFEST.csv")}; preds = {r["window_id"]: r for r in read_csv(out / "STAGE2_HELDOUT_PREDICTIONS.csv")}
    timeline = read_csv(gen / "participant_timeline.csv")
    durations = {}
    for r in timeline:
        if r["event"] != "sensor_stream": continue
        if r["dataset"] == "WESAD" and "signal.wrist.EDA" not in r["note"]: continue
        if r["dataset"] == "Non-EEG" and "AccTempEDA" not in r["recording"]: continue
        durations[(r["dataset"], r["participant"])] = float(r["end_sec"])
    time_rows = []
    for r in features:
        m = manifest[r["window_id"]]; start, end = float(r["start_sec"]), float(r["end_sec"]); mid = (start + end) / 2.0; cstart = float(m["source_interval_start_sec"])
        pr = preds.get(r["window_id"])
        time_rows.append({"window_id": r["window_id"], "dataset": r["dataset"], "participant": r["participant"], "block_id": r["block_id"], "block_order": block_order(r["dataset"], r["block_id"]), "condition": r["condition"], "scoring_role": r["scoring_role"], "scoring_included": r["scoring_included"], "start_sec": r["start_sec"], "end_sec": r["end_sec"], "midpoint_session_elapsed_sec": fmt(mid), "within_condition_start_sec": fmt(start-cstart), "within_condition_midpoint_sec": fmt(mid-cstart), "session_duration_sec": fmt(durations[(r["dataset"], r["participant"])]), "normalized_session_midpoint": fmt(mid / durations[(r["dataset"], r["participant"])]), "true_label": (pr["true_label"] if pr else ""), "heldout_stress_probability": (pr["stress_probability"] if pr else ""), "feature_valid": r["all_three_valid"]})
    write(out / "STAGE3_TIME_VARIABLES.csv", time_rows, list(time_rows[0]))

    # Primary scored windows only, analyzed separately within rest and stress labels.
    primary_rows = []
    for r in features:
        if r["scoring_included"] != "1" or r["all_three_valid"] != "1": continue
        d = r["dataset"]
        if r["condition"] not in PRIMARY[d].values(): continue
        m = manifest[r["window_id"]]; start, end = float(r["start_sec"]), float(r["end_sec"]); mid = (start+end)/2
        p = preds[r["window_id"]]
        label_name = "stress" if r["condition"] == PRIMARY[d]["stress"] else "rest"
        primary_rows.append({**r, "label_group": label_name, "session_mid": mid, "within_mid": mid-float(m["source_interval_start_sec"]), "stress_probability": float(p["stress_probability"])})

    slope_rows = []
    grouped = defaultdict(list)
    for r in primary_rows: grouped[(r["dataset"], r["participant"], r["label_group"])].append(r)
    for (d, participant, label), rs in sorted(grouped.items()):
        for variable in PREDICTORS:
            y = [r[variable] if variable == "stress_probability" else r[variable] for r in rs]
            slope_rows.append({"dataset": d, "participant": participant, "label_group": label, "variable": variable, "n_windows": len(rs), "session_time_slope_per_minute": fmt(rank_slope([r["session_mid"] / 60 for r in rs], y)), "within_condition_time_slope_per_minute": fmt(rank_slope([r["within_mid"] / 60 for r in rs], y)), "session_time_min_sec": fmt(min(r["session_mid"] for r in rs)), "session_time_max_sec": fmt(max(r["session_mid"] for r in rs)), "within_condition_min_sec": fmt(min(r["within_mid"] for r in rs)), "within_condition_max_sec": fmt(max(r["within_mid"] for r in rs)), "slope_status": "PASS" if len(rs) >= 2 and len({r["session_mid"] for r in rs}) >= 2 else "UNDEFINED_TOO_FEW_TIME_POINTS"})
    write(out / "STAGE3_PRIMARY_LABEL_TIME_SLOPES.csv", slope_rows, list(slope_rows[0]))

    # Equal-participant summaries and participant bootstrap for slopes.
    sum_rows = []
    sg = defaultdict(list)
    for r in slope_rows:
        for scale, key in (("session", "session_time_slope_per_minute"), ("within_condition", "within_condition_time_slope_per_minute")):
            if r[key] != "": sg[(r["dataset"], r["label_group"], r["variable"], scale)].append(float(r[key]))
    rng = np.random.default_rng(2027)
    for key, vals in sorted(sg.items()):
        vals = np.asarray(vals); draws = rng.integers(0, len(vals), size=(10000, len(vals))); boot = np.mean(vals[draws], axis=1)
        sum_rows.append({"dataset": key[0], "label_group": key[1], "variable": key[2], "time_scale": key[3], "participants_with_defined_slope": len(vals), "equal_participant_mean_slope_per_minute": fmt(float(np.mean(vals))), "median_slope_per_minute": fmt(float(np.median(vals))), "bootstrap_seed": 2027, "bootstrap_replicates": 10000, "ci_2.5": fmt(float(np.percentile(boot, 2.5))), "ci_97.5": fmt(float(np.percentile(boot, 97.5)))})
    write(out / "STAGE3_EQUAL_PARTICIPANT_TIME_SUMMARY.csv", sum_rows, list(sum_rows[0]))

    # Non-EEG Relaxation 1-4, all complete feature-valid windows; descriptive only.
    relax = [r for r in features if r["dataset"] == "Non-EEG" and r["condition"] == "relaxation" and r["all_three_valid"] == "1"]
    relax_rows = []
    rg = defaultdict(list)
    for r in relax: rg[(r["participant"], r["block_id"])].append(r)
    for (p, block), rs in sorted(rg.items()):
        for var in FEATURES:
            vals = [float(r[var]) for r in rs]
            relax_rows.append({"dataset": "Non-EEG", "participant": p, "block_id": block, "block_order": block_order("Non-EEG", block), "variable": var, "n_windows": len(rs), "mean_value": fmt(float(np.mean(vals))), "session_time_min_sec": fmt(min(float(r["start_sec"]) for r in rs)), "session_time_max_sec": fmt(max(float(r["end_sec"]) for r in rs)), "within_condition_min_sec": "0", "within_condition_max_sec": fmt(max(float(manifest[r["window_id"]]["source_interval_end_sec"]) - float(manifest[r["window_id"]]["source_interval_start_sec"]) for r in rs))})
    write(out / "STAGE3_NONEEG_RELAXATION_BLOCK_SUMMARY.csv", relax_rows, list(relax_rows[0]))

    # WESAD scored Baseline early/late, same true label.
    earlylate = []
    for p in sorted({r["participant"] for r in primary_rows if r["dataset"] == "WESAD" and r["label_group"] == "rest"}):
        rs = sorted([r for r in primary_rows if r["dataset"] == "WESAD" and r["participant"] == p and r["label_group"] == "rest"], key=lambda x: x["session_mid"]); half = len(rs)//2
        for name, grp in (("early", rs[:half]), ("late", rs[half:])):
            for var in FEATURES + ["stress_probability"]:
                vals = [float(r[var]) for r in grp]
                earlylate.append({"dataset": "WESAD", "participant": p, "label_group": "rest", "baseline_half": name, "variable": var, "n_windows": len(grp), "mean_value": fmt(float(np.mean(vals))), "session_time_min_sec": fmt(min(r["session_mid"] for r in grp)), "session_time_max_sec": fmt(max(r["session_mid"] for r in grp))})
    write(out / "STAGE3_WESAD_BASELINE_EARLY_LATE.csv", earlylate, list(earlylate[0]))

    counts = []
    cg = defaultdict(list)
    for r in time_rows: cg[(r["dataset"], r["condition"], r["block_id"])].append(r)
    for key, rs in sorted(cg.items()): counts.append({"dataset": key[0], "condition": key[1], "block_id": key[2], "participants": len({r["participant"] for r in rs}), "windows": len(rs), "session_min_sec": fmt(min(float(r["midpoint_session_elapsed_sec"]) for r in rs)), "session_max_sec": fmt(max(float(r["midpoint_session_elapsed_sec"]) for r in rs)), "within_condition_min_sec": fmt(min(float(r["within_condition_midpoint_sec"]) for r in rs)), "within_condition_max_sec": fmt(max(float(r["within_condition_midpoint_sec"]) for r in rs))})
    write(out / "STAGE3_TIME_COUNTS.csv", counts, list(counts[0]))
    (out / "STAGE3_DIAGNOSTIC_METADATA.json").write_text(json.dumps({"no_classifier_fit": True, "primary_label_stratified_scope": "scoring_included=1; primary condition labels only", "noneeg_relaxation_scope": "all complete feature-valid Relax_1 through Relax_4 windows, including reserved and diagnostic roles", "session_time": "window midpoint seconds from native recording sample zero: WESAD synchronized 700-Hz label clock; Non-EEG AccTempEDA 8-Hz clock", "within_condition_time": "window midpoint minus raw source annotation interval start", "normalized_session": "window midpoint divided by dataset recording duration", "bootstrap_seed": 2027, "bootstrap_replicates": 10000, "hongn_accessed": False}, indent=2) + "\n")
    print(json.dumps({"time_rows": len(time_rows), "primary_rows": len(primary_rows), "slope_rows": len(slope_rows), "relax_block_rows": len(relax_rows), "baseline_early_late_rows": len(earlylate)}, indent=2))


if __name__ == "__main__": main()
