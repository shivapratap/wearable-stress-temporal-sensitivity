#!/usr/bin/env python3
"""Audit WESAD Stress/Amusement order feasibility without scoring Amusement.

Inputs are the raw participant quest files, the Stage 0 raw-label timeline,
and the frozen Stage 1 window/feature manifests.  This script does not read
Stage 2 predictions and does not fit or apply a model.
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
PROJECT = REPO.parent
RAW = PROJECT / "Raw Data" / "WESAD"
GEN = REPO / "manifests" / "generated"
REPORTS = REPO / "reports" / "generated"


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def quest_order(path):
    line = next(line.rstrip("\r\n") for line in path.read_text(errors="replace").splitlines()
                if line.startswith("# ORDER;"))
    fields = [x.strip() for x in line.split(";")[1:] if x.strip()]
    fun = fields.index("Fun")
    tsst = fields.index("TSST")
    version = "A" if fun < tsst else "B"
    return line, ";".join(fields), version


def f(x):
    return float(x)


timeline = read_csv(GEN / "participant_timeline.csv")
timeline_w = [r for r in timeline if r["dataset"] == "WESAD" and r["label"] in {"amusement", "stress"}]
by_p = defaultdict(dict)
for r in timeline_w:
    by_p[r["participant"]][r["label"]] = r

manifest = read_csv(GEN / "STAGE1_WINDOW_MANIFEST.csv")
features = read_csv(GEN / "STAGE1_COMMON_FEATURE_TABLE.csv")
exclusions = read_csv(GEN / "STAGE1_WINDOW_EXCLUSIONS.csv")

manifest_w = [r for r in manifest if r["dataset"] == "WESAD" and r["condition"] in {"amusement", "stress"}]
features_w = [r for r in features if r["dataset"] == "WESAD" and r["condition"] in {"amusement", "stress"}]
exclusions_w = [r for r in exclusions if r["dataset"] == "WESAD" and r["condition"] in {"amusement", "stress"}]

quest = {}
for p in sorted(by_p):
    line, order, version = quest_order(RAW / p / f"{p}_quest.csv")
    quest[p] = {"line": line, "order": order, "version": version,
                "path": str((RAW / p / f"{p}_quest.csv").relative_to(PROJECT))}

rows = []
for p in sorted(by_p):
    q = quest[p]
    intervals = by_p[p]
    row = {"participant": p, "protocol_version": q["version"],
           "order_evidence": q["line"], "quest_source": q["path"],
           "posture_source_status": "UNKNOWN_NO_PARTICIPANT_FIELD",
           "posture_source": "WESAD quest/raw manifests contain no participant-specific posture field",
           "posture_baseline": "unknown", "posture_amusement": "unknown", "posture_stress": "unknown"}
    for condition in ("amusement", "stress"):
        r = intervals[condition]
        ws = [x for x in manifest_w if x["participant"] == p and x["condition"] == condition]
        fs = [x for x in features_w if x["participant"] == p and x["condition"] == condition]
        ex = [x for x in exclusions_w if x["participant"] == p and x["condition"] == condition]
        valid = [x for x in fs if x["all_three_valid"] == "1"]
        tails = [x for x in ex if x["reason"] == "INCOMPLETE_TAIL"]
        no_complete = [x for x in ex if x["reason"] == "NO_COMPLETE_60S_WINDOW"]
        prefix = condition
        start, end = f(r["start_sec"]), f(r["end_sec"])
        row.update({
            f"{prefix}_start_sec": f"{start:.9f}",
            f"{prefix}_end_sec": f"{end:.9f}",
            f"{prefix}_midpoint_sec": f"{(start + end) / 2:.9f}",
            f"{prefix}_duration_sec": f"{end - start:.9f}",
            f"{prefix}_complete_windows": len(ws),
            f"{prefix}_valid_all_three_windows": len(valid),
            f"{prefix}_invalid_feature_windows": len(fs) - len(valid),
            f"{prefix}_incomplete_tail_events": len(tails),
            f"{prefix}_incomplete_tail_sec": f"{sum(f(x['tail_sec']) for x in tails):.9f}",
            f"{prefix}_no_complete_window_events": len(no_complete),
        })
    row["raw_order_check"] = (
        "PASS" if ((q["version"] == "A" and f(row["amusement_start_sec"]) < f(row["stress_start_sec"])) or
                   (q["version"] == "B" and f(row["stress_start_sec"]) < f(row["amusement_start_sec"])))
        else "FAIL"
    )
    row["amusement_mean_feasibility"] = "AT_LEAST_ONE_VALID_WINDOW" if int(row["amusement_valid_all_three_windows"]) >= 1 else "NO_VALID_WINDOW"
    rows.append(row)

fields = list(rows[0])
REPORTS.mkdir(parents=True, exist_ok=True)
with (REPORTS / "STUDY2A_WESAD_ORDER_PARTICIPANTS.csv").open("w", newline="") as f_out:
    w = csv.DictWriter(f_out, fieldnames=fields); w.writeheader(); w.writerows(rows)

posture_rows = []
for version in ("A", "B"):
    for condition in ("baseline", "amusement", "stress"):
        posture_rows.append({"protocol_version": version, "condition": condition,
                             "posture": "unknown", "participant_count": sum(r["protocol_version"] == version for r in rows),
                             "participant_specific_evidence": "none located in quest files, Stage 0 timeline, or frozen manifests"})
with (REPORTS / "STUDY2A_WESAD_ORDER_POSTURE_CROSSTAB.csv").open("w", newline="") as f_out:
    w = csv.DictWriter(f_out, fieldnames=list(posture_rows[0])); w.writeheader(); w.writerows(posture_rows)

integrity = {
    "participants": len(rows),
    "versions": Counter(r["protocol_version"] for r in rows),
    "raw_order_checks": Counter(r["raw_order_check"] for r in rows),
    "all_source_paths_exist": all((PROJECT / r["quest_source"]).exists() for r in rows),
    "all_conditions_present": all(p in by_p and set(by_p[p]) == {"amusement", "stress"} for p in quest),
    "manifest_rows": len(manifest_w),
    "feature_rows": len(features_w),
    "manifest_feature_row_ids_match": {r["window_id"] for r in manifest_w} == {r["window_id"] for r in features_w},
    "all_manifest_windows_have_60_sec_duration": all(abs(f(r["end_sec"]) - f(r["start_sec"]) - 60.0) < 1e-7 for r in manifest_w),
    "no_amusement_participant_missing_valid_window": all(int(r["amusement_valid_all_three_windows"]) >= 1 for r in rows),
    "model_predictions_read": False,
    "hongn_accessed": False,
}
with (REPORTS / "STUDY2A_WESAD_ORDER_INTEGRITY.json").open("w") as f_out:
    json.dump(integrity, f_out, indent=2, default=dict); f_out.write("\n")

print(json.dumps(integrity, indent=2, default=dict))
