#!/usr/bin/env python3
"""Reconcile the frozen Study 2A 539-row cohort to Study 2E windows."""
from __future__ import annotations

import csv
import os
from collections import Counter
from pathlib import Path

ROOT = Path(os.environ["STUDY2A_NW_WORK"])
STUDY2A = ROOT / "study2a_protocol_time_audit/manifests/generated/STAGE1_COMMON_FEATURE_TABLE.csv"
STUDY2E = ROOT / "data/study2e/representations_v1/normwear_eda_only.csv"
OUT = ROOT / "data/study2e/STUDY2E_PRIMARY_539_COHORT.csv"


def participant_key(dataset: str, participant: str) -> str:
    return participant if dataset == "WESAD" else participant.removeprefix("Subject")


def main() -> None:
    with STUDY2A.open(newline="") as f:
        source = [r for r in csv.DictReader(f) if r["scoring_included"] == "1" and r["all_three_valid"] == "1"]
    with STUDY2E.open(newline="") as f:
        extracted = list(csv.DictReader(f))
    if len(source) != 539:
        raise RuntimeError(f"Expected 539 frozen Study 2A rows, found {len(source)}")
    index = {}
    for row in extracted:
        k = (row["dataset"], participant_key(row["dataset"], row["subject_id"]), row["condition_canonical"], round(float(row["window_start_sec"]), 6), round(float(row["window_end_sec"]), 6))
        if k in index:
            raise RuntimeError(f"Duplicate Study 2E coordinate key: {k}")
        index[k] = row
    out = []
    for row in source:
        k = (row["dataset"], participant_key(row["dataset"], row["participant"]), row["condition"], round(float(row["start_sec"]), 6), round(float(row["end_sec"]), 6))
        match = index.get(k)
        if match is None:
            raise RuntimeError(f"No exact Study 2E representation window for frozen Study 2A row {row['window_id']}: {k}")
        out.append({
            "study2a_window_id": row["window_id"], "study2e_window_id": match["window_id"],
            "dataset": row["dataset"], "participant": row["participant"], "study2e_subject_id": match["subject_id"],
            "condition": row["condition"], "true_label": "1" if row["condition"] in {"stress", "cognitive_stress"} else "0",
            "block_id": row["block_id"], "scoring_role": row["scoring_role"],
            "start_sec": row["start_sec"], "end_sec": row["end_sec"],
            "study2a_all_three_valid": row["all_three_valid"], "study2a_eda_valid": row["eda_valid"],
            "study2a_temp_valid": row["temp_valid"], "study2a_hr_valid": row["hr_valid"],
        })
    if len({r["study2a_window_id"] for r in out}) != 539 or len({r["study2e_window_id"] for r in out}) != 539:
        raise RuntimeError("Cohort join is not one-to-one")
    fields = list(out[0])
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(out)
    print({"rows": len(out), "datasets": Counter(r["dataset"] for r in out), "conditions": Counter((r["dataset"], r["condition"]) for r in out), "participants": len({r["participant"] for r in out})})


if __name__ == "__main__":
    main()
