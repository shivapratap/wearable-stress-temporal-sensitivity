#!/usr/bin/env python3
"""Generate figures from already validated Study 2A output tables only."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MPL_CACHE = REPO / "data" / "matplotlib_cache"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


GEN = REPO / "reports" / "generated"
OUT = REPO / "figures" / "generated"
OUT.mkdir(parents=True, exist_ok=True)


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.titlesize": 12, "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
BLUE, ORANGE, GREEN, GREY = "#1f77b4", "#d95f02", "#2ca02c", "#555555"

qa = {"figures": {}, "strict_three_signal_transfer_figure": "NOT_GENERATED_BLOCKED"}

# Figure 1: frozen Stage 2 participant-level summaries.
stage2 = read_csv(GEN / "STAGE2_SUMMARY_METRICS.csv")
metrics = ["balanced_accuracy", "auroc"]
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5), sharey=False)
for ax, metric in zip(axes, metrics):
    rs = [r for r in stage2 if r["metric"] == metric]
    x = np.arange(len(rs)); means = [float(r["equal_participant_mean"]) for r in rs]
    lo = [float(r["ci_2.5"]) for r in rs]; hi = [float(r["ci_97.5"]) for r in rs]
    ax.errorbar(x, means, yerr=[np.array(means)-lo, np.array(hi)-means], fmt="o", capsize=4,
                color=BLUE, markersize=6, linewidth=1.4)
    ax.set_xticks(x, [r["dataset"] for r in rs]); ax.set_ylim(0, 1.05)
    ax.set_ylabel(metric.replace("_", " ").title()); ax.grid(axis="y", alpha=.25)
    for xi, yi in zip(x, means): ax.text(xi, yi + .045, f"{yi:.3f}", ha="center", fontsize=8)
fig.suptitle("Frozen Stage 2 within-dataset LOSO performance", y=1.02)
fig.text(.5, -.02, "Equal-participant mean with percentile bootstrap 95% interval; 10,000 resamples, seed 2027", ha="center", fontsize=8)
save(fig, "Figure_Stage2_LOSO_Summary")
qa["figures"]["Figure_Stage2_LOSO_Summary"] = {"source": "STAGE2_SUMMARY_METRICS.csv", "rows": len(stage2), "participant_unit": True}

# Figure 2: protocol-only label diagnostic.
stage3 = read_csv(GEN / "STAGE3_PROTOCOL_ONLY_SUMMARY.csv")
fig, ax = plt.subplots(figsize=(5.4, 3.6))
x = np.arange(2); width = .36
for j, (metric, color) in enumerate((("balanced_accuracy", BLUE), ("auroc", ORANGE))):
    rs = [r for r in stage3 if r["metric"] == metric]
    vals = [float(r["time_only_equal_participant_mean"]) for r in rs]
    ax.bar(x + (j-.5)*width, vals, width, label=metric.replace("_", " ").title(), color=color)
    for xi, yi in zip(x + (j-.5)*width, vals): ax.text(xi, yi + .015, f"{yi:.2f}", ha="center", fontsize=8)
ax.set_xticks([0, 1], ["WESAD", "Non-EEG"])
ax.set_xlim(-.6, 1.6); ax.set_ylim(0, 1.18); ax.set_ylabel("Equal-participant score")
ax.set_title("Protocol midpoint alone predicts the frozen labels")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2); ax.grid(axis="y", alpha=.25)
fig.subplots_adjust(bottom=.22)
fig.text(.5, -.02, "Normalized session midpoint; descriptive time-only diagnostic, not a causal test", ha="center", fontsize=8)
save(fig, "Figure_Stage3_Protocol_Time_Diagnostic")
qa["figures"]["Figure_Stage3_Protocol_Time_Diagnostic"] = {"source": "STAGE3_PROTOCOL_ONLY_SUMMARY.csv", "rows": len(stage3), "participant_unit": True}

# Figure 3: Stage 4 covariance decomposition, direct values from equal-fold summary.
stage4 = read_csv(GEN / "STAGE4_TIME_COVARIANCE_SUMMARY.csv")
features = [r["feature"] for r in stage4 if r["dataset"] == "WESAD"]
fig, axes = plt.subplots(2, 1, figsize=(10.0, 6.0), sharex=True)
for ax, dataset in zip(axes, ("WESAD", "Non-EEG")):
    rs = [r for r in stage4 if r["dataset"] == dataset]
    y = np.array([float(r["mean_absolute_between_share"]) for r in rs])
    ax.bar(np.arange(len(rs)), y, color=GREEN, alpha=.85)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Mean absolute between share")
    ax.set_title(dataset, loc="left", fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=.25)
    ax.axhline(.5, color=GREY, linewidth=.8, linestyle="--")
axes[-1].set_xticks(np.arange(len(features)), features, rotation=65, ha="right")
fig.suptitle("Stage 4 time-covariance decomposition", y=.995)
fig.text(.5, .01, "Equal held-out-participant-weighted fold summaries; bars are descriptive and do not partition accuracy loss", ha="center", fontsize=8)
fig.tight_layout(rect=(0, .06, 1, .97))
save(fig, "Figure_Stage4_Time_Covariance_Decomposition")
qa["figures"]["Figure_Stage4_Time_Covariance_Decomposition"] = {"source": "STAGE4_TIME_COVARIANCE_SUMMARY.csv", "rows": len(stage4), "participant_weighted_folds": True}

# Figure 4: prespecified shuffled-time BA control.
stage5 = read_csv(GEN / "STAGE5_SHUFFLED_SUMMARY.csv")
rs = [r for r in stage5 if r["metric"] == "balanced_accuracy"]
fig, ax = plt.subplots(figsize=(5.8, 3.7))
x = np.arange(len(rs))
real = np.array([float(r["real_stage4_minus_stage2_delta"]) for r in rs])
null = np.array([float(r["shuffled_mean_delta"]) for r in rs])
lo = np.array([float(r["shuffled_ci_2.5"]) for r in rs]); hi = np.array([float(r["shuffled_ci_97.5"]) for r in rs])
ax.errorbar(x, null, yerr=[null-lo, hi-null], fmt="o", color=ORANGE, capsize=5, label="Shuffled-time mean ± 95% interval")
ax.scatter(x, real, color=BLUE, marker="D", s=42, label="Real-time change")
for xi, yi in zip(x, real): ax.text(xi, yi+.015, f"{yi:.3f}", ha="center", va="bottom", fontsize=8)
ax.axhline(0, color=GREY, linewidth=.8); ax.set_xticks(x, [r["dataset"] for r in rs])
ax.set_ylabel("Balanced-accuracy change")
ax.set_title("Prespecified shuffled-time falsification control")
ax.legend(frameon=False, fontsize=8); ax.grid(axis="y", alpha=.25)
fig.text(.5, -.02, "500 repetitions; the control tests selectivity, not temporal causality", ha="center", fontsize=8)
save(fig, "Figure_Stage5_Shuffled_Time_BA_Control")
qa["figures"]["Figure_Stage5_Shuffled_Time_BA_Control"] = {"source": "STAGE5_SHUFFLED_SUMMARY.csv", "rows": len(stage5), "repetitions": 500}

# Figure 5: WESAD Amusement participant-level contrasts and frozen intervals.
contrasts = read_csv(GEN / "STUDY2A_WESAD_AMUSEMENT_PARTICIPANT_CONTRASTS.csv")
summary = read_csv(GEN / "STUDY2A_WESAD_AMUSEMENT_ORDER_SUMMARY.csv")
order = ["A", "B", "pooled"]
labels = ["A: Amusement → Stress\n(n=8)", "B: Stress → Amusement\n(n=7)", "Pooled\n(n=15)"]
fig, ax = plt.subplots(figsize=(7.2, 4.2))
for i, version in enumerate(("A", "B")):
    vals = [float(r["delta_stress_minus_amusement"]) for r in contrasts if r["protocol_version"] == version]
    # Deterministic vertical offsets expose each participant without implying a numeric x jitter.
    ys = np.linspace(i-.17, i+.17, len(vals))
    ax.scatter(vals, ys, s=28, color=BLUE if version == "A" else ORANGE, alpha=.85,
               label=f"Participant Δ ({version})" if i == 0 else "Participant Δ (B)")
for i, version in enumerate(order):
    s = next(r for r in summary if r["stratum"] == version)
    mean = float(s["mean_delta_stress_minus_amusement"]); low = float(s["bootstrap_ci_2.5"]); high = float(s["bootstrap_ci_97.5"])
    ax.errorbar(mean, i, xerr=[[mean-low], [high-mean]], fmt="D", color="black", capsize=5, markersize=6,
                label="Stratum mean ± participant bootstrap" if i == 0 else "")
    ax.text(mean, i+.25, f"{mean:.3f}", ha="center", fontsize=8)
ax.axvline(0, color=GREY, linewidth=.9); ax.set_yticks(range(3), labels)
ax.set_xlabel("Stress probability on Stress − Amusement (Δ)")
ax.set_title("WESAD held-out Amusement challenge")
ax.grid(axis="x", alpha=.25); ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.12), ncol=3)
fig.subplots_adjust(bottom=.22)
fig.text(.5, -.025, "Descriptive frozen-model diagnostic; intervals: 10,000 participant bootstrap resamples, seed 2027", ha="center", fontsize=8)
save(fig, "Figure_WESAD_Amusement_Order_Contrast")
qa["figures"]["Figure_WESAD_Amusement_Order_Contrast"] = {"source": "STUDY2A_WESAD_AMUSEMENT_PARTICIPANT_CONTRASTS.csv + ORDER_SUMMARY.csv", "rows": 90, "participant_unit": True, "bootstrap": "10000, seed 2027"}

(OUT / "FIGURE_QA_SOURCE_CHECKS.json").write_text(json.dumps(qa, indent=2) + "\n")
print(json.dumps(qa, indent=2))
