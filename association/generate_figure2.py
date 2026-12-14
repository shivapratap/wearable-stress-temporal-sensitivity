#!/usr/bin/env python3
"""Regenerate the visible v35 Figure 2 using the original v30 plotting design.

Reads saved sweep-bin summaries, real WESAD contrast summaries and simulated
known-origin points. Panel B uses the historical selection code and window
metadata. No classifiers are fit and no saved results are rewritten.
"""
import argparse
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paths import REFERENCE, add_window_arguments
from nine_cell_adjustment import load_windows


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_window_arguments(parser)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = REFERENCE
    beta = float(read_csv(results / "diagnostic_rule.csv")[0]["beta"])
    tab = [{k: float(r[k]) for k in ("snr", "r2_lo", "r2_hi", "mean_rel_loss")}
           for r in read_csv(results / "diagnostic_sweep_bins.csv")]
    real = [{k: r[k] for k in ("contrast", "subset")} |
            {k: float(r[k]) for k in ("linear_time_r2", "obs_rel_loss", "rel_loss_CI_2.5", "rel_loss_CI_97.5")}
            for r in read_csv(results / "diagnostic_real_cells.csv")]
    known = read_csv(results / "diagnostic_known_origin_points.csv")
    if len(real) != 9 or len(known) != 4:
        raise ValueError("Unexpected saved plot coverage")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7,
                         "axes.labelsize": 7, "legend.fontsize": 6,
                         "xtick.labelsize": 6, "ytick.labelsize": 6,
                         "pdf.fonttype": 42, "axes.linewidth": 0.6})
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(3.5, 4.7), gridspec_kw={"height_ratios": [1.25, 1]})
    shades = {0.01: "#c6d4e3", 0.02: "#8fb0cf", 0.04: "#4f80b0", 0.08: "#1f4e79"}
    for s in sorted({t["snr"] for t in tab}):
        rows = [t for t in tab if t["snr"] == s]
        xs = [(t["r2_lo"] + t["r2_hi"]) / 2 for t in rows]
        ax.plot(xs, [t["mean_rel_loss"] for t in rows], "-", color=shades.get(s, "grey"), lw=1, label=f"SNR {s:g}")
    xx = np.linspace(0, 1, 50); ax.plot(xx, beta * xx, "k--", lw=0.8, label="Rule")
    mk = {"baseline_vs_stress": ("o", "Baseline"), "amusement_vs_stress": ("s", "Amusement"), "meditation_vs_stress": ("^", "Meditation")}
    col = {"A": "#c0504d", "B": "#e3a33b", "pooled": "#333333"}
    for r in real:
        m, lab = mk[r["contrast"]]
        y = r["obs_rel_loss"]; e = [[y - r["rel_loss_CI_2.5"]], [r["rel_loss_CI_97.5"] - y]]
        ax.errorbar(r["linear_time_r2"], y, yerr=e, fmt=m, ms=3.5, color=col[r["subset"]], mfc=col[r["subset"]], mec="k", mew=0.4, elinewidth=0.6, capsize=1.5)
    from matplotlib.lines import Line2D
    for r in known:
        color = "#2e7d32" if r["dataset"] == "Non-EEG" else "#6a3d9a"
        marker = "D" if r["generator"] == "linear_time_only" else "P"
        ax.plot(float(r["r2"]), float(r["rel"]), marker, ms=4.5,
                mfc="white", mec=color, mew=0.9)
    h1, l1 = ax.get_legend_handles_labels()
    h2 = [Line2D([], [], marker=mk[c][0], ls="", color="grey", mec="k", mew=0.4, ms=3.5) for c in mk] + \
         [Line2D([], [], marker="o", ls="", color=col[v], ms=3.5) for v in col]
    h2 += [Line2D([], [], marker="P", ls="", mfc="white", mec="k", ms=4.5), Line2D([], [], marker="D", ls="", mfc="white", mec="k", ms=4),
           Line2D([], [], marker="s", ls="", color="#6a3d9a", ms=3.5), Line2D([], [], marker="s", ls="", color="#2e7d32", ms=3.5)]
    h2 = h2[:6] + h2[6:8]
    l2 = [mk[c][1] for c in mk] + ["Version A", "Version B", "Pooled", "Condition-only", "Time-only"]
    ax.legend(h1 + h2, l1 + l2, ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), handlelength=1.1, columnspacing=0.5, handletextpad=0.3, fontsize=6)
    ax.set_xlim(-0.02, 1.02); ax.set_xlabel("Linear time–label association (r²)")
    ax.set_ylabel(r"Relative BA loss $\rho$"); ax.axhline(0, color="grey", lw=0.4)
    ax.text(-0.16, 1.33, "A", transform=ax.transAxes, fontweight="bold", fontsize=9, va="top")

    W = load_windows(args.study_run, args.wesad); colors = {"baseline": "#7f7f7f", "amusement": "#e3a33b", "meditation": "#4f80b0", "stress": "#c0504d"}
    people = sorted({w["participant"] for w in W}, key=lambda p: (W[[w["participant"] for w in W].index(p)]["version"], int(p[1:])))
    for i, p in enumerate(people):
        for w in W:
            if w["participant"] == p: bx.plot([w["time"] - 0.004, w["time"] + 0.004], [i, i], color=colors[w["condition"]], lw=3, solid_capstyle="butt")
    nA = sum(1 for p in people if W[[w["participant"] for w in W].index(p)]["version"] == "A")
    bx.axhline(nA - 0.5, color="k", lw=0.5)
    bx.set_yticks([(nA - 1) / 2, nA + (len(people) - nA - 1) / 2]); bx.set_yticklabels(["Version A", "Version B"])
    bx.invert_yaxis(); bx.set_xlim(0, 1); bx.set_xlabel("Normalized session time")
    bx.legend([Line2D([], [], color=c, lw=3) for c in colors.values()], [k.capitalize() for k in colors], ncol=4, frameon=False,
              loc="upper center", bbox_to_anchor=(0.5, 1.2), handlelength=1.2, columnspacing=0.8)
    bx.text(-0.16, 1.12, "B", transform=bx.transAxes, fontweight="bold", fontsize=9, va="top")
    fig.tight_layout(h_pad=1.2)
    with args.output.open("xb") as output:
        fig.savefig(output, format="pdf", metadata={"Title": "Association sweep and real WESAD contrasts"})
    plt.close(fig)


if __name__ == "__main__":
    main()
