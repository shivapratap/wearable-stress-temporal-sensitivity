#!/usr/bin/env python3
"""Reproduce the saved WESAD schedule-association sweep with the frozen model."""
import argparse, csv, importlib.util, math, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np

from paths import SIM, add_window_arguments
from nine_cell_adjustment import load_windows, cell_rows, loso

SNRS = [0.01, 0.02, 0.04, 0.08]
BASES = [("baseline", "pooled"), ("baseline", "A")]   # observed r2 0.83 and 0.97
SWEEP_SEED = 20261212


def features(sim, labels, draws, snr, A):
    y = np.where(labels == 1, 1.0, -1.0)
    lam = math.sqrt(snr / math.exp(0.04))
    base = draws["intercepts"][draws["row_person"]] + draws["noise"]
    return base + draws["gains"][draws["row_person"]][:, None] * lam * y[:, None] * A[None, :]


def relabel(rows, flip):
    by = defaultdict(list)
    for i, r in enumerate(rows): by[r["participant"]].append(i)
    lab = np.array([r["label"] for r in rows])
    for p in flip:
        ix = sorted(by[p], key=lambda i: (rows[i]["start_sec"], rows[i]["window_id"]))
        n_s = int(lab[ix].sum())
        for rank, i in enumerate(ix): lab[i] = int(rank < n_s)   # stress-first
    return lab


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_window_arguments(ap)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--output", type=Path, required=True, help="New results directory")
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    spec = importlib.util.spec_from_file_location("sim", SIM); sim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sim); A, B = sim.loading_vectors()
    W = load_windows(a.study_run, a.wesad); out = []; t0 = time.time()
    for neg, sub in BASES:
        rows = cell_rows(W, neg, sub); people = sorted({r["participant"] for r in rows})
        times = np.array([r["time"] for r in rows]); obs = np.array([r["label"] for r in rows])
        sd_rows = [{"participant": r["participant"], "time": r["time"], "label": r["label"]} for r in rows]
        for k in range(0, len(people) // 2 + 1):
            for rep in range(1, a.reps + 1):
                rng = np.random.default_rng(np.random.SeedSequence([SWEEP_SEED, len(people), k, rep]))
                flip = set(rng.choice(people, size=k, replace=False)) if k else set()
                lab = relabel(rows, flip)
                r2 = float(np.corrcoef(times, lab)[0, 1] ** 2)
                t1, t0_ = times[lab == 1], times[lab == 0]
                draws = sim.base_draws("WESAD", sd_rows, rep)
                if k == 0 and rep == 1:
                    assert np.allclose(features(sim, lab, draws, 0.04, A), sim.make_features(lab, draws, "condition_only", A, B))
                for snr in SNRS:
                    X = features(sim, lab, draws, snr, A)
                    o = sim_loso(sim, X, lab, sd_rows, "original", times); j = sim_loso(sim, X, lab, sd_rows, "actual_time_adjusted", times)
                    out.append({"base": f"{neg}_vs_stress|{sub}", "participants": len(people), "k_flipped": k, "rep": rep,
                                "snr": snr, "linear_time_r2": round(r2, 4), "centroid_gap": round(float(t1.mean() - t0_.mean()), 4),
                                "BA_original": round(float(np.mean([o[p] for p in people])), 4),
                                "delta_BA": round(float(np.mean([j[p] - o[p] for p in people])), 4)})
            print(f"  {neg}|{sub} k={k} done ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)
    path = a.output / f"sweep_condonly_reps{a.reps}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(f"Wrote {path} ({len(out)} rows)")


def sim_loso(sim, X, labels, rows, arm, times):
    rows2 = [dict(r, label=int(l)) for r, l in zip(rows, labels)]
    return loso(sim, X, labels, rows2, arm, times)


if __name__ == "__main__":
    main()
