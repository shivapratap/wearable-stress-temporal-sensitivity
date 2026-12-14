#!/usr/bin/env python3
"""Reproduce the Pass 2 simulation table using the frozen inputs and fits."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import math
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import warnings

# Each process fits small LOSO models. Avoid nested BLAS/OpenMP parallelism.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from sklearn.exceptions import ConvergenceWarning

import sweep_simulation as sweep
from nine_cell_adjustment import cell_rows, load_windows, read
from paths import REFERENCE, SIM, add_window_arguments, audit_work

FEATURE_SEED = 20261022
BASE = "baseline_vs_stress|A"
TARGETS = {"low": 0.01, "intermediate": 0.40, "high": 0.97}
REPS = 100
CONFIGS = [
    ("reference", 0.04, 0.0, False),
    *(("SNR", snr, 0.0, False) for snr in (0.08, 0.16, 0.32, 0.64)),
    ("AR1", 0.04, 0.5, False),
    ("AR1", 0.04, 0.8, False),
    ("mixed", 0.04, 0.0, True),
]


def select_schedules(rows):
    """Select exact saved sweep schedules based only on their association."""
    saved = [row for row in read(REFERENCE / "sweep_condonly_reps50.csv")
             if row["base"] == BASE and float(row["snr"]) == 0.04]
    people = sorted({r["participant"] for r in rows})
    times = np.array([r["time"] for r in rows])
    schedules = {}
    for name, target in TARGETS.items():
        selected = min(saved, key=lambda r: (abs(float(r["linear_time_r2"]) - target),
                                             int(r["k_flipped"]), int(r["rep"])))
        k, rep = int(selected["k_flipped"]), int(selected["rep"])
        seed = [sweep.SWEEP_SEED, len(people), k, rep]
        rng = np.random.default_rng(np.random.SeedSequence(seed))
        flipped = sorted(rng.choice(people, size=k, replace=False))
        labels = sweep.relabel(rows, flipped)
        r2 = float(np.corrcoef(times, labels)[0, 1] ** 2)
        if round(r2, 4) != float(selected["linear_time_r2"]):
            raise ValueError(f"Could not replay the saved {name} sweep schedule")
        for p in people:
            group = [i for i, row in enumerate(rows) if row["participant"] == p]
            if labels[group].sum() != sum(rows[i]["label"] for i in group):
                raise ValueError(f"Changed class count for {p}")
        schedules[name] = (labels, r2, k, rep, flipped)
    return schedules


def block_continuations(rows, times_path):
    """Use recorded blocks and consecutive 60-second windows for AR(1)."""
    metadata = {r["window_id"]: r for r in read(times_path)}
    consecutive = []
    for i in range(1, len(rows)):
        prev, cur = rows[i - 1], rows[i]
        prev_meta, cur_meta = metadata[prev["window_id"]], metadata[cur["window_id"]]
        same_block = (prev["participant"] == cur["participant"]
                      and prev_meta["block_id"] == cur_meta["block_id"])
        if same_block and math.isclose(float(prev_meta["end_sec"]), cur["start_sec"],
                                       abs_tol=1e-7, rel_tol=0):
            consecutive.append(i)
    if not consecutive:
        raise ValueError("No within-block window pairs")
    return consecutive


def ar1_noise(innovations, rho, continuations):
    noise = innovations.copy()
    scale = math.sqrt(1 - rho ** 2)
    for i in continuations:
        noise[i] = rho * noise[i - 1] + scale * innovations[i]
    return noise


def mixed_features(labels, draws, a, b):
    base = draws["intercepts"][draws["row_person"]] + draws["noise"]
    condition_scale = math.sqrt(0.04 / math.exp(0.04))
    signed_gain = draws["gains"][draws["row_person"]] * (2 * labels - 1)
    condition = condition_scale * signed_gain
    # Equal centred variance across windows with equal-norm, orthogonal loadings.
    # The total equals the realised centred variance of the paired reference.
    time_signal = draws["g"] * (condition.std() / draws["g"].std())
    return base + (condition[:, None] * a + time_signal[:, None] * b) / math.sqrt(2)


def init_worker(rows, schedules, continuations):
    global SIM_MODULE, ROWS, TIMES_ARRAY, SCHEDULES, CONTINUATIONS, A, B
    spec = importlib.util.spec_from_file_location("pass2_frozen_sim", SIM)
    SIM_MODULE = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(SIM_MODULE)
    if SIM_MODULE.MASTER_SEED != FEATURE_SEED:
        raise ValueError("Reported master seed differs from frozen implementation")
    ROWS, SCHEDULES, CONTINUATIONS = rows, schedules, continuations
    TIMES_ARRAY = np.array([r["time"] for r in rows])
    A, B = SIM_MODULE.loading_vectors()
    if not (np.isclose(np.dot(A, B), 0) and np.isclose(np.linalg.norm(A), np.linalg.norm(B))):
        raise ValueError("Unexpected frozen loadings")


def evaluate_repetition(rep):
    draws = SIM_MODULE.base_draws("WESAD", ROWS, rep)
    ar_draws = {rho: dict(draws, noise=ar1_noise(draws["noise"], rho, CONTINUATIONS))
                for rho in (0.5, 0.8)}
    results = []
    for name, (labels, r2, _, _, _) in SCHEDULES.items():
        for departure, snr, rho, mixed in CONFIGS:
            if mixed:
                x = mixed_features(labels, draws, A, B)
            else:
                active_draws = ar_draws[rho] if rho else draws
                x = sweep.features(SIM_MODULE, labels, active_draws, snr, A)
                if departure == "reference" and rep == 1:
                    frozen = SIM_MODULE.make_features(labels, draws, "condition_only", A, B)
                    np.testing.assert_allclose(x, frozen, rtol=0, atol=1e-14)
            with warnings.catch_warnings(record=True) as logged:
                warnings.simplefilter("always", ConvergenceWarning)
                original = sweep.sim_loso(SIM_MODULE, x, labels, ROWS, "original", TIMES_ARRAY)
                adjusted = sweep.sim_loso(SIM_MODULE, x, labels, ROWS, "actual_time_adjusted", TIMES_ARRAY)
            unexpected = [str(w.message) for w in logged if not issubclass(w.category, ConvergenceWarning)]
            if unexpected:
                raise RuntimeError(unexpected)
            original_ba = float(np.mean(list(original.values())))
            adjusted_ba = float(np.mean(list(adjusted.values())))
            observed = adjusted_ba - original_ba
            predicted = -r2 * (original_ba - 0.5)
            results.append(((name, departure, snr, rho, mixed),
                            (original_ba, adjusted_ba, predicted, observed,
                             observed - predicted, len(logged))))
    return results


def verify_archived_high_schedule(grouped):
    """Check all 50 archived high-schedule repetitions at the shared SNRs."""
    archived = [r for r in read(REFERENCE / "sweep_condonly_reps50.csv")
                if r["base"] == BASE and int(r["k_flipped"]) == 0]
    for departure, snr in (("reference", 0.04), ("SNR", 0.08)):
        previous = sorted((r for r in archived if float(r["snr"]) == snr),
                          key=lambda r: int(r["rep"]))
        if [int(r["rep"]) for r in previous] != list(range(1, 51)):
            raise ValueError("Unexpected archival replay repetitions")
        current = np.asarray(grouped["high", departure, snr, 0.0, False])[:50]
        expected = np.array([[float(r["BA_original"]), float(r["delta_BA"])] for r in previous])
        np.testing.assert_allclose(current[:, [0, 3]], expected, rtol=0, atol=0.000050000001)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    add_window_arguments(parser)
    parser.add_argument("--output", type=Path, required=True, help="New results directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = cell_rows(load_windows(args.study_run, args.wesad), "baseline", "A")
    schedules = select_schedules(rows)
    continuations = block_continuations(
        rows, audit_work(args.study_run) / "reports/generated/STAGE3_TIME_VARIABLES.csv"
    )
    for name, (_, r2, k, rep, flipped) in schedules.items():
        print(f"{name}: r2={r2:.6f}, k={k}, sweep rep={rep}, flipped={flipped}", flush=True)
    grouped = {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=(rows, schedules, continuations)) as executor:
        for index, results in enumerate(executor.map(evaluate_repetition, range(1, REPS + 1)), 1):
            for key, metrics in results:
                grouped.setdefault(key, []).append(metrics)
            if index % 10 == 0:
                print(f"{index}/{REPS} paired repetitions complete", flush=True)
    verify_archived_high_schedule(grouped)
    print("Replayed 100 archived configuration–repetition pairs.", flush=True)
    output = []
    for (name, departure, snr, rho, mixed), scores in grouped.items():
        _, r2, k, rep, flipped = schedules[name]
        ba0, ba_adj, predicted, observed, error, warnings_per_rep = np.array(scores).T
        output.append(dict(
            schedule=name, sweep_base=BASE, participants=len({r["participant"] for r in rows}),
            windows=len(rows), r2_pooled=r2, schedule_seed_master=sweep.SWEEP_SEED,
            schedule_sweep_k_flipped=k, schedule_sweep_rep=rep,
            departure=departure, snr_reference=snr, ar1_rho=rho, equal_variance_mixed=mixed,
            repetitions=REPS, feature_seed_master=FEATURE_SEED, feature_seed_first_rep=1,
            feature_seed_last_rep=REPS, ar1_eligible_transitions=len(continuations),
            mean_ba_original=ba0.mean(), mean_ba_adjusted=ba_adj.mean(),
            mean_predicted_delta_ba=predicted.mean(), mean_observed_delta_ba=observed.mean(),
            mean_observed_minus_predicted=error.mean(), mean_absolute_prediction_error=np.abs(error).mean(),
            mc_sd_ba_original=ba0.std(ddof=1), mc_sd_ba_adjusted=ba_adj.std(ddof=1),
            mc_sd_predicted_delta_ba=predicted.std(ddof=1), mc_sd_observed_delta_ba=observed.std(ddof=1),
            mc_sd_prediction_error=error.std(ddof=1),
            count_ba_original_le_0_55=int(np.sum(ba0 <= 0.55)),
            convergence_warnings=int(warnings_per_rep.sum())))
    if len(output) != len(schedules) * len(CONFIGS) or any(len(v) != REPS for v in grouped.values()):
        raise ValueError("Incomplete simulation grid")
    with (args.output / "PASS2_SIMULATION_ROBUSTNESS.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    main()
