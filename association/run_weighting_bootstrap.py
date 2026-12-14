#!/usr/bin/env python3
"""Compute the weighting check and conditional saved-prediction bootstrap."""
import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import numpy as np

from nine_cell_adjustment import cell_rows, load_windows, read
from paths import REFERENCE, add_window_arguments, audit_work

BOOT_SEED = 20261214
BOOT_REPS = 10_000

# Historical manuscript values for the four Table I rows.
PRIMARY_V30 = {
    ("WESAD", "three_signal"): (0.83, 0.861, 0.568, -0.294, -0.299),
    ("WESAD", "EDA_temperature"): (0.83, 0.783, None, -0.213, -0.235),
    ("Non-EEG", "three_signal"): (0.96, 0.910, 0.528, -0.382, -0.393),
    ("Non-EEG", "EDA_temperature"): (0.96, 0.910, None, -0.401, -0.393),
}


@dataclass
class Comparison:
    dataset: str
    table: str
    contrast: str
    subset: str
    features: str
    windows_by_person: dict
    ba_by_person: dict
    v30: tuple
    saved_r2_rounded: float | None

    @property
    def identity(self):
        return dict(dataset=self.dataset, v30_table=self.table, contrast=self.contrast,
                    subset=self.subset, features=self.features)


def class_balanced_accuracy(label, prediction):
    return float(np.mean([(prediction[label == c] == c).mean() for c in (0, 1)]))


def primary_comparisons(study_run):
    generated = audit_work(study_run) / "reports/generated"
    hr_free = generated.parent / "publication_20261022/hr_free_sensitivity_20261022"
    meta_list = read(generated / "STAGE3_TIME_VARIABLES.csv")
    metadata = {row["window_id"]: row for row in meta_list}
    if len(metadata) != len(meta_list):
        raise ValueError("Duplicate window IDs in time metadata")
    sources = {
        "three_signal": (generated / "STAGE4_HELDOUT_PREDICTIONS.csv",
                         "prediction_original", "prediction_nuisance_removed"),
        "EDA_temperature": (hr_free / "primary_heldout_predictions.csv",
                            "hr_free_original_prediction", "hr_free_adjusted_prediction"),
    }
    stages = {r["dataset"]: r for r in read(generated / "STAGE4_SUMMARY_METRICS.csv")
              if r["metric"] == "balanced_accuracy"}
    hr_summary = {(r["dataset"], r["endpoint"]): float(r["equal_participant_mean"])
                  for r in read(hr_free / "paired_comparisons_bootstrap.csv")}
    id_sets = {}
    for features, (path, original, adjusted) in sources.items():
        rows = read(path)
        id_sets[features] = {r["window_id"] for r in rows}
        if len(id_sets[features]) != len(rows):
            raise ValueError(f"Duplicate prediction IDs in {path}")
        for dataset, contrast, n_people, n_windows in (
            ("WESAD", "baseline_vs_stress", 15, 400),
            ("Non-EEG", "relaxation1_vs_cognitive_stress", 20, 139),
        ):
            windows, decisions = defaultdict(list), defaultdict(list)
            for r in rows:
                if r["dataset"] != dataset:
                    continue
                m = metadata[r["window_id"]]
                for key in ("dataset", "participant", "condition", "true_label"):
                    if r[key] != m[key]:
                        raise ValueError(f"Prediction/time metadata mismatch for {r['window_id']}: {key}")
                if m["scoring_included"] != "1":
                    raise ValueError(f"Unexpected scoring status for {r['window_id']}")
                p = r["participant"]
                windows[p].append((float(m["normalized_session_midpoint"]), int(r["true_label"])))
                decisions[p].append((int(r[original]), int(r[adjusted])))
            if len(windows) != n_people or sum(map(len, windows.values())) != n_windows:
                raise ValueError(f"Unexpected primary cohort size for {dataset}")
            scores = {}
            for p, values in windows.items():
                y = np.array(values)[:, 1].astype(int)
                if set(y) != {0, 1}:
                    raise ValueError(f"Missing class: {dataset}/{p}")
                scores[p] = [class_balanced_accuracy(y, prediction)
                             for prediction in np.array(decisions[p]).T]
            ba0, ba_adj = np.mean(list(scores.values()), axis=0)
            expected = (
                [float(stages[dataset][k]) for k in
                 ("original_equal_participant_mean", "nuisance_removed_equal_participant_mean", "mean_delta")]
                if features == "three_signal" else
                [hr_summary[dataset, k] for k in
                 ("hr_free_original_balanced_accuracy", "hr_free_adjusted_balanced_accuracy", "hr_free_delta_ba")]
            )
            np.testing.assert_allclose([ba0, ba_adj, ba_adj - ba0], expected, rtol=0, atol=1e-11)
            yield Comparison(dataset, "I", contrast, "pooled", features, dict(windows),
                             scores, PRIMARY_V30[dataset, features], None)
    if id_sets["three_signal"] != id_sets["EDA_temperature"]:
        raise ValueError("Primary feature sets are not using identical windows")


def nine_comparisons(study_run, wesad, nine_results):
    source = load_windows(study_run, wesad)
    saved = defaultdict(dict)
    for r in read(nine_results / "nine_cell_participants_reps100.csv"):
        scores = [float(r["BA_original"]), float(r["BA_adjusted"])]
        np.testing.assert_allclose(scores[1] - scores[0], float(r["delta_BA"]), rtol=0, atol=1e-14)
        key = r["contrast"], r["subset"]
        if r["participant"] in saved[key]:
            raise ValueError(f"Duplicate saved nine-cell participant: {r}")
        saved[key][r["participant"]] = scores
    summaries = {(r["contrast"], r["subset"]): r
                 for r in read(REFERENCE / "nine_cell_summary_reps100.csv")}
    rule = {(r["contrast"], r["subset"]): float(r["rule_pred_delta_BA"])
            for r in read(REFERENCE / "diagnostic_real_cells.csv")}
    for contrast in ("baseline", "amusement", "meditation"):
        for subset in ("A", "B", "pooled"):
            key = f"{contrast}_vs_stress", subset
            hist = summaries[key]
            windows = defaultdict(list)
            for r in cell_rows(source, contrast, subset):
                windows[r["participant"]].append((r["time"], r["label"]))
            if windows.keys() != saved[key].keys():
                raise ValueError(f"Participant coverage mismatch for {key}")
            labels = [y for items in windows.values() for _, y in items]
            if (len(windows), labels.count(0), labels.count(1)) != (
                int(hist["participants"]), int(hist["n_neg"]), int(hist["n_stress"])
            ):
                raise ValueError(f"Window counts do not match saved summary for {key}")
            ba0, ba_adj = np.mean(list(saved[key].values()), axis=0)
            np.testing.assert_allclose(
                [ba0, ba_adj, ba_adj - ba0],
                [float(hist[k]) for k in ("BA_original", "BA_adjusted", "obs_delta_BA")],
                rtol=0, atol=0.0005,
            )
            historical_r2 = float(hist["linear_time_r2"])
            v30 = (round(historical_r2, 2), float(hist["BA_original"]), None,
                   float(hist["obs_delta_BA"]), rule[key])
            yield Comparison("WESAD", "III", key[0], subset, "three_signal", dict(windows),
                             saved[key], v30, historical_r2)


def participant_moments(windows):
    t, y = np.asarray(windows, dtype=float).T
    if set(y) != {0, 1} or not np.all(np.isfinite(t)):
        raise ValueError("Invalid participant window metadata")
    return np.array([len(t), t.sum(), y.sum(), t @ t, y @ y, t @ y])


def r2_from_moments(moments):
    weight, t, y, t2, y2, ty = np.asarray(moments).T
    cov, vt, vy = ty - t * y / weight, t2 - t * t / weight, y2 - y * y / weight
    if np.any(vt <= 0) or np.any(vy <= 0):
        raise ValueError("Time–label association undefined")
    return np.square(cov) / (vt * vy)


@lru_cache
def bootstrap_counts(dataset, subset, people):
    # Matching cohorts share identical draws. Subsets and pooled estimates
    # are interpreted as dependent and receive pointwise intervals only.
    seed = np.random.SeedSequence([BOOT_SEED, {"WESAD": 1, "Non-EEG": 2}[dataset],
                                  {"pooled": 0, "A": 1, "B": 2}[subset]])
    rng = np.random.default_rng(seed)
    n = len(people)
    draws = rng.integers(0, n, size=(BOOT_REPS, n))
    return np.apply_along_axis(np.bincount, 1, draws, minlength=n)


def verify_r2(windows, index_counts, expected_pooled, expected_weighted, comparison):
    """Cross-check a repeated-cluster draw by expanding its member windows."""
    people = sorted(windows)
    values = np.concatenate([np.tile(windows[p], (count, 1))
                             for p, count in zip(people, index_counts) if count])
    weights = np.concatenate([np.repeat(1 / len(windows[p]), len(windows[p]) * count)
                              for p, count in zip(people, index_counts) if count])
    centered = values - np.average(values, axis=0, weights=weights)
    weighted_cov = (centered.T * weights) @ centered
    np.testing.assert_allclose(np.corrcoef(values.T)[0, 1] ** 2, expected_pooled, atol=1e-12,
                               err_msg=str(comparison.identity))
    np.testing.assert_allclose(weighted_cov[0, 1] ** 2 / np.prod(weighted_cov.diagonal()),
                               expected_weighted, atol=1e-12, err_msg=str(comparison.identity))


def evaluate(comparison):
    people = tuple(sorted(comparison.windows_by_person))
    base = np.stack([participant_moments(comparison.windows_by_person[p]) for p in people])
    weighted = base / base[:, :1]
    ba = np.array([comparison.ba_by_person[p] for p in people])
    ba0, ba_adj = np.mean(ba, axis=0)
    observed = ba_adj - ba0
    full_r2 = r2_from_moments(base.sum(axis=0))
    weighted_r2 = r2_from_moments(weighted.sum(axis=0))
    training_r2 = r2_from_moments(weighted.sum(axis=0) - weighted)
    predicted = -np.array([full_r2, weighted_r2]) * (ba0 - 0.5)
    err = observed - predicted
    ds = comparison.identity
    h_r2, h_ba, h_adj, h_observed, h_predicted = comparison.v30
    if comparison.saved_r2_rounded is not None:
        np.testing.assert_allclose(full_r2, comparison.saved_r2_rounded, rtol=0, atol=0.0005)
    np.testing.assert_allclose(full_r2, h_r2, rtol=0, atol=0.005)
    np.testing.assert_allclose([ba0, observed], [h_ba, h_observed], rtol=0, atol=0.0005)
    weighting = dict(ds, participants=len(people), windows=int(base[:, 0].sum()),
                     v30_r2_displayed=h_r2, saved_diagnostic_r2_rounded=comparison.saved_r2_rounded,
                     v30_ba_original=h_ba, v30_ba_adjusted=h_adj, v30_observed_delta_ba=h_observed,
                     v30_predicted_delta_ba=h_predicted,
                     r2_pooled=full_r2, r2_participant_weighted=weighted_r2,
                     training_folds=len(training_r2),
                     training_weighted_r2_mean=training_r2.mean(),
                     training_weighted_r2_sd=training_r2.std(ddof=1),
                     training_weighted_r2_median=np.median(training_r2),
                     training_weighted_r2_min=training_r2.min(), training_weighted_r2_max=training_r2.max(),
                     training_weighted_r2_by_holdout="|".join(f"{p}:{v:.12f}" for p, v in zip(people, training_r2)),
                     ba_original=ba0, ba_adjusted=ba_adj, observed_delta_ba=observed,
                     predicted_delta_ba_pooled=predicted[0], predicted_delta_ba_participant_weighted=predicted[1],
                     observed_minus_predicted_pooled=err[0], observed_minus_predicted_participant_weighted=err[1])

    counts = bootstrap_counts(comparison.dataset, comparison.subset, people)
    observed_boot_original, observed_boot_adjusted = (counts @ ba / len(people)).T
    observed_boot = observed_boot_adjusted - observed_boot_original
    boot_r2_pooled = r2_from_moments(counts @ base)
    boot_r2_weighted = r2_from_moments(counts @ weighted)
    verify_r2(comparison.windows_by_person, np.ones(len(people), int), full_r2, weighted_r2, comparison)
    for i in (0, BOOT_REPS - 1):
        verify_r2(comparison.windows_by_person, counts[i], boot_r2_pooled[i], boot_r2_weighted[i], comparison)

    bootstrap = []
    for index, (definition, r2_boot) in enumerate((
        ("pooled", boot_r2_pooled), ("participant_weighted", boot_r2_weighted)
    )):
        predicted_boot = -r2_boot * (observed_boot_original - 0.5)
        errors = observed_boot - predicted_boot
        lower, upper = np.percentile(errors, [2.5, 97.5])
        bootstrap.append(dict(ds, participants=len(people), r2_definition=definition,
                              interval="conditional saved-prediction participant-bootstrap percentile 95%",
                              bootstrap_seed_master=BOOT_SEED, bootstrap_replicates=len(errors),
                              observed_delta_ba=observed, predicted_delta_ba=predicted[index],
                              observed_minus_predicted=err[index], ci_2_5=lower, ci_97_5=upper,
                              bootstrap_mean_error=errors.mean(), bootstrap_sd_error=errors.std(ddof=1)))
    return weighting, bootstrap


def write_csv(output, name, rows):
    with (output / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_window_arguments(parser)
    parser.add_argument("--nine-results", type=Path, required=True, help="Full nine-cell run output directory")
    parser.add_argument("--output", type=Path, required=True, help="New results directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    weighting, bootstrap = [], []
    primary = primary_comparisons(args.study_run)
    nine = nine_comparisons(args.study_run, args.wesad, args.nine_results)
    for comparison in [*primary, *nine]:
        weighted_row, boot_rows = evaluate(comparison)
        weighting.append(weighted_row)
        bootstrap.extend(boot_rows)
    if len(weighting) != 13 or len(bootstrap) != 26:
        raise ValueError("Expected 4 primary and 9 WESAD comparisons, two interval definitions per comparison")
    write_csv(args.output, "PASS2_WEIGHTING_CHECK.csv", weighting)
    write_csv(args.output, "PASS2_PREDICTION_ERROR_BOOTSTRAP.csv", bootstrap)


if __name__ == "__main__":
    main()
