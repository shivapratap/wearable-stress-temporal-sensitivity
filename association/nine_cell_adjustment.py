#!/usr/bin/env python3
"""Reproduce the nine overlapping WESAD contrasts using the original LOSO pipeline."""
import argparse, csv, importlib.util, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np

from paths import SIM, add_window_arguments, audit_work

FEATURES = [f"{c}_{s}" for c in ("eda", "temp") for s in (
    "mean", "median", "std", "variance", "min", "max", "range", "rms", "mean_abs",
    "first_diff_mean", "first_diff_std", "first_diff_mean_abs")] + ["hr_median_bpm"]
CONTRASTS = ["baseline", "amusement", "meditation"]   # each vs stress
SUBSETS = ["A", "B", "pooled"]
BOOT_SEED = 2027


def read(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def versions(wesad):
    v = {}
    for q in sorted(wesad.glob("S*/S*_quest.csv")):
        line = next(l for l in q.read_text(errors="replace").splitlines() if l.startswith("# ORDER;"))
        f = [x.strip() for x in line.split(";")[1:] if x.strip()]
        v[q.parent.name] = "A" if f.index("Fun") < f.index("TSST") else "B"
    return v


def load_windows(study_run, wesad):
    work = audit_work(study_run)
    times = work / 'reports/generated/STAGE3_TIME_VARIABLES.csv'
    features = work / 'manifests/generated/STAGE1_COMMON_FEATURE_TABLE.csv'
    t = {r["window_id"]: float(r["normalized_session_midpoint"]) for r in read(times) if r["dataset"] == "WESAD"}
    ver = versions(wesad); out = []
    for r in read(features):
        if r["dataset"] != "WESAD" or r["all_three_valid"] != "1": continue
        c = r["condition"]
        if c == "baseline" and r["scoring_role"] != "primary_rest_scored": continue  # same 240 as the paper
        if c not in ("baseline", "stress", "amusement", "meditation"): continue
        x = [float(r[f]) for f in FEATURES]
        if not np.isfinite(x).all(): raise ValueError(f"non-finite feature in {r['window_id']}")
        out.append({"window_id": r["window_id"], "participant": r["participant"], "version": ver[r["participant"]],
                    "condition": c, "start_sec": float(r["start_sec"]), "time": t[r["window_id"]], "x": x})
    return out


def cell_rows(W, neg, subset):
    rows = [dict(r, label=int(r["condition"] == "stress")) for r in W
            if r["condition"] in (neg, "stress") and (subset == "pooled" or r["version"] == subset)]
    rows.sort(key=lambda r: (r["participant"], r["start_sec"], r["window_id"]))
    return rows


def overlap(rows, bw=0.05):
    t = np.array([r["time"] for r in rows]); y = np.array([r["label"] for r in rows])
    cnt = defaultdict(int)
    for r in rows: cnt[(r["participant"], r["label"])] += 1
    w = np.array([1.0 / cnt[(r["participant"], r["label"])] for r in rows])
    edges = np.arange(0, 1 + bw / 2, bw)
    h0 = np.histogram(t[y == 0], edges, weights=w[y == 0])[0]; h1 = np.histogram(t[y == 1], edges, weights=w[y == 1])[0]
    ovl = float(np.minimum(h0 / h0.sum(), h1 / h1.sum()).sum())
    t0, t1 = t[y == 0], t[y == 1]
    auc = float(((t1[:, None] > t0[None, :]).sum() + 0.5 * (t1[:, None] == t0[None, :]).sum()) / (len(t0) * len(t1)))
    r_pb = float(np.corrcoef(t, y)[0, 1])
    return {"OVL_ppt_equal_bw0.05": round(ovl, 3), "time_AUROC": round(auc, 3),
            "linear_time_r2": round(r_pb ** 2, 3), "centroid_gap": round(float(t1.mean() - t0.mean()), 3)}


def loso(sim, X, labels, rows, arm, times):
    groups = defaultdict(list)
    for i, r in enumerate(rows): groups[r["participant"]].append(i)
    people = sorted(groups); ba = {}
    for p in people:
        te = np.asarray(groups[p]); tr = np.asarray([i for q in people if q != p for i in groups[q]])
        ba[p] = sim.fit_arm(X, labels, rows, tr, te, arm, times)[0]
    return ba


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--boot", type=int, default=10000); ap.add_argument("--dry-run", action="store_true")
    add_window_arguments(ap)
    ap.add_argument("--output", type=Path, required=True, help="New results directory")
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    W = load_windows(a.study_run, a.wesad)
    if not a.dry_run:
        spec = importlib.util.spec_from_file_location("sim", SIM); sim = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sim); A, B = sim.loading_vectors()
    summary, per_ppt = [], []; t0 = time.time()
    for neg in CONTRASTS:
        for sub in SUBSETS:
            rows = cell_rows(W, neg, sub); cell = f"{neg}_vs_stress|{sub}"
            people = sorted({r["participant"] for r in rows})
            rec = {"contrast": f"{neg}_vs_stress", "subset": sub, "participants": len(people),
                   "n_neg": sum(1 for r in rows if r["label"] == 0), "n_stress": sum(r["label"] for r in rows), **overlap(rows)}
            if a.dry_run:
                summary.append(rec); continue
            labels = np.asarray([r["label"] for r in rows]); times = np.asarray([r["time"] for r in rows])
            X = np.asarray([r["x"] for r in rows], float)
            o = loso(sim, X, labels, rows, "original", times); j = loso(sim, X, labels, rows, "actual_time_adjusted", times)
            d = np.array([j[p] - o[p] for p in people])
            boot = d[np.random.default_rng(BOOT_SEED).integers(0, len(d), (a.boot, len(d)))].mean(1)
            for p in people: per_ppt.append({"contrast": rec["contrast"], "subset": sub, "participant": p, "BA_original": o[p], "BA_adjusted": j[p], "delta_BA": j[p] - o[p]})
            # condition-only prediction on this cell's schedule (labels and times unchanged)
            sd_rows = [{"participant": r["participant"], "time": r["time"], "label": r["label"]} for r in rows]
            sim_d, sim_o = [], []
            for rep in range(1, a.reps + 1):  # paper uses repetitions 1..100
                draws = sim.base_draws("WESAD", sd_rows, rep)
                Xs = sim.make_features(labels, draws, "condition_only", A, B)
                so = loso(sim, Xs, labels, sd_rows, "original", times); sj = loso(sim, Xs, labels, sd_rows, "actual_time_adjusted", times)
                sim_o.append(np.mean([so[p] for p in people])); sim_d.append(np.mean([sj[p] - so[p] for p in people]))
            rec.update({"BA_original": round(float(np.mean([o[p] for p in people])), 3),
                        "BA_adjusted": round(float(np.mean([j[p] for p in people])), 3),
                        "obs_delta_BA": round(float(d.mean()), 3),
                        "obs_CI_2.5": round(float(np.percentile(boot, 2.5)), 3), "obs_CI_97.5": round(float(np.percentile(boot, 97.5)), 3),
                        "sim_condonly_BA_original": round(float(np.mean(sim_o)), 3),
                        "pred_delta_BA_condonly": round(float(np.mean(sim_d)), 3), "pred_MC_SD": round(float(np.std(sim_d, ddof=1)), 3) if a.reps > 1 else "",
                        "sim_reps": a.reps})
            summary.append(rec)
            print(f"  done {cell}  ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)
    tag = "dryrun" if a.dry_run else f"reps{a.reps}"
    with open(a.output / f"nine_cell_summary_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[-1].keys())); w.writeheader(); w.writerows(summary)
    if per_ppt:
        with open(a.output / f"nine_cell_participants_{tag}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_ppt[0].keys())); w.writeheader(); w.writerows(per_ppt)
    cols = ["contrast", "subset", "participants", "n_neg", "n_stress", "OVL_ppt_equal_bw0.05", "time_AUROC", "linear_time_r2"]
    if not a.dry_run: cols += ["BA_original", "obs_delta_BA", "obs_CI_2.5", "obs_CI_97.5", "pred_delta_BA_condonly", "pred_MC_SD"]
    short = {"OVL_ppt_equal_bw0.05": "OVL", "time_AUROC": "tAUC", "linear_time_r2": "r2_t", "participants": "P",
             "BA_original": "BA0", "obs_delta_BA": "dBA_obs", "obs_CI_2.5": "lo", "obs_CI_97.5": "hi",
             "pred_delta_BA_condonly": "dBA_pred", "pred_MC_SD": "SD"}
    print("  ".join(f"{short.get(c, c):>{21 if c == 'contrast' else 7}}" for c in cols))
    for r in summary: print("  ".join(f"{str(r[c]):>{21 if c == 'contrast' else 7}}" for c in cols))
    if not a.dry_run:
        ref = next(r for r in summary if r["contrast"] == "baseline_vs_stress" and r["subset"] == "pooled")
        print(f"\nCheck: pooled baseline vs stress should match the paper (0.861 -> 0.568, delta -0.294): "
              f"{ref['BA_original']} -> {ref['BA_adjusted']}, delta {ref['obs_delta_BA']}; "
              f"condition-only prediction should match -0.229 (SD 0.033) at 100 reps: {ref['pred_delta_BA_condonly']} (SD {ref['pred_MC_SD']})")
    print(f"Wrote {a.output}/nine_cell_summary_{tag}.csv")


if __name__ == "__main__":
    main()
