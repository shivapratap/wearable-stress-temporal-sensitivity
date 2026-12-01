#!/usr/bin/env python3
"""Restartable, label-blind Study 2E representation extraction.

Each window is materialized once as an atomic NPZ cache entry. Consolidated CSV
tables are regenerated from the cache, so an interrupted run can be resumed
without duplicating rows or corrupting completed windows.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import psutil
from scipy.signal import welch

import torch

from study2e_normwear_adapter_v1 import (
    CHANNEL_ORDER, PROJECT_ROOT, N_SEGMENTS, SEGMENT_SAMPLES,
    extract_pooled_embeddings, load_frozen_encoder, preprocess_window,
    raw_window, read_csv,
)

MANIFESTS = (
    PROJECT_ROOT / "01_data/manifests/windows_60s/noneeg_windows_60s.csv",
    PROJECT_ROOT / "01_data/manifests/windows_60s/wesad_windows_60s.csv",
)
OUT = PROJECT_ROOT / "data/study2e"
CACHE = OUT / "representation_cache_v1"
TABLE_DIR = OUT / "representations_v1"
META_FIELDS = [
    "dataset", "subject_id", "session_id", "recording_id", "window_id",
    "condition_original", "condition_canonical", "condition_interval_id",
    "window_index_within_condition", "window_start_sec", "window_end_sec", "start_sample_primary",
    "end_sample_primary", "modality_sample_bounds", "source_files",
    "channel_configuration",
]
R1_NAMES = ("mean", "sd", "median", "iqr", "range", "slope_per_s",
            "first_diff_rms", "first_diff_abs_mean", "rms", "q95_minus_q05")
R3_BASE_NAMES = ("mean", "sd", "median", "iqr", "range", "slope_per_s",
                 "first_diff_rms", "rms")
BANDS = ((0.0, 0.1), (0.1, 0.5), (0.5, 1.5))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def signal_stats(x: np.ndarray, fs: float) -> dict[str, float]:
    x = np.asarray(x, dtype=np.float64).ravel()
    t = np.arange(len(x), dtype=np.float64) / fs
    slope = float(np.polyfit(t, x, 1)[0]) if len(x) > 1 else float("nan")
    d = np.diff(x)
    return {
        "mean": float(np.mean(x)), "sd": float(np.std(x)),
        "median": float(np.median(x)),
        "iqr": float(np.percentile(x, 75) - np.percentile(x, 25)),
        "range": float(np.max(x) - np.min(x)), "slope_per_s": slope,
        "first_diff_rms": float(np.sqrt(np.mean(d * d))) if len(d) else 0.0,
        "first_diff_abs_mean": float(np.mean(np.abs(d))) if len(d) else 0.0,
        "rms": float(np.sqrt(np.mean(x * x))),
        "q95_minus_q05": float(np.percentile(x, 95) - np.percentile(x, 5)),
    }


def band_powers(x: np.ndarray, fs: float) -> list[float]:
    x = np.asarray(x, dtype=np.float64).ravel()
    f, p = welch(x, fs=fs, nperseg=min(256, len(x)))
    out = []
    for lo, hi in BANDS:
        if hi > fs / 2:
            out.append(float("nan"))
        else:
            mask = (f >= lo) & (f < hi)
            out.append(float(np.trapz(p[mask], f[mask])) if mask.any() else 0.0)
    return out


def feature_vector_native(arrays: dict[str, np.ndarray], rates: dict[str, float], channels: tuple[str, ...], kind: str) -> np.ndarray:
    vals: list[float] = []
    for ch in channels:
        st = signal_stats(arrays[ch], rates[ch])
        if kind == "r1":
            vals.extend(st[n] for n in R1_NAMES)
        else:
            vals.extend(st[n] for n in R3_BASE_NAMES)
            vals.extend(band_powers(arrays[ch], rates[ch]))
    return np.asarray(vals, dtype=np.float32)


def feature_vector_matched(processed: np.ndarray, channels: tuple[str, ...], kind: str) -> np.ndarray:
    # processed is [10, channels, 390]. For matched R3, summarize each local
    # 6-second statistic by its across-segment mean and SD, as frozen in the
    # method document. R1 uses the same per-segment summaries and aggregates
    # them identically so the signal transform—not a different window—is the
    # comparison.
    vals: list[float] = []
    for j, _ in enumerate(channels):
        segs = processed[:, j, :]
        if kind == "r1":
            names = R1_NAMES
            local = np.asarray([[signal_stats(seg, 65.0)[n] for n in names] for seg in segs])
        else:
            local = np.asarray([[*([signal_stats(seg, 65.0)[n] for n in R3_BASE_NAMES]), *band_powers(seg, 65.0)] for seg in segs])
        vals.extend(np.mean(local, axis=0))
        vals.extend(np.std(local, axis=0))
    return np.asarray(vals, dtype=np.float32)


@torch.no_grad()
def batched_pooled_embedding(model, processed: np.ndarray) -> np.ndarray:
    """Run all ten fixed segments in one encoder call, then CLS-pool."""
    y = model.get_embedding(torch.from_numpy(processed), sampling_rate=65, device=torch.device("cpu"))
    if tuple(y.shape[:2]) != (10, processed.shape[1]) or y.shape[-1] != 768:
        raise RuntimeError(f"unexpected encoder output {tuple(y.shape)}")
    return y[:, :, 0, :].detach().cpu().numpy().mean(axis=0).reshape(-1)


def metadata(row: dict[str, str], channels: tuple[str, ...]) -> dict[str, str]:
    return {k: row.get(k, "") for k in META_FIELDS if k != "channel_configuration"} | {"channel_configuration": "+".join(channels)}


def atomic_save(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp + ".npz", path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def main() -> None:
    t0 = time.perf_counter()
    rows = []
    for manifest in MANIFESTS:
        rows.extend(read_csv(manifest))
    if len(rows) != 1419 or len({r["window_id"] for r in rows}) != 1419:
        raise RuntimeError("Expected exactly 1,419 unique manifest windows")
    shard_count = int(os.environ.get("STUDY2E_SHARD_COUNT", "1"))
    shard_index = int(os.environ.get("STUDY2E_SHARD_INDEX", "0"))
    if not 0 <= shard_index < shard_count:
        raise RuntimeError("Invalid shard index/count")
    work_rows = rows[shard_index::shard_count]

    model = load_frozen_encoder()
    processed_count = 0
    created = 0
    for i, row in enumerate(work_rows, 1):
        cache = CACHE / row["dataset"].replace("-", "_") / row["subject_id"] / f"{row['window_id']}.npz"
        if cache.exists():
            try:
                z = np.load(cache, allow_pickle=False)
                if z["eda_embedding"].shape == (768,) and z["all_embedding"].shape == (3072,):
                    processed_count += 1
                    continue
            except Exception:
                pass
        arrays, rates = raw_window(row)
        eda_proc, _ = preprocess_window(row, ("EDA",))
        all_proc, _ = preprocess_window(row, CHANNEL_ORDER)
        eda_emb = batched_pooled_embedding(model, eda_proc)
        all_emb = batched_pooled_embedding(model, all_proc)
        vals = {
            "eda_embedding": eda_emb.astype(np.float32),
            "all_embedding": all_emb.astype(np.float32),
            "eda_r1_native": feature_vector_native(arrays, rates, ("EDA",), "r1"),
            "eda_r3_native": feature_vector_native(arrays, rates, ("EDA",), "r3"),
            "all_r1_native": feature_vector_native(arrays, rates, CHANNEL_ORDER, "r1"),
            "all_r3_native": feature_vector_native(arrays, rates, CHANNEL_ORDER, "r3"),
            "eda_r1_matched": feature_vector_matched(eda_proc, ("EDA",), "r1"),
            "eda_r3_matched": feature_vector_matched(eda_proc, ("EDA",), "r3"),
            "all_r1_matched": feature_vector_matched(all_proc, CHANNEL_ORDER, "r1"),
            "all_r3_matched": feature_vector_matched(all_proc, CHANNEL_ORDER, "r3"),
        }
        if not all(np.isfinite(v).all() for v in vals.values()):
            raise RuntimeError(f"Non-finite representation at {row['window_id']}")
        atomic_save(cache, **vals)
        created += 1
        processed_count += 1
        if i == 1 or i % 25 == 0:
            print(f"shard={shard_index}/{shard_count} window={i}/{len(work_rows)} cached={processed_count} new={created} rss_gb={psutil.Process().memory_info().rss/2**30:.3f}", flush=True)

    if os.environ.get("STUDY2E_WORKER_ONLY", "0") == "1":
        print(json.dumps({"shard": shard_index, "shards": shard_count, "windows": len(work_rows), "new_cache_entries": created, "elapsed_seconds": time.perf_counter() - t0, "peak_rss_gb": psutil.Process().memory_info().rss / 2**30}, indent=2), flush=True)
        return

    # Consolidate all cache entries in manifest order; no label-based filtering.
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    specs = {
        "normwear_eda_only.csv": "eda_embedding",
        "normwear_eda_acc.csv": "all_embedding",
        "r1_native_eda_only.csv": "eda_r1_native",
        "r1_native_eda_acc.csv": "all_r1_native",
        "r3_native_eda_only.csv": "eda_r3_native",
        "r3_native_eda_acc.csv": "all_r3_native",
        "r1_matched_eda_only.csv": "eda_r1_matched",
        "r1_matched_eda_acc.csv": "all_r1_matched",
        "r3_matched_eda_only.csv": "eda_r3_matched",
        "r3_matched_eda_acc.csv": "all_r3_matched",
    }
    handles = {}
    writers = {}
    try:
        for filename, key in specs.items():
            p = TABLE_DIR / filename
            f = p.open("w", newline="")
            handles[filename] = f
            writers[filename] = (key, None)
        first = np.load(CACHE / rows[0]["dataset"].replace("-", "_") / rows[0]["subject_id"] / f"{rows[0]['window_id']}.npz")
        for filename, key in specs.items():
            dim = int(first[key].shape[0])
            names = [f"f{i:04d}" for i in range(dim)]
            if key == "eda_embedding": names = [f"embedding_{i:04d}" for i in range(dim)]
            elif key == "all_embedding": names = [f"embedding_{i:04d}" for i in range(dim)]
            elif "r1" in key and "native" in key: names = [f"{ch}_{n}" for ch in (("EDA",) if "eda_only" in filename else CHANNEL_ORDER) for n in R1_NAMES]
            elif "r3" in key and "native" in key: names = [f"{ch}_{n}" for ch in (("EDA",) if "eda_only" in filename else CHANNEL_ORDER) for n in (*R3_BASE_NAMES, "band_0_0_1", "band_0_1_0_5", "band_0_5_1_5")]
            elif "r1" in key: names = [f"{ch}_{agg}_{n}" for ch in (("EDA",) if "eda_only" in filename else CHANNEL_ORDER) for agg in ("segmean", "segsd") for n in R1_NAMES]
            elif "r3" in key: names = [f"{ch}_{agg}_{n}" for ch in (("EDA",) if "eda_only" in filename else CHANNEL_ORDER) for agg in ("segmean", "segsd") for n in (*R3_BASE_NAMES, "band_0_0_1", "band_0_1_0_5", "band_0_5_1_5")]
            fieldnames = META_FIELDS + names
            w = csv.DictWriter(handles[filename], fieldnames=fieldnames); w.writeheader(); writers[filename] = (key, w)
        for row in rows:
            cache = CACHE / row["dataset"].replace("-", "_") / row["subject_id"] / f"{row['window_id']}.npz"
            z = np.load(cache, allow_pickle=False)
            for filename, (key, w) in writers.items():
                record = metadata(row, ("EDA",) if "eda_only" in filename else CHANNEL_ORDER)
                record.update({name: f"{float(value):.10g}" for name, value in zip(w.fieldnames[len(META_FIELDS):], z[key])})
                w.writerow(record)
    finally:
        for f in handles.values(): f.close()

    digest = {}
    for filename in specs:
        digest[filename] = {"sha256": sha256(TABLE_DIR / filename), "rows": sum(1 for _ in TABLE_DIR.joinpath(filename).open()) - 1}
    (OUT / "representation_output_hashes.json").write_text(json.dumps({"tables": digest, "elapsed_seconds": time.perf_counter() - t0, "cache_entries": processed_count}, indent=2) + "\n")
    print(json.dumps({"windows": len(rows), "new_cache_entries": created, "cache_entries": processed_count, "elapsed_seconds": time.perf_counter() - t0, "peak_rss_gb": psutil.Process().memory_info().rss / 2**30, "tables": digest}, indent=2), flush=True)


if __name__ == "__main__":
    main()
