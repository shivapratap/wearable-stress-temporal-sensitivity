"""Study 2E frozen NormWear adapter v1.

This adapter does not modify the downloaded NormWear repository. It explicitly
bridges the released bare checkpoint and the Study 2E signal contract.
"""
from __future__ import annotations

import csv
import os
import pickle
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import detrend, resample_poly
import torch

PROJECT_ROOT = Path(os.environ["STUDY2A_NW_WORK"])
NORMWEAR_ROOT = Path(os.environ["STUDY2A_NW_REPO"])
CHECKPOINT_PATH = Path(os.environ["STUDY2A_NW_CHECKPOINT"])
RAW_ROOT = Path(os.environ["STUDY2A_NW_RAW"])
CHANNEL_ORDER = ("EDA", "ax", "ay", "az")
TARGET_FS_HZ = 65
SEGMENT_SECONDS = 6
SEGMENT_SAMPLES = TARGET_FS_HZ * SEGMENT_SECONDS
N_SEGMENTS = 10
GAUSSIAN_SIGMA_SAMPLES = 1.3
GAUSSIAN_BOUNDARY_MODE = "reflect"
REPO_COMMIT = "ae87d940d907e1a0d104d313bde968aa8ce23099"
CHECKPOINT_SHA256 = "36d0bca18356ccfc8e8916058bf838f26f1212a646f5780b487ad78581a92561"

if str(NORMWEAR_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(NORMWEAR_ROOT.parent))
from NormWear.main_model import NormWearModel  # noqa: E402


def _header_channels(path: Path):
    lines = [x.strip() for x in path.read_text(errors="replace").splitlines() if x.strip()]
    first = lines[0].split()
    channels = []
    for line in lines[1 : 1 + int(first[1])]:
        m = re.search(r"([-+0-9.eE]+)\(([-+0-9.eE]+)\)/", line)
        gain, baseline = (float(m.group(1)), float(m.group(2))) if m else (1.0, 0.0)
        channels.append((line.split()[-1], gain, baseline))
    return float(first[2]), int(first[3]), channels


@lru_cache(maxsize=None)
def read_noneeg(subject_id: str) -> tuple[float, dict[str, np.ndarray]]:
    stem = RAW_ROOT / "physionet-noneeg" / f"Subject{subject_id}_AccTempEDA"
    fs, n, channels = _header_channels(stem.with_suffix(".hea"))
    raw = np.fromfile(stem.with_suffix(".dat"), dtype="<i2").reshape(n, len(channels))
    out = {name: (raw[:, i].astype(np.float64) - baseline) / gain for i, (name, gain, baseline) in enumerate(channels)}
    return fs, out


@lru_cache(maxsize=None)
def read_wesad(subject_id: str) -> dict[str, np.ndarray]:
    with (RAW_ROOT / "WESAD" / subject_id / f"{subject_id}.pkl").open("rb") as f:
        wrist = pickle.load(f, encoding="latin1")["signal"]["wrist"]
    acc = np.asarray(wrist["ACC"], dtype=np.float64)
    return {"EDA": np.asarray(wrist["EDA"], dtype=np.float64).ravel(), "ax": acc[:, 0], "ay": acc[:, 1], "az": acc[:, 2]}


def raw_window(row: dict[str, str]) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    start, end = float(row["window_start_sec"]), float(row["window_end_sec"])
    if row["dataset"] == "Non-EEG":
        fs, data = read_noneeg(row["subject_id"])
        return ({k: data[k][int(round(start * fs)) : int(round(end * fs))] for k in CHANNEL_ORDER},
                {k: fs for k in CHANNEL_ORDER})
    data = read_wesad(row["subject_id"])
    rates = {"EDA": 4.0, "ax": 32.0, "ay": 32.0, "az": 32.0}
    return ({k: data[k][int(round(start * rates[k])) : int(round(end * rates[k]))] for k in CHANNEL_ORDER}, rates)


def resample_to_65(signal: np.ndarray, native_fs_hz: float) -> np.ndarray:
    """Polyphase resampling with integer rational ratios for 4, 8, and 32 Hz."""
    native = int(round(native_fs_hz))
    if native <= 0:
        raise ValueError("native sampling rate must be positive")
    # Explicit linear edge extension avoids artificial endpoint transients on
    # constant and linear signals; this boundary rule is part of the adapter.
    y = resample_poly(np.asarray(signal, dtype=np.float64), TARGET_FS_HZ, native, padtype="line")
    expected = int(round(len(signal) * TARGET_FS_HZ / native))
    if len(y) != expected:
        raise AssertionError((len(y), expected, native_fs_hz))
    return y


def preprocess_channel(signal: np.ndarray, native_fs_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (raw_65hz, processed_10x390).

    Order is frozen as: resample -> partition into ten non-overlapping 6-s
    segments -> per-segment linear least-squares detrend -> Gaussian smoothing
    sigma=1.3 samples, scipy reflect boundary.
    """
    y = resample_to_65(signal, native_fs_hz)
    expected = N_SEGMENTS * SEGMENT_SAMPLES
    if len(y) != expected:
        raise ValueError(f"60-second window produced {len(y)} samples, expected {expected}")
    raw_segments = y.reshape(N_SEGMENTS, SEGMENT_SAMPLES)
    processed = np.stack([
        gaussian_filter1d(detrend(seg, type="linear"), sigma=GAUSSIAN_SIGMA_SAMPLES, mode=GAUSSIAN_BOUNDARY_MODE)
        for seg in raw_segments
    ])
    return y, processed


def preprocess_window(row: dict[str, str], channels: Iterable[str] = CHANNEL_ORDER) -> tuple[np.ndarray, dict[str, object]]:
    arrays, rates = raw_window(row)
    processed = []
    meta = {"dataset": row["dataset"], "subject_id": row["subject_id"], "window_id": row["window_id"], "condition_canonical": row["condition_canonical"], "native_rates_hz": {k: rates[k] for k in channels}, "native_samples": {k: len(arrays[k]) for k in channels}}
    for channel in channels:
        _, p = preprocess_channel(arrays[channel], rates[channel])
        processed.append(p)
    x = np.stack(processed, axis=1).astype(np.float32)  # [10 segments, channels, 390]
    meta["processed_shape"] = tuple(x.shape)
    meta["finite"] = bool(np.isfinite(x).all())
    return x, meta


def load_frozen_encoder(device: str = "cpu") -> NormWearModel:
    """Load the official model class with a strict bare-state-dict load."""
    model = NormWearModel(optimized_cwt=True).to(torch.device(device)).eval()
    state = torch.load(CHECKPOINT_PATH, map_location="cpu")
    # The release asset is a bare state dict; strict loading is intentional.
    model.backbone.load_state_dict(state, strict=True)
    return model


@torch.no_grad()
def extract_pooled_embeddings(model: NormWearModel, processed: np.ndarray, device: str = "cpu") -> np.ndarray:
    """CLS token per segment, average ten segments, concatenate channels."""
    if processed.ndim != 3 or processed.shape[0:] != (N_SEGMENTS, processed.shape[1], SEGMENT_SAMPLES):
        raise ValueError(f"expected [10, channels, 390], got {processed.shape}")
    out = []
    for segment in processed:
        y = model.get_embedding(torch.from_numpy(segment[None]), sampling_rate=TARGET_FS_HZ, device=torch.device(device))
        if tuple(y.shape[:2]) != (1, processed.shape[1]) or y.shape[-1] != 768:
            raise RuntimeError(f"unexpected encoder output {tuple(y.shape)}")
        out.append(y[:, :, 0, :].detach().cpu().numpy()[0])
    return np.stack(out, axis=0).mean(axis=0).reshape(-1)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))
