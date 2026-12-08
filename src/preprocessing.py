"""
Preprocessing for EIT frames.

Golden rule: anything that is *learned from data* (mean, std, PCA, ...) must be
fitted on the training split only. That's why scaling is done with an sklearn
`StandardScaler` placed inside a Pipeline (see `make_pipeline_with_scaler`),
and not here on the full dataset.

Steps available here (all stateless, safe to apply before splitting):
  1. remove_zero_channels  : drop the 48 measurements that are always 0 -> 208 features
  2. subtract_baseline     : frame - baseline ('diff') or (frame - baseline) / baseline ('relative')
                             (task 2 only: the lab gives one baseline per recording)
  3. smooth_within_recording : optional moving average along time, never across recordings
  4. to_image              : reshape to (16 injections x 16 pairs) e.g. for a CNN
"""

from __future__ import annotations

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data_loader import EITDataset, N_MEAS

# Indices (0-based) of the 48 measurements that are exactly 0 in every frame of
# every file of MLdata-20261121 (3 per current injection: the measurement pairs
# that touch the injecting electrodes). Checked by `find_zero_channels`.
ZERO_CHANNELS = np.array([
    0, 1, 15, 16, 17, 18, 33, 34, 35, 50, 51, 52, 67, 68, 69, 84, 85, 86,
    101, 102, 103, 118, 119, 120, 135, 136, 137, 152, 153, 154, 169, 170, 171,
    186, 187, 188, 203, 204, 205, 220, 221, 222, 237, 238, 239, 240, 254, 255,
])
USEFUL_CHANNELS = np.setdiff1d(np.arange(N_MEAS), ZERO_CHANNELS)  # 208 indices


def find_zero_channels(X: np.ndarray) -> np.ndarray:
    """Return the indices of columns that are 0 in every frame."""
    return np.where(np.all(X == 0, axis=0))[0]


def remove_zero_channels(X: np.ndarray, check: bool = True) -> np.ndarray:
    """(n, 256) -> (n, 208). With check=True, raises if the zero pattern changed (e.g. new data)."""
    if check:
        zeros = find_zero_channels(X)
        if not np.array_equal(zeros, ZERO_CHANNELS):
            raise ValueError(f"zero-channel pattern differs from the expected one: {zeros.tolist()}")
    return X[:, USEFUL_CHANNELS]


def subtract_baseline(X: np.ndarray, baseline: np.ndarray, mode: str = "diff") -> np.ndarray:
    """Baseline correction, frame by frame. X and baseline both (n, 256) or both (n, 208).

    'diff'     : X - B               (what the lab's mean_diff/median_diff are computed on)
    'relative' : (X - B) / B         (classic time-difference EIT normalisation; zero channels -> 0)
    """
    if np.isnan(baseline).any():
        raise ValueError("no baseline available for these frames (task 1 has none)")
    diff = X - baseline
    if mode == "diff":
        return diff
    if mode == "relative":
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(baseline != 0, diff / baseline, 0.0)
        return rel
    raise ValueError(f"unknown mode {mode!r}")


def smooth_within_recording(X: np.ndarray, recording: np.ndarray, window: int = 5) -> np.ndarray:
    """Causal moving average over the last `window` frames of the SAME recording.

    Causal (past frames only) so it could run online on the robot, and it never
    mixes two recordings. window=1 -> no change.
    """
    if window <= 1:
        return X.copy()
    out = np.empty_like(X, dtype=float)
    for r in np.unique(recording):
        idx = np.where(recording == r)[0]
        c = np.cumsum(X[idx], axis=0)
        c = np.vstack([np.zeros((1, X.shape[1])), c])
        k = np.arange(1, len(idx) + 1)
        lo = np.maximum(0, k - window)
        out[idx] = (c[k] - c[lo]) / (k - lo)[:, None]
    return out


def to_image(X: np.ndarray) -> np.ndarray:
    """(n, 256) -> (n, 16, 16): rows = current injection, columns = measurement pair."""
    if X.shape[1] != N_MEAS:
        raise ValueError("to_image needs the full 256 values (call it before remove_zero_channels)")
    return X.reshape(-1, 16, 16)


def build_features(ds: EITDataset, baseline: str | None = None, smooth: int = 1) -> np.ndarray:
    """One-call feature builder used by everyone -> (n, 208).

    baseline : None (raw, the only option for task 1), 'diff' or 'relative' (task 2)
    smooth   : moving-average window (1 = off)
    """
    X = ds.X.astype(float)
    if baseline is not None:
        X = subtract_baseline(X, ds.baseline, mode=baseline)
    X = remove_zero_channels(X)  # baseline is also 0 there, so zeros stay zeros after correction
    if smooth > 1:
        X = smooth_within_recording(X, ds.recording, smooth)
    return X


def make_pipeline_with_scaler(model):
    """Standardisation fitted on the training data only, followed by `model`."""
    return make_pipeline(StandardScaler(), model)
