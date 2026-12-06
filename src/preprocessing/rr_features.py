"""RR-interval timing feature computation for ECG heartbeat sequences."""
from __future__ import annotations

import numpy as np


def compute_rr_features(
    peaks: np.ndarray,
    fs: int = 360,
    local_window: int = 10,
) -> np.ndarray:
    """Compute normalized previous-RR and next-RR ratios for sorted R-peak indices.

    For each beat i in ``peaks``:
      - pre_rr[i]  = peaks[i] - peaks[i - 1] (falls back to first interval at i=0)
      - post_rr[i] = peaks[i + 1] - peaks[i] (falls back to last interval at i=N-1)
      - local_mean_rr[i] = mean of RR intervals within [i - local_window, i + local_window)
    Returns an array of shape (len(peaks), 2) containing:
      [pre_rr / local_mean_rr, post_rr / local_mean_rr].
    """
    peaks = np.asarray(peaks, dtype=np.int64)
    n = len(peaks)
    if n == 0:
        return np.empty((0, 2), dtype=np.float32)
    if n == 1:
        return np.ones((1, 2), dtype=np.float32)

    if np.any(np.diff(peaks) < 0):
        raise ValueError("peaks must be sorted in non-decreasing order.")

    rr = np.maximum(np.diff(peaks).astype(np.float64), 1.0)
    pre_rr = np.empty(n, dtype=np.float64)
    post_rr = np.empty(n, dtype=np.float64)
    local_mean = np.empty(n, dtype=np.float64)

    pre_rr[0] = rr[0]
    pre_rr[1:] = rr

    post_rr[:-1] = rr
    post_rr[-1] = rr[-1]

    w = max(1, int(local_window))
    n_rr = len(rr)
    for i in range(n):
        start = max(0, i - w)
        end = min(n_rr, i + w)
        local_mean[i] = float(np.mean(rr[start:end]))

    local_mean = np.maximum(local_mean, 1.0)
    features = np.column_stack([pre_rr / local_mean, post_rr / local_mean])
    return features.astype(np.float32)


def map_peak_rr_features(
    all_peaks: np.ndarray,
    valid_peaks: np.ndarray,
    rr_features: np.ndarray,
) -> np.ndarray:
    """Select RR feature rows corresponding to ``valid_peaks`` from sorted ``all_peaks``."""
    all_peaks = np.asarray(all_peaks, dtype=np.int64)
    valid_peaks = np.asarray(valid_peaks, dtype=np.int64)
    if len(valid_peaks) == 0:
        return np.empty((0, 2), dtype=np.float32)

    indices = np.searchsorted(all_peaks, valid_peaks)
    if np.any(indices >= len(all_peaks)) or not np.array_equal(all_peaks[indices], valid_peaks):
        raise ValueError("valid_peaks must be a subset of sorted all_peaks.")
    return rr_features[indices]
