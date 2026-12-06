import numpy as np
import wfdb

from .channel_selection import select_ecg_channel
from .filter_ecg import butterworth_filter
from .labels import SYMBOL_TO_AAMI
from .normalization import zscore_normalize
from .resampling import resample_heartbeats
from .rr_features import compute_rr_features, map_peak_rr_features
from .segmentation import segment_heartbeats


def preprocess_record(
    record_path,
    fs=360,
    lowcut=0.5,
    highcut=40.0,
    order=3,
    pre_r=180,
    post_r=180,
    target_features=32,
    epsilon=1e-8,
    include_rr=False,
    local_rr_window=10,
):
    # 1. Load record
    record = wfdb.rdrecord(record_path)
    if record.fs != fs:
        raise ValueError(f"Unexpected sampling frequency: {record.fs}")

    # 2. Select channel and filter continuous ECG before cutting beats
    signal, channel = select_ecg_channel(record)
    filtered = butterworth_filter(signal, fs, lowcut, highcut, order)

    # 3. Load annotations filtered to AAMI classes (sorted by sample index)
    annotation = wfdb.rdann(record_path, "atr")
    aami_pairs = sorted(
        (
            (int(r), symbol)
            for r, symbol in zip(annotation.sample, annotation.symbol)
            if symbol in SYMBOL_TO_AAMI
        ),
        key=lambda pair: pair[0],
    )
    aami_peaks = np.asarray([r for r, _ in aami_pairs], dtype=int)
    peak_to_symbol = {r: symbol for r, symbol in aami_pairs}

    # 4. Compute RR timing features on full AAMI beat sequence prior to edge filtering
    rr_all = compute_rr_features(aami_peaks, fs=fs, local_window=local_rr_window)

    # 5. Segment heartbeats via shared helper
    heartbeats, peaks = segment_heartbeats(
        filtered, aami_peaks, pre_r=pre_r, post_r=post_r
    )
    labels = np.asarray(
        [SYMBOL_TO_AAMI[peak_to_symbol[int(r)]] for r in peaks]
    )
    rr_features = map_peak_rr_features(aami_peaks, peaks, rr_all)

    # 6. Normalize per beat and resample morphology
    normalized = zscore_normalize(heartbeats, epsilon)
    morphology = resample_heartbeats(normalized, target_features)
    features = (
        np.hstack([morphology, rr_features]).astype(np.float32)
        if include_rr
        else morphology.astype(np.float32)
    )

    return {
        "X": features,
        "y": labels,
        "r_peaks": peaks,
        "normalized_beats": normalized.astype(np.float32),
        "rr_features": rr_features,
        "channel": channel,
        "record_id": record.record_name,
    }
