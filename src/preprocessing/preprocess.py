import numpy as np
import wfdb

from .channel_selection import select_ecg_channel
from .filter_ecg import butterworth_filter
from .labels import SYMBOL_TO_AAMI
from .normalization import zscore_normalize
from .resampling import resample_heartbeats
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
):
    # 1. Load record
    record = wfdb.rdrecord(record_path)
    if record.fs != fs:
        raise ValueError(f"Unexpected sampling frequency: {record.fs}")

    # 2. Select channel and filter ECG
    signal, channel = select_ecg_channel(record)
    filtered = butterworth_filter(signal, fs, lowcut, highcut, order)

    # 3. Load annotations filtered to AAMI classes
    annotation = wfdb.rdann(record_path, "atr")
    aami_pairs = [
        (int(r), symbol)
        for r, symbol in zip(annotation.sample, annotation.symbol)
        if symbol in SYMBOL_TO_AAMI
    ]
    aami_peaks = np.asarray([r for r, _ in aami_pairs], dtype=int)
    peak_to_symbol = {r: symbol for r, symbol in aami_pairs}

    # 4. Segment heartbeats via shared helper
    heartbeats, peaks = segment_heartbeats(
        filtered, aami_peaks, pre_r=pre_r, post_r=post_r
    )
    labels = np.asarray(
        [SYMBOL_TO_AAMI[peak_to_symbol[int(r)]] for r in peaks]
    )

    # 5. Normalize and resample
    normalized = zscore_normalize(heartbeats, epsilon)
    features = resample_heartbeats(normalized, target_features)

    return {
        "X": features,
        "y": labels,
        "r_peaks": peaks,
        "channel": channel,
        "record_id": record.record_name,
    }
