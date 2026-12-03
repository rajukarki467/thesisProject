import wfdb

from .channel_selection import select_ecg_channel
from .filter_ecg import butterworth_filter
from .normalization import zscore_normalize
from .resampling import resample_heartbeats
from .labels import SYMBOL_TO_AAMI


def preprocess_record(
    record_path,
    fs=360,
    lowcut=0.5,
    highcut=40.0,
    order=3,
    pre_r=180,
    post_r=180,
    target_features=32,
    epsilon=1e-8
):

    # 1. Load record
    record = wfdb.rdrecord(record_path)

    if record.fs != fs:
        raise ValueError(
            f"Unexpected sampling frequency: {record.fs}"
        )

    # 2. Select channel
    signal, channel = select_ecg_channel(record)

    # 3. Filter ECG
    filtered = butterworth_filter(
        signal, fs, lowcut, highcut, order
    )

    # 4. Load annotations
    annotation = wfdb.rdann(record_path, "atr")

    # 5. Segment and map labels together
    heartbeats = []
    labels = []
    peaks = []

    for r, symbol in zip(
        annotation.sample,
        annotation.symbol
    ):

        if symbol not in SYMBOL_TO_AAMI:
            continue

        start = r - pre_r
        end = r + post_r

        if start < 0 or end > len(filtered):
            continue

        beat = filtered[start:end]

        if len(beat) == pre_r + post_r:
            heartbeats.append(beat)
            labels.append(SYMBOL_TO_AAMI[symbol])
            peaks.append(r)

    import numpy as np

    heartbeats = np.asarray(heartbeats)
    labels = np.asarray(labels)
    peaks = np.asarray(peaks)

    # 6. Normalize
    normalized = zscore_normalize(
        heartbeats, epsilon
    )

    # 7. Resample
    features = resample_heartbeats(
        normalized, target_features
    )

    return {
        "X": features,
        "y": labels,
        "r_peaks": peaks,
        "channel": channel,
        "record_id": record.record_name
    }