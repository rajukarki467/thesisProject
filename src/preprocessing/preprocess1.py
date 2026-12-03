
import numpy as np
import wfdb

from .channel_selection import select_ecg_channel
from .pan_tompkins import pan_tompkins_detector
from .filter_ecg import butterworth_filter
from .segmentation import segment_heartbeats
from .normalization import zscore_normalize
from .resampling import resample_heartbeats
from .labels import SYMBOL_TO_AAMI


def match_rpeaks_to_annotations(
    detected_peaks,
    reference_peaks,
    reference_symbols,
    fs=360,
    tolerance_seconds=0.15
):
    """
    Match Pan-Tompkins detected R-peaks with MIT-BIH
    reference annotations using one-to-one matching.

    Returns
    -------
    matched_peaks : np.ndarray
        Detected peak positions with matching annotations.

    matched_symbols : np.ndarray
        Corresponding MIT-BIH annotation symbols.

    unmatched_peaks : np.ndarray
        Detected peaks without matching annotations.
    """

    detected_peaks = np.asarray(detected_peaks, dtype=int)
    reference_peaks = np.asarray(reference_peaks, dtype=int)
    reference_symbols = np.asarray(reference_symbols)

    if len(reference_peaks) != len(reference_symbols):
        raise ValueError(
            "Reference peaks and symbols must have equal lengths."
        )

    tolerance = int(tolerance_seconds * fs)

    # Store all possible detection-annotation matches
    possible_matches = []

    for detected_index, detected_peak in enumerate(detected_peaks):

        distances = np.abs(reference_peaks - detected_peak)

        valid_indices = np.where(distances <= tolerance)[0]

        for reference_index in valid_indices:

            possible_matches.append(
                (
                    distances[reference_index],
                    detected_index,
                    reference_index
                )
            )

    # Process closest matches first
    possible_matches.sort(key=lambda item: item[0])

    used_detections = set()
    used_references = set()
    matched_pairs = []

    for distance, detected_index, reference_index in possible_matches:

        if detected_index in used_detections:
            continue

        if reference_index in used_references:
            continue

        used_detections.add(detected_index)
        used_references.add(reference_index)

        matched_pairs.append(
            (detected_index, reference_index)
        )

    # Sort matches by detected peak position
    matched_pairs.sort(key=lambda item: item[0])

    matched_peaks = np.asarray(
        [detected_peaks[d] for d, r in matched_pairs],
        dtype=int
    )

    matched_symbols = np.asarray(
        [reference_symbols[r] for d, r in matched_pairs]
    )

    unmatched_peaks = np.asarray(
        [
            peak
            for index, peak in enumerate(detected_peaks)
            if index not in used_detections
        ],
        dtype=int
    )

    return matched_peaks, matched_symbols, unmatched_peaks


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
    tolerance_seconds=0.15
):
    """
    Complete ECG preprocessing pipeline for one MIT-BIH record.

    Steps
    -----
    1. Load ECG recording.
    2. Select ECG channel.
    3. Detect R-peaks using Pan-Tompkins.
    4. Filter ECG using Butterworth band-pass filter.
    5. Load MIT-BIH reference annotations.
    6. Match detected R-peaks with reference annotations.
    7. Extract heartbeat windows.
    8. Assign AAMI labels.
    9. Normalize each heartbeat.
    10. Resample each heartbeat.

    Returns
    -------
    dict
        X, y, r_peaks, channel, record_id and detection statistics.
    """

    # ---------------------------------------------------------
    # 1. Load ECG record
    # ---------------------------------------------------------
    record = wfdb.rdrecord(str(record_path))

    if record.fs != fs:
        raise ValueError(
            f"Unexpected sampling frequency: {record.fs} Hz. "
            f"Expected: {fs} Hz."
        )

    # ---------------------------------------------------------
    # 2. Select ECG channel
    # ---------------------------------------------------------
    signal, channel = select_ecg_channel(record)

    signal = np.asarray(signal, dtype=float).squeeze()

    # ---------------------------------------------------------
    # 3. Detect R-peaks using Pan-Tompkins
    # ---------------------------------------------------------
    detected_peaks = pan_tompkins_detector(
        signal,
        fs=fs
    )

    # ---------------------------------------------------------
    # 4. Apply Butterworth band-pass filter
    # ---------------------------------------------------------
    filtered = butterworth_filter(
        signal,
        fs,
        lowcut,
        highcut,
        order
    )

    # ---------------------------------------------------------
    # 5. Load MIT-BIH reference annotations
    # ---------------------------------------------------------
    annotation = wfdb.rdann(
        str(record_path),
        "atr"
    )

    reference_peaks = np.asarray(annotation.sample)
    reference_symbols = np.asarray(annotation.symbol)

    # ---------------------------------------------------------
    # 6. Keep annotations belonging to AAMI classes
    # ---------------------------------------------------------
    aami_mask = np.array([
        symbol in SYMBOL_TO_AAMI
        for symbol in reference_symbols
    ])

    aami_reference_peaks = reference_peaks[aami_mask]
    aami_reference_symbols = reference_symbols[aami_mask]

    # ---------------------------------------------------------
    # 7. Match detected peaks with reference annotations
    # ---------------------------------------------------------
    matched_peaks, matched_symbols, unmatched_peaks = (
        match_rpeaks_to_annotations(
            detected_peaks,
            aami_reference_peaks,
            aami_reference_symbols,
            fs=fs,
            tolerance_seconds=tolerance_seconds
        )
    )

    # ---------------------------------------------------------
    # 8. Extract heartbeat windows
    # ---------------------------------------------------------
    heartbeats, valid_peaks = segment_heartbeats(
        filtered,
        matched_peaks,
        pre_r=pre_r,
        post_r=post_r
    )

    # Map each matched detected peak to its reference symbol
    peak_to_symbol = dict(
        zip(matched_peaks, matched_symbols)
    )

    valid_symbols = np.asarray([
        peak_to_symbol[peak]
        for peak in valid_peaks
    ])

    # ---------------------------------------------------------
    # 9. Assign AAMI labels
    # ---------------------------------------------------------
    labels = np.asarray([
        SYMBOL_TO_AAMI[symbol]
        for symbol in valid_symbols
    ])

    # ---------------------------------------------------------
    # 10. Check heartbeat and label alignment
    # ---------------------------------------------------------
    if len(heartbeats) == 0:
        raise ValueError(
            f"No valid heartbeat segments found in {record_path}."
        )

    if len(heartbeats) != len(labels):
        raise ValueError(
            "Heartbeat and label counts do not match."
        )

    expected_length = pre_r + post_r

    if heartbeats.shape[1] != expected_length:
        raise ValueError(
            f"Unexpected heartbeat length: {heartbeats.shape[1]}"
        )

    # ---------------------------------------------------------
    # 11. Normalize each heartbeat
    # ---------------------------------------------------------
    normalized = zscore_normalize(
        heartbeats,
        epsilon
    )

    # ---------------------------------------------------------
    # 12. Resample each heartbeat
    # ---------------------------------------------------------
    features = resample_heartbeats(
        normalized,
        target_features
    )

    # ---------------------------------------------------------
    # 13. Return processed data and detection statistics
    # ---------------------------------------------------------
    return {
        "X": features,
        "y": labels,
        "r_peaks": valid_peaks,
        "channel": channel,
        "record_id": record.record_name,

        "detected_peaks": detected_peaks,
        "matched_peaks": matched_peaks,
        "unmatched_peaks": unmatched_peaks,

        "total_detected": len(detected_peaks),
        "total_reference_aami": len(aami_reference_peaks),
        "total_matched": len(matched_peaks),
        "total_unmatched": len(unmatched_peaks),
        "total_heartbeats": len(heartbeats)
    }
