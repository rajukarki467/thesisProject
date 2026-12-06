
import numpy as np
import wfdb

from .channel_selection import select_ecg_channel
from .pan_tompkins import pan_tompkins_detector
from .filter_ecg import butterworth_filter
from .segmentation import segment_heartbeats
from .normalization import zscore_normalize
from .resampling import resample_heartbeats
from .rr_features import compute_rr_features, map_peak_rr_features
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


def compare_annotations_on_signal(
    ecg_signal,
    reference_peaks,
    reference_symbols,
    detected_peaks,
    fs=360,
    tolerance_seconds=0.15,
):
    """
    Compare MIT-BIH reference annotations (standard) against Pan-Tompkins
    detected R-peaks by annotation symbol/AAMI class and signal amplitude.
    """
    ecg_signal = np.asarray(ecg_signal, dtype=float).squeeze()
    ref_peaks = np.asarray(reference_peaks, dtype=int)
    ref_symbols = np.asarray(reference_symbols)
    det_peaks = np.asarray(detected_peaks, dtype=int)

    aami_mask = np.array([s in SYMBOL_TO_AAMI for s in ref_symbols], dtype=bool)
    aami_ref_peaks = ref_peaks[aami_mask]
    aami_ref_symbols = ref_symbols[aami_mask]

    tolerance = int(tolerance_seconds * fs)
    possible = []
    for d_idx, d_peak in enumerate(det_peaks):
        dists = np.abs(aami_ref_peaks - d_peak)
        for r_idx in np.where(dists <= tolerance)[0]:
            possible.append((int(dists[r_idx]), d_idx, int(r_idx)))
    possible.sort(key=lambda item: item[0])

    used_d, used_r = set(), set()
    beat_rows = []
    for dist, d_idx, r_idx in possible:
        if d_idx in used_d or r_idx in used_r:
            continue
        used_d.add(d_idx)
        used_r.add(r_idx)
        ref_p = int(aami_ref_peaks[r_idx])
        det_p = int(det_peaks[d_idx])
        sym = str(aami_ref_symbols[r_idx])
        ref_amp = float(ecg_signal[ref_p]) if 0 <= ref_p < len(ecg_signal) else np.nan
        det_amp = float(ecg_signal[det_p]) if 0 <= det_p < len(ecg_signal) else np.nan
        beat_rows.append(
            {
                "reference_peak": ref_p,
                "detected_peak": det_p,
                "symbol": sym,
                "aami_class": SYMBOL_TO_AAMI[sym],
                "matched": True,
                "offset_samples": det_p - ref_p,
                "abs_offset_ms": abs(det_p - ref_p) * 1000.0 / fs,
                "reference_signal_val": ref_amp,
                "detected_signal_val": det_amp,
                "signal_val_diff": det_amp - ref_amp,
            }
        )

    for r_idx, (ref_p, sym) in enumerate(zip(aami_ref_peaks, aami_ref_symbols)):
        if r_idx in used_r:
            continue
        ref_p = int(ref_p)
        sym = str(sym)
        ref_amp = float(ecg_signal[ref_p]) if 0 <= ref_p < len(ecg_signal) else np.nan
        beat_rows.append(
            {
                "reference_peak": ref_p,
                "detected_peak": -1,
                "symbol": sym,
                "aami_class": SYMBOL_TO_AAMI[sym],
                "matched": False,
                "offset_samples": np.nan,
                "abs_offset_ms": np.nan,
                "reference_signal_val": ref_amp,
                "detected_signal_val": np.nan,
                "signal_val_diff": np.nan,
            }
        )

    unmatched_detected = np.asarray(
        [int(p) for idx, p in enumerate(det_peaks) if idx not in used_d],
        dtype=int,
    )

    class_summary = {}
    for cls in ("N", "S", "V", "F", "Q"):
        cls_rows = [r for r in beat_rows if r["aami_class"] == cls]
        matched_rows = [r for r in cls_rows if r["matched"]]
        total_ref = len(cls_rows)
        n_matched = len(matched_rows)
        class_summary[cls] = {
            "reference_count": total_ref,
            "pantomkins_matched": n_matched,
            "missed_count": total_ref - n_matched,
            "detection_rate_pct": (100.0 * n_matched / total_ref) if total_ref else np.nan,
            "mean_abs_offset_ms": (
                float(np.mean([r["abs_offset_ms"] for r in matched_rows]))
                if matched_rows
                else np.nan
            ),
            "mean_abs_signal_diff": (
                float(np.mean([abs(r["signal_val_diff"]) for r in matched_rows]))
                if matched_rows
                else np.nan
            ),
        }

    return {
        "beat_comparisons": beat_rows,
        "unmatched_detected_peaks": unmatched_detected,
        "class_summary": class_summary,
        "total_reference_aami": len(aami_ref_peaks),
        "total_detected": len(det_peaks),
        "total_matched": len(used_r),
        "false_positives": len(unmatched_detected),
        "false_negatives": len(aami_ref_peaks) - len(used_r),
    }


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
    tolerance_seconds=0.15,
    include_rr=False,
    local_rr_window=10,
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
    # 3. Detect R-peaks using Pan-Tompkins & compute RR from detected peaks ONLY
    # ---------------------------------------------------------
    detected_peaks = np.sort(
        np.asarray(pan_tompkins_detector(signal, fs=fs), dtype=int)
    )
    rr_all = compute_rr_features(
        detected_peaks,
        fs=fs,
        local_window=local_rr_window,
    )

    # ---------------------------------------------------------
    # 4. Filter continuous record before cutting beats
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
    # 7. Match detected peaks with reference annotations ONLY to assign labels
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
    det_comp = compare_annotations_on_signal(
        filtered,
        aami_reference_peaks,
        aami_reference_symbols,
        detected_peaks,
        fs=fs,
        tolerance_seconds=tolerance_seconds,
    )

    # ---------------------------------------------------------
    # 8. Extract heartbeat windows & map RR features
    # ---------------------------------------------------------
    heartbeats, valid_peaks = segment_heartbeats(
        filtered,
        matched_peaks,
        pre_r=pre_r,
        post_r=post_r
    )
    rr_features = map_peak_rr_features(detected_peaks, valid_peaks, rr_all)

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
    morphology = resample_heartbeats(
        normalized,
        target_features
    )
    features = (
        np.hstack([morphology, rr_features]).astype(np.float32)
        if include_rr
        else morphology.astype(np.float32)
    )

    # ---------------------------------------------------------
    # 13. Return processed data and detection statistics
    # ---------------------------------------------------------
    return {
        "X": features,
        "y": labels,
        "r_peaks": valid_peaks,
        "normalized_beats": normalized.astype(np.float32),
        "rr_features": rr_features,
        "channel": channel,
        "record_id": record.record_name,

        "detected_peaks": detected_peaks,
        "matched_peaks": matched_peaks,
        "unmatched_peaks": unmatched_peaks,

        "total_detected": len(detected_peaks),
        "total_reference_aami": len(aami_reference_peaks),
        "total_matched": len(matched_peaks),
        "total_unmatched": len(unmatched_peaks),
        "false_positives": int(det_comp["false_positives"]),
        "false_negatives": int(det_comp["false_negatives"]),
        "class_detection_summary": det_comp["class_summary"],
        "tolerance_seconds": float(tolerance_seconds),
        "total_heartbeats": len(heartbeats)
    }
