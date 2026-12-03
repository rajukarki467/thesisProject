
import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks


def pan_tompkins_detector(ecg_signal, fs=360):
    """
    Detect R-peaks using the Pan-Tompkins algorithm.

    Parameters
    ----------
    ecg_signal : np.ndarray
        One-dimensional ECG signal.
    fs : int
        Sampling frequency in Hz.

    Returns
    -------
    np.ndarray
        Detected R-peak sample indices.
    """

    # ---------------------------------------------------------
    # 1. Validate input
    # ---------------------------------------------------------
    ecg_signal = np.asarray(ecg_signal, dtype=float).squeeze()

    if ecg_signal.ndim != 1:
        raise ValueError("ECG signal must be one-dimensional.")

    if len(ecg_signal) < int(2 * fs):
        raise ValueError("ECG signal is too short for reliable detection.")

    if not np.all(np.isfinite(ecg_signal)):
        raise ValueError("ECG signal contains NaN or infinite values.")

    if fs <= 30:
        raise ValueError("Sampling frequency must be greater than 30 Hz.")

    # Remove DC offset
    signal = ecg_signal - np.mean(ecg_signal)

    # ---------------------------------------------------------
    # 2. Band-pass filtering (QRS detection)
    # ---------------------------------------------------------
    # Pan-Tompkins-style QRS detection band: 5-15 Hz
    lowcut = 5.0
    highcut = 15.0

    sos = butter(
        N=2,
        Wn=[lowcut, highcut],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    try:
        filtered = sosfiltfilt(sos, signal)
    except ValueError:
        # Fallback for signals too short for zero-phase filtering
        from scipy.signal import sosfilt
        filtered = sosfilt(sos, signal)

    # ---------------------------------------------------------
    # 3. Derivative
    # ---------------------------------------------------------
    derivative = np.diff(filtered, prepend=filtered[0])

    # Scale derivative by sampling frequency
    derivative = derivative * fs

    # ---------------------------------------------------------
    # 4. Squaring
    # ---------------------------------------------------------
    squared = derivative ** 2

    # ---------------------------------------------------------
    # 5. Moving-window integration
    # ---------------------------------------------------------
    # Approximately 150 ms integration window
    integration_window = max(1, int(0.150 * fs))

    window = np.ones(integration_window) / integration_window

    integrated = np.convolve(
        squared,
        window,
        mode="same"
    )

    # ---------------------------------------------------------
    # 6. Find candidate QRS peaks
    # ---------------------------------------------------------
    # Use a short minimum distance here; the adaptive
    # refractory period is applied in the next stage.
    min_candidate_distance = max(1, int(0.08 * fs))

    candidate_peaks, _ = find_peaks(
        integrated,
        distance=min_candidate_distance
    )

    if len(candidate_peaks) == 0:
        return np.array([], dtype=int)

    # ---------------------------------------------------------
    # 7. Initialize adaptive thresholds
    # ---------------------------------------------------------
    initialization_end = min(
        len(integrated),
        int(2 * fs)
    )

    initial_candidates = candidate_peaks[
        candidate_peaks < initialization_end
    ]

    if len(initial_candidates) == 0:
        initial_candidates = candidate_peaks

    initial_values = integrated[initial_candidates]

    signal_level = 0.25 * np.max(initial_values)
    noise_level = 0.5 * np.mean(initial_values)

    threshold_1 = noise_level + 0.25 * (
        signal_level - noise_level
    )

    threshold_2 = 0.5 * threshold_1

    # ---------------------------------------------------------
    # 8. Adaptive thresholding and refractory period
    # ---------------------------------------------------------
    refractory_period = int(0.200 * fs)
    twave_period = int(0.360 * fs)

    accepted_peaks = []
    rejected_peaks = []

    previous_peak = None
    previous_slope = 0.0

    for peak in candidate_peaks:

        peak_value = integrated[peak]

        # Calculate local slope for T-wave discrimination
        slope_start = max(0, peak - int(0.075 * fs))
        slope_end = min(len(derivative), peak + int(0.075 * fs))

        local_slope = np.max(
            np.abs(derivative[slope_start:slope_end])
        ) if slope_end > slope_start else 0.0

        is_qrs = peak_value >= threshold_1

        # T-wave discrimination
        if (
            is_qrs
            and previous_peak is not None
            and peak - previous_peak < twave_period
            and local_slope < 0.5 * previous_slope
        ):
            is_qrs = False

        # Refractory period
        if (
            is_qrs
            and previous_peak is not None
            and peak - previous_peak < refractory_period
        ):
            # Keep the stronger candidate within the refractory period
            if peak_value > integrated[previous_peak]:
                accepted_peaks[-1] = peak
                previous_peak = peak
                previous_slope = local_slope

            continue

        if is_qrs:
            accepted_peaks.append(peak)
            previous_peak = peak
            previous_slope = local_slope

            # Update signal level
            signal_level = (
                0.125 * peak_value
                + 0.875 * signal_level
            )

        else:
            rejected_peaks.append(peak)

            # Update noise level
            noise_level = (
                0.125 * peak_value
                + 0.875 * noise_level
            )

        # Recalculate adaptive thresholds
        threshold_1 = noise_level + 0.25 * (
            signal_level - noise_level
        )

        threshold_2 = 0.5 * threshold_1

    # ---------------------------------------------------------
    # 9. Search-back for missed QRS complexes
    # ---------------------------------------------------------
    # If the interval between accepted beats is unusually long,
    # reconsider rejected candidates using the lower threshold.

    if len(accepted_peaks) >= 2:

        accepted_peaks = sorted(accepted_peaks)

        rr_intervals = np.diff(accepted_peaks)

        average_rr = np.mean(rr_intervals[-8:])

        for candidate in rejected_peaks:

            if any(
                abs(candidate - accepted) < refractory_period
                for accepted in accepted_peaks
            ):
                continue

            previous_candidates = [
                p for p in accepted_peaks if p < candidate
            ]

            next_candidates = [
                p for p in accepted_peaks if p > candidate
            ]

            if not previous_candidates or not next_candidates:
                continue

            previous = previous_candidates[-1]
            following = next_candidates[0]

            left_gap = candidate - previous
            right_gap = following - candidate

            if (
                left_gap > 1.66 * average_rr
                or right_gap > 1.66 * average_rr
            ):
                if integrated[candidate] >= threshold_2:
                    accepted_peaks.append(candidate)

        accepted_peaks = sorted(accepted_peaks)

    # ---------------------------------------------------------
    # 10. Locate R-peaks in the original ECG signal
    # ---------------------------------------------------------
    # The integrated signal identifies QRS locations.
    # Refine each location using the largest absolute ECG
    # amplitude within a local search window.

    search_radius = int(0.100 * fs)

    r_peaks = []

    for peak in accepted_peaks:

        start = max(0, peak - search_radius)
        end = min(len(signal), peak + search_radius + 1)

        local_segment = signal[start:end]

        if len(local_segment) == 0:
            continue

        local_r_peak = start + np.argmax(
            np.abs(local_segment)
        )

        r_peaks.append(local_r_peak)

    # ---------------------------------------------------------
    # 11. Remove duplicate or too-close detections
    # ---------------------------------------------------------
    r_peaks = np.asarray(sorted(set(r_peaks)), dtype=int)

    if len(r_peaks) > 1:
        final_peaks = [r_peaks[0]]

        for peak in r_peaks[1:]:

            if peak - final_peaks[-1] >= refractory_period:
                final_peaks.append(peak)

            elif abs(signal[peak]) > abs(signal[final_peaks[-1]]):
                final_peaks[-1] = peak

        r_peaks = np.asarray(final_peaks, dtype=int)

    return r_peaks
