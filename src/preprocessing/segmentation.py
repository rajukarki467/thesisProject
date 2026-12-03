import numpy as np


def segment_heartbeats(
    signal,
    r_peaks,
    pre_r=180,
    post_r=180
):

    heartbeats = []
    valid_peaks = []

    for r in r_peaks:

        start = r - pre_r
        end = r + post_r

        if start < 0 or end > len(signal):
            continue

        heartbeat = signal[start:end]

        if len(heartbeat) == pre_r + post_r:

            heartbeats.append(heartbeat)
            valid_peaks.append(r)

    return (
        np.asarray(heartbeats),
        np.asarray(valid_peaks)
    )