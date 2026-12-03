import numpy as np


def resample_heartbeats(
    heartbeats,
    target_features=32
):

    original_points = np.arange(
        heartbeats.shape[1]
    )

    target_points = np.linspace(
        0,
        heartbeats.shape[1] - 1,
        target_features
    )

    resampled = np.array([
        np.interp(
            target_points,
            original_points,
            heartbeat
        )
        for heartbeat in heartbeats
    ])

    return resampled