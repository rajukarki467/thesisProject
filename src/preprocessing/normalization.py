import numpy as np


def zscore_normalize(
    heartbeats,
    epsilon=1e-8
):

    mean = np.mean(
        heartbeats,
        axis=1,
        keepdims=True
    )

    std = np.std(
        heartbeats,
        axis=1,
        keepdims=True
    )

    normalized = (
        heartbeats - mean
    ) / (std + epsilon)

    return normalized