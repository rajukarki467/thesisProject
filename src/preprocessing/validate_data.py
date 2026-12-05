import numpy as np

from .labels import AAMI_MAPPING


def validate_dataset(X, y):
    assert X.ndim == 2
    assert X.shape[1] == 32
    assert len(X) > 0, "Dataset must contain at least one sample."
    assert len(X) == len(y)
    assert np.isfinite(X).all()

    valid_classes = set(AAMI_MAPPING.keys()) | set(range(len(AAMI_MAPPING)))
    unique_y = set(np.unique(y).tolist())
    assert unique_y.issubset(valid_classes), f"Unexpected label values: {unique_y}"

    print("Dataset validation successful.")
    print("Feature shape:", X.shape)
    print("Label shape:", y.shape)
    print("Unique classes:", np.unique(y))
