import numpy as np


def validate_dataset(X, y):

    assert X.ndim == 2
    assert X.shape[1] == 32

    assert len(X) == len(y)

    assert np.isfinite(X).all()

    print("Dataset validation successful.")

    print("Feature shape:", X.shape)
    print("Label shape:", y.shape)
    print("Unique classes:", np.unique(y))