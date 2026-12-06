### Data loader for ECG heartbeat classification

from pathlib import Path

import numpy as np
import torch

from torch.utils.data import TensorDataset, DataLoader


CLASS_MAPPING = {
    "N": 0,
    "S": 1,
    "SVEB": 1,
    "V": 2,
    "VEB": 2,
    "F": 3,
    "Q": 4
}


def load_npz(file_path):

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    with np.load(file_path, allow_pickle=False) as data:

        keys = data.files

        x_key = next(
            (k for k in ["X", "x", "features"] if k in keys),
            None
        )

        y_key = next(
            (k for k in ["y", "Y", "labels"] if k in keys),
            None
        )

        if x_key is None or y_key is None:
            raise KeyError(
                f"Cannot identify feature and label arrays in "
                f"{file_path}. Available keys: {keys}"
            )

        X = np.asarray(data[x_key])
        y = np.asarray(data[y_key])

    X = X.astype(np.float32)
    y = y.reshape(-1)

    if len(X) != len(y):
        raise ValueError(
            f"Feature-label mismatch in {file_path}"
        )

    if len(X) == 0:
        raise ValueError(
            f"Empty dataset found in {file_path}"
        )
    
    if X.ndim != 2 or X.shape[1] == 0:
        raise ValueError(
            f"Expected 2-D X with positive feature count, got {X.shape}"
        )

    if not np.isfinite(X).all():
        raise ValueError(
            f"Non-finite features detected in {file_path}"
        )

    # Convert string AAMI labels to integer labels.
    if y.dtype.kind in ["U", "S", "O"]:

        converted = []

        for label in y:

            label = str(label)

            if label not in CLASS_MAPPING:
                raise ValueError(
                    f"Unknown AAMI class: {label}"
                )

            converted.append(CLASS_MAPPING[label])

        y = np.asarray(converted, dtype=np.int64)

    else:

        if not np.isfinite(y.astype(np.float64)).all():
            raise ValueError("Non-finite labels detected")

        if not np.all(y == y.astype(np.int64)):
            raise ValueError("Labels must be integer class IDs")

        y = y.astype(np.int64)

    if not np.isin(y, np.arange(5)).all():
        raise ValueError(
            f"Expected class IDs 0-4, found {np.unique(y)}"
        )

    return X, y


def make_loader(
    X,
    y,
    batch_size=64,
    shuffle=False,
    pin_memory=False
):
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")

    dataset = TensorDataset(
        torch.from_numpy(X),
        torch.from_numpy(y)
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=pin_memory
    )


def _resolve_dataset_root(dataset_name: str, partitions_dir: str | Path | None) -> Path:
    if partitions_dir is not None:
        base = Path(partitions_dir)
        if not base.is_absolute():
            base = Path(__file__).resolve().parents[2] / base
        if (base / dataset_name).is_dir():
            return base / dataset_name
        if base.name == dataset_name and (base / "validation.npz").is_file():
            return base
        return base / dataset_name

    root = Path("data/partitions") / dataset_name
    if not root.exists():
        root = Path(__file__).resolve().parents[2] / "data" / "partitions" / dataset_name
    return root


def _validate_feature_dim(X: np.ndarray, expected_dim: int | None, source_path: Path) -> int:
    actual_dim = int(X.shape[1])
    if expected_dim is not None and actual_dim != int(expected_dim):
        raise ValueError(
            f"Input dimension mismatch for {source_path}: "
            f"config input_dim={int(expected_dim)}, but data has {actual_dim} features."
        )
    return actual_dim


def load_federated_data(
    dataset_name,
    alpha,
    num_clients=8,
    batch_size=64,
    pin_memory=False,
    include_test=True,
    partitions_dir=None,
    expected_input_dim=None,
):
    root = _resolve_dataset_root(dataset_name, partitions_dir)
    if not root.is_dir():
        raise FileNotFoundError(
            f"Partition dataset directory not found: {root}"
        )

    client_dir = root / f"alpha_{alpha}"
    if not client_dir.is_dir():
        raise FileNotFoundError(
            f"Client partition directory not found: {client_dir}"
        )

    clients = {}
    detected_dim = expected_input_dim

    for client_id in range(num_clients):
        file_path = client_dir / f"client_{client_id}.npz"
        X, y = load_npz(file_path)
        dim = _validate_feature_dim(X, detected_dim, file_path)
        detected_dim = dim if detected_dim is None else detected_dim

        clients[client_id] = make_loader(
            X,
            y,
            batch_size=batch_size,
            shuffle=True,
            pin_memory=pin_memory
        )

    val_path = root / "validation.npz"
    X_val, y_val = load_npz(val_path)
    _validate_feature_dim(X_val, detected_dim, val_path)

    validation_loader = make_loader(
        X_val,
        y_val,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=pin_memory
    )

    test_loader = None
    if include_test:
        test_path = root / "test.npz"
        X_test, y_test = load_npz(test_path)
        _validate_feature_dim(X_test, detected_dim, test_path)
        test_loader = make_loader(
            X_test,
            y_test,
            batch_size=batch_size,
            shuffle=False,
            pin_memory=pin_memory
        )

    return {
        "clients": clients,
        "validation": validation_loader,
        "test": test_loader,
        "feature_dim": int(detected_dim),
        "partitions_dir": str(root),
        "client_samples": {
            client_id: len(loader.dataset)
            for client_id, loader in clients.items()
        }
    }
