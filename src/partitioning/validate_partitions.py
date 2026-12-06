"""Integrity and leakage validation helpers for generated client partitions."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .load_partitions import load_all_clients, load_partition_npz
from .patient_split import load_splits, normalize_record_id


def validate_client_arrays(clients: dict[int, dict[str, np.ndarray]], expected_features: int | None = None) -> list[dict]:
    """Check feature shape, finiteness, label range (0-4), and sample counts per client."""
    reports = []
    inferred_features = expected_features
    for client_id in sorted(clients):
        data = clients[client_id]
        X, y = data["X"], data["y"]
        if X.ndim != 2 or X.shape[1] == 0:
            raise ValueError(f"Client {client_id}: expected 2D X with >0 features, got {X.shape}")
        if inferred_features is None:
            inferred_features = int(X.shape[1])
        elif X.shape[1] != inferred_features:
            raise ValueError(f"Client {client_id}: expected X shape (N, {inferred_features}), got {X.shape}")
        if len(X) != len(y) or len(X) == 0:
            raise ValueError(f"Client {client_id}: invalid sample count X={len(X)}, y={len(y)}")
        if not np.isfinite(X).all():
            raise ValueError(f"Client {client_id}: non-finite values detected in X")
        if not np.isin(y, np.arange(5)).all():
            raise ValueError(f"Client {client_id}: unexpected class labels {np.unique(y)}")
        reports.append({"client_id": client_id, "num_samples": int(len(X)), "num_classes": int(len(np.unique(y)))})
    return reports


def validate_partition_directory(
    method_dir: str | Path,
    alpha: float,
    splits_path: str | Path,
    paired_records: list[list[str]],
    num_clients: int = 8,
) -> dict:
    """Validate array integrity and absence of record leakage between train clients and val/test."""
    method_dir = Path(method_dir)
    splits = load_splits(splits_path, paired_records)
    clients = load_all_clients(method_dir / f"alpha_{alpha}", num_clients=num_clients)
    array_report = validate_client_arrays(clients)

    val_data = load_partition_npz(method_dir / "validation.npz")
    test_data = load_partition_npz(method_dir / "test.npz")

    client_records = set()
    for data in clients.values():
        if "record_ids" in data:
            client_records.update(normalize_record_id(r) for r in data["record_ids"])

    val_records = {normalize_record_id(r) for r in val_data.get("record_ids", [])}
    test_records = {normalize_record_id(r) for r in test_data.get("record_ids", [])}

    if client_records & val_records or client_records & test_records or val_records & test_records:
        raise ValueError("Record overlap detected across train/validation/test partitions.")

    return {
        "clients": array_report,
        "train_records": len(client_records) or len(splits["train"]),
        "validation_records": len(val_records) or len(splits["validation"]),
        "test_records": len(test_records) or len(splits["test"]),
    }
