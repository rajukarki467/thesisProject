"""Utilities for loading saved federated partition NPZs and mappings."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_partition_npz(path: str | Path) -> dict[str, np.ndarray]:
    """Load an NPZ partition subset containing X, y, and optional record_ids."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as data:
        out = {
            "X": np.asarray(data["X"], dtype=np.float32),
            "y": np.asarray(data["y"], dtype=np.int64),
        }
        if "record_ids" in data.files:
            out["record_ids"] = np.asarray(data["record_ids"], dtype=str)
        return out


def load_client_mapping(partition_dir: str | Path) -> dict:
    """Load `client_mapping.json` from a partition alpha directory."""
    mapping_path = Path(partition_dir) / "client_mapping.json"
    if not mapping_path.is_file():
        raise FileNotFoundError(mapping_path)
    with mapping_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_all_clients(partition_dir: str | Path, num_clients: int = 8) -> dict[int, dict[str, np.ndarray]]:
    """Load all `client_<id>.npz` subsets from `partition_dir`."""
    partition_dir = Path(partition_dir)
    return {
        client_id: load_partition_npz(partition_dir / f"client_{client_id}.npz")
        for client_id in range(num_clients)
    }
