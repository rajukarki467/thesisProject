"""Run the complete configuration-driven MIT-BIH partitioning pipeline.

Run from the project root:
    python -m src.partitioning.run_partitioning
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from .patient_split import (
    create_patient_splits, load_splits, save_splits, normalize_record_id,
)
from .dirichlet_partition import (
    calculate_patient_histograms, dirichlet_patient_partition,
    print_client_distributions,
)
from .partition_analysis import (
    save_record_class_csv, save_client_class_csv,
    save_heterogeneity_csv, validate_client_mapping,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "partitioning.yaml"


def load_config(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError("YAML configuration must contain a mapping at its root.")
    return config


def encode_labels(labels: np.ndarray, class_mapping: dict[str, int]) -> np.ndarray:
    """Accept either AAMI string labels or already encoded integer labels."""
    labels = np.asarray(labels)
    if labels.dtype.kind in ("U", "S", "O"):
        encoded = []
        for value in labels:
            if isinstance(value, bytes):
                value = value.decode("utf-8")
            key = str(value).strip()
            if key not in class_mapping:
                raise ValueError(f"Unknown label {key!r}. Expected {list(class_mapping)}.")
            encoded.append(class_mapping[key])
        return np.asarray(encoded, dtype=np.int64)

    if labels.dtype.kind in ("i", "u"):
        encoded = labels.astype(np.int64)
        valid = set(class_mapping.values())
        unknown = set(np.unique(encoded).tolist()) - valid
        if unknown:
            raise ValueError(f"Unknown numeric labels: {sorted(unknown)}")
        return encoded

    raise TypeError(f"Unsupported label dtype: {labels.dtype}")


def normalize_record_array(record_ids: np.ndarray) -> np.ndarray:
    normalized = []
    for value in np.asarray(record_ids):
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        normalized.append(normalize_record_id(value))
    return np.asarray(normalized, dtype=str)


def load_dataset(name: str, path: Path, class_mapping: dict[str, int]) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Dataset '{name}' not found: {path}")

    with np.load(path, allow_pickle=False) as data:
        required = {"X", "y", "record_ids"}
        missing = required - set(data.files)
        if missing:
            raise KeyError(f"{path} is missing NPZ arrays: {sorted(missing)}")
        X = np.asarray(data["X"], dtype=np.float32)
        y = encode_labels(data["y"], class_mapping)
        record_ids = normalize_record_array(data["record_ids"])

    if X.ndim != 2:
        raise ValueError(f"{name}: X must be 2-D; got shape {X.shape}")
    if not (len(X) == len(y) == len(record_ids)):
        raise ValueError(f"{name}: X, y and record_ids lengths do not match.")
    if not np.isfinite(X).all():
        raise ValueError(f"{name}: X contains NaN or infinite values.")

    print(f"\n{name}: {path}")
    print(f"  X shape: {X.shape}")
    print(f"  y shape: {y.shape}")
    print(f"  records: {len(np.unique(record_ids))}")
    return {"X": X, "y": y, "record_ids": record_ids}


def save_npz_subset(dataset: dict, records: list[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mask = np.isin(dataset["record_ids"], np.asarray(records, dtype=str))
    np.savez_compressed(
        path,
        X=dataset["X"][mask],
        y=dataset["y"][mask],
        record_ids=dataset["record_ids"][mask],
    )
    print(f"Saved {path.relative_to(ROOT)}: {int(mask.sum())} beats")


def build_patient_to_records(train_records: list[str], paired_records: list[list[str]]) -> dict:
    from .patient_split import get_patient_id
    result = {}
    for record in train_records:
        patient = get_patient_id(record, paired_records)
        result.setdefault(patient, []).append(record)
    return result


def save_client_mapping(
    assignment: dict[int, list[str]],
    patient_to_records: dict[str, list[str]],
    output_path: Path,
) -> dict[int, list[str]]:
    client_records = {
        client: sorted(r for patient in patients for r in patient_to_records[patient])
        for client, patients in assignment.items()
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        f"client_{client}": {
            "patients": assignment[client],
            "records": client_records[client],
        }
        for client in sorted(assignment)
    }
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved mapping: {output_path.relative_to(ROOT)}")
    return client_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Partition MIT-BIH datasets by patient and Dirichlet alpha.")
    parser.add_argument(
        "--variant",
        default=None,
        help="Optional variant under data/processed_variants/<dataset>/<variant>.npz (e.g., A_32, B_34, C_130).",
    )
    args = parser.parse_args()

    cfg = load_config(CONFIG_PATH)
    seed = int(cfg["project"]["seed"])
    class_names = list(cfg["project"]["class_names"])
    class_mapping = {str(k): int(v) for k, v in cfg["project"]["class_mapping"].items()}
    class_count = len(class_names)
    paired_records = cfg["split"]["paired_records"]

    if args.variant:
        dataset_paths = {
            name: ROOT / "data" / "processed_variants" / name / f"{args.variant}.npz"
            for name in cfg["datasets"]
        }
        output_root = ROOT / "data" / "partitions_variants" / args.variant
    else:
        dataset_paths = {
            name: ROOT / relative_path
            for name, relative_path in cfg["datasets"].items()
        }
        output_root = ROOT / cfg["federated"]["output_dir"]

    datasets = {
        name: load_dataset(name, path, class_mapping)
        for name, path in dataset_paths.items()
    }

    expected_records = int(cfg["project"]["expected_records"])
    standard_records = set(datasets["standard"]["record_ids"].tolist())
    for name, dataset in datasets.items():
        records = set(dataset["record_ids"].tolist())
        if len(records) != expected_records:
            raise ValueError(f"{name}: expected {expected_records} records, found {len(records)}.")
        if records != standard_records:
            raise ValueError(f"{name}: record inventory differs from standard dataset.")

    split_path = ROOT / cfg["split"]["split_file"]
    if cfg["split"].get("reuse_existing", True) and split_path.exists():
        splits = load_splits(split_path, paired_records)
        print(f"\nReusing existing patient split: {split_path.relative_to(ROOT)}")
    else:
        splits = create_patient_splits(
            record_ids=datasets["standard"]["record_ids"],
            train_records=int(cfg["split"]["train_records"]),
            validation_records=int(cfg["split"]["validation_records"]),
            test_records=int(cfg["split"]["test_records"]),
            seed=seed,
            paired_records=paired_records,
        )
        save_splits(splits, split_path)
        print(f"\nCreated patient split: {split_path.relative_to(ROOT)}")

    # Check the stored split matches the current record inventory and configured sizes.
    all_split_records = set(splits["train"] + splits["validation"] + splits["test"])
    if all_split_records != standard_records:
        raise ValueError("Existing patient_splits.json does not match the current dataset inventory.")
    expected_sizes = {
        "train": int(cfg["split"]["train_records"]),
        "validation": int(cfg["split"]["validation_records"]),
        "test": int(cfg["split"]["test_records"]),
    }
    for key, expected in expected_sizes.items():
        if len(splits[key]) != expected:
            raise ValueError(f"Split '{key}' has {len(splits[key])} records; expected {expected}.")

    print("\nPatient split summary:")
    for name in ("train", "validation", "test"):
        print(f"  {name}: {len(splits[name])} records")

    for method, dataset in datasets.items():
        method_dir = output_root / method
        save_npz_subset(dataset, splits["validation"], method_dir / "validation.npz")
        save_npz_subset(dataset, splits["test"], method_dir / "test.npz")
        if cfg["analysis"].get("save_record_class_csv", True):
            save_record_class_csv(
                dataset["y"], dataset["record_ids"], class_names,
                method_dir / "record_class_distribution.csv",
            )

    # Build grouped patient histograms using the configured reference dataset.
    reference_name = cfg["federated"].get("mapping_reference_dataset", "standard")
    if reference_name not in datasets:
        raise ValueError(f"Unknown mapping_reference_dataset: {reference_name}")
    reference = datasets[reference_name]
    histograms_by_method = {
        method: calculate_patient_histograms(
            ds["y"], ds["record_ids"], splits["train"],
            class_count, paired_records,
        )
        for method, ds in datasets.items()
    }
    histograms = histograms_by_method[reference_name]
    patient_to_records = build_patient_to_records(splits["train"], paired_records)

    for alpha in cfg["federated"]["dirichlet_alphas"]:
        alpha = float(alpha)
        print(f"\n{'=' * 65}\nPATIENT-GROUPED DIRICHLET PARTITION | alpha={alpha}\n{'=' * 65}")
        assignment, loss = dirichlet_patient_partition(
            patient_histograms=histograms,
            alpha=alpha,
            num_clients=int(cfg["federated"]["num_clients"]),
            seed=seed + int(round(alpha * 1000)),
            n_restarts=int(cfg["federated"]["dirichlet_restarts"]),
        )
        print(f"Best allocation loss: {loss:.6f}")
        validate_client_mapping(assignment, splits["train"], paired_records)

        for method, dataset in datasets.items():
            method_dir = output_root / method / f"alpha_{alpha}"
            method_dir.mkdir(parents=True, exist_ok=True)
            client_records = save_client_mapping(
                assignment, patient_to_records, method_dir / "client_mapping.json"
            )

            for client, records in sorted(client_records.items()):
                save_npz_subset(dataset, records, method_dir / f"client_{client}.npz")

            method_hist = histograms_by_method[method]
            if method == reference_name and cfg["analysis"].get("print_client_distributions", True):
                print_client_distributions(assignment, method_hist, class_names)
            if cfg["analysis"].get("save_client_class_csv", True):
                save_client_class_csv(
                    assignment, method_hist, class_names,
                    method_dir / "client_class_distribution.csv",
                )
            if cfg["analysis"].get("save_heterogeneity_csv", True):
                save_heterogeneity_csv(
                    assignment, method_hist, class_names,
                    method_dir / "client_heterogeneity.csv",
                )

    print("\n" + "=" * 65)
    print("PARTITIONING COMPLETED")
    print(f"Output directory: {output_root}")
    print(f"Patient split file: {split_path}")
    print(f"Methods: {', '.join(datasets)}")
    print(f"Clients: {cfg['federated']['num_clients']}")
    print(f"Alpha values: {cfg['federated']['dirichlet_alphas']}")
    print("=" * 65)


if __name__ == "__main__":
    main()
