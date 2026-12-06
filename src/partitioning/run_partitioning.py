"""Run the configuration-driven MIT-BIH partitioning pipeline inside `runs/<RUN_ID>/`.

Run from the project root:
    python -m src.partitioning.run_partitioning --variant C_130 --input-dir data/processed_variants
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from src.utils.run_context import (
    VARIANT_INPUT_DIMS,
    check_overwrite_guard,
    format_cli_command,
    get_git_commit,
    get_run_paths,
    resolve_run_id,
    update_latest_run,
    utc_now_iso,
    write_json,
    write_yaml,
)

from .dirichlet_partition import (
    calculate_patient_histograms,
    dirichlet_patient_partition,
    print_client_distributions,
)
from .partition_analysis import (
    save_client_class_csv,
    save_heterogeneity_csv,
    save_record_class_csv,
    validate_client_mapping,
)
from .patient_split import (
    create_patient_splits,
    load_splits,
    normalize_record_id,
    save_splits,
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


def load_dataset(name: str, path: Path, class_mapping: dict[str, int], expected_dim: int | None = None) -> dict:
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
    if expected_dim is not None and X.shape[1] != expected_dim:
        raise ValueError(
            f"{name}: expected {expected_dim} features for selected variant, got {X.shape[1]} in {path}"
        )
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


def _resolve_input_dataset_paths(
    input_dir: str | None,
    run_paths: dict[str, Path],
    variant: str,
    dataset_names: list[str],
) -> dict[str, Path]:
    """Resolve input NPZ files from explicit `--input-dir` or `runs/<RUN_ID>/data/`."""
    if input_dir:
        base = Path(input_dir)
        if not base.is_absolute():
            base = ROOT / base
        resolved = {}
        for name in dataset_names:
            candidate = base / name / f"{variant}.npz"
            if not candidate.is_file():
                raise FileNotFoundError(
                    f"Missing preprocessed NPZ for '{name}' ({variant}) under --input-dir: {candidate}"
                )
            resolved[name] = candidate
        return resolved

    run_variants_dir = run_paths["data_dir"] / "processed_variants"
    resolved = {}
    for name in dataset_names:
        candidate = run_variants_dir / name / f"{variant}.npz"
        if not candidate.is_file():
            raise FileNotFoundError(
                f"Preprocessed NPZ not found in run folder: {candidate}. "
                "Either run preprocessing with the same --run-id first, or pass "
                "--input-dir data/processed_variants."
            )
        resolved[name] = candidate
    return resolved


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Partition MIT-BIH datasets by patient and Dirichlet alpha inside runs/<RUN_ID>/."
    )
    parser.add_argument("--run-id", default=None, help="Shared RUN_ID (or set RUN_ID env var).")
    parser.add_argument("--run-label", default=None, help="Optional label when auto-generating RUN_ID.")
    parser.add_argument(
        "--variant",
        default="C_130",
        choices=sorted(VARIANT_INPUT_DIMS),
        help="Feature variant to partition: A_32 (32), B_34 (34), or C_130 (130) (default: C_130).",
    )
    parser.add_argument(
        "--input-dir",
        default=None,
        help="Optional explicit preprocessed variants directory (containing <dataset>/<variant>.npz).",
    )
    parser.add_argument(
        "--split-file",
        default=None,
        help="Optional explicit patient_splits.json path (read-only reference if outside run dir).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional partition output directory override (default: runs/<RUN_ID>/partitions/<variant>).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing partition outputs in target directory.",
    )
    args = parser.parse_args()

    start_time = utc_now_iso()
    cfg = load_config(CONFIG_PATH)
    seed = int(cfg["project"]["seed"])
    class_names = list(cfg["project"]["class_names"])
    class_mapping = {str(k): int(v) for k, v in cfg["project"]["class_mapping"].items()}
    class_count = len(class_names)
    paired_records = cfg["split"]["paired_records"]
    expected_dim = VARIANT_INPUT_DIMS[args.variant]

    run_id = resolve_run_id(cli_run_id=args.run_id, run_label=args.run_label, project_root=ROOT)
    run_paths = get_run_paths(ROOT, run_id, create=True)

    output_root = (
        Path(args.output_dir)
        if args.output_dir
        else (run_paths["partitions_dir"] / args.variant)
    )
    check_overwrite_guard(
        target_dir=output_root,
        overwrite=args.overwrite,
        label=f"Partition outputs for RUN_ID={run_id} ({args.variant})",
    )

    dataset_paths = _resolve_input_dataset_paths(
        input_dir=args.input_dir,
        run_paths=run_paths,
        variant=args.variant,
        dataset_names=list(cfg["datasets"]),
    )
    print(f"RUN_ID: {run_id} | Variant: {args.variant} (expected_dim={expected_dim})")
    datasets = {
        name: load_dataset(name, path, class_mapping, expected_dim=expected_dim)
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

    run_split_path = run_paths["partitions_dir"] / "patient_splits.json"
    cfg_ref_split = ROOT / cfg["split"]["split_file"]
    explicit_split = Path(args.split_file) if args.split_file else None
    if explicit_split is not None and not explicit_split.is_absolute():
        explicit_split = ROOT / explicit_split

    if explicit_split is not None:
        if not explicit_split.is_file():
            raise FileNotFoundError(f"Explicit split file not found: {explicit_split}")
        splits = load_splits(explicit_split, paired_records)
        split_source = str(explicit_split)
        save_splits(splits, run_split_path)
        print(f"\nLoaded explicit patient split: {explicit_split} -> {run_split_path.relative_to(ROOT)}")
    elif cfg["split"].get("reuse_existing", True) and run_split_path.exists():
        splits = load_splits(run_split_path, paired_records)
        split_source = str(run_split_path)
        print(f"\nReusing run patient split: {run_split_path.relative_to(ROOT)}")
    elif cfg["split"].get("reuse_existing", True) and cfg_ref_split.exists():
        splits = load_splits(cfg_ref_split, paired_records)
        split_source = str(cfg_ref_split)
        save_splits(splits, run_split_path)
        print(f"\nCopied reference patient split: {cfg_ref_split.relative_to(ROOT)} -> {run_split_path.relative_to(ROOT)}")
    else:
        splits = create_patient_splits(
            record_ids=datasets["standard"]["record_ids"],
            train_records=int(cfg["split"]["train_records"]),
            validation_records=int(cfg["split"]["validation_records"]),
            test_records=int(cfg["split"]["test_records"]),
            seed=seed,
            paired_records=paired_records,
        )
        save_splits(splits, run_split_path)
        split_source = f"generated(seed={seed})"
        print(f"\nCreated patient split: {run_split_path.relative_to(ROOT)}")

    all_split_records = set(splits["train"] + splits["validation"] + splits["test"])
    if all_split_records != standard_records:
        raise ValueError("patient_splits.json does not match the current dataset inventory.")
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

    reference_name = cfg["federated"].get("mapping_reference_dataset", "standard")
    if reference_name not in datasets:
        raise ValueError(f"Unknown mapping_reference_dataset: {reference_name}")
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

    git_info = get_git_commit(ROOT)
    write_yaml(run_paths["logs_dir"] / "partitioning_config.yaml", cfg)
    manifest = {
        "stage": "partitioning",
        "run_id": run_id,
        "start_time_utc": start_time,
        "completed_time_utc": utc_now_iso(),
        "command": format_cli_command(),
        "seed": seed,
        "feature_variant": args.variant,
        "expected_input_dim": expected_dim,
        "input_datasets": {k: str(v) for k, v in dataset_paths.items()},
        "split_source": split_source,
        "run_split_file": str(run_split_path),
        "output_dir": str(output_root),
        "git": git_info,
        "config": cfg,
    }
    write_json(run_paths["logs_dir"] / f"partitioning_manifest_{args.variant}.json", manifest)
    update_latest_run(ROOT, run_id)

    print("\n" + "=" * 65)
    print("PARTITIONING COMPLETED")
    print(f"RUN_ID          : {run_id}")
    print(f"Variant         : {args.variant}")
    print(f"Output directory: {output_root}")
    print(f"Patient split   : {run_split_path}")
    print(f"Methods         : {', '.join(datasets)}")
    print(f"Clients         : {cfg['federated']['num_clients']}")
    print(f"Alpha values    : {cfg['federated']['dirichlet_alphas']}")
    print("=" * 65)


if __name__ == "__main__":
    main()
