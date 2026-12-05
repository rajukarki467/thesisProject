"""CSV reports and validation for generated patient/client partitions."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .patient_split import normalize_record_id, get_patient_id


def save_record_class_csv(
    y: np.ndarray,
    record_ids: np.ndarray,
    class_names: list[str],
    output_path: str | Path,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["record_id", *class_names, "total"])
        norm_ids = np.asarray([normalize_record_id(x) for x in record_ids], dtype=str)
        for record in sorted(set(norm_ids.tolist())):
            mask = norm_ids == record
            counts = np.bincount(y[mask].astype(int), minlength=len(class_names))[:len(class_names)]
            writer.writerow([record, *counts.tolist(), int(counts.sum())])


def save_client_class_csv(
    assignment: dict[int, list[str]],
    patient_histograms: dict[str, np.ndarray],
    class_names: list[str],
    output_path: str | Path,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["client_id", "patient_count", *class_names, "total_beats"])
        for client in sorted(assignment):
            counts = sum(
                (patient_histograms[p] for p in assignment[client]),
                start=np.zeros(len(class_names), dtype=np.int64),
            )
            writer.writerow([f"client_{client}", len(assignment[client]),
                             *counts.tolist(), int(counts.sum())])


def save_heterogeneity_csv(
    assignment: dict[int, list[str]],
    patient_histograms: dict[str, np.ndarray],
    class_names: list[str],
    output_path: str | Path,
) -> None:
    """Save per-client total variation distance from the global training distribution."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    client_counts = {}
    for client, patients in assignment.items():
        client_counts[client] = sum(
            (patient_histograms[p] for p in patients),
            start=np.zeros(len(class_names), dtype=np.int64),
        )
    global_counts = sum(client_counts.values(), start=np.zeros(len(class_names), dtype=np.int64))
    global_dist = global_counts / max(global_counts.sum(), 1)

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["client_id", "total_variation_distance", "total_beats"])
        for client in sorted(client_counts):
            counts = client_counts[client]
            dist = counts / max(counts.sum(), 1)
            tvd = 0.5 * np.abs(dist - global_dist).sum()
            writer.writerow([f"client_{client}", f"{tvd:.8f}", int(counts.sum())])


def validate_client_mapping(
    assignment: dict[int, list[str]],
    train_records: list[str],
    paired_records: list[list[str]],
) -> None:
    assigned_patients = [p for patients in assignment.values() for p in patients]
    if len(assigned_patients) != len(set(assigned_patients)):
        raise ValueError("A patient is assigned to more than one client.")

    expected_patients = {
        get_patient_id(r, paired_records) for r in train_records
    }
    if set(assigned_patients) != expected_patients:
        missing = expected_patients - set(assigned_patients)
        extra = set(assigned_patients) - expected_patients
        raise ValueError(f"Client assignment mismatch. Missing={missing}, extra={extra}")
