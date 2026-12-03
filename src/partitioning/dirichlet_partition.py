"""Patient-grouped Dirichlet allocation across federated clients."""
from __future__ import annotations

import numpy as np

from .patient_split import get_patient_id, normalize_record_id


def calculate_patient_histograms(
    y: np.ndarray,
    record_ids: np.ndarray,
    train_records: list[str],
    class_count: int,
    paired_records: list[list[str]],
) -> dict[str, np.ndarray]:
    histograms: dict[str, np.ndarray] = {}
    train_set = {normalize_record_id(r) for r in train_records}

    for record in np.unique(record_ids):
        record = normalize_record_id(record)
        if record not in train_set:
            continue
        patient = get_patient_id(record, paired_records)
        mask = np.array([normalize_record_id(x) == record for x in record_ids])
        counts = np.bincount(y[mask].astype(int), minlength=class_count)[:class_count]
        histograms.setdefault(patient, np.zeros(class_count, dtype=np.int64))
        histograms[patient] += counts

    if not histograms:
        raise ValueError("No training patient histograms were created.")
    return histograms


def dirichlet_patient_partition(
    patient_histograms: dict[str, np.ndarray],
    alpha: float,
    num_clients: int,
    seed: int,
    n_restarts: int = 200,
) -> tuple[dict[int, list[str]], float]:
    """Assign whole patients to clients using Dirichlet-derived class targets.

    This is a patient-grouped Dirichlet approximation: patients are indivisible.
    It is not sample-level Dirichlet partitioning.
    """
    if alpha <= 0:
        raise ValueError("Dirichlet alpha must be > 0.")
    if len(patient_histograms) < num_clients:
        raise ValueError("There must be at least one patient group per client.")

    patient_ids = list(patient_histograms)
    matrix = np.stack([patient_histograms[p] for p in patient_ids]).astype(float)
    total_by_class = matrix.sum(axis=0)
    total_beats = float(total_by_class.sum())
    if total_beats <= 0:
        raise ValueError("Training histogram contains no beats.")

    rng = np.random.default_rng(seed)
    best_assignment = None
    best_loss = float("inf")

    for _ in range(max(1, n_restarts)):
        # Each class receives its own Dirichlet client proportions.
        target = np.zeros((num_clients, matrix.shape[1]), dtype=float)
        for cls in range(matrix.shape[1]):
            if total_by_class[cls] > 0:
                proportions = rng.dirichlet(np.full(num_clients, alpha))
                target[:, cls] = proportions * total_by_class[cls]

        # Start with larger patient groups; randomize ties/order between restarts.
        order = np.arange(len(patient_ids))
        rng.shuffle(order)
        order = sorted(order, key=lambda idx: -matrix[idx].sum())

        assigned = {client: [] for client in range(num_clients)}
        current = np.zeros_like(target)
        for position, idx in enumerate(order):
            patient = patient_ids[idx]
            counts = matrix[idx]

            # Ensure every client receives at least one patient.
            if position < num_clients:
                chosen = position
            else:
                losses = []
                for client in range(num_clients):
                    trial = current.copy()
                    trial[client] += counts
                    # Relative squared deviation from sampled class targets.
                    denom = np.maximum(target, 1.0)
                    loss = np.square((trial - target) / denom).sum()
                    losses.append(loss)
                chosen = int(np.argmin(losses))

            assigned[chosen].append(patient)
            current[chosen] += counts

        denom = np.maximum(target, 1.0)
        loss = float(np.square((current - target) / denom).sum())
        if loss < best_loss:
            best_loss = loss
            best_assignment = assigned

    assert best_assignment is not None
    return best_assignment, best_loss


def print_client_distributions(
    assignment: dict[int, list[str]],
    patient_histograms: dict[str, np.ndarray],
    class_names: list[str],
) -> None:
    for client in sorted(assignment):
        patients = assignment[client]
        counts = sum(
            (patient_histograms[p] for p in patients),
            start=np.zeros(len(class_names), dtype=np.int64),
        )
        total = int(counts.sum())
        percentages = 100.0 * counts / max(total, 1)
        print(f"\nClient {client}")
        print(f"Patients: {patients}")
        print("Class counts: " + ", ".join(
            f"{name}={int(count)}" for name, count in zip(class_names, counts)
        ))
        print("Class percentages: " + ", ".join(
            f"{name}={pct:.2f}%" for name, pct in zip(class_names, percentages)
        ))
        print(f"Total beats: {total}")
