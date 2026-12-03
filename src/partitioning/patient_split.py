"""Patient-level train/validation/test splitting for MIT-BIH."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable


def normalize_record_id(value) -> str:
    """Convert values such as np.str_('100') or '100.atr' to '100'."""
    value = str(value).strip()
    if value.lower().endswith((".atr", ".dat", ".hea")):
        value = value.rsplit(".", 1)[0]
    return value


def get_patient_id(record_id: str, paired_records: list[list[str]]) -> str:
    record_id = normalize_record_id(record_id)
    for pair in paired_records:
        normalized_pair = [normalize_record_id(x) for x in pair]
        if record_id in normalized_pair:
            return "_".join(sorted(normalized_pair))
    return record_id


def group_records_by_patient(
    record_ids: Iterable[str], paired_records: list[list[str]]
) -> list[list[str]]:
    groups: dict[str, list[str]] = {}
    for record in sorted({normalize_record_id(x) for x in record_ids}):
        patient = get_patient_id(record, paired_records)
        groups.setdefault(patient, []).append(record)
    return list(groups.values())


def _find_group_subset(groups: list[list[str]], target_records: int, rng: random.Random):
    """Find complete patient groups whose record count equals target_records."""
    shuffled = groups[:]
    rng.shuffle(shuffled)
    # Dynamic programming: sum of selected record counts -> selected groups.
    dp: dict[int, list[list[str]]] = {0: []}
    for group in shuffled:
        size = len(group)
        for current_sum in sorted(list(dp.keys()), reverse=True):
            new_sum = current_sum + size
            if new_sum <= target_records and new_sum not in dp:
                dp[new_sum] = dp[current_sum] + [group]
        if target_records in dp:
            return dp[target_records]
    raise ValueError(
        f"Cannot form an exact split of {target_records} records while keeping "
        "paired patient records together."
    )


def create_patient_splits(
    record_ids: Iterable[str],
    train_records: int,
    validation_records: int,
    test_records: int,
    seed: int,
    paired_records: list[list[str]],
) -> dict[str, list[str]]:
    records = sorted({normalize_record_id(x) for x in record_ids})
    requested = train_records + validation_records + test_records
    if len(records) != requested:
        raise ValueError(
            f"Found {len(records)} unique records, but split configuration "
            f"requests {requested} ({train_records}+{validation_records}+{test_records})."
        )

    groups = group_records_by_patient(records, paired_records)
    rng = random.Random(seed)

    test_groups = _find_group_subset(groups, test_records, rng)
    remaining = [g for g in groups if g not in test_groups]

    validation_groups = _find_group_subset(remaining, validation_records, rng)
    remaining = [g for g in remaining if g not in validation_groups]

    train_groups = remaining
    if sum(map(len, train_groups)) != train_records:
        raise AssertionError("Training record count does not match configuration.")

    result = {
        "train": sorted(r for g in train_groups for r in g),
        "validation": sorted(r for g in validation_groups for r in g),
        "test": sorted(r for g in test_groups for r in g),
    }
    validate_patient_splits(result, paired_records)
    return result


def validate_patient_splits(
    splits: dict[str, list[str]], paired_records: list[list[str]]
) -> None:
    split_names = ("train", "validation", "test")
    for i, first in enumerate(split_names):
        first_patients = {get_patient_id(r, paired_records) for r in splits[first]}
        for second in split_names[i + 1:]:
            second_patients = {get_patient_id(r, paired_records) for r in splits[second]}
            overlap = first_patients & second_patients
            if overlap:
                raise ValueError(f"Patient leakage between {first} and {second}: {sorted(overlap)}")

    all_records = [normalize_record_id(r) for name in split_names for r in splits[name]]
    if len(all_records) != len(set(all_records)):
        raise ValueError("A record appears in more than one split.")


def save_splits(splits: dict[str, list[str]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)


def load_splits(path: str | Path, paired_records: list[list[str]]) -> dict[str, list[str]]:
    with Path(path).open("r", encoding="utf-8") as f:
        splits = json.load(f)
    validate_patient_splits(splits, paired_records)
    return splits
