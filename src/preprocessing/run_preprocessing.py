"""Run non-paced ECG preprocessing for both standard and Pan-Tompkins datasets.

Generates feature variants A (32), B (32 + 2 RR), and C (128 + 2 RR) from the
exact same filtered continuous records and heartbeat segments, and logs
Pan-Tompkins detection vs MIT-BIH reference annotation statistics.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import yaml

from .load_data import get_record_names
from .preprocess import preprocess_record as preprocess_standard_record
from .preprocess1 import preprocess_record as preprocess_pantomkins_record
from .resampling import resample_heartbeats
from .validate_data import validate_dataset

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "preprocessing.yaml"
AAMI_CLASSES = ("N", "S", "V", "F", "Q")


def load_config(path: Path = CONFIG_PATH) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _build_variants_for_dataset(
    dataset_name: str,
    record_names: list[str],
    raw_dir: Path,
    cfg: dict,
    variants_dir: Path,
) -> dict:
    fs = int(cfg["dataset"]["sampling_frequency"])
    filt = cfg["filter"]
    seg = cfg["segmentation"]
    norm = cfg["normalization"]
    local_rr_window = int(cfg.get("rr_features", {}).get("local_window", 10))
    tolerance_s = float(cfg.get("pantomkins", {}).get("tolerance_seconds", 0.15))

    fn = (
        preprocess_standard_record
        if dataset_name == "standard"
        else preprocess_pantomkins_record
    )

    all_32, all_128, all_rr = [], [], []
    all_y, all_rids = [], []
    detection_rows = []
    class_totals = {
        cls: {"reference": 0, "matched": 0, "missed": 0}
        for cls in AAMI_CLASSES
    }

    for rec in record_names:
        kwargs = {
            "record_path": str(raw_dir / rec),
            "fs": fs,
            "lowcut": float(filt["lowcut"]),
            "highcut": float(filt["highcut"]),
            "order": int(filt["order"]),
            "pre_r": int(seg["pre_r_samples"]),
            "post_r": int(seg["post_r_samples"]),
            "target_features": 32,
            "epsilon": float(norm["epsilon"]),
            "include_rr": False,
            "local_rr_window": local_rr_window,
        }
        if dataset_name == "pantomkins":
            kwargs["tolerance_seconds"] = tolerance_s

        res = fn(**kwargs)
        beats_norm = res["normalized_beats"]
        feat_32 = res["X"].astype(np.float32)
        feat_128 = resample_heartbeats(beats_norm, target_features=128).astype(np.float32)
        rr = res["rr_features"].astype(np.float32)

        all_32.append(feat_32)
        all_128.append(feat_128)
        all_rr.append(rr)
        all_y.append(np.asarray(res["y"], dtype="U4"))
        all_rids.append(np.full(len(res["y"]), str(rec), dtype=f"U{max(4, len(str(rec)))}"))

        if dataset_name == "pantomkins":
            row = {
                "record_id": rec,
                "total_reference_aami": int(res["total_reference_aami"]),
                "total_detected": int(res["total_detected"]),
                "total_matched": int(res["total_matched"]),
                "missed_detections_fn": int(res["false_negatives"]),
                "false_detections_fp": int(res["false_positives"]),
                "segmented_beats": int(res["total_heartbeats"]),
            }
            for cls in AAMI_CLASSES:
                cs = res["class_detection_summary"][cls]
                row[f"{cls}_ref"] = int(cs["reference_count"])
                row[f"{cls}_matched"] = int(cs["pantomkins_matched"])
                row[f"{cls}_missed"] = int(cs["missed_count"])
                class_totals[cls]["reference"] += int(cs["reference_count"])
                class_totals[cls]["matched"] += int(cs["pantomkins_matched"])
                class_totals[cls]["missed"] += int(cs["missed_count"])
            detection_rows.append(row)

    X_A = np.vstack(all_32).astype(np.float32)
    X_128 = np.vstack(all_128).astype(np.float32)
    rr_mat = np.vstack(all_rr).astype(np.float32)
    X_B = np.hstack([X_A, rr_mat]).astype(np.float32)
    X_C = np.hstack([X_128, rr_mat]).astype(np.float32)
    y = np.concatenate(all_y)
    record_ids = np.concatenate(all_rids)

    ds_dir = variants_dir / dataset_name
    ds_dir.mkdir(parents=True, exist_ok=True)
    for variant_name, X_var in [("A_32", X_A), ("B_34", X_B), ("C_130", X_C)]:
        validate_dataset(X_var, y, expected_features=X_var.shape[1])
        out_path = ds_dir / f"{variant_name}.npz"
        np.savez_compressed(out_path, X=X_var, y=y, record_ids=record_ids)
        print(f"Saved {out_path.relative_to(ROOT)}: shape={X_var.shape}")

    summary = {"dataset": dataset_name, "records": len(record_names), "beats": int(len(y))}
    if dataset_name == "pantomkins":
        meta_dir = ROOT / cfg["dataset"].get("pantomkins_dir", "data/pantomkinsprocessed") / "metadata"
        meta_dir.mkdir(parents=True, exist_ok=True)
        csv_path = meta_dir / "detection_report.csv"
        fieldnames = list(detection_rows[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(detection_rows)

        tot_ref = sum(r["total_reference_aami"] for r in detection_rows)
        tot_det = sum(r["total_detected"] for r in detection_rows)
        tot_mat = sum(r["total_matched"] for r in detection_rows)
        tot_fn = sum(r["missed_detections_fn"] for r in detection_rows)
        tot_fp = sum(r["false_detections_fp"] for r in detection_rows)
        det_summary = {
            "tolerance_seconds": tolerance_s,
            "tolerance_samples": int(tolerance_s * fs),
            "records": len(record_names),
            "total_reference_aami": tot_ref,
            "total_detected": tot_det,
            "total_matched": tot_mat,
            "missed_detections_fn": tot_fn,
            "false_detections_fp": tot_fp,
            "sensitivity_pct": 100.0 * tot_mat / max(tot_ref, 1),
            "ppv_pct": 100.0 * tot_mat / max(tot_det, 1),
            "per_class": class_totals,
        }
        (meta_dir / "detection_summary.json").write_text(
            json.dumps(det_summary, indent=2), encoding="utf-8"
        )
        summary["detection"] = det_summary
    return summary


def main() -> None:
    cfg = load_config()
    raw_dir = ROOT / cfg["dataset"]["raw_dir"]
    variants_dir = ROOT / cfg["dataset"].get("variants_dir", "data/processed_variants")
    excluded = {str(r) for r in cfg["dataset"].get("exclude_records", [])}
    all_records = get_record_names(raw_dir)
    kept_records = [r for r in all_records if r not in excluded]
    print(f"Found {len(all_records)} raw records; excluded {sorted(excluded)}; keeping {len(kept_records)}.")

    std_summary = _build_variants_for_dataset("standard", kept_records, raw_dir, cfg, variants_dir)
    pt_summary = _build_variants_for_dataset("pantomkins", kept_records, raw_dir, cfg, variants_dir)

    det = pt_summary["detection"]
    print("\n" + "=" * 70)
    print("PAN-TOMPKINS DETECTION REPORT (44 non-paced records)")
    print("=" * 70)
    print(f"Matching tolerance : +/- {det['tolerance_seconds']} s ({det['tolerance_samples']} samples @ 360 Hz)")
    print(f"Reference AAMI     : {det['total_reference_aami']:,}")
    print(f"Total Detected     : {det['total_detected']:,}")
    print(f"Matched            : {det['total_matched']:,} (Sensitivity = {det['sensitivity_pct']:.2f}%, PPV = {det['ppv_pct']:.2f}%)")
    print(f"Missed (FN)        : {det['missed_detections_fn']:,}")
    print(f"False (FP)         : {det['false_detections_fp']:,}")
    print("\nPer-class detection breakdown:")
    for cls, stats in det["per_class"].items():
        ref = stats["reference"]
        mat = stats["matched"]
        mis = stats["missed"]
        pct = 100.0 * mat / max(ref, 1)
        print(f"  {cls}: ref={ref:6,d} | matched={mat:6,d} | missed={mis:5,d} ({pct:.2f}%)")


if __name__ == "__main__":
    main()
