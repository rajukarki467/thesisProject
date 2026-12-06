"""Run non-paced ECG preprocessing for both standard and Pan-Tompkins datasets.

Generates feature variants A_32 (32), B_34 (32 + 2 RR), and C_130 (128 + 2 RR)
from filtered continuous records and heartbeat segments inside an isolated
`runs/<RUN_ID>/` workspace, and logs Pan-Tompkins detection statistics.
"""
from __future__ import annotations

import argparse
import csv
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

from .load_data import get_record_names
from .preprocess import preprocess_record as preprocess_standard_record
from .preprocess1 import preprocess_record as preprocess_pantomkins_record
from .resampling import resample_heartbeats
from .validate_data import validate_dataset

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "preprocessing.yaml"
AAMI_CLASSES = ("N", "S", "V", "F", "Q")
ALL_VARIANTS = ("A_32", "B_34", "C_130")


def load_config(path: Path = CONFIG_PATH) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _build_variants_for_dataset(
    dataset_name: str,
    record_names: list[str],
    raw_dir: Path,
    cfg: dict,
    variants_dir: Path,
    meta_dir: Path,
    selected_variants: tuple[str, ...],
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

    variant_arrays = {"A_32": X_A, "B_34": X_B, "C_130": X_C}
    ds_dir = variants_dir / dataset_name
    ds_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = {}
    for variant_name in selected_variants:
        X_var = variant_arrays[variant_name]
        validate_dataset(X_var, y, expected_features=VARIANT_INPUT_DIMS[variant_name])
        out_path = ds_dir / f"{variant_name}.npz"
        np.savez_compressed(out_path, X=X_var, y=y, record_ids=record_ids)
        saved_paths[variant_name] = str(out_path.relative_to(ROOT))
        print(f"Saved {out_path.relative_to(ROOT)}: shape={X_var.shape}")

    summary = {
        "dataset": dataset_name,
        "records": len(record_names),
        "beats": int(len(y)),
        "saved_files": saved_paths,
    }
    if dataset_name == "pantomkins":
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run non-paced MIT-BIH preprocessing into runs/<RUN_ID>/data/."
    )
    parser.add_argument("--run-id", default=None, help="Shared RUN_ID (or set RUN_ID env var).")
    parser.add_argument("--run-label", default=None, help="Optional label appended when auto-generating RUN_ID.")
    parser.add_argument(
        "--variant",
        default="all",
        choices=["all", *ALL_VARIANTS],
        help="Feature variant(s) to generate (default: all).",
    )
    parser.add_argument(
        "--raw-dir",
        default=None,
        help="Optional explicit raw MIT-BIH directory (default from configs/preprocessing.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional output directory override (default: runs/<RUN_ID>/data/processed_variants).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing outputs in the target directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start_time = utc_now_iso()
    cfg = load_config()

    run_id = resolve_run_id(cli_run_id=args.run_id, run_label=args.run_label, project_root=ROOT)
    run_paths = get_run_paths(ROOT, run_id, create=True)

    raw_dir = Path(args.raw_dir) if args.raw_dir else (ROOT / cfg["dataset"]["raw_dir"])
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw MIT-BIH directory not found: {raw_dir}")

    variants_dir = (
        Path(args.output_dir)
        if args.output_dir
        else (run_paths["data_dir"] / "processed_variants")
    )
    meta_dir = run_paths["data_dir"] / "pantomkins_metadata"
    selected_variants = ALL_VARIANTS if args.variant == "all" else (args.variant,)

    expected_files = [
        variants_dir / ds / f"{v}.npz"
        for ds in ("standard", "pantomkins")
        for v in selected_variants
    ] + [
        meta_dir / "detection_report.csv",
        meta_dir / "detection_summary.json",
    ]
    check_overwrite_guard(
        overwrite=args.overwrite,
        label=f"Preprocessing outputs for RUN_ID={run_id}",
        expected_files=expected_files,
    )

    excluded = {str(r) for r in cfg["dataset"].get("exclude_records", [])}
    all_records = get_record_names(raw_dir)
    kept_records = [r for r in all_records if r not in excluded]
    print(f"RUN_ID: {run_id}")
    print(f"Found {len(all_records)} raw records; excluded {sorted(excluded)}; keeping {len(kept_records)}.")

    std_summary = _build_variants_for_dataset(
        "standard", kept_records, raw_dir, cfg, variants_dir, meta_dir, selected_variants
    )
    pt_summary = _build_variants_for_dataset(
        "pantomkins", kept_records, raw_dir, cfg, variants_dir, meta_dir, selected_variants
    )

    git_info = get_git_commit(ROOT)
    write_yaml(run_paths["logs_dir"] / "preprocessing_config.yaml", cfg)
    manifest = {
        "stage": "preprocessing",
        "run_id": run_id,
        "start_time_utc": start_time,
        "completed_time_utc": utc_now_iso(),
        "command": format_cli_command(),
        "seed": None,
        "feature_variant": args.variant,
        "selected_variants": list(selected_variants),
        "raw_dir": str(raw_dir),
        "output_dir": str(variants_dir),
        "pantomkins_metadata_dir": str(meta_dir),
        "git": git_info,
        "config": cfg,
        "summaries": {"standard": std_summary, "pantomkins": pt_summary},
    }
    write_json(run_paths["logs_dir"] / "preprocessing_manifest.json", manifest)
    update_latest_run(ROOT, run_id)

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
