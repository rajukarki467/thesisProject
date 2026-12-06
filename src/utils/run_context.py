"""Shared RUN_ID, directory layout, overwrite protection, and provenance helpers."""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

VARIANT_INPUT_DIMS: dict[str, int] = {
    "A_32": 32,
    "B_34": 34,
    "C_130": 130,
}
INPUT_DIM_TO_VARIANT: dict[int, str] = {v: k for k, v in VARIANT_INPUT_DIMS.items()}
VALID_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sanitize_label(label: str) -> str:
    """Normalize an optional RUN_ID label to filesystem-safe characters."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", label.strip()).strip("._-")
    if not cleaned:
        raise ValueError(f"Invalid run label: {label!r}")
    return cleaned


def sanitize_run_id(run_id: str) -> str:
    """Validate an explicit RUN_ID string."""
    rid = str(run_id).strip()
    if not rid or rid in (".", "..") or "/" in rid or "\\" in rid or not VALID_RUN_ID_RE.match(rid):
        raise ValueError(
            f"Invalid RUN_ID {run_id!r}. Use only letters, digits, '.', '_', '-'."
        )
    return rid


def generate_run_id(label: str | None = None) -> str:
    """Generate a timestamped RUN_ID with an optional label."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    if label:
        return f"{ts}_{sanitize_label(label)}"
    return ts


def read_latest_run(project_root: Path = PROJECT_ROOT) -> str:
    """Read the latest successful RUN_ID from `runs/latest.txt`."""
    latest_path = Path(project_root) / "runs" / "latest.txt"
    if not latest_path.is_file():
        raise FileNotFoundError(
            f"No latest run recorded at {latest_path}. Specify --run-id / RUN_ID or run a stage first."
        )
    rid = latest_path.read_text(encoding="utf-8").strip()
    if not rid:
        raise ValueError(f"{latest_path} is empty.")
    return sanitize_run_id(rid)


def update_latest_run(project_root: Path, run_id: str) -> Path:
    """Record `run_id` in `runs/latest.txt` after a successful run."""
    rid = sanitize_run_id(run_id)
    runs_dir = Path(project_root) / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    latest_path = runs_dir / "latest.txt"
    latest_path.write_text(f"{rid}\n", encoding="utf-8")
    return latest_path


def resolve_run_id(
    cli_run_id: str | None = None,
    run_label: str | None = None,
    project_root: Path | None = None,
    use_latest: bool = False,
) -> str:
    """Resolve RUN_ID from CLI arg, RUN_ID env var, latest.txt (for readers), or new timestamp."""
    if cli_run_id:
        return sanitize_run_id(cli_run_id)
    env_rid = os.environ.get("RUN_ID", "").strip()
    if env_rid:
        return sanitize_run_id(env_rid)
    if use_latest:
        root = Path(project_root) if project_root else PROJECT_ROOT
        return read_latest_run(root)
    return generate_run_id(label=run_label)


def get_run_paths(project_root: Path, run_id: str, create: bool = True) -> dict[str, Path]:
    """Return (and optionally create) standard `runs/<RUN_ID>/` subdirectories."""
    rid = sanitize_run_id(run_id)
    run_dir = Path(project_root) / "runs" / rid
    paths = {
        "run_dir": run_dir,
        "data_dir": run_dir / "data",
        "partitions_dir": run_dir / "partitions",
        "results_dir": run_dir / "results",
        "logs_dir": run_dir / "logs",
        "plots_dir": run_dir / "plots",
    }
    if create:
        for p in paths.values():
            p.mkdir(parents=True, exist_ok=True)
    return paths


def resolve_eval_run_dir(
    project_root: Path = PROJECT_ROOT,
    run_id: str | None = None,
) -> tuple[str, dict[str, Path]]:
    """Resolve an existing `runs/<RUN_ID>` directory for evaluation/notebooks (never mixes runs)."""
    rid = resolve_run_id(cli_run_id=run_id, project_root=project_root, use_latest=True)
    paths = get_run_paths(project_root, rid, create=False)
    if not paths["run_dir"].is_dir():
        raise FileNotFoundError(
            f"Run directory does not exist: {paths['run_dir']} (RUN_ID={rid})"
        )
    return rid, paths


def check_overwrite_guard(
    target_dir: Path | None = None,
    overwrite: bool = False,
    label: str = "Output target",
    expected_files: list[Path] | None = None,
) -> None:
    """Stop with a clear FileExistsError if outputs already exist unless `overwrite=True`."""
    if overwrite:
        return
    if expected_files:
        existing = [p for p in expected_files if p.exists()]
        if existing:
            sample = ", ".join(str(p) for p in existing[:3])
            raise FileExistsError(
                f"{label} already exists ({len(existing)} file(s), e.g. {sample}). "
                "Refusing to overwrite. Pass --overwrite or use a new --run-id."
            )
    if target_dir is not None and target_dir.exists():
        existing_any = [p for p in target_dir.rglob("*") if p.is_file()]
        if existing_any:
            raise FileExistsError(
                f"{label} already holds {len(existing_any)} file(s) in {target_dir}. "
                "Refusing to overwrite. Pass --overwrite or use a new --run-id."
            )


def clean_experiment_stale_files(exp_dir: Path) -> None:
    """Remove prior checkpoint/log outputs inside `exp_dir` when `--overwrite` is explicit."""
    ckpt_dir = exp_dir / "checkpoints"
    if ckpt_dir.is_dir():
        for p in ckpt_dir.glob("*.pt"):
            p.unlink()
    log_dir = exp_dir / "logs"
    if log_dir.is_dir():
        for name in (
            "test_metrics.json",
            "experiment_metadata.json",
            "confusion_matrix.csv",
            "resolved_config.yaml",
        ):
            target = log_dir / name
            if target.is_file():
                target.unlink()


def validate_variant_and_dim(variant: str | None, input_dim: int) -> str:
    """Validate `input_dim` is 32, 34, or 130 and consistent with `variant`."""
    dim = int(input_dim)
    if dim not in INPUT_DIM_TO_VARIANT:
        raise ValueError(
            f"Unsupported model input_dim={dim}. Expected one of {sorted(INPUT_DIM_TO_VARIANT)} "
            "(A_32=32, B_34=34, C_130=130)."
        )
    inferred = INPUT_DIM_TO_VARIANT[dim]
    if variant is not None:
        v = str(variant).strip()
        if v not in VARIANT_INPUT_DIMS:
            raise ValueError(
                f"Unknown feature variant {v!r}. Expected one of {sorted(VARIANT_INPUT_DIMS)}."
            )
        if VARIANT_INPUT_DIMS[v] != dim:
            raise ValueError(
                f"Feature variant {v} requires input_dim={VARIANT_INPUT_DIMS[v]}, "
                f"but config specifies input_dim={dim}."
            )
        return v
    return inferred


def method_dir_name(model_name: str, algorithm: str) -> str:
    """Canonical `<MODEL>_<ALGORITHM>` directory name for `results/variant/dataset/method/alpha_x/seed_y/`."""
    return f"{str(model_name).strip().upper()}_{str(algorithm).strip().upper()}"


def parse_method_dir_name(method_name: str) -> tuple[str, str]:
    """Split `<MODEL>_<ALGORITHM>` into `(MODEL, ALGORITHM)`."""
    if "_" in method_name:
        model, algo = method_name.rsplit("_", 1)
        return model.upper(), algo.upper()
    return method_name.upper(), ""


def get_git_commit(project_root: Path = PROJECT_ROOT) -> dict[str, str | bool]:
    """Capture current git commit hash and dirty status safely."""
    try:
        full = subprocess.check_output(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        short = full[:8]
        dirty_out = subprocess.check_output(
            ["git", "-C", str(project_root), "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return {"commit": full, "short_commit": short, "dirty": bool(dirty_out)}
    except Exception:
        return {"commit": "unknown", "short_commit": "unknown", "dirty": False}


def format_cli_command(argv: list[str] | None = None) -> str:
    """Format the invoked Python command as a reproducible shell string."""
    args = argv if argv is not None else sys.argv
    return shlex.join([sys.executable, *args])


def write_json(path: Path, payload: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def write_yaml(path: Path, payload: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path
