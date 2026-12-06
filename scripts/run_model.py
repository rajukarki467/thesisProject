"""Sequential batch runner to train federated models inside a shared `runs/<RUN_ID>/`."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.common.device import resolve_device
from src.training.visualizer import generate_all_comparisons
from src.utils.run_context import (
    VARIANT_INPUT_DIMS,
    format_cli_command,
    get_git_commit,
    get_run_paths,
    method_dir_name,
    sanitize_run_id,
    update_latest_run,
    utc_now_iso,
    validate_variant_and_dim,
    write_json,
)

MODEL_CONFIGS = {
    "fmlp": "fmlp.yaml",
    "efficientkan_fedavg": "efficientkan_fedavg.yaml",
    "efficientkan_fedprox": "efficientkan_fedprox.yaml",
    "fastkan_fedavg": "fastkan_fedavg.yaml",
    "fastkan_fedprox": "fastkan_fedprox.yaml",
}

MODEL_OUTPUT_DIRS = {
    "fmlp": ("FMLP", "FEDAVG"),
    "efficientkan_fedavg": ("EFFICIENTKAN", "FEDAVG"),
    "efficientkan_fedprox": ("EFFICIENTKAN", "FEDPROX"),
    "fastkan_fedavg": ("FASTKAN", "FEDAVG"),
    "fastkan_fedprox": ("FASTKAN", "FEDPROX"),
}

DATASETS = ("standard", "pantomkins")
ALPHAS = (0.1, 0.5, 1.0)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run federated ECG experiments sequentially inside one RUN_ID."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODEL_CONFIGS.keys()),
        default=list(MODEL_CONFIGS.keys()),
        help="Subset of model-algorithm pairs to run (default: all).",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(DATASETS),
        default=list(DATASETS),
        help="Datasets to train on (default: standard pantomkins).",
    )
    parser.add_argument(
        "--alphas",
        nargs="+",
        type=float,
        choices=list(ALPHAS),
        default=list(ALPHAS),
        help="Dirichlet alpha values (default: 0.1 0.5 1.0).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Target compute device (default: auto, uses cuda if available else cpu).",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional RUN_ID for runs/<RUN_ID>/ isolation (or set RUN_ID env var). "
             "If omitted, saves directly under results/<variant>/<dataset>/<method>/alpha_<alpha>/.",
    )
    parser.add_argument(
        "--run-label",
        default=None,
        help="Optional label appended when auto-generating RUN_ID.",
    )
    parser.add_argument(
        "--variant",
        default=None,
        choices=sorted(VARIANT_INPUT_DIMS),
        help="Feature variant (A_32, B_34, C_130). Defaults to config input_dim.",
    )
    parser.add_argument(
        "--partitions-dir",
        default=None,
        help="Optional explicit partitions directory (containing <dataset>/alpha_<alpha>/).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed override applied to every run in the batch.",
    )
    parser.add_argument(
        "--num-rounds",
        type=int,
        default=None,
        help="Optional communication rounds override (e.g., 2 for smoke tests).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing results inside the target RUN_ID.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip runs that already have logs/experiment_metadata.json.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue remaining runs if a run fails.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned commands without executing training or creating files.",
    )
    return parser.parse_args()


def _resolve_batch_variant_and_seeds(
    datasets: list[str],
    models: list[str],
    cli_variant: str | None,
    cli_seed: int | None,
) -> tuple[str, dict[str, int]]:
    """Validate that all selected configs agree on `input_dim` and selected `--variant`."""
    resolved_variant = cli_variant
    seeds: dict[str, int] = {}

    for ds in datasets:
        base_cfg = yaml.safe_load(
            (PROJECT_ROOT / "configs" / "training" / f"{ds}.yaml").read_text(encoding="utf-8")
        )
        seeds[ds] = int(cli_seed if cli_seed is not None else base_cfg["experiment"]["seed"])
        base_dim = base_cfg.get("data", {}).get("input_dim")

        for model_key in models:
            model_cfg = yaml.safe_load(
                (PROJECT_ROOT / "configs" / "training" / ds / MODEL_CONFIGS[model_key]).read_text(
                    encoding="utf-8"
                )
            )
            dim = int(model_cfg["model"]["input_dim"])
            if base_dim is not None and int(base_dim) != dim:
                raise ValueError(
                    f"Config mismatch in {ds}.yaml (data.input_dim={base_dim}) vs "
                    f"{ds}/{MODEL_CONFIGS[model_key]} (model.input_dim={dim})."
                )
            v = validate_variant_and_dim(resolved_variant, dim)
            resolved_variant = v

    assert resolved_variant is not None
    return resolved_variant, seeds


def expected_metadata_path(
    results_dir: Path,
    variant: str,
    dataset: str,
    model_key: str,
    alpha: float,
    seed: int,
    use_seed_dir: bool = False,
) -> Path:
    model_name, algorithm = MODEL_OUTPUT_DIRS[model_key]
    exp_dir = (
        results_dir
        / variant
        / dataset
        / method_dir_name(model_name, algorithm)
        / f"alpha_{alpha}"
    )
    if use_seed_dir:
        exp_dir = exp_dir / f"seed_{seed}"
    return exp_dir / "logs" / "experiment_metadata.json"


def main():
    args = parse_args()
    start_time = utc_now_iso()
    selected_device = resolve_device(args.device)
    variant, ds_seeds = _resolve_batch_variant_and_seeds(
        args.datasets, args.models, args.variant, args.seed
    )
    raw_run_id = args.run_id or os.environ.get("RUN_ID", "").strip() or None
    run_id = sanitize_run_id(raw_run_id) if raw_run_id else None
    run_paths = get_run_paths(PROJECT_ROOT, run_id, create=not args.dry_run) if run_id else None
    results_dir = run_paths["results_dir"] if run_paths else (PROJECT_ROOT / "results")
    logs_dir = run_paths["logs_dir"] if run_paths else (results_dir / "logs")

    runs = [
        (model_key, dataset, alpha)
        for model_key in args.models
        for dataset in args.datasets
        for alpha in args.alphas
    ]
    total_runs = len(runs)
    overall_start = time.perf_counter()

    completed = []
    skipped = []
    failed = []

    print("=" * 75)
    print(
        f"SEQUENTIAL FEDERATED TRAINING RUNNER ({total_runs} runs) | "
        f"RUN_ID={run_id or 'results'} | variant={variant} | device={selected_device}"
    )
    print("=" * 75)

    for idx, (model_key, dataset, alpha) in enumerate(runs, start=1):
        config_file = MODEL_CONFIGS[model_key]
        seed = ds_seeds[dataset]
        label = f"[{idx}/{total_runs}] {model_key} | dataset={dataset} | alpha={alpha} | seed={seed}"

        if args.skip_existing and expected_metadata_path(
            results_dir, variant, dataset, model_key, alpha, seed, use_seed_dir=(run_id is not None)
        ).is_file():
            print(f"\nSKIP {label} (metadata already exists)")
            skipped.append((model_key, dataset, alpha, seed))
            continue

        command = [
            sys.executable,
            "-m",
            "src.training.run_training",
            "--dataset",
            dataset,
            "--alpha",
            str(alpha),
            "--model-config",
            config_file,
            "--device",
            selected_device,
            "--variant",
            variant,
            "--seed",
            str(seed),
            "--skip-global-plots",
        ]
        if run_id is not None:
            command.extend(["--run-id", run_id])
        if args.partitions_dir:
            command.extend(["--partitions-dir", args.partitions_dir])
        if args.num_rounds is not None:
            command.extend(["--num-rounds", str(args.num_rounds)])
        if args.overwrite:
            command.append("--overwrite")

        print("\n" + "=" * 75)
        print(f"START {label}")
        print(f"CMD  : {' '.join(command)}")
        print("=" * 75, flush=True)

        if args.dry_run:
            completed.append((model_key, dataset, alpha, seed, 0.0))
            continue

        run_start = time.perf_counter()
        try:
            subprocess.run(command, cwd=PROJECT_ROOT, check=True)
            elapsed = time.perf_counter() - run_start
            completed.append((model_key, dataset, alpha, seed, elapsed))
            print(f"DONE {label} in {elapsed:.2f}s", flush=True)
        except subprocess.CalledProcessError as exc:
            elapsed = time.perf_counter() - run_start
            failed.append((model_key, dataset, alpha, seed, exc.returncode))
            print(f"FAIL {label} (exit code {exc.returncode}) after {elapsed:.2f}s", flush=True)
            if not args.continue_on_error:
                write_json(
                    logs_dir / "batch_manifest.json",
                    {
                        "stage": "batch_training",
                        "status": "failed",
                        "run_id": run_id or "results",
                        "variant": variant,
                        "seeds": ds_seeds,
                        "start_time_utc": start_time,
                        "completed_time_utc": utc_now_iso(),
                        "command": format_cli_command(),
                        "git": get_git_commit(PROJECT_ROOT),
                        "completed": completed,
                        "skipped": skipped,
                        "failed": failed,
                    },
                )
                raise

    if not args.dry_run:
        if (completed or skipped) and not failed:
            print("\nUpdating final evaluation tables and visualizations...", flush=True)
            generate_all_comparisons(
                PROJECT_ROOT,
                run_id=run_id,
                variant=variant,
                seed=args.seed,
                overwrite=True,
            )
            if run_id is not None:
                update_latest_run(PROJECT_ROOT, run_id)

        write_json(
            logs_dir / "batch_manifest.json",
            {
                "stage": "batch_training",
                "status": "completed" if not failed else "partial_failure",
                "run_id": run_id or "results",
                "variant": variant,
                "seeds": ds_seeds,
                "partitions_dir": args.partitions_dir,
                "num_rounds_override": args.num_rounds,
                "start_time_utc": start_time,
                "completed_time_utc": utc_now_iso(),
                "command": format_cli_command(),
                "git": get_git_commit(PROJECT_ROOT),
                "completed": completed,
                "skipped": skipped,
                "failed": failed,
            },
        )

    total_elapsed = time.perf_counter() - overall_start
    print("\n" + "=" * 75)
    print("SEQUENTIAL RUNNER SUMMARY")
    print("=" * 75)
    print(f"RUN_ID    : {run_id or 'results'}")
    print(f"Variant   : {variant}")
    print(f"Completed : {len(completed)}")
    print(f"Skipped   : {len(skipped)}")
    print(f"Failed    : {len(failed)}")
    print(f"Total Time: {total_elapsed:.2f}s")

    if failed:
        print("\nFailed runs:")
        for model_key, dataset, alpha, seed, code in failed:
            print(f"  - {model_key} | dataset={dataset} | alpha={alpha} | seed={seed} (code={code})")
        sys.exit(1)


if __name__ == "__main__":
    main()
