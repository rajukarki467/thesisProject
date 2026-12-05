"""Sequential batch runner to train all federated models one by one."""

import argparse
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.common.device import resolve_device
from src.training.visualizer import generate_all_comparisons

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
        description="Run all federated ECG experiments sequentially."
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
        help="Print planned commands without executing training.",
    )
    return parser.parse_args()


def expected_metadata_path(dataset: str, model_key: str, alpha: float) -> Path:
    model_name, algorithm = MODEL_OUTPUT_DIRS[model_key]
    return (
        PROJECT_ROOT
        / "results"
        / dataset
        / model_name
        / algorithm
        / f"alpha_{alpha}"
        / "logs"
        / "experiment_metadata.json"
    )


def main():
    args = parse_args()
    selected_device = resolve_device(args.device)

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
    print(f"SEQUENTIAL FEDERATED TRAINING RUNNER ({total_runs} runs) | device={selected_device}")
    print("=" * 75)

    for idx, (model_key, dataset, alpha) in enumerate(runs, start=1):
        config_file = MODEL_CONFIGS[model_key]
        label = f"[{idx}/{total_runs}] {model_key} | dataset={dataset} | alpha={alpha}"

        if args.skip_existing and expected_metadata_path(dataset, model_key, alpha).is_file():
            print(f"\nSKIP {label} (metadata already exists)")
            skipped.append((model_key, dataset, alpha))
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
            "--skip-global-plots",
        ]

        print("\n" + "=" * 75)
        print(f"START {label}")
        print(f"CMD  : {' '.join(command)}")
        print("=" * 75, flush=True)

        if args.dry_run:
            completed.append((model_key, dataset, alpha, 0.0))
            continue

        run_start = time.perf_counter()
        try:
            subprocess.run(command, cwd=PROJECT_ROOT, check=True)
            elapsed = time.perf_counter() - run_start
            completed.append((model_key, dataset, alpha, elapsed))
            print(f"DONE {label} in {elapsed:.2f}s", flush=True)
        except subprocess.CalledProcessError as exc:
            elapsed = time.perf_counter() - run_start
            failed.append((model_key, dataset, alpha, exc.returncode))
            print(f"FAIL {label} (exit code {exc.returncode}) after {elapsed:.2f}s", flush=True)
            if not args.continue_on_error:
                if completed:
                    generate_all_comparisons(PROJECT_ROOT)
                raise

    if not args.dry_run and (completed or skipped):
        print("\nUpdating global comparison tables and visualizations...", flush=True)
        generate_all_comparisons(PROJECT_ROOT)

    total_elapsed = time.perf_counter() - overall_start
    print("\n" + "=" * 75)
    print("SEQUENTIAL RUNNER SUMMARY")
    print("=" * 75)
    print(f"Completed : {len(completed)}")
    print(f"Skipped   : {len(skipped)}")
    print(f"Failed    : {len(failed)}")
    print(f"Total Time: {total_elapsed:.2f}s")

    if failed:
        print("\nFailed runs:")
        for model_key, dataset, alpha, code in failed:
            print(f"  - {model_key} | dataset={dataset} | alpha={alpha} (code={code})")
        sys.exit(1)


if __name__ == "__main__":
    main()
