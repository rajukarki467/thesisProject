
import subprocess
import sys
from pathlib import Path


# Project root: thesisProject/
PROJECT_ROOT = Path(__file__).resolve().parent.parent


datasets = [
    "standard",
    "pantomkins"
]

alphas = [
    0.1,
    0.5,
    1.0
]


for dataset in datasets:

    for alpha in alphas:

        print("\n" + "=" * 60)

        print(
            f"Starting EfficientKAN-FedAvg: "
            f"{dataset}, alpha={alpha}"
        )

        print("=" * 60)

        command = [
            sys.executable,
            "-m",
            "src.training.run_training",
            "--dataset",
            dataset,
            "--alpha",
            str(alpha),
            "--model-config",
            "efficientkan_fedavg.yaml"
        ]

        subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            check=True
        )


print("\nAll six EfficientKAN-FedAvg experiments completed.")
