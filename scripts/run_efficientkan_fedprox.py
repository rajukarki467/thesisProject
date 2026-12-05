"""Run all six EfficientKAN-FedProx configurations."""
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for dataset in ("standard", "pantomkins"):
    for alpha in (0.1, 0.5, 1.0):
        print("\\n" + "=" * 68)
        print(f"EfficientKAN-FedProx | {dataset} | alpha={alpha}")
        command = [
            sys.executable, "-m", "src.training.run_training",
            "--dataset", dataset,
            "--alpha", str(alpha),
            "--model-config", "efficientkan_fedprox.yaml",
        ]
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)
print("\\nAll six FedProx runs completed.")
