"""Regenerate cross-experiment tables, confusion matrices, and comparison plots for a single RUN_ID."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.visualizer import generate_all_comparisons


def main():
    parser = argparse.ArgumentParser(
        description="Regenerate evaluation tables and plots for a chosen RUN_ID."
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Target RUN_ID (defaults to RUN_ID env var or runs/latest.txt).",
    )
    parser.add_argument(
        "--variant",
        default=None,
        choices=["A_32", "B_34", "C_130"],
        help="Optional feature variant filter.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional seed filter.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing final_evaluation outputs in the target RUN_ID.",
    )
    args = parser.parse_args()
    generate_all_comparisons(
        PROJECT_ROOT,
        run_id=args.run_id,
        variant=args.variant,
        seed=args.seed,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
