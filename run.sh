#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

if [[ -n "${PYTHON:-}" ]]; then
    PYTHON_BIN="$PYTHON"
elif [[ -x "$PROJECT_ROOT/.venv/bin/python" ]]; then
    PYTHON_BIN="$PROJECT_ROOT/.venv/bin/python"
else
    PYTHON_BIN="python3"
fi

usage() {
    cat <<'EOF'
Usage: ./run.sh <command> [arguments]

Commands:
  setup      Create .venv and install requirements
  download   Download raw MIT-BIH WFDB records
  notebook   Start Jupyter Notebook
  partition  Generate client and evaluation partitions
  train      Run one experiment (arguments are passed to run_training)
  batch      Run selected/all experiments (arguments are passed to run_model)
  help       Show this help
EOF
}

command="${1:-help}"
if [[ $# -gt 0 ]]; then
    shift
fi

case "$command" in
    setup)
        python3 -m venv "$PROJECT_ROOT/.venv"
        "$PROJECT_ROOT/.venv/bin/python" -m pip install --upgrade pip
        "$PROJECT_ROOT/.venv/bin/python" -m pip install -r "$PROJECT_ROOT/requirements.txt"
        ;;
    download)
        "$PYTHON_BIN" "$PROJECT_ROOT/download_dataset.py" "$@"
        ;;
    notebook)
        "$PYTHON_BIN" -m jupyter notebook "$@"
        ;;
    partition)
        "$PYTHON_BIN" -m src.partitioning.run_partitioning "$@"
        ;;
    train)
        "$PYTHON_BIN" -m src.training.run_training "$@"
        ;;
    batch)
        "$PYTHON_BIN" "$PROJECT_ROOT/scripts/run_model.py" "$@"
        ;;
    help|-h|--help)
        usage
        ;;
    *)
        printf 'Unknown command: %s\n\n' "$command" >&2
        usage >&2
        exit 2
        ;;
esac
