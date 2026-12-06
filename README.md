# Federated ECG Arrhythmia Classification

This project compares federated learning methods for five-class ECG arrhythmia
classification using the MIT-BIH Arrhythmia Database. It includes standard
heartbeat preprocessing (annotation R-peaks) and a Pan-Tompkins R-peak detection
pipeline, with patient-level train/validation/test splits and patient-grouped
Dirichlet client partitioning.

The experiments cover FMLP with FedAvg, EfficientKAN with FedAvg/FedProx, and
FastKAN with FedAvg/FedProx. Current configurations use 8 clients, up to 50
communication rounds (with early stopping), `input_dim: 130` (`C_130`: 128
morphology samples + 2 RR features), and AAMI labels `N`, `S`, `V`, `F`, and `Q`.
Running all five model/algorithm pairs across both datasets (`standard`,
`pantomkins`) and three Dirichlet alpha values (`0.1`, `0.5`, `1.0`) produces 30
experiments.

## Project layout

```text
_archive/      Archived unused models, legacy scripts, and old backups
configs/       Preprocessing, partitioning, dataset, and model YAML settings
data/          Raw and generated MIT-BIH data (not tracked by Git)
docs/          Audit reports, cleanup plan, overwrite check, and changelog
notebooks/     Exploration, preprocessing, partition validation, and analysis
old_results/   Timestamped preserved outputs from earlier runs
runs/          Isolated per-batch run workspaces (configured in Phase 4)
scripts/       Batch training (`run_model.py`) and comparison (`compare_experiments.py`)
src/
  models/      FMLP, EfficientKAN, FastKAN, factory, and device utilities
  partitioning/ Patient split, Dirichlet client partition, and validation pipeline
  preprocessing/ ECG filtering, segmentation, RR features, and Pan-Tompkins
  training/    Federated server, FedAvg/FedProx, local trainer, profiler, plots
download_dataset.py
requirements.txt
run.sh         Convenience command-line entry point (Linux/macOS)
```

## Requirements

- Python 3.10 or newer (developed on Python 3.12)
- Git
- Dependencies listed in `requirements.txt` (verified against `.venv`, including
  PyTorch, WFDB, NumPy, SciPy, scikit-learn, PyYAML, Jupyter, matplotlib,
  seaborn, psutil, and nvidia-ml-py)

For GPU training, confirm that the installed PyTorch build supports your CUDA
driver; pass `--device cpu` if CUDA is unavailable.

## Step-by-step setup

### 1. Clone the project

```bash
git clone https://github.com/rajukarki467/thesisProject.git
cd thesisProject
```

### 2. Create the virtual environment and install dependencies

```bash
./run.sh setup
```

To do this manually (including on Windows PowerShell):

```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`./run.sh` automatically uses `.venv/bin/python` when present; override it with
`PYTHON=python3 ./run.sh <command>`.

### 3. Download raw MIT-BIH records

```bash
./run.sh download
# Equivalent: python download_dataset.py
```

Raw WFDB records (`.dat`, `.hea`, `.atr`) are saved to `data/mitbih/`.

### 4. Generate preprocessed datasets

1. **Feature variants (`A_32`, `B_34`, `C_130`) on the 44 non-paced records:**
   ```bash
   .venv/bin/python -m src.preprocessing.run_preprocessing
   ```
   Generates `data/processed_variants/{standard,pantomkins}/{A_32,B_34,C_130}.npz`
   and `data/pantomkinsprocessed/metadata/detection_{report.csv,summary.json}`.
2. **Analysis notebooks (optional visual exploration):**
   ```bash
   ./run.sh notebook
   ```
   Run `notebooks/01_dataset_exploration.ipynb`,
   `notebooks/02_preprocessing_analysis.ipynb`, and
   `notebooks/02_preprocessing_analysis1.ipynb`.

### 5. Generate patient splits and client partitions

```bash
./run.sh partition
# Or for a specific feature variant (e.g., A_32, B_34, C_130):
python -m src.partitioning.run_partitioning --variant C_130
```

Settings in `configs/partitioning.yaml` create a patient-level 29/7/8-record
train/validation/test split (44 non-paced records; paired records `201` and
`202` kept together), 8 clients, and alpha values `0.1`, `0.5`, and `1.0`.

### 6. Run training experiments

Single experiment:

```bash
./run.sh train \
  --dataset standard \
  --alpha 0.5 \
  --model-config efficientkan_fedavg.yaml \
  --device cpu
```

Batch execution (`scripts/run_model.py`):

```bash
./run.sh batch --dry-run
./run.sh batch --device cpu
```

Note: `configs/training/{standard,pantomkins}/*.yaml` currently configure
`input_dim: 130` (`C_130`). Ensure the active partition dimension matches the
configured `input_dim` before training.

### 7. Review results and notebooks

- Per-model analysis notebooks:
  - `notebooks/03_partition_validation_analysis.ipynb`
  - `notebooks/04_fmlp_training.ipynb`
  - `notebooks/05_efficientkan_fedavg.ipynb`
  - `notebooks/06_efficientkan_fedprox.ipynb`
  - `notebooks/07_fastkan_fedavg.ipynb`
  - `notebooks/08_fastkan_fedprox.ipynb`
  - `notebooks/09_efficientkan_fedprox_resultcomparision.ipynb`
  - `notebooks/10_final_evaluation_all_models.ipynb`
- Refresh cross-experiment comparison tables and plots:
  ```bash
  python scripts/compare_experiments.py
  ```
- Audit and organization documentation: see `docs/CLEANUP_PLAN.md`,
  `docs/OVERWRITE_CHECK.md`, and `docs/CHANGELOG.md`.
