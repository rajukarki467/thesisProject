# Federated ECG Arrhythmia Classification

This project compares federated learning methods for five-class ECG arrhythmia
classification using the MIT-BIH Arrhythmia Database. It provides two heartbeat
preprocessing pipelines:

- **Standard:** R-peaks are taken from MIT-BIH annotations.
- **Pan-Tompkins:** R-peaks are detected from the filtered MLII signal.

The supported models are FMLP, EfficientKAN, and FastKAN. The federated
algorithms are FedAvg and FedProx. Experiments use patient-level data splitting
and Dirichlet-based client partitioning.

## Project structure

```text
thesisProject/
├── configs/
│   ├── preprocessing.yaml
│   ├── partitioning.yaml
│   └── training/
│       ├── standard.yaml
│       ├── pantomkins.yaml
│       ├── standard/              # FMLP and FedAvg/FedProx model configs
│       └── pantomkins/            # FMLP and FedAvg/FedProx model configs
├── data/
│   ├── mitbih/                    # Downloaded WFDB .hea/.dat/.atr records
│   ├── processed/                 # Legacy/single-view processed outputs
│   ├── processed_variants/        # A_32, B_34, and C_130 variants
│   ├── pantomkinsprocessed/       # Legacy Pan-Tompkins processed outputs
│   ├── partitions/                # Default patient splits and client partitions
│   ├── partitions_variants/       # Partitions for A_32, B_34, and C_130
│   └── processes/                 # Processing-related intermediate artifacts
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_preprocessing_analysis.ipynb
│   ├── 03_partition_validation_analysis.ipynb
│   ├── 04_fmlp_training.ipynb
│   ├── 05_efficientkan_fedavg.ipynb
│   ├── 06_efficientkan_fedprox.ipynb
│   ├── 07_fastkan_fedavg.ipynb
│   ├── 08_fastkan_fedprox.ipynb
│   ├── 09_efficientkan_fedprox_resultcomparision.ipynb
│   └── 10_final_evaluation_all_models.ipynb
├── results/
│   ├── C_130/                     # Direct-run model outputs
│   ├── final_evaluation/          # Cross-experiment tables and plots
│   ├── logs/
│   ├── preprocessing/
│   ├── partition_validation/
│   └── pantomkinspreprocessing/
├── runs/                          # Created for isolated RUN_ID workspaces
├── scripts/
│   ├── run_model.py               # Sequential batch experiment runner
│   └── compare_experiments.py     # Cross-experiment result refresh
├── src/
│   ├── models/                    # FMLP, EfficientKAN, FastKAN, and device utilities
│   ├── preprocessing/             # Filtering, segmentation, RR features, Pan-Tompkins
│   ├── partitioning/              # Patient splits and Dirichlet client partitioning
│   ├── training/                  # FedAvg, FedProx, server, local training, metrics
│   └── utils/                     # RUN_ID and run-context helpers
├── download_dataset.py
├── requirements.txt
└── README.md
```

Generated run workspaces use this structure:

```text
runs/<RUN_ID>/
├── data/
│   ├── processed_variants/
│   └── pantomkins_metadata/
├── partitions/<VARIANT>/
├── results/<VARIANT>/<DATASET>/<METHOD>/alpha_<ALPHA>/seed_<SEED>/
├── plots/final_evaluation/
└── logs/
```

`runs/latest.txt` records the latest run ID. Direct training commands without
`--run-id` write to `results/<VARIANT>/...`.

## System configuration

### Software

- Linux is the primary tested environment.
- Python 3.10 or newer; Python 3.12 was used for development.
- `pip` and Python virtual environments.
- Git for source control.
- Internet access is needed on the first dataset download.

### Hardware

- CPU is supported. Use `--device cpu` for reproducible CPU-only runs.
- NVIDIA GPU training is optional. Use `--device cuda` or `--device auto`.
- The environment must contain a compatible PyTorch CUDA build if CUDA is used.
- RAM and storage should account for raw WFDB files, NPZ variants, partitions,
  models, logs, plots, and optional run-isolated outputs.

### Python environment

```bash
cd thesisProject
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The dependencies include PyTorch, WFDB, NumPy, SciPy, scikit-learn, PyYAML,
Pandas, Matplotlib, Seaborn, Jupyter, psutil, and NVIDIA monitoring utilities.
Activate the environment before running scripts or notebooks.

## Dataset

The dataset is the MIT-BIH Arrhythmia Database distributed by PhysioNet/WFDB.
The project downloads 48 records and excludes four paced records:
`102`, `104`, `107`, and `217`. The remaining 44 records are used for
preprocessing, patient splitting, and training.

Download the raw files:

```bash
python download_dataset.py
```

This command uses `wfdb.dl_database("mitdb", "data/mitbih")` and creates
`.hea`, `.dat`, and `.atr` files under `data/mitbih/`.

## Preprocessing

Configuration is in `configs/preprocessing.yaml`.

### Standard and Pan-Tompkins paths

Both paths use:

- Sampling frequency: 360 Hz.
- Preferred ECG channel: MLII, with channel index 0 as fallback.
- Third-order Butterworth bandpass filter: 0.5–40 Hz.
- Zero-phase `filtfilt` filtering.
- A one-second beat window: 180 samples before R and 180 after R.
- Z-score normalization with epsilon `1e-8`.
- AAMI five-class mapping:
  - `N`: N, L, R, e, j
  - `S`: A, a, J, S
  - `V`: V, E
  - `F`: F
  - `Q`: `/`, f, Q

The standard pipeline uses annotated R-peaks. The Pan-Tompkins pipeline detects
R-peaks from the filtered signal and matches detected peaks with annotated
AAMI beats within `0.15` seconds (54 samples at 360 Hz).

### Feature variants

| Variant | Features | Construction |
|---|---:|---|
| `A_32` | 32 | Linear interpolation of each normalized heartbeat to 32 samples |
| `B_34` | 34 | 32 morphology samples plus two RR features |
| `C_130` | 130 | 128 morphology samples plus two RR features |

The RR feature window is `10` beats. The NPZ arrays contain `X`, string labels
`y`, and `record_ids`.

### Generate preprocessing outputs

Generate all variants in a new or existing isolated run:

```bash
python -m src.preprocessing.run_preprocessing --run-id ecg_experiment
```

Generate only one variant:

```bash
python -m src.preprocessing.run_preprocessing \
  --run-id ecg_experiment \
  --variant C_130
```

Useful options include `--raw-dir`, `--output-dir`, `--run-label`, and
`--overwrite`. The generated files include:

- `data/processed_variants/{standard,pantomkins}/{A_32,B_34,C_130}.npz`
- Pan-Tompkins `detection_report.csv`
- Pan-Tompkins `detection_summary.json`
- Preprocessing manifests and resolved configuration YAML in the run logs

## Dataset partition

Configuration is in `configs/partitioning.yaml`.

### Patient-level split

The 44 non-paced records are divided into:

- Training: 29 records
- Validation: 7 records
- Test: 8 records

Records `201` and `202` are treated as the same patient and are kept together.
The split is controlled by seed `42` and saved to `patient_splits.json`.

### Federated client partition

Each training set is divided among eight clients using patient-grouped
Dirichlet sampling. The tested concentration values are `0.1`, `0.5`, and
`1.0`, with 200 Dirichlet restart attempts. Smaller alpha values create higher
non-IID heterogeneity. The standard-dataset client mapping is used as the
reference mapping for Pan-Tompkins so experiments use the same patients.

### Generate partitions

Partition all preprocessing variants in an isolated run:

```bash
python -m src.partitioning.run_partitioning \
  --run-id ecg_experiment \
  --variant C_130 \
  --input-dir data/processed_variants
```

To use the preprocessing outputs already saved by a run:

```bash
python -m src.partitioning.run_partitioning \
  --run-id ecg_experiment \
  --variant C_130
```

Partition outputs include:

- `patient_splits.json`
- `<dataset>/validation.npz`
- `<dataset>/test.npz`
- `<dataset>/alpha_<alpha>/client_<id>.npz`
- `<dataset>/alpha_<alpha>/client_mapping.json`
- Record/client class distribution CSV files
- Heterogeneity CSV files

## Model training

Training configuration is split between the dataset configuration and model
configuration:

- `configs/training/standard.yaml`
- `configs/training/pantomkins.yaml`
- `configs/training/{dataset}/fmlp.yaml`
- `configs/training/{dataset}/efficientkan_{fedavg,fedprox}.yaml`
- `configs/training/{dataset}/fastkan_{fedavg,fedprox}.yaml`

Current common defaults are:

- Eight clients
- Full client participation
- 10 communication rounds
- Three local epochs
- Batch size 32
- Seed 42
- Adam optimizer
- Learning rate `0.0005`
- Square-root inverse class weights
- Cosine learning-rate scheduling
- Macro-F1-based early stopping with patience 15
- Input dimension 130 (`C_130`)
- Five output classes

The model-algorithm combinations are:

| Model key | Model | Algorithm |
|---|---|---|
| `fmlp` | FMLP | FedAvg |
| `efficientkan_fedavg` | EfficientKAN | FedAvg |
| `efficientkan_fedprox` | EfficientKAN | FedProx |
| `fastkan_fedavg` | FastKAN | FedAvg |
| `fastkan_fedprox` | FastKAN | FedProx |

### Run one experiment

```bash
python -m src.training.run_training \
  --dataset standard \
  --alpha 0.5 \
  --model-config efficientkan_fedavg.yaml \
  --variant C_130 \
  --device cpu \
  --run-id ecg_experiment
```

Use `pantomkins` for the Pan-Tompkins dataset. Common overrides are
`--seed`, `--num-rounds`, `--partitions-dir`, `--output-dir`, and `--overwrite`.

If no `--run-id` is provided, the output is written directly under:

```text
results/<VARIANT>/<DATASET>/<METHOD>/alpha_<ALPHA>/
```

### Run a batch

Dry-run the default 30 experiments:

```bash
python scripts/run_model.py --dry-run --run-id ecg_experiment
```

Run selected subsets:

```bash
python scripts/run_model.py \
  --run-id ecg_experiment \
  --models efficientkan_fedavg fastkan_fedavg \
  --datasets standard \
  --alphas 0.1 0.5 1.0 \
  --variant C_130 \
  --device cpu
```

The default batch covers five model/algorithm pairs, both datasets, and all
three alpha values (30 experiments). Use `--continue-on-error`,
`--skip-existing`, `--num-rounds`, `--seed`, and `--overwrite` for smoke tests,
reruns, and existing-run management.

## Results and evaluation

Each experiment writes:

```text
logs/
├── experiment_metadata.json
├── resolved_config.yaml
├── run_manifest.json
├── round_metrics.csv
├── client_metrics.csv
├── system_metrics.csv
└── confusion_matrix.csv
```

Additional directories contain checkpoints, communication measurements, plots,
and model-size or timing reports.

Refresh cross-experiment comparisons:

```bash
python scripts/compare_experiments.py \
  --run-id ecg_experiment \
  --variant C_130 \
  --overwrite
```

Without `--run-id`, the visualizer uses `RUN_ID`, `runs/latest.txt`, or direct
`results/` in that order.

## Notebooks

Start Jupyter:

```bash
.venv/bin/python -m jupyter lab
```

The notebooks cover dataset exploration, preprocessing analysis, partition
validation, individual model training, and final cross-model evaluation.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python download_dataset.py

python -m src.preprocessing.run_preprocessing \
  --run-id ecg_experiment \
  --variant C_130

python -m src.partitioning.run_partitioning \
  --run-id ecg_experiment \
  --variant C_130

python scripts/run_model.py \
  --run-id ecg_experiment \
  --variant C_130 \
  --device cpu \
  --skip-existing
```
