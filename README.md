# Federated ECG Arrhythmia Classification

This project evaluates federated learning models for five-class ECG arrhythmia
classification using the MIT-BIH Arrhythmia Database. It compares an MLP,
EfficientKAN, and FastKAN under FedAvg and FedProx, with data heterogeneity
controlled by Dirichlet partitioning.

## Experiments

| Dataset | Preprocessing | Partition alphas |
|---|---|---|
| Standard | 360 Hz filtering, heartbeat windows, z-score normalization, 32 features | 0.1, 0.5, 1.0 |
| Pan-Tompkins | Standard preprocessing plus Pan-Tompkins R-peak detection | 0.1, 0.5, 1.0 |

### Models and algorithms

- FMLP with FedAvg
- EfficientKAN with FedAvg and FedProx
- FastKAN with FedAvg and FedProx
- 8 federated clients
- 15 communication rounds
- AAMI five-class labels: `N`, `S`, `V`, `F`, and `Q`

This configuration produces 30 dataset/model/algorithm/alpha experiment runs.

## Repository structure

```text
configs/
  preprocessing.yaml
  partitioning.yaml
  training/                 Dataset and model YAML configurations
data/
  mitbih/                   Raw MIT-BIH WFDB records
  processed/                Standard preprocessed dataset
  pantomkinsprocessed/      Pan-Tompkins preprocessed dataset
  partitions/               Train, validation, test, and client partitions
notebooks/                  Data, partition, training, and evaluation notebooks
results/                    Experiment metrics, plots, and comparisons
scripts/                    Batch experiment runners
src/
  evaluation/               Metrics and reporting
  models/                   MLP, EfficientKAN, and FastKAN implementations
  monitoring/               Communication and resource monitoring
  partitioning/             Patient splits and Dirichlet partitioning
  preprocessing/            ECG filtering, segmentation, and R-peak detection
  training/                 FedAvg, FedProx, aggregation, and training runner
download_dataset.py         Download MIT-BIH through WFDB
requirements.txt
```

## Requirements

- Python 3.10 or later
- PyTorch
- NumPy, pandas, SciPy, and scikit-learn
- WFDB
- PyYAML
- Jupyter and plotting packages

The repository also provides a CUDA-enabled dependency set in
`requirements.txt`. Install the appropriate PyTorch/CUDA build for your system.

## Installation

```bash
git clone <repository-url>
cd thesisProject

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

## Dataset setup

If the raw dataset is not already present, download it from PhysioNet:

```bash
python download_dataset.py
```

This writes the MIT-BIH `mitdb` WFDB files to `data/mitbih/`. The repository
already includes paths for the processed datasets and partitioned data:

- `data/processed/mitbih_preprocessed.npz`
- `data/pantomkinsprocessed/mitbih_preprocessed.npz`
- `data/partitions/standard/`
- `data/partitions/pantomkins/`

Preprocessing analyses and record-level processing are available in
`notebooks/01_dataset_exploration.ipynb` and
`notebooks/02_preprocessing_analysis.ipynb`.

## Generate partitions

The partition pipeline uses the 48-record MIT-BIH dataset, a patient-level
33/7/8 train/validation/test split, and Dirichlet alphas of 0.1, 0.5, and 1.0.

```bash
python -m src.partitioning.run_partitioning
```

Configuration is read from `configs/partitioning.yaml`. Generated mappings,
client subsets, validation/test data, and analysis CSV files are written below
`data/partitions/`.

## Run training

Run a single experiment by selecting the dataset, alpha, and model
configuration:

```bash
python -m src.training.run_training \
  --dataset standard \
  --alpha 0.5 \
  --model-config efficientkan_fedavg.yaml \
  --device cpu
```

Supported values:

- `--dataset`: `standard` or `pantomkins`
- `--alpha`: `0.1`, `0.5`, or `1.0`
- `--device`: `cpu` or `cuda`
- `--model-config`: a YAML file under `configs/training/<dataset>/`

Example GPU and Pan-Tompkins run:

```bash
python -m src.training.run_training \
  --dataset pantomkins \
  --alpha 0.1 \
  --model-config efficientkan_fedprox.yaml \
  --device cuda
```

The runner validates the FedAvg/FedProx configuration before training. FedAvg
uses `proximal_mu: 0.0`; FedProx uses a positive proximal value.

## Batch runners

The following scripts run all six dataset/alpha combinations for each
model-algorithm pair:

```bash
python scripts/run_fmlp.py
python scripts/run_efficientkan_fedavg.py
python scripts/run_efficientkan_fedprox.py
python scripts/run_fastkan_fedavg.py
python scripts/run_fastkan_fedprox.py
```

Run experiment comparison or aggregation utilities with:

```bash
python scripts/compare_experiments.py
```

## Notebooks

Start Jupyter from the project root:

```bash
jupyter notebook
```

The main workflow notebooks are:

1. `01_dataset_exploration.ipynb`
2. `02_preprocessing_analysis.ipynb`
3. `03_partition_validation_analysis.ipynb`
4. `04_fmlp_training.ipynb`
5. `05_efficientkan_fedavg.ipynb`
6. `06_efficientkan_fedprox.ipynb`
7. `07_fastkan_fedavg.ipynb`
8. `08_fastkan_fedaprox.ipynb`
9. `09_efficientkan_fedprox_resultcomparision.ipynb`
10. `10_final_evaluation_all_models.ipynb`

## Outputs

Training results are written under:

```text
results/
  <dataset>/<MODEL>/<ALGORITHM>/alpha_<alpha>/
```

Typical contents include round metrics, client metrics, system metrics,
checkpoints, final model state, and evaluation reports. Processed experiment
artifacts and figures are also stored in `results/preprocessing/`,
`results/partition_validation/`, `results/comparisons/`, and
`results/final_evaluation/`.

## Configuration

Common dataset settings are in:

- `configs/training/standard.yaml`
- `configs/training/pantomkins.yaml`

Model and algorithm overrides are in:

- `configs/training/standard/*.yaml`
- `configs/training/pantomkins/*.yaml`

Shared preprocessing and partitioning behavior is controlled by
`configs/preprocessing.yaml` and `configs/partitioning.yaml`.

## Troubleshooting

- **CUDA requested but unavailable:** use `--device cpu` or install a compatible
  PyTorch/CUDA environment.
- **Missing partition file:** run
  `python -m src.partitioning.run_partitioning`.
- **Missing raw WFDB records:** run `python download_dataset.py`.
- **Unknown model configuration:** ensure the YAML is located in the matching
  `configs/training/standard/` or `configs/training/pantomkins/` directory.
- **FedProx configuration error:** set `proximal_mu` to a value greater than
  zero in the selected YAML file.
