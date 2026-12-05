# Federated ECG Arrhythmia Classification

This project compares federated learning methods for five-class ECG arrhythmia
classification using the MIT-BIH Arrhythmia Database. It includes standard
heartbeat preprocessing and a Pan-Tompkins R-peak detection pipeline, with
patient-level train/validation/test splits and Dirichlet-partitioned clients.

The experiments cover FMLP with FedAvg, EfficientKAN with FedAvg/FedProx, and
FastKAN with FedAvg/FedProx. The current configurations use 8 clients, 10
communication rounds, and AAMI labels `N`, `S`, `V`, `F`, and `Q`. Running all
five model/algorithm pairs on both datasets and all three alpha values creates
30 experiments.

## Project layout

```text
configs/       Preprocessing, partitioning, dataset, and model YAML settings
data/          Raw and generated MIT-BIH data (not tracked by Git)
notebooks/     Exploration, preprocessing, partition analysis, training, evaluation
results/       Experiment logs, tables, plots, and comparisons
scripts/       Batch training and comparison utilities
src/
  models/      FMLP, EfficientKAN, and FastKAN implementations
  partitioning/Patient split and Dirichlet client partition pipeline
  preprocessing/ECG filtering, segmentation, and R-peak detection
  training/   Federated training, aggregation, evaluation, and visualization
download_dataset.py
requirements.txt
run.sh         Convenience command-line entry point (Linux/macOS)
```

## Requirements

- Python 3.10 or newer
- Git
- Dependencies listed in `requirements.txt` (including PyTorch, WFDB, NumPy,
  SciPy, scikit-learn, PyYAML, Jupyter, and plotting packages)

The requirements file pins PyTorch and related packages. For GPU training,
confirm that the installed PyTorch build supports your CUDA driver; use CPU
training if CUDA is unavailable.

## Step-by-step setup

### 1. Clone the project

```bash
git clone https://github.com/rajukarki467/thesisProject.git
cd thesisProject
```

### 2. Create the virtual environment and install dependencies

On Linux or macOS, the included launcher creates `.venv` and installs the
requirements:

```bash
./run.sh setup
```

To do this manually (including on Windows PowerShell):

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The launcher automatically uses `.venv/bin/python` when it exists. You can
choose another interpreter by setting `PYTHON`, for example:

```bash
PYTHON=python3 ./run.sh partition
```

### 3. Get the raw MIT-BIH records

Raw records and generated datasets are ignored by Git. If they are not already
available locally, download the raw records from PhysioNet:

```bash
./run.sh download
# Equivalent: python download_dataset.py
```

The files are saved in `data/mitbih/`.

### 4. Generate the preprocessed datasets

The training pipeline needs both preprocessed NPZ files. From the project root,
start Jupyter:

```bash
./run.sh notebook
```

In the Jupyter interface, run all cells in both notebooks:

1. `notebooks/02_preprocessing_analysis.ipynb` generates
   `data/processed/mitbih_preprocessed.npz`.
2. `notebooks/02_preprocessing_analysis1.ipynb` generates
   `data/pantomkinsprocessed/mitbih_preprocessed.npz`.

Both files contain 32-feature heartbeat arrays, AAMI labels, and record IDs.
This preprocessing step is needed when those files are absent; it can take
time because it processes the MIT-BIH records.

### 5. Generate train, validation, test, and client partitions

After both NPZ files exist, run:

```bash
./run.sh partition
# Equivalent: python -m src.partitioning.run_partitioning
```

The settings in `configs/partitioning.yaml` produce a patient-level
33/7/8-record train/validation/test split, 8 clients, and alpha values `0.1`,
`0.5`, and `1.0`. Output is written below `data/partitions/`.

### 6. Run one training experiment

For example, train EfficientKAN with FedAvg on the standard dataset at alpha
`0.5`:

```bash
./run.sh train \
  --dataset standard \
  --alpha 0.5 \
  --model-config efficientkan_fedavg.yaml \
  --device cpu
```

To use CUDA, pass `--device cuda` and ensure your PyTorch installation can see
the GPU. Supported datasets are `standard` and `pantomkins`; supported alphas
are `0.1`, `0.5`, and `1.0`. Select a model YAML from
`configs/training/<dataset>/`. For example:

```bash
./run.sh train \
  --dataset pantomkins \
  --alpha 0.1 \
  --model-config efficientkan_fedprox.yaml \
  --device cuda
```

FedAvg configurations use `proximal_mu: 0.0`; FedProx configurations require a
positive `proximal_mu`.

### 7. Run a batch of experiments

Plan all 30 runs without starting training:

```bash
./run.sh batch --dry-run
```

Run all experiments (this may take a long time):

```bash
./run.sh batch --device cpu
```

The batch runner also accepts `--models`, `--datasets`, `--alphas`,
`--skip-existing`, and `--continue-on-error`. For example:

```bash
./run.sh batch \
  --models fmlp efficientkan_fedavg \
  --datasets standard \
  --alphas 0.5 \
  --device cpu
```

### 8. Review results

Training logs, checkpoints, and per-experiment metrics are written below
`results/<dataset>/<MODEL>/<ALGORITHM>/alpha_<alpha>/`. The batch runner
refreshes the global comparison outputs when it finishes. You can also refresh
comparisons directly:

```bash
python scripts/compare_experiments.py
```

## Launcher commands

```text
./run.sh setup      Create .venv and install requirements
./run.sh download   Download raw MIT-BIH WFDB records
./run.sh notebook   Start Jupyter Notebook
./run.sh partition  Generate client and evaluation partitions
./run.sh train      Run one experiment (forwards training arguments)
./run.sh batch      Run selected/all experiments (forwards batch arguments)
./run.sh help       Show launcher usage
```

The shell launcher is for Linux/macOS. On Windows, activate `.venv` and use the
equivalent Python commands shown above.

## Configuration and notebooks

- `configs/preprocessing.yaml`: preprocessing options
- `configs/partitioning.yaml`: data paths, patient split, client count, alpha
  values, and partition outputs
- `configs/training/standard.yaml` and `configs/training/pantomkins.yaml`:
  dataset-level training defaults
- `configs/training/standard/*.yaml` and
  `configs/training/pantomkins/*.yaml`: model and algorithm settings

Additional analysis and evaluation notebooks are in `notebooks/`, including
`03_partition_validation_analysis.ipynb` and `10_final_evaluation_all_models.ipynb`.

## Troubleshooting

- **Missing raw records:** run `./run.sh download`.
- **Missing preprocessed NPZ files:** run all cells in the two preprocessing
  notebooks in step 4.
- **Missing partition files:** generate both preprocessed datasets, then run
  `./run.sh partition`.
- **CUDA requested but unavailable:** use `--device cpu` or install a compatible
  PyTorch/CUDA build.
- **Unknown model configuration:** choose a YAML file in the directory for the
  selected dataset.
- **FedProx configuration error:** ensure the selected FedProx YAML sets
  `proximal_mu` above zero.
