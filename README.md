Here is the fully combined, professional `README.md`. It seamlessly integrates the high-level project overview with the specific technical details for the **EfficientKAN-FedProx** integration. 

You can copy everything inside the block below and directly replace your existing `README.md` file.

```markdown
# Federated Learning for ECG Arrhythmia Classification using KANs and MLPs

This repository contains the complete codebase for a comprehensive thesis project on **Federated Learning (FL)** applied to **ECG Arrhythmia Classification**. The project benchmarks Kolmogorov-Arnold Networks (KANs) against standard Multi-Layer Perceptrons (MLPs) across varying degrees of non-IID data distributions, including specialized implementations for the FedProx algorithm.

## 📖 Overview

The framework simulates a federated environment with 8 clients. It evaluates model performance, communication costs, and robustness across distinct experimental runs (2 datasets × 3 alphas × 5 model-algorithm combinations).

### Datasets
1. **Standard**: The raw MIT-BIH Arrhythmia Database.
2. **Pan-Tompkins**: The MIT-BIH dataset processed using the Pan-Tompkins algorithm for R-peak detection.

### Models Evaluated
* **FMLP**: Standard Multi-Layer Perceptron.
* **EfficientKAN**: Efficient Kolmogorov-Arnold Network.
* **FastKAN**: Fast Kolmogorov-Arnold Network.

### Aggregation Algorithms
* **FedAvg**: Federated Averaging.
* **FedProx**: Federated Proximal (designed for statistical heterogeneity).
* *(Note: FMLP is only trained using FedAvg, resulting in 5 distinct model-algorithm pairs)*

### Data Heterogeneity (Dirichlet \(\alpha\))
* `alpha=0.1`: Highly non-IID (extreme heterogeneity).
* `alpha=0.5`: Moderately non-IID.
* `alpha=1.0`: IID (uniform data distribution).

---

## 📂 Project Structure

```text
thesisProject/
│
├── configs/                  # YAML configuration files for models, training, and partitioning
├── data/                     # Raw, processed, and partitioned datasets
│   ├── mitbih/               # Raw WFDB files
│   ├── pantomkinsprocessed/  # Processed .npz files
│   └── partitions/           # Dirichlet partitioned client data (alpha_0.1, 0.5, 1.0)
│
├── notebooks/                # Jupyter Notebooks for analysis and results
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_preprocessing_analysis.ipynb
│   ├── 03_partition_validation_analysis.ipynb
│   ├── 04_fmlp_training.ipynb
│   ├── 05_efficientkan_fedavg.ipynb
│   ├── 06_efficientkan_fedprox_comparison.ipynb  <-- FedProx Analysis
│   ├── 07_fastkan_fedavg.ipynb
│   ├── 08_fastkan_fedaprox.ipynb
│   ├── 09_efficientkan_fedprox_resultcomparision.ipynb
│   └── 10_final_evaluation_all_models.ipynb      <-- Master Evaluation Notebook
│
├── results/                  # Experiment outputs (30 runs)
│   ├── standard/             # Results for the Standard dataset
│   ├── pantomkins/           # Results for the Pan-Tompkins dataset
│   ├── comparisons/          # Algorithm comparisons
│   └── final_evaluation/     # Aggregated analysis
│       ├── plots/            # Confusion matrices, F1 vs Alpha, Loss curves
│       └── tables/           # all_30_runs_summary.csv, macro_f1_scores.csv
│
├── scripts/                  # Entry point scripts for training runs
│   ├── run_fmlp.py
│   ├── run_efficientkan_fedavg.py
│   ├── run_efficientkan_fedprox.py
│   ├── run_fastkan_fedavg.py
│   └── run_fastkan_fedprox.py
│
└── src/                      # Core source code
    ├── evaluation/           # Metrics, confusion matrices, classification reports
    ├── models/               # Model architectures (MLP, EfficientKAN, FastKAN)
    ├── monitoring/           # Communication, latency, and resource tracking
    ├── partitioning/         # Dirichlet partition generation
    ├── preprocessing/        # Signal filtering, segmentation, normalization
    └── training/             # FL server, local trainer, FedAvg/FedProx logic
```

---

## ⚙️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd thesisProject
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 🔧 EfficientKAN-FedProx Integration

This project includes a specialized integration for `EfficientKAN` using the `FedProx` algorithm. Existing models, dataset loaders, and the standard FedAvg logic remain untouched.

### Included Components
*   `src/training/local_trainer.py`: Supports the optional FedProx proximal term (setting `proximal_mu=0.0` retains default FedAvg behavior).
*   `src/training/fedprox.py`: The dedicated FedProx round loop, handling validation, checkpoints, CSV logs, and test evaluation.
*   `src/training/run_training.py`: Routes the `algorithm: fedprox` config to the new loop.
*   `scripts/run_efficientkan_fedprox.py`: Automated runner for 6 combinations (2 datasets × 3 alpha values).
*   `notebooks/06_efficientkan_fedprox_comparison.ipynb`: Generates plots and consolidated comparison tables.

> **⚠️ Backup First:** Before applying the FedProx integration, back up your existing files:
> ```bash
> cp src/training/local_trainer.py src/training/local_trainer.py.bak
> cp src/training/run_training.py src/training/run_training.py.bak
> ```


## 🚀 Execution Guide

### 1. Preprocessing & Partitioning
The partitioned client data is already available in `data/partitions/`. If you need to regenerate the data partitions:
```bash
python src/preprocessing/preprocess.py
python src/partitioning/run_partitioning.py
```

### 2. Model Training
Use the scripts in the `scripts/` folder to train specific models. 

**Example 1: Standard FMLP (FedAvg)**
```bash
python scripts/run_fmlp.py --dataset standard --alpha 0.5 --device cpu
```

**Example 2: EfficientKAN (FedProx) Smoke Test**
Before running the full batch, test a single configuration:
```bash
python -m src.training.run_training --dataset standard --alpha 0.1 --model-config efficientkan_fedprox.yaml
```

**Example 3: Run all EfficientKAN FedProx experiments**
```bash
python scripts/run_efficientkan_fedprox.py
```
*(Replace `--device cpu` with `--device cuda` if you have a GPU).*

### 3. Final Evaluation & Analysis
Once training runs are completed, open the **master evaluation notebook**:
```bash
jupyter notebook notebooks/10_final_evaluation_all_models.ipynb
```
**What the evaluation notebook does:**
* Loads the saved models and validation data.
* Extracts Validation Accuracy, Loss, Macro F1-Score, Inference Latency, Parameter Count, and Communication Bandwidth.
* Generates **30 Confusion Matrices** for the validation sets.
* Plots **Macro F1 vs. Alpha** to compare model robustness across non-IID settings.
* Plots **Loss Curves** comparing model convergence.

For specific FedAvg vs. FedProx comparison on EfficientKAN, open:
```bash
jupyter notebook notebooks/06_efficientkan_fedprox_comparison.ipynb
```

---

## 📊 Evaluation Metrics & Output Artifacts

For each experimental run, the following metrics are evaluated and stored:
* **Performance**: Accuracy, Macro F1-Score, Validation Loss.
* **Efficiency**: Trainable Parameters, Inference Latency (ms).
* **Communication**: Total Upload/Download Bandwidth (MB).
* **Robustness**: Performance degradation across Dirichlet alphas (0.1 → 1.0).

### Output Paths
* **FedProx Round Metrics**: `results/{dataset}/EFFICIENTKAN/FEDPROX/alpha_{alpha}/logs/round_metrics.csv`
* **Aggregated Tables**: `results/final_evaluation/tables/` (e.g., `all_30_runs_summary.csv`, `macro_f1_scores.csv`)
* **Final Figures**: `results/final_evaluation/plots/` (Confusion matrices, loss curves, F1 comparisons)
```