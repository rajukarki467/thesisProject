# Project Inventory and Cleanup Plan (Phase 1 Audit)

**Repository:** `/home/raju/thesisProject`  
**Audit Date:** 2026-12-06  
**Git HEAD:** `67d9a82` (clean working tree; note 511 files under `backups/`, `data/`, and `results/` are currently tracked by Git, including 30 `best_model.pt` checkpoints).  
**Disk Usage:** Project total excluding `.venv` (~6.0 GB) and `.git` (~30 MB): ~1.1 GB (`data/` 853 MB, `backups/` 218 MB, `results/` 20 MB, `notebooks/` 4.4 MB, `src/` 740 KB, `configs/` 72 KB, `scripts/` 72 KB). Free disk space on `/home/raju/thesisProject`: 861 GB.

> **Safety Notice:** Phase 1 is read-only. No files were moved, deleted, or modified outside `docs/`. All classifications and proposed actions below await user approval before Phase 2/3 execution.

---

## 1. Classification Legend

| Class | Meaning |
|---|---|
| **REQUIRED** | Core source code, configurations, active notebooks, raw dataset, or documentation needed to reproduce the project. |
| **GENERATED** | Active pipeline outputs (preprocessed `.npz`, partitions, experiment logs, plots) that can be archived/regenerated or preserved per Phase 2. |
| **DUPLICATE** | Byte-for-byte identical (verified by SHA-256) or superseded redundant copy of another file/directory. |
| **OBSOLETE** | Unused, empty, superseded, or stale artifacts from earlier runs/experiments. |
| **UNCERTAIN** | Needs user confirmation before archiving/renaming (e.g., whether legacy 15-round `results/` or `scripts/run_*.py` wrappers should be kept or archived). |

---

## 2. Targeted Deep-Dive Findings (Special Checks)

### 2.1 `backups/` vs `data/` and `results/`
- `backups/data_pre_phase2/mitbih/` vs `data/mitbih/`: **144/144 files identical (SHA-256)**. Both hold all 48 raw MIT-BIH records (`.dat`, `.hea`, `.atr`).
- `backups/data_pre_phase2/processes/` vs `data/processes/`: **6/6 files identical (SHA-256)**.
- `backups/data_pre_phase2/processed/` vs `data/processed/`: 4 metadata CSVs are identical (48-record counts from `02_preprocessing_analysis.ipynb`), while `mitbih_preprocessed.npz` **differs**: `backups/` holds the older 48-record, 32-feature `float64` array (`(109438, 32)`), whereas `data/processed/mitbih_preprocessed.npz` was overwritten on 2026-12-05 19:32 with the 44-record, 130-feature `float32` array (`(100682, 130)`, SHA-256 `f0875c7574ab...`, identical to `data/processed_variants/standard/C_130.npz`).
- `backups/data_pre_phase2/pantomkinsprocessed/` vs `data/pantomkinsprocessed/`: 4 metadata CSVs are identical (48-record counts), `data/pantomkinsprocessed/` adds `detection_report.csv` and `detection_summary.json` (44 non-paced records, written 2026-12-05 19:34 by `src/preprocessing/run_preprocessing.py`), and `mitbih_preprocessed.npz` **differs**: `backups/` holds `(108036, 32) float64` (48 records), whereas `data/pantomkinsprocessed/mitbih_preprocessed.npz` holds `(100224, 130) float32` (44 records, SHA-256 `83908bbf3de2...`, identical to `data/processed_variants/pantomkins/C_130.npz`).
- `backups/data_pre_phase2/partitions/` vs `data/partitions/`: **67 files differ** (`backups/` holds the older 32-feature partitions; `data/partitions/` holds 130-feature partitions matching `C_130`).
- `backups/results_pre_phase2/` vs `results/`: **374/374 files identical (SHA-256)**. `backups/results_pre_phase2/` is an exact duplicate of `results/` (both contain the older 15-round, 32-feature training runs).

### 2.2 `src/models/standard/` and `src/models/pantomkins/` vs `src/models/common/`
- `src/models/common/` contains all active model implementations (`mlp.py`, `efficientkan.py`, `fastkan.py`, `model_factory.py`, `device.py`), all with compiled `__pycache__/*.pyc` files.
- `src/models/standard/ffastkan.py` and `src/models/pantomkins/ffastkan.py` are **0 bytes** (empty).
- `src/models/standard/fmlp.py` (427 B) and `src/models/pantomkins/fmlp.py` (436 B) only define thin subclasses `StandardFMLP(MLP)` and `PanTompkinsFMLP(MLP)` with `input_dim=32`.
- Repo-wide grep across `src/`, `scripts/`, `notebooks/`, `configs/`, `README.md`, and `run.sh` shows **zero imports or references** to `StandardFMLP`, `PanTompkinsFMLP`, `ffastkan`, `src.models.standard`, or `src.models.pantomkins`.
- Neither `src/models/standard/` nor `src/models/pantomkins/` has a `__pycache__/` directory, proving Python has never imported them.

### 2.3 `src/preprocessing/preprocess.py` vs `src/preprocessing/preprocess1.py`
- **Not duplicates.**
  - `preprocess.py` (77 lines, 2,475 B): Standard annotation pipeline—reads reference R-peaks directly from `.atr` annotations (`wfdb.rdann`), computes RR features on AAMI peaks, segments 360-sample windows, normalizes, resamples. Imported by `src/preprocessing/run_preprocessing.py` and `notebooks/02_preprocessing_analysis.ipynb`.
  - `preprocess1.py` (446 lines, 14,124 B): Pan-Tompkins pipeline—runs `pan_tompkins_detector()`, computes RR features strictly from detected peaks, matches detections to reference AAMI annotations within `tolerance_seconds=0.15` (`match_rpeaks_to_annotations`, `compare_annotations_on_signal`), and records FN/FP detection statistics. Imported by `src/preprocessing/run_preprocessing.py` and `notebooks/02_preprocessing_analysis1.ipynb`.
- Both have compiled `.pyc` files in `src/preprocessing/__pycache__/`.

### 2.4 `notebooks/02_preprocessing_analysis.ipynb` vs `notebooks/02_preprocessing_analysis1.ipynb`
- **Not duplicates.** Diff of code cells shows 845 diff lines:
  - `02_preprocessing_analysis.ipynb` runs the **standard** annotation pipeline (`preprocess.py`), writes `data/processed/mitbih_preprocessed.npz` and `results/preprocessing/{figures,tables}/`.
  - `02_preprocessing_analysis1.ipynb` runs the **Pan-Tompkins** pipeline (`preprocess1.py` + `pan_tompkins.py`), writes `data/pantomkinsprocessed/mitbih_preprocessed.npz` and `results/pantomkinspreprocessing/{figures,tables}/`, and adds cells 64–66 comparing standard `.atr` vs Pan-Tompkins detections across all records (`annotation_comparison_by_class.csv`, `standard_vs_pantomkins_signal_annotations.png`, `annotation_class_retention_comparison.png`).
- Note: Both notebooks process **all 48 records** (not excluding paced `102, 104, 107, 217`) and output **32 features**, whereas `src/preprocessing/run_preprocessing.py` excludes the 4 paced records (44 records) and generates `A_32`, `B_34`, and `C_130`.

### 2.5 `data/processes/` vs `data/processed/`
- **Not duplicates.**
  - `data/processes/metadata/` (6 CSVs, 36 KB) is created by `notebooks/ 01_dataset_exploration.ipynb` (Cell 3) and holds raw 48-record exploration tables (`annotation_symbol_counts.csv`, `signal_quality.csv`, `signal_statistics.csv`, `aami_class_distribution.csv`, `record_class_distribution.csv`, `record_metadata.csv`).
  - `data/processed/` (46.26 MB) is created by `02_preprocessing_analysis.ipynb` (and its `.npz` was later overwritten by `C_130`). Its `metadata/` CSVs (`record_metadata.csv` has 48 records) are now out of sync with its `mitbih_preprocessed.npz` (44 records, 130 features).

### 2.6 `scripts/run_*.py` vs `scripts/run_model.py`, `run.sh`, and `src/training/run_training.py`
- `run.sh` is the primary CLI launcher (`./run.sh setup|download|notebook|partition|train|batch`), calling `src.training.run_training` (`train`) and `scripts/run_model.py` (`batch`).
- `scripts/run_model.py` (190 lines) is the unified sequential batch runner supporting `--models`, `--datasets`, `--alphas`, `--device`, `--skip-existing`, `--continue-on-error`, `--dry-run`, and updating `results/final_evaluation/`.
- `scripts/run_fmlp.py`, `run_efficientkan_fedavg.py`, `run_efficientkan_fedprox.py`, `run_fastkan_fedavg.py`, `run_fastkan_fedprox.py` are legacy single-model 6-run loop wrappers (`--dataset` x `--alpha`) with no `--device`, `--skip-existing`, `--seed`, or global comparison step. Nothing in `run.sh`, `README.md`, `src/`, or `notebooks/` calls them, though `scripts/__pycache__/` shows they were run previously.

### 2.7 `data/partitions/` vs `data/partitions_variants/` (`A_32`, `B_34`, `C_130`)
- `data/partitions/` (73 files, 211.20 MB) vs `data/partitions_variants/C_130/` (72 files, 212 MB): **All 72 partition/CSV/JSON files are byte-for-byte identical (SHA-256)**; `data/partitions/` additionally contains `patient_splits.json`.
- `data/partitions_variants/A_32/` (53 MB) and `B_34/` (56 MB) contain 32-feature and 34-feature (32 + 2 RR) partitions on the exact same 44 non-paced records and patient splits.

### 2.8 Old Checkpoints and Mismatched `results/`
- All 30 experiment directories under `results/standard/` and `results/pantomkins/` contain **OLD 15-round runs trained on 32-feature data** (verified by loading tensor shapes from `best_model.pt`: `(64, 32)` for EfficientKAN/FMLP, `(32, 5)` for FastKAN `log_inv_width`), whereas current `configs/training/{standard,pantomkins}/*.yaml` specify `input_dim: 130`, `num_rounds: 50`, `hidden_dims: [16, 8]` (KAN) / `[32, 16]` (FMLP), and `data/partitions/` currently holds 130-feature data (`C_130`).
- `results/standard/FMLP/FEDAVG/alpha_0.1/checkpoints/` contains **9 mixed checkpoints from 3 incompatible model runs**:
  - `best_model.pt`, `round_006.pt`: `[64, 32]` MLP without Dropout (`network.{0,2,4}.weight`)
  - `round_015.pt`: `[64]` MLP (`network.{0,2}.weight`)
  - `global_model.pt`, `round_009.pt`, `round_010.pt`, `round_019.pt`, `round_020.pt`, `round_029.pt`: `[32, 16]` MLP with Dropout (`network.{0,3,6}.weight`)
- `results/preprocessing/` and `results/standardpreprocessing/` have **12/12 identical files (SHA-256)**; nothing in `notebooks/` or `src/` references `results/standardpreprocessing/`.
- Note path mismatch in current code: `src/training/run_training.py:402` writes to `results/<dataset>/<MODEL>/<ALGO>/alpha_<alpha>/seed_<seed>/`, while `scripts/run_model.py`, `src/training/visualizer.py`, `src/training/notebook_utils.py`, and `notebooks/10_final_evaluation_all_models.ipynb` expect `results/<dataset>/<MODEL>/<ALGO>/alpha_<alpha>/` (without `seed_<seed>`).

---

## 3. Complete File & Folder Inventory and Cleanup Plan

| Path | Purpose | Created By | Used By | Size | Last Modified | Class | Evidence | Proposed Action | Space Saved | Risk |
|---|---|---|---|---:|---|---|---|---|---:|---|
| `README.md` | Project overview & CLI guide | Manual | User / Docs | 7.0 KB | 2026-12-05 15:48 | **REQUIRED** | Core documentation | Keep & update in Phase 3 | 0 | Low |
| `.gitignore` | Git ignore rules | Manual | Git | 3.9 KB | 2026-12-05 15:40 | **REQUIRED** | Tracks ignores (`!results/`, `!data/*` quirks present) | Keep & clean up in Phase 3 | 0 | Low |
| `requirements.txt` | Pinned Python packages | `pip freeze` | `run.sh setup` | 2.8 KB | 2026-12-05 11:44 | **REQUIRED** | Referenced by `run.sh:39` | Keep & verify in Phase 3 | 0 | Low |
| `run.sh` | Main CLI entry point | Manual | User | 1.6 KB | 2026-12-05 15:46 | **REQUIRED** | Entry point for `setup`, `download`, `notebook`, `partition`, `train`, `batch` | Keep (extend in Phase 4 for `RUN_ID`) | 0 | Low |
| `download_dataset.py` | Downloads MIT-BIH from PhysioNet | Manual | `run.sh download` | 0.6 KB | 2026-11-19 07:18 | **REQUIRED** | Called by `run.sh:42` | Keep | 0 | Low |
| `.venv/` | Python 3.12 virtualenv | `run.sh setup` | Local execution | 6.0 GB | 2026-11-19 05:30 | **REQUIRED** | Active interpreter for project | Keep untouched; exclude from backups/Git | 0 | None |
| `configs/preprocessing.yaml` | Preprocessing parameters | Manual | `run_preprocessing.py`, `02_*.ipynb` | 1.9 KB | 2026-12-05 19:29 | **REQUIRED** | Loaded by preprocessing scripts & notebooks | Keep | 0 | Low |
| `configs/partitioning.yaml` | Patient split & Dirichlet config | Manual | `src/partitioning/run_partitioning.py` | 1.2 KB | 2026-12-05 19:32 | **REQUIRED** | Loaded by `run_partitioning.py:29` | Keep | 0 | Low |
| `configs/training/standard.yaml` | Standard dataset training defaults (`input_dim: 130`) | Manual | `src/training/run_training.py` | 2.2 KB | 2026-12-05 19:46 | **REQUIRED** | Loaded by `run_training.py:218` | Keep | 0 | Low |
| `configs/training/pantomkins.yaml` | Pan-Tompkins training defaults (`input_dim: 130`) | Manual | `src/training/run_training.py` | 2.1 KB | 2026-12-05 19:46 | **REQUIRED** | Loaded by `run_training.py:218` | Keep | 0 | Low |
| `configs/training/standard/*.yaml` (5 files) | Model/algorithm overrides (`fmlp`, `efficientkan_{fedavg,fedprox}`, `fastkan_{fedavg,fedprox}`) | Manual | `run_training.py`, `visualizer.py`, `10_*.ipynb` | 2.6 KB | 2026-12-05 19:46 | **REQUIRED** | Loaded via `--model-config` | Keep | 0 | Low |
| `configs/training/pantomkins/*.yaml` (5 files) | Model/algorithm overrides for Pan-Tompkins | Manual | `run_training.py`, `visualizer.py`, `10_*.ipynb` | 2.6 KB | 2026-12-05 19:46 | **REQUIRED** | Loaded via `--model-config` (diff shows near-identical to `standard/`) | Keep (dataset-specific overrides) | 0 | Low |
| `src/__init__.py` | Package marker | Manual | Python imports | 0 B | 2026-12-03 19:44 | **REQUIRED** | Enables `src.*` imports | Keep | 0 | Low |
| `src/models/common/` (6 `.py` files) | `MLP`, `EfficientKAN`, `FastKAN`, `model_factory`, `device` | Manual | `run_training.py`, `server.py`, `local_trainer.py`, `visualizer.py`, `10_*.ipynb` | ~14 KB | 2026-12-05 19:45 | **REQUIRED** | Active `__pycache__`, imported everywhere | Keep | 0 | Low |
| `src/models/standard/` (`__init__.py`, `ffastkan.py`, `fmlp.py`) | Empty `ffastkan.py` (0 B) + unused `StandardFMLP` wrapper (427 B) | Manual | Nothing | 427 B | 2026-12-05 17:51 | **OBSOLETE** | Zero grep hits outside file; no `__pycache__`; `model_factory.py` uses `common/mlp.py` | Move to `_archive/src_models_unused/standard/` | <1 KB | Very Low |
| `src/models/pantomkins/` (`__init__.py`, `ffastkan.py`, `fmlp.py`) | Empty `ffastkan.py` (0 B) + unused `PanTompkinsFMLP` wrapper (436 B) | Manual | Nothing | 436 B | 2026-12-05 17:51 | **OBSOLETE** | Zero grep hits outside file; no `__pycache__`; `model_factory.py` uses `common/mlp.py` | Move to `_archive/src_models_unused/pantomkins/` | <1 KB | Very Low |
| `src/preprocessing/preprocess.py` | Standard annotation record preprocessor | Manual | `run_preprocessing.py`, `02_preprocessing_analysis.ipynb` | 2.4 KB | 2026-12-05 19:29 | **REQUIRED** | Active `__pycache__`, imported by standard pipeline | Keep (optionally clarify naming in docs, keep symbol compatibility) | 0 | Low |
| `src/preprocessing/preprocess1.py` | Pan-Tompkins record preprocessor + beat matcher | Manual | `run_preprocessing.py`, `02_preprocessing_analysis1.ipynb` | 13.8 KB | 2026-12-05 19:29 | **REQUIRED** | Active `__pycache__`, imported by Pan-Tompkins pipeline | Keep (optionally alias `preprocess_pantomkins.py` or keep name to avoid breaking imports) | 0 | Low |
| `src/preprocessing/run_preprocessing.py` | CLI generator for `A_32`, `B_34`, `C_130` variants & detection report | Manual | User / CLI | 7.9 KB | 2026-12-05 19:32 | **REQUIRED** | Active `__pycache__`, builds `data/processed_variants/` | Keep | 0 | Low |
| `src/preprocessing/{channel_selection,filter_ecg,labels,load_data,normalization,pan_tompkins,resampling,rr_features,segmentation,validate_data,__init__}.py` | Core ECG preprocessing modules | Manual | `preprocess.py`, `preprocess1.py`, `run_preprocessing.py`, `02_*.ipynb` | ~14 KB | 2026-12-03 – 12-05 | **REQUIRED** | All have `.pyc` in `__pycache__` and active callers | Keep | 0 | Low |
| `src/partitioning/` (7 `.py` files) | Patient split, Dirichlet allocation, analysis CSVs, NPZ loader, validation | Manual | `run.sh partition`, `03_*.ipynb` | ~29 KB | 2026-12-03 – 12-05 | **REQUIRED** | All have `.pyc` in `__pycache__`, called by `run.sh partition` | Keep | 0 | Low |
| `src/training/` (11 `.py` files) | FL server, FedAvg/FedProx, local trainer, profiler, loader, visualizer, notebook utils | Manual | `run.sh train`, `run_model.py`, `compare_experiments.py`, `04-09_*.ipynb` | ~140 KB | 2026-12-04 – 12-05 | **REQUIRED** | All have `.pyc` in `__pycache__` and active callers | Keep (fix `seed_` path mismatch & add `RUN_ID` safety in Phase 4) | 0 | Low |
| `scripts/run_model.py` | Unified sequential batch runner (30 runs + comparisons) | Manual | `run.sh batch` | 5.7 KB | 2026-12-05 16:27 | **REQUIRED** | Called by `run.sh:54` | Keep | 0 | Low |
| `scripts/compare_experiments.py` | Regenerates `results/final_evaluation/` | Manual | `README.md:187`, User | 0.4 KB | 2026-12-05 14:49 | **REQUIRED** | Calls `generate_all_comparisons()` | Keep | 0 | Low |
| `scripts/run_fmlp.py`, `run_efficientkan_fedavg.py`, `run_efficientkan_fedprox.py`, `run_fastkan_fedavg.py`, `run_fastkan_fedprox.py` | Per-model 6-run hardcoded wrappers | Manual | Nothing in code/docs (`__pycache__` exists from earlier use) | 4.2 KB total | 2026-12-04 – 12-05 | **OBSOLETE** (or **UNCERTAIN**) | Superseded by `scripts/run_model.py --models ...`; lack `--device`, `--skip-existing`, `--continue-on-error`, global plots | Move to `_archive/scripts_legacy/` (unless user still invokes them directly) | 4 KB | Low |
| `notebooks/ 01_dataset_exploration.ipynb` | Raw MIT-BIH exploration & metadata CSV generation | Manual | User | 952 KB | 2026-12-05 16:14 | **REQUIRED** | Note leading space in filename `' 01_dataset_exploration.ipynb'` | Rename to `notebooks/01_dataset_exploration.ipynb` in Phase 3 | 0 | Low |
| `notebooks/02_preprocessing_analysis.ipynb` | Standard preprocessing analysis & NPZ generation | Manual | User | 835 KB | 2026-12-05 16:14 | **REQUIRED** | Standard pipeline (`preprocess.py`) | Keep (consider naming clarity; keep or link in docs) | 0 | Low |
| `notebooks/02_preprocessing_analysis1.ipynb` | Pan-Tompkins preprocessing analysis & comparison | Manual | User | 1.32 MB | 2026-12-05 16:14 | **REQUIRED** | Pan-Tompkins pipeline (`preprocess1.py`) | Keep (optionally rename to `02b_pantomkins_preprocessing_analysis.ipynb` in Phase 3) | 0 | Low |
| `notebooks/03_partition_validation_analysis.ipynb` | Partition integrity, leakage & Non-IID analysis | Manual | User | 1.18 MB | 2026-12-05 16:14 | **REQUIRED** | Reads `data/partitions/`, writes `results/partition_validation/` | Keep (fix `feature_dimension_32` hardcoded check in Phase 3/4) | 0 | Low |
| `notebooks/04_fmlp_training.ipynb` – `07_fastkan_fedavg.ipynb` | Per-model experiment inspection via `notebook_utils.py` | Manual | User | ~2.5 KB each | 2026-12-05 15:07–15:08 | **REQUIRED** | Thin wrappers calling `notebook_utils.py` | Keep | 0 | Low |
| `notebooks/08_fastkan_fedaprox.ipynb` | FastKAN-FedProx inspection notebook | Manual | User | 2.5 KB | 2026-12-05 15:07 | **REQUIRED** | Typo `"fedaprox"` in filename | Rename to `notebooks/08_fastkan_fedprox.ipynb` in Phase 3 | 0 | Low |
| `notebooks/09_efficientkan_fedprox_resultcomparision.ipynb` | EfficientKAN FedAvg vs FedProx comparison | Manual | User | 8.2 KB | 2026-12-05 15:07 | **REQUIRED** | Writes `results/comparisons/efficientkan/` | Keep (optionally fix typo `resultcomparison`) | 0 | Low |
| `notebooks/10_final_evaluation_all_models.ipynb` | Aggregates all 30 runs into `results/final_evaluation/` | Manual | User | 24.8 KB | 2026-12-05 16:27 | **REQUIRED** | Parallels `visualizer.generate_all_comparisons()` | Keep (update in Phase 4 to select a single `RUN_ID`) | 0 | Low |
| `data/mitbih/` (144 files) | Raw PhysioNet MIT-BIH records (48 x `.dat/.hea/.atr`) | `download_dataset.py` | Exploration, preprocessing | 89.51 MB | 2026-11-19 07:21 | **REQUIRED** | Raw source data; never alter | Keep untouched | 0 | **Critical** |
| `data/processes/` (6 CSVs) | Raw 48-record exploration metadata | ` 01_dataset_exploration.ipynb` | Exploration reference | ~12 KB | 2026-12-05 15:56 | **GENERATED** | Distinct from `data/processed/` (has `signal_quality.csv`, `signal_statistics.csv`, `annotation_symbol_counts.csv`) | Rename/clarify as `data/exploration/` or keep under `data/processes/` (preserve) | 0 | Low |
| `data/processed/` (5 files) | Standard `mitbih_preprocessed.npz` (130-feat, 44 recs) + stale 48-rec metadata CSVs | `02_*.ipynb` + `C_130` overwrite | `run_partitioning.py`, `03_*.ipynb` | 46.26 MB | 2026-12-05 19:32 | **DUPLICATE** / **GENERATED** | `.npz` is SHA-256 identical to `data/processed_variants/standard/C_130.npz`; metadata CSVs are 48-rec leftovers | Phase 2: copy to `old_results/<ts>/`. Phase 3: untrack metadata CSVs from Git | 0 (after copy) | Medium |
| `data/pantomkinsprocessed/` (7 files) | Pan-Tompkins `mitbih_preprocessed.npz` (130-feat, 44 recs) + `detection_{report,summary}` + stale 48-rec CSVs | `02_*1.ipynb` + `run_preprocessing.py` | `run_partitioning.py`, `03_*.ipynb` | 46.05 MB | 2026-12-05 19:34 | **DUPLICATE** / **GENERATED** | `.npz` is SHA-256 identical to `data/processed_variants/pantomkins/C_130.npz`; `detection_report.csv` & `detection_summary.json` are unique & needed | Phase 2: copy to `old_results/<ts>/`. Keep detection reports | 0 | Medium |
| `data/processed_variants/` (`standard/`, `pantomkins/` x `A_32`, `B_34`, `C_130`) | Clean 44-record feature variants (`32`, `34`, `130` dims) | `src/preprocessing/run_preprocessing.py` | `run_partitioning.py --variant` | 139.16 MB | 2026-12-05 19:34 | **GENERATED** | Authoritative 44-record variant NPZs | Phase 2: copy to `old_results/<ts>/` | 0 | Medium |
| `data/partitions/` (73 files) | Active partitions (`standard/`, `pantomkins/`, `patient_splits.json`) | `src/partitioning/run_partitioning.py` | `dataset_loader.py`, `03_*.ipynb`, `visualizer.py` | 211.20 MB | 2026-12-05 19:34 | **DUPLICATE** / **GENERATED** | 72/72 files SHA-256 identical to `data/partitions_variants/C_130/`; holds `patient_splits.json` | Phase 2: copy to `old_results/<ts>/`. Keep `patient_splits.json` | 0 | Medium |
| `data/partitions_variants/` (`A_32`, `B_34`, `C_130`) | Partitioned client/val/test NPZs for all 3 feature variants | `run_partitioning.py --variant` | Future variant runs | 318.49 MB | 2026-12-05 19:34 | **GENERATED** | 216 files (72 per variant); `C_130` duplicates `data/partitions/` | Phase 2: copy to `old_results/<ts>/` | 0 | Medium |
| `results/standard/` & `results/pantomkins/` (264 files, 30 runs) | Old 15-round, 32-feature checkpoints, logs, plots (`alpha_0.1` FMLP has 9 mixed checkpoints) | Earlier `run_training.py` runs | `04-10_*.ipynb`, `visualizer.py` | 7.70 MB | 2026-12-05 19:05 | **GENERATED** / **OBSOLETE** (for 130-feat configs) | All `.pt` tensors have `in_features=32`; incompatible with current `input_dim: 130` configs | Phase 2: move `results/` to `old_results/<ts>/` | 7.7 MB freed from active `results/` | Medium |
| `results/preprocessing/` (12 files) | Standard preprocessing plots & summary CSV | `02_preprocessing_analysis.ipynb` | Thesis figures | 2.03 MB | 2026-12-05 16:04 | **GENERATED** | Active output of `02_preprocessing_analysis.ipynb` | Phase 2: move with `results/` to `old_results/<ts>/` | 2.0 MB | Low |
| `results/standardpreprocessing/` (12 files) | Identical copy of `results/preprocessing/` | Earlier run (Dec 3 17:42) | Nothing references it | 2.03 MB | 2026-12-03 17:42 | **DUPLICATE** | 12/12 files SHA-256 identical to `results/preprocessing/` | Move to `_archive/results_standardpreprocessing_dup/` (or included in Phase 2 `results/` move) | 2.03 MB | Very Low |
| `results/pantomkinspreprocessing/` (15 files) | Pan-Tompkins preprocessing plots & detection comparison table | `02_preprocessing_analysis1.ipynb` | Thesis figures | 2.37 MB | 2026-12-05 16:09 | **GENERATED** | Active output of `02_preprocessing_analysis1.ipynb` | Phase 2: move with `results/` to `old_results/<ts>/` | 2.4 MB | Low |
| `results/partition_validation/` (30 files) | Partition validation tables, heatmaps, JSD/entropy plots, report | `03_partition_validation_analysis.ipynb` | Thesis figures | 2.70 MB | 2026-12-05 16:13 | **GENERATED** | Active output of `03_partition_validation_analysis.ipynb` | Phase 2: move with `results/` to `old_results/<ts>/` | 2.7 MB | Low |
| `results/comparisons/` (3 CSVs) | EfficientKAN FedAvg vs FedProx comparison CSVs | `09_efficientkan_fedprox_resultcomparision.ipynb` | Thesis tables | 2 KB | 2026-12-05 14:58 | **GENERATED** | Active output of `09_*.ipynb` | Phase 2: move with `results/` to `old_results/<ts>/` | <1 MB | Low |
| `results/final_evaluation/` (38 files) | Cross-model summary tables, CMs, comparison plots | `visualizer.py` / `10_*.ipynb` | Thesis figures/tables | 1.19 MB | 2026-12-05 19:05 | **GENERATED** | Generated from old 32-feature runs | Phase 2: move with `results/` to `old_results/<ts>/` | 1.2 MB | Low |
| `backups/data_pre_phase2/` (227 files) | Pre-Phase2 snapshot: 144 raw `mitbih/` + 48-rec 32-feat `processed/`, `pantomkinsprocessed/`, `processes/`, `partitions/` | Manual backup | Nothing | 197.87 MB | 2026-12-05 16:07 | **DUPLICATE** / **OBSOLETE** | `mitbih/` (89.5 MB) & `processes/` 100% duplicate `data/`; 32-feat NPZs are superseded by 44-rec `A_32` | Move non-raw parts to `_archive/` or `old_results/` after Phase 2 verification; drop duplicate `mitbih/` copy only with explicit user approval | up to 197.9 MB | Medium |
| `backups/results_pre_phase2/` (374 files) | Exact pre-Phase2 copy of `results/` | Manual backup | Nothing | 18.03 MB | 2026-12-05 19:05 | **DUPLICATE** | 374/374 files SHA-256 identical to `results/` | Move to `_archive/backups_results_pre_phase2/` (after Phase 2 preserves `results/`) | 18.03 MB | Very Low |

---

## 4. Summary of Proposed Phase 2 & Phase 3 Cleanup Actions

1. **Before any change (Safety Rule):** Make a Git commit of current clean state / Phase 1 docs, and ensure `backups/`/`old_results/` preserve everything without deleting anything.
2. **Phase 2 (Preserve):**
   - Move `results/` (and `logs/` if created) to `old_results/<YYYYMMDD_HHMMSS>/`.
   - Copy `data/processed/`, `data/pantomkinsprocessed/`, `data/processed_variants/`, `data/partitions/`, and `data/partitions_variants/` into `old_results/<YYYYMMDD_HHMMSS>/`, verify file counts & SHA-256 checksums, and write `MANIFEST.md`.
3. **Phase 3 (Organize, pending approval):**
   - Move unused `src/models/standard/`, `src/models/pantomkins/` to `_archive/src_models_unused/`.
   - Move `scripts/run_fmlp.py`, `scripts/run_efficientkan_fedavg.py`, `scripts/run_efficientkan_fedprox.py`, `scripts/run_fastkan_fedavg.py`, `scripts/run_fastkan_fedprox.py` to `_archive/scripts_legacy/`.
   - Move `backups/results_pre_phase2/` (exact duplicate of `results/`) and `backups/data_pre_phase2/` (after verifying `old_results/` + `data/mitbih/`) to `_archive/backups/`.
   - Fix messy filenames:
     - `'notebooks/ 01_dataset_exploration.ipynb'` -> `notebooks/01_dataset_exploration.ipynb`
     - `notebooks/08_fastkan_fedaprox.ipynb` -> `notebooks/08_fastkan_fedprox.ipynb`
     - (Optional, confirm with user) `notebooks/02_preprocessing_analysis1.ipynb` -> `notebooks/02b_pantomkins_preprocessing_analysis.ipynb` and `notebooks/09_efficientkan_fedprox_resultcomparision.ipynb` -> `notebooks/09_efficientkan_fedprox_result_comparison.ipynb`.
   - Create clean layout directories (`runs/`, `old_results/`, `_archive/`, `docs/`), untrack generated `data/` CSVs/JSONs and old `results/` `.pt`/`.png`/`.csv` from Git (`git rm --cached` without deleting from disk), fix `.gitignore` (remove contradictory `!results/`, `!data/*/` negations at bottom), and update `README.md`, `requirements.txt`, and `docs/CHANGELOG.md`.
