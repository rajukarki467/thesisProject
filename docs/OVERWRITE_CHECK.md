# Overwrite & Output Path Safety Audit (Phase 1)

**Repository:** `/home/raju/thesisProject`  
**Scope:** All file-writing operations across `download_dataset.py`, `run.sh`, `configs/`, `src/`, `scripts/`, and `notebooks/`.  
**Audit Date:** 2026-12-06  

---

## 1. Classification Definitions

| Status | Meaning on Re-run |
|---|---|
| **OVERWRITE** | Re-running with the same or updated parameters writes to the exact same file path and replaces existing files (`"w"`, `np.savez_compressed`, `to_csv`, `torch.save`, `savefig`, `write_text`). |
| **APPEND** | Opens existing file in append mode (`"a"`) or adds rows without clearing. |
| **MIXED** | Overwrites some files in a directory while leaving stale files from prior runs (e.g., extra `round_*.pt` checkpoints, old `test_metrics.json`, or mismatched `metadata/` CSVs). |
| **SAFE** | Refuses to overwrite existing non-empty target, writes to an in-memory buffer, or isolates outputs per unique run ID/timestamp. |
| **UNCERTAIN** | Behavior depends on external library internals or runtime flags without explicit guard. |

---

## 2. File-Write Audit Table

| Stage | Script / Notebook & Line | Output Path | On Rerun | Evidence |
|---|---|---|---|---|
| **Download** | `download_dataset.py:12-17` (via `run.sh:42`) | `data/mitbih/*.{dat,hea,atr}` | **UNCERTAIN** (likely **OVERWRITE**) | `os.makedirs(DATA_DIR)` only when absent; `wfdb.dl_database('mitdb', DATA_DIR)` downloads directly into fixed `data/mitbih/` without timestamp or overwrite guard. |
| **Exploration** | `notebooks/ 01_dataset_exploration.ipynb` Cell 3 L23, Cell 23 L4, Cell 40 L1, Cell 61 L3,9,15,21,27,33 | `data/processes/metadata/{record_metadata,annotation_symbol_counts,aami_class_distribution,signal_statistics,signal_quality,record_class_distribution}.csv` | **OVERWRITE** | `METADATA_DIR.mkdir(parents=True, exist_ok=True)`; `df.to_csv(..., index=...)` overwrites all 6 CSVs in fixed directory. |
| **Preprocessing (Standard Notebook)** | `notebooks/02_preprocessing_analysis.ipynb` Cell 3 L17, Cell 49 L1-16, Cell 51 L3, Cells 52-54 & 58 | `data/processed/mitbih_preprocessed.npz` & `data/processed/metadata/*.csv` | **OVERWRITE** / **MIXED** | `mkdir(exist_ok=True)`; `np.savez_compressed` and `to_csv` overwrite in place. Note: `run_preprocessing.py` also overwrote `mitbih_preprocessed.npz` (44 recs, 130-feat), leaving 48-rec `metadata/` CSVs mismatched (**MIXED**). |
| **Preprocessing (Standard Plots/Tables)** | `notebooks/02_preprocessing_analysis.ipynb` Cells 8,10,11,15,20,23,28,31,33,42,48 & Cell 55 L21 | `results/preprocessing/figures/*.png` (11 files), `results/preprocessing/tables/preprocessing_summary.csv` | **OVERWRITE** | `plt.savefig(...)` and `preprocessing_summary.to_csv(...)` overwrite fixed paths. |
| **Preprocessing (Pan-Tompkins Notebook)** | `notebooks/02_preprocessing_analysis1.ipynb` Cell 3 L17, Cell 54, Cell 55 L3, Cells 56-58 & 62 | `data/pantomkinsprocessed/mitbih_preprocessed.npz` & `data/pantomkinsprocessed/metadata/*.csv` | **OVERWRITE** / **MIXED** | `mkdir(exist_ok=True)`; `np.savez_compressed` and `to_csv` overwrite in place. Later `run_preprocessing.py` left `record_metadata.csv` (48 recs) alongside 44-rec `detection_report.csv` (**MIXED**). |
| **Preprocessing (Pan-Tompkins Plots/Tables)** | `notebooks/02_preprocessing_analysis1.ipynb` Cells 8,10,11,20,25,28,33,36,38,46,52,65,66 & Cell 59 L23 | `results/pantomkinspreprocessing/figures/*.png` (13 files), `results/pantomkinspreprocessing/tables/*.csv` (2 files) | **OVERWRITE** | `plt.savefig` / `fig.savefig` and `to_csv` overwrite fixed paths. |
| **Preprocessing (Variants A_32, B_34, C_130)** | `src/preprocessing/run_preprocessing.py:118-123` | `data/processed_variants/<dataset>/{A_32,B_34,C_130}.npz` | **OVERWRITE** | `ds_dir.mkdir(parents=True, exist_ok=True)`; `np.savez_compressed(out_path, ...)` unconditionally overwrites existing variant NPZs. |
| **Preprocessing (PT Detection Report)** | `src/preprocessing/run_preprocessing.py:127-156` | `data/pantomkinsprocessed/metadata/detection_report.csv`, `detection_summary.json` | **OVERWRITE** | `meta_dir.mkdir(parents=True, exist_ok=True)`; `csv_path.open("w")` and `.write_text(...)` overwrite existing reports. |
| **Validation (Preprocessing)** | `src/preprocessing/validate_data.py:1-22` | *(none)* | **SAFE** | Read-only assertions and `print()` only; writes no files. |
| **Partitioning (Patient Split)** | `src/partitioning/run_partitioning.py:190-204`, `patient_split.py:112-116` | `data/partitions/patient_splits.json` | **SAFE** when `reuse_existing: true`; **OVERWRITE** if `false` | `if cfg["split"].get("reuse_existing", True) and split_path.exists():` loads existing file; otherwise `save_splits()` opens with `"w"` and overwrites. |
| **Partitioning (Standard / Default)** | `src/partitioning/run_partitioning.py:103-144, 223-283`, `partition_analysis.py:12-76` | `data/partitions/<dataset>/{validation,test}.npz`, `record_class_distribution.csv`, `alpha_<alpha>/{client_0..7.npz, client_mapping.json, client_class_distribution.csv, client_heterogeneity.csv}` | **OVERWRITE** | `mkdir(parents=True, exist_ok=True)`; `np.savez_compressed`, `json.dump(..., "w")`, and `csv.writer(..., "w")` overwrite every file in place. Switching variants into `data/partitions/` silently replaces previous dimensions. |
| **Partitioning (Variants A_32, B_34, C_130)** | `src/partitioning/run_partitioning.py:163-168, 223-283` (`--variant`) | `data/partitions_variants/<variant>/<dataset>/{validation,test,alpha_<alpha>/client_*}.npz`, CSVs, JSONs | **OVERWRITE** (within `<variant>`) | Same `save_npz_subset`, `save_client_mapping`, and `save_*_csv` helpers overwrite inside `data/partitions_variants/<variant>/`. |
| **Validation (Partitions)** | `src/partitioning/validate_partitions.py:1-64` | *(none)* | **SAFE** | Read-only verification helpers; writes no files. |
| **Partition Analysis** | `notebooks/03_partition_validation_analysis.ipynb` Cell 2 L37, Cells 18,19,33,34,36,38,40,42,53,55-57,62-64,68 | `results/partition_validation/{tables/*.csv, figures/*.png, reports/*.csv, reports/final_validation_report.txt}` | **OVERWRITE** | `mkdir(parents=True, exist_ok=True)`; `.to_csv`, `plt.savefig`, and `open(report_path, "w")` overwrite fixed paths. |
| **Training (Directory Setup)** | `src/training/run_training.py:393-403`, `server.py:416-421` | `results/<dataset>/<MODEL>/<ALGO>/alpha_<alpha>/seed_<seed>/{checkpoints,logs,communication}` | **OVERWRITE** / **MIXED** | `directory.mkdir(parents=True, exist_ok=True)` without checking if directory already contains prior results. (`scripts/run_model.py --skip-existing` checks `results/<ds>/<MODEL>/<ALGO>/alpha_<alpha>/logs/experiment_metadata.json`, which does NOT match `seed_<seed>`!) |
| **Checkpoints** | `src/training/server.py:856, 869, 872-875, 913-916` | `<output_dir>/checkpoints/{global_model,best_model,round_NNN}.pt` | **MIXED** | `torch.save` overwrites `global_model.pt`, `best_model.pt`, and matching `round_NNN.pt`, but does NOT clear old `round_*.pt` files from prior runs. Observed directly in `results/standard/FMLP/FEDAVG/alpha_0.1/checkpoints/`, where 3 incompatible model architectures (`[64,32]`, `[64]`, `[32,16]`) coexist. |
| **Training Logs** | `src/training/server.py:216-234, 573, 878-882, 929, 953, 957-961, 1024` | `<output_dir>/logs/{hardware_profile.json, round_metrics.csv, client_metrics.csv, client_epoch_metrics.csv, system_metrics.csv, client_summary.csv, test_metrics.json, confusion_matrix.csv, experiment_metadata.json}` & `<output_dir>/communication/communication_metrics.csv` | **OVERWRITE** (directory **MIXED** if `--skip-test` varies) | `write_csv` and `write_json` open with `"w"` every round/end of run. If rerun with `--skip-test`, stale `test_metrics.json` from an earlier run remains on disk. |
| **Profiler Serialization** | `src/training/profiler.py:271` | In-memory `io.BytesIO()` | **SAFE** | `torch.save(state_dict, buf)` writes only to memory to measure serialized byte size. |
| **Per-Experiment Plots** | `src/training/server.py:1026-1032`, `visualizer.py:84-340` | `<output_dir>/plots/{training_curves, client_performance, client_system_metrics, client_communication_and_wait, communication_and_energy, confusion_matrix}.png` | **OVERWRITE** | `plots_dir.mkdir(parents=True, exist_ok=True)` and `fig.savefig(..., dpi=150)` overwrite PNGs in place. |
| **Comparison (EfficientKAN)** | `notebooks/09_efficientkan_fedprox_resultcomparision.ipynb` Cell 5 L2-11 | `results/comparisons/efficientkan/{fedavg_vs_fedprox_validation_summary, efficientkan_test_summary, fedprox_test_summary}.csv` | **OVERWRITE** | `mkdir(parents=True, exist_ok=True)` and `.to_csv(..., index=False)` overwrite fixed paths. |
| **Final Evaluation (Script)** | `src/training/visualizer.py:372-758` (called by `run_training.py:529`, `scripts/run_model.py:171`, `scripts/compare_experiments.py:14`) | `results/final_evaluation/{tables/*.csv, plots/*.png}` | **OVERWRITE** / **MIXED** | `mkdir(parents=True, exist_ok=True)`; `to_csv` and `savefig` overwrite all summary tables and plots. Note: `_discover_experiments()` scans `results/<ds>/<MODEL>/<ALGO>/alpha_<alpha>` (ignoring `seed_<seed>`), so it fails to find new `seed_<seed>` runs or reads legacy runs instead. |
| **Final Evaluation (Notebook)** | `notebooks/10_final_evaluation_all_models.ipynb` Cells 0-4 | `results/final_evaluation/{tables/*.csv, plots/*.png}` | **OVERWRITE** / **MIXED** | Identical fixed target directory and discovery logic without `seed_` or `RUN_ID` awareness. |

---

## 3. Output Path Parameterization Matrix

Whether each identifier is currently encoded in the output path:

| Stage / Output | `dataset` (`standard`/`pantomkins`) | `method` (`FMLP`/`EFFICIENTKAN`/`FASTKAN` + `FEDAVG`/`FEDPROX`) | `alpha` (`0.1`/`0.5`/`1.0`) | `seed` | `feature variant` (`A_32`/`B_34`/`C_130`) | `timestamp` / `RUN_ID` |
|---|---|---|---|---|---|---|
| Raw data (`data/mitbih/`) | N/A | N/A | N/A | N/A | N/A | **No** |
| Exploration (`data/processes/metadata/`) | N/A | N/A | N/A | N/A | N/A | **No** |
| Standard/PT preprocessed (`data/processed/`, `data/pantomkinsprocessed/`) | **Yes** (folder name) | N/A | N/A | N/A | **No** (overwritten by `C_130`) | **No** |
| Preprocessed variants (`data/processed_variants/<dataset>/<variant>.npz`) | **Yes** | N/A | N/A | N/A | **Yes** | **No** |
| Preprocessing figures/tables (`results/{preprocessing,pantomkinspreprocessing}/`) | **Yes** | N/A | N/A | N/A | **No** | **No** |
| Default partitions (`data/partitions/<dataset>/alpha_<alpha>/`) | **Yes** | N/A | **Yes** | **No** | **No** (currently `C_130` copy) | **No** |
| Variant partitions (`data/partitions_variants/<variant>/<dataset>/alpha_<alpha>/`) | **Yes** | N/A | **Yes** | **No** | **Yes** | **No** |
| Partition validation (`results/partition_validation/`) | Inside filenames | N/A | Inside filenames | **No** | **No** | **No** |
| Training outputs (`src/training/run_training.py:397-403`) | **Yes** | **Yes** | **Yes** | **Yes** (`seed_<seed>`) | **No** | **No** |
| Batch/Eval readers (`run_model.py`, `visualizer.py`, `notebook_utils.py`, `10_*.ipynb`) | **Yes** | **Yes** | **Yes** | **No** (mismatch!) | **No** | **No** |
| EfficientKAN comparisons (`results/comparisons/efficientkan/`) | Inside CSV | **Yes** (EfficientKAN only) | Inside CSV | **No** | **No** | **No** |
| Final evaluation (`results/final_evaluation/`) | Inside CSV/PNG names | Inside CSV/PNG names | Inside CSV/PNG names | **No** | **No** | **No** |

---

## 4. Key Overwrite & Integrity Risks Identified for Phase 4

1. **No `RUN_ID` or timestamp isolation anywhere:** Re-running preprocessing, partitioning, training (with same seed), evaluation, or notebooks silently overwrites prior artifacts or leaves mixed files (`checkpoints/round_*.pt`, stale `test_metrics.json`).
2. **Feature-variant collisions:** `data/processed/`, `data/pantomkinsprocessed/`, `data/partitions/`, and `results/` have no variant segment (`A_32`, `B_34`, `C_130`) in their paths, which already caused 130-feature NPZs to overwrite 32-feature NPZs and caused `configs/training/*/*.yaml` (`input_dim: 130`) to mismatch existing `results/` (`input_dim: 32`).
3. **`seed_<seed>` path mismatch:** `run_training.py` writes to `.../alpha_<alpha>/seed_<seed>/`, while `run_model.py --skip-existing`, `visualizer.py`, `notebook_utils.py`, and `10_final_evaluation_all_models.ipynb` read from `.../alpha_<alpha>/` (without `seed_<seed>`).
4. **No overwrite guard or `input_dim` validation:** `run_training.py` does not verify that `config["model"]["input_dim"]` matches `X.shape[1]` in the loaded partition before launching training, and never refuses to write into an already-populated output directory.
