# Project Changelog

All filesystem, configuration, and repository organization changes are logged below (`old path -> new path` or change description). Nothing was deleted; unused or legacy items were moved to `_archive/old_files/` or `old_results/`.

---

## Phase 1 — Read-Only Audit (2026-12-06, Commit `f6360ea`)

- Created `docs/CLEANUP_PLAN.md` (full inventory, hash/diff/`__pycache__`/import audit, classification, and cleanup plan).
- Created `docs/OVERWRITE_CHECK.md` (line-level file-write and overwrite-risk audit across scripts, `src/`, `configs/`, and `notebooks/`).

---

## Phase 2 — Preserve Current Output (2026-12-06)

Scoped per user instruction (`"only move the result"`):

- `results/` -> `old_results/20261206_022846/results/` (374 files, `18,903,031` bytes; verified via pre/post SHA-256 checksums).
- Created `old_results/20261206_022846/SHA256SUMS.txt` and `old_results/20261206_022846/MANIFEST.md`.
- Left `data/` directories untouched per user instruction.

---

## Phase 3 — Organize Layout & Clean Naming (2026-12-06)

### 1. Moved Unused / Legacy Items to `_archive/old_files/`
- `src/models/standard/` -> `_archive/old_files/src_models_unused/standard/` (`__init__.py`, `ffastkan.py`, `fmlp.py`)
- `src/models/pantomkins/` -> `_archive/old_files/src_models_unused/pantomkins/` (`__init__.py`, `ffastkan.py`, `fmlp.py`)
- `scripts/run_fmlp.py` -> `_archive/old_files/scripts_legacy/run_fmlp.py`
- `scripts/run_efficientkan_fedavg.py` -> `_archive/old_files/scripts_legacy/run_efficientkan_fedavg.py`
- `scripts/run_efficientkan_fedprox.py` -> `_archive/old_files/scripts_legacy/run_efficientkan_fedprox.py`
- `scripts/run_fastkan_fedavg.py` -> `_archive/old_files/scripts_legacy/run_fastkan_fedavg.py`
- `scripts/run_fastkan_fedprox.py` -> `_archive/old_files/scripts_legacy/run_fastkan_fedprox.py`
- `backups/` -> `_archive/old_files/backups/` (includes `data_pre_phase2/` and `results_pre_phase2/`)

### 2. Fixed Messy Notebook Filenames
- `notebooks/ 01_dataset_exploration.ipynb` -> `notebooks/01_dataset_exploration.ipynb` (removed leading space)
- `notebooks/08_fastkan_fedaprox.ipynb` -> `notebooks/08_fastkan_fedprox.ipynb` (fixed `"fedaprox"` typo)

### 3. Layout, Git Tracking, and Documentation
- Created `runs/` directory (establishing layout: `configs/`, `data/`, `src/`, `scripts/`, `notebooks/`, `runs/`, `old_results/`, `docs/`, `_archive/`).
- Updated `.gitignore` to cleanly ignore `.venv/`, `__pycache__/`, `data/*`, `results/`, `runs/`, `old_results/`, `_archive/`, `backups/`, `logs/`, and binary/checkpoint extensions (`*.pt`, `*.npz`, `*.dat`, `*.hea`, `*.atr`).
- Untracked generated/archived files under `backups/`, `data/`, and `results/` from Git index (`git rm --cached -r`, local disk files preserved).
- Verified `requirements.txt` matches `.venv/bin/pip freeze` with zero diff.
- Updated `README.md` to reflect the clean directory layout, `src.preprocessing.run_preprocessing` variant pipeline, `configs/partitioning.yaml` (29/7/8 record split across 44 non-paced records), `input_dim: 130`, and updated notebook names.
- Created `docs/CHANGELOG.md`.
