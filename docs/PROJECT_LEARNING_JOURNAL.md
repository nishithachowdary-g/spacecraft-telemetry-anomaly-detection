# Project Learning Journal — SPACECRAFT AI

---

## Entry 1 — 2026-12-14 | Phase 0: Architecture & Project Foundation

### 1. What Was Implemented
- Inspected the local repository, Git configuration, and installed runtimes.
- Researched NASA SMAP/MSL telemetry datasets and the official `khundman/telemanom` (KDD 2018) framework.
- Designed the 19-component modular monolithic system architecture, evaluated the technology stack for 8 GB RAM / Windows / ₹0 budget, defined the repository layout and engineering standards, and established the 9-file learning documentation system.

### 2. Files Created or Modified
- **Created**: `.gitignore`
- **Created**: `docs/ARCHITECTURE_GUIDE.md`
- **Created**: `docs/TECH_STACK_GUIDE.md`
- **Created**: `docs/ML_CONCEPTS_GUIDE.md`
- **Created**: `docs/PROJECT_MASTERY_GUIDE.md`
- **Created**: `docs/CODE_WALKTHROUGH.md`
- **Created**: `docs/INTERVIEW_PREPARATION.md`
- **Created**: `docs/REVISION_NOTES.md`
- **Created**: `docs/TROUBLESHOOTING.md`
- **Created**: `docs/PROJECT_LEARNING_JOURNAL.md`
- **Unmodified**: `README.md` (inspected; left intact for Phase 1/8 updates).

### 3. Technologies Introduced
- Evaluated: Python 3.12, NumPy, Pandas, Scikit-learn, PyTorch (CPU), FastAPI, SQLite, Pytest, React, TypeScript, Tailwind CSS, Plotly, GitHub Actions, Docker (deferred to Phase 8). No packages were installed in Phase 0.

### 4. Why Each Decision Was Made
- **Modular Monolith over Microservices**: Eliminates network/container overhead on 8 GB RAM while keeping `data/`, `models/`, `inference/`, `persistence/`, and `api/` cleanly decoupled.
- **CPU PyTorch + `float32` + Lazy Windowing**: Fits within 8 GB RAM at ₹0 cost.
- **SQLite over PostgreSQL**: Zero-server, built into Python, ideal for single-node metadata and anomaly logs.
- **Deferring Docker to Phase 8**: Docker is not installed locally and Docker Desktop consumes significant RAM on Windows.

### 5. How the Foundation Works
- `.gitignore` protects the repository from accidentally committing ~86 MB+ datasets, model checkpoints, virtual environments, SQLite databases, and `node_modules/`.
- `docs/` establishes the single source of truth for architecture, ML theory, engineering standards, and phase-by-phase progress.

### 6. Important Concepts Covered
- NASA SMAP (55 channels, 69 anomalies) & MSL (27 channels, 36 anomalies) telemetry structure.
- Point anomalies vs. contextual anomalies, and why one-hot encoded command vectors matter.
- Nonparametric dynamic thresholding and event/segment-based evaluation vs. naive accuracy.

### 7. Problems Encountered & Solutions
- **Problem**: `python --version` returned `Python 3.15.2` (and `py -0p` found no `py`-registered Pythons), whereas ML libraries target Python 3.12.
  - **Solution**: Documented in `TROUBLESHOOTING.md` to explicitly install/use Python 3.12 when creating `.venv` in Phase 1.
- **Problem**: `docker --version` failed (`docker` not installed) and CIM hardware query was blocked in sandbox.
  - **Solution**: Recorded Docker as unavailable locally and deferred Docker packaging to Phase 8.

### 8. Testing / Verification Performed
- Verified repository file listing, `git status` (clean `main` branch tracking `origin/main`), `git config`, `node v26.13.1`, `npm 11.20.0`, and `python --version` (`3.15.2`).
- Verified all 10 created files exist in the repository.

### 9. What the Project Owner Should Understand
- Why we start with statistical baselines and Isolation Forest before building LSTMs.
- Why `.npy` files contain both a continuous sensor stream (column 0) and one-hot command features.
- Why `data/raw/` and `models/artifacts/` must never be committed to Git.

### 10. Questions for Independent Revision
1. Why is point-by-point accuracy a poor metric for spacecraft anomaly detection?
2. How does including one-hot encoded command vectors reduce false positives in an LSTM forecaster?
3. What three memory-saving techniques allow us to train PyTorch LSTMs on 8 GB RAM?

---

## Entry 2 — 2026-12-14 | Phase 01: Environment & Data Acquisition

### 1. What Was Implemented
- Resolved Python 3.12.10 via `py -3.12` (Microsoft Store `WindowsApps` package) and created `.venv`.
- Created `pyproject.toml` with minimal Phase 01 dependencies (`numpy`, `pandas`, `requests`, `pytest`, `ruff`).
- Implemented `src/spacecraft_ai/data/` (`archive.py`, `ingestion.py`, `validation.py`, `inventory.py`).
- Implemented `scripts/download_data.py` with streaming download, `.part` atomic writes, ZIP CRC verification, path-traversal-safe extraction, channel-by-channel validation, and JSON inventory reporting.
- Added 11 unit tests (`tests/unit/`) and 1 integration test (`tests/integration/`).

### 2. Files Created or Modified
- **Created**: `pyproject.toml`, `scripts/download_data.py`, `docs/DATASET_GUIDE.md`
- **Created**: `src/spacecraft_ai/__init__.py`, `src/spacecraft_ai/data/__init__.py`, `archive.py`, `ingestion.py`, `validation.py`, `inventory.py`
- **Created**: `tests/unit/test_archive.py`, `tests/unit/test_validation_and_inventory.py`, `tests/integration/test_dataset_acquisition.py`
- **Updated**: `docs/DATASET_GUIDE.md`, `docs/CODE_WALKTHROUGH.md`, `docs/TECH_STACK_GUIDE.md`, `docs/TROUBLESHOOTING.md`, `docs/PROJECT_MASTERY_GUIDE.md`, `docs/PROJECT_LEARNING_JOURNAL.md`

### 3. Technologies & Versions Installed
- Python `3.12.10`, `numpy 2.2.6`, `pandas 2.3.3`, `requests 2.34.2`, `pytest 8.4.2`, `ruff 0.17.7`, `spacecraft-ai 0.1.0` (editable).

### 4. Key Decisions & Rationale
- **Atomic `.part` streaming downloads**: Prevents corrupted partial files on interrupted connections and keeps download RAM near zero (64 KB chunks).
- **Fallback from legacy S3 (`403 Forbidden`) to Telemanom-recommended Kaggle mirror**: The original S3 URL returned HTTP 403; `download_data.py` logs the failure and falls back to `patrickfleith/nasa-anomaly-detection-dataset-smap-msl` while keeping the official `khundman/telemanom` `labeled_anomalies.csv`.
- **Channel-by-channel validation with `float32`**: Avoids loading all 82 `.npy` arrays into RAM simultaneously.

### 5. Problems Encountered & Solutions
1. **Python 3.12 hidden in sandbox**: `py -0p` failed inside the sandbox due to `WindowsApps` reparse points; running `py -3.12` outside the sandbox located `Python 3.12.10` and built `.venv`.
2. **Legacy S3 403 Forbidden**: Added automatic fallback to the Telemanom-recommended Kaggle mirror.
3. **`labeled_anomalies.csv` quirks**: `class` uses unquoted `[point, contextual]` syntax (not valid Python literals for `ast.literal_eval`), and `P-2` appears twice in the official CSV. Updated `parse_anomaly_classes` and added `allow_duplicate_chan_ids` reporting.

### 6. Testing Performed
- `pytest` (unit + integration): **12 passed in 2.87s** (`11` synthetic unit tests + `1` live dataset integration test).
- `ruff check src tests scripts`: **All checks passed**.

### 7. What the Project Owner Should Understand
- Why path traversal checks (`_resolve_safe_target`) matter when extracting archives.
- Why `df.itertuples()` renames reserved-word columns like `class`, and why real-world CSVs often violate strict literal syntax.
- Why raw `.npy` files (`float64`) are cast to `float32` on load to protect 8 GB RAM.

---

## Entry 3 — 2026-12-14 | Phase 02: Exploratory Data Analysis & Preprocessing

### 1. What Was Implemented
- Resolved all 6 Phase 01/02 data-quality questions empirically from `data/raw/`.
- Added `matplotlib>=3.9,<3.11` to `pyproject.toml` (`3.10.9` installed).
- Implemented `src/spacecraft_ai/eda/` (`statistics.py`, `plots.py`) and `scripts/run_eda.py`, generating `reports/eda/eda_summary.json` and 6 PNG visualizations.
- Implemented `src/spacecraft_ai/preprocessing/` (`scaling.py`, `windowing.py`, `features.py`) for leakage-safe per-channel scaling (`float32`), chronological train/val splitting, lazy sliding windows, and causal rolling/lag features.
- Added 8 new unit tests (`test_eda.py`, `test_preprocessing.py`) and 1 integration test (`test_phase02_pipeline.py`).

### 2. Files Created or Modified
- **Created**: `src/spacecraft_ai/eda/__init__.py`, `statistics.py`, `plots.py`
- **Created**: `src/spacecraft_ai/preprocessing/__init__.py`, `scaling.py`, `windowing.py`, `features.py`
- **Created**: `scripts/run_eda.py`, `tests/unit/test_eda.py`, `tests/unit/test_preprocessing.py`, `tests/integration/test_phase02_pipeline.py`
- **Generated**: `reports/eda/eda_summary.json` + 6 PNG plots in `reports/eda/`
- **Updated**: `pyproject.toml`, `docs/DATASET_GUIDE.md`, `docs/ML_CONCEPTS_GUIDE.md`, `docs/CODE_WALKTHROUGH.md`, `docs/TECH_STACK_GUIDE.md`, `docs/TROUBLESHOOTING.md`, `docs/PROJECT_MASTERY_GUIDE.md`, `docs/PROJECT_LEARNING_JOURNAL.md`

### 3. Key Findings & Decisions
- **Timestep Discrepancy Solved**: Raw `test/*.npy` sum across 82 CSV rows = `517,764`, minus `82 * 260 = 21,320` initial unpredicted steps (`l_s=250 + n_predictions=10`) = `496,444` (exact Hundman et al. 2018 Table 1 figure).
- **14 Constant Training Channels**: `D-2`, `G-2`, `D-7`, `P-4`, `D-8`, `D-9`, `D-12`, `B-1`, `D-13` (SMAP) and `M-6`, `S-2`, `T-5`, `C-2`, `D-14` (MSL) have `train_std == 0`; guarded with `scale = 1.0`.
- **Pure NumPy `float32` Scalers**: Avoids `float64` memory overhead and `pickle` serialization risks (JSON state).

---

## Entry 4 — 2026-12-14 | Phase 03: Statistical Baselines, Isolation Forest & Evaluation Engine

### 1. What Was Implemented
- Added `scikit-learn>=1.5,<1.7` (`1.6.1` installed) to `pyproject.toml`.
- Implemented `src/spacecraft_ai/evaluation/` (`intervals.py`, `metrics.py`) with pointwise metrics, segment-overlap event metrics, macro/micro aggregation, and `P-2` union interval merging.
- Implemented `src/spacecraft_ai/baselines/` (`base.py`, `statistical.py`, `isolation_forest.py`): Z-score (`standard` & `robust`), causal Rolling IQR, causal EWMA, and Isolation Forest on causal features with validation-only unsupervised quantile threshold calibration.
- Implemented `scripts/run_baselines.py` and executed it across all 81 deduplicated channels, saving `reports/baselines/baseline_summary.json`, `baseline_comparison.csv`, and `baseline_per_channel.csv`.
- Added 9 new unit tests (`test_evaluation.py`, `test_baselines.py`) and 1 integration test (`test_phase03_baselines.py`).

### 2. Measured 81-Channel Benchmark Results
- `zscore_standard`: Event Micro F1 = `0.3888` (SMAP `0.3465`, MSL `0.4260`), Pointwise Micro F1 = `0.2147`, Runtime = `0.06s`
- `zscore_robust`: Event Micro F1 = `0.4434` (SMAP `0.4230`, MSL `0.4097`), Pointwise Micro F1 = `0.3033`, Runtime = `0.06s`
- `rolling_iqr`: Event Micro F1 = `0.2060` (SMAP `0.1941`, MSL `0.2760`), Pointwise Micro F1 = `0.0731`, Runtime = `1.74s`
- `ewma`: Event Micro F1 = `0.3490` (SMAP `0.4304`, MSL `0.1989`), Pointwise Micro F1 = `0.1760`, Runtime = `2.13s`
- `isolation_forest`: Event Micro F1 = `0.4580` (SMAP `0.4490`, MSL `0.4923`), Pointwise Micro F1 = `0.1517`, Runtime = `30.39s`

### 3. Key Takeaways
- Robust Z-score achieves the highest pointwise micro F1 (`0.3033`) and lowest false-alarm rate (`0.70/1k` steps), while Isolation Forest achieves the highest event micro F1 (`0.4580`, `75%` event recall) at the cost of higher false alarms (`7.36/1k` steps).
- Classical/statistical baselines struggle on contextual anomalies (~41% of all events), motivating Phase 04's LSTM Forecaster + nonparametric dynamic thresholding.

---

## Entry 5 — 2026-12-15 | Phase 04: PyTorch CPU LSTM Forecaster & Nonparametric Dynamic Thresholding

### 1. What Was Implemented
- Installed `torch==2.15.0+cpu` from the PyTorch CPU wheel index (`pyproject.toml` updated, `.gitignore` updated for `artifacts/`).
- Implemented `src/spacecraft_ai/models/lstm_forecaster.py` (`LSTMForecaster`, `weights_only=True` checkpointing).
- Implemented `src/spacecraft_ai/training/` (`trainer.py`, `forecasting.py`) using lazy `SlidingWindowSequence.iter_batches`, gradient clipping, early stopping, and aligned `abs_errors`/`sq_errors`.
- Implemented `src/spacecraft_ai/detection/dynamic_threshold.py` (causal EWMA error smoothing, nonparametric `z_range` search, `p=0.13` false-positive pruning).
- Implemented `scripts/run_lstm.py` and executed the 8-channel CPU benchmark (`P-1, S-1, E-1, P-2, M-6, M-1, T-4, F-7`).
- Added 5 unit tests (`test_lstm_model.py`, `test_dynamic_thresholding.py`) and 1 integration test (`test_phase04_lstm.py`).

### 2. Measured 8-Channel Benchmark Comparison
- **`lstm_forecaster`**: Event Micro F1 = `0.5217` (P=`0.6000`, R=`0.4615`), Event Macro F1 = `0.6000`, FA/1k steps = `0.0923` (vs `8.16` Isolation Forest, `11.80` EWMA, `2.33` Z-score robust).
- Total 8-channel CPU training duration: `417.34s`; inference duration: `15.30s`.
- All **37/37 pytest tests** passed (`69.54s`) and `ruff check` passed with 0 errors.

---

## Entry 6 — 2026-12-15 | Phase 05: LSTM Autoencoder & Unified Model Registry

### 1. What Was Implemented
- Implemented `src/spacecraft_ai/models/lstm_autoencoder.py` (`LSTMAutoencoder`, `weights_only=True` checkpointing).
- Implemented `src/spacecraft_ai/training/autoencoder_trainer.py` (lazy `AutoencoderWindowSequence`, `train_channel_autoencoder`, overlapping-window `reconstruct_and_score`, and validation-only `calibrate_reconstruction_threshold`).
- Implemented `src/spacecraft_ai/registry/model_registry.py` (`ModelRecord`, `ModelRegistry` with SHA-256 verification, protocol-safe `best_model()`, and lazy loading).
- Implemented `scripts/run_autoencoder.py` and ran the 8-channel benchmark + 7-model comparison (`reports/autoencoder/`).
- Added 5 unit tests (`test_autoencoder.py`, `test_registry.py`) and 1 integration test (`test_phase05_autoencoder.py`).

### 2. Measured 8-Channel Autoencoder Results
- **`lstm_autoencoder`**: Pointwise Micro F1 = `0.2808` (Macro `0.1989`), Event Micro F1 = `0.1625` (Recall = `0.9231`, `12/13` events including `3/3` on `P-1` and `3/3` on `F-7`), Event Macro F1 = `0.3247`, FA/1k = `48.39`.
- Total 8-channel CPU training = `126.88s`, inference = `6.44s` (total `133.33s`).

---

## Entry 7 — 2026-12-16 | Phase 06: Persistence, Inference Service & FastAPI Backend

### 1. What Was Implemented
- Installed `fastapi==0.119.1`, `uvicorn==0.35.0`, `httpx==0.28.1` (`pydantic==2.14.4`).
- Implemented `src/spacecraft_ai/persistence/` (`database.py`, `repositories.py`) with SQLite schema v1, foreign keys, indexes, transactions, and inventory channel sync.
- Implemented `src/spacecraft_ai/services/` (`model_cache.py`, `postprocessing.py`, `inference_service.py`) with bounded `LRUModelCache(max_size=4)`, `torch.inference_mode()`, causal post-processing, and SQLite persistence.
- Implemented `src/spacecraft_ai/api/` (`main.py`, `dependencies.py`, `schemas.py`, `routes/`) and `scripts/run_api.py`.
- Added 7 new tests (`test_persistence.py`, `test_inference_service.py`, `test_api.py`).

### 2. Verification
- `pytest`: **50 passed**; `ruff check`: **All checks passed**.
- Live `uvicorn` E2E test verified `/health`, `/channels`, `/models`, `/telemetry`, `/predict` (`runtime=0.03s`, detected `[30, 55]` critical interval), and `/predictions/{run_id}/anomalies`.

---

## Entry 8 — 2026-12-16 | Phase 07: React Dashboard & Interactive Visualization

### 1. What Was Implemented
- Added memory-mapped `GET /channels/{channel_id}/telemetry` endpoint in `src/spacecraft_ai/api/routes/channels.py` + `schemas.py` + `tests/integration/test_api.py`.
- Scaffolded `frontend/` with Vite 6, React 18.3, TypeScript 5.7, Tailwind CSS v4, React Router v7, `plotly.js-dist-min`, `react-plotly.js`, and Vitest.
- Implemented `services/api.ts`, `types/api.ts`, `hooks/useBackendHealth.ts`, `layouts/AppLayout.tsx`, `components/` (`TelemetryChart`, `ErrorBoundary`, `StatusBadge`, `LoadingSkeleton`, `EmptyState`), and all 6 pages (`Overview`, `Telemetry Explorer`, `Anomaly Detection`, `Model Registry`, `Prediction History`, `System Health`).

### 2. Verification
- `pytest`: **51 passed**; `ruff check`: **All checks passed**.
- `vitest run`: **5 passed**; `tsc -b && vite build`: **built in 20.07s**.
- Live browser E2E against `uvicorn` (`:8000`) + `vite` (`:5173`) verified all 6 pages with 0 console/network errors.

---

## Entry 9 — 2026-12-17 | Phase 08: CI/CD, Production Hardening & Documentation

### 1. What Was Implemented
- Created `.github/workflows/ci.yml` with `python-ci` (Python 3.12, CPU PyTorch, Ruff, Pytest) and `frontend-ci` (Node 22, `npm ci`, Vitest, `tsc -b`, Vite build).
- Created `.env.example` and hardened `src/spacecraft_ai/api/main.py` with security headers, `5 MB` payload limit (`413`), configurable CORS, and optional `X-API-Key` (`401` via `secrets.compare_digest`).
- Added security integration test in `tests/integration/test_api.py`.
- Created PowerShell 5.1 startup scripts under `scripts/ps/` (`start_backend.ps1`, `start_frontend.ps1`, `start_dev.ps1`).
- Completed portfolio-grade `README.md` and expanded `docs/PROJECT_MASTERY_GUIDE.md` + all 9 `docs/*.md` guides.

### 2. Verification & Next
- `ruff check`, `pytest`, `vitest`, `tsc -b`, and `vite build` all passed in Phase 08.

---

## Entry 10 — 2026-12-17 | Phase 09: Advanced ML Evaluation & Optimization

### 1. What Was Implemented
- **Root-Cause Audit of `[30, 55]` Extension**: Proved via controlled `70x25` `P-1` spike injection (`[30..39]`) that `reconstruct_and_score()` has **zero** window spillover (`Raw > thresh: [30..39]`), and the `[30, 55]` extension was caused 100% by causal EWMA (`alpha=0.25`) exponential tail decay (`238.28 * 0.75^16 > 2.2191`).
- **Multi-Feature Autoencoder Scoring (`src/spacecraft_ai/training/autoencoder_trainer.py`)**: Added `ScoreMode` (`target_col`, `mean_all`, `standardized_all`, `weighted_target_cmd`), `FeatureErrorStats`, and `fit_feature_error_stats()` (median + `1.4826 * MAD` with `min_scale=1e-3` constant-feature guard, fit strictly on train/val).
- **Post-Processing Improvements (`src/spacecraft_ai/services/postprocessing.py`, `api/schemas.py`, `api/routes/predictions.py`)**: Added `smoothing_method: Literal["none", "ewma", "rolling_median"] = "none"` and causal `_causal_rolling_median()` to eliminate EWMA tail smear while still suppressing fragmented 1-step spikes via `merge_gap` + `min_segment_length`.
- **4-Family Registry & Serving Completion (`src/spacecraft_ai/baselines/serialization.py`, `registry/model_registry.py`, `services/inference_service.py`)**: Added JSON/joblib serialization for `statistical` and `isolation_forest` models, updated `ModelRegistry.load_artifact()` and `InferenceService.run_inference()` to serve all 4 families (`statistical`, `isolation_forest`, `lstm_forecaster`, `lstm_autoencoder`), and registered **32 models** across the 8 benchmark channels (`scripts/run_phase09.py`).
- **Reproducible Benchmark (`reports/phase09/`)**: Generated `phase09_comparison.csv`, `phase09_ae_variants.csv`, `phase09_summary.json`, and 3 plots (`phase09_f1_comparison.png`, `phase09_fa_vs_recall.png`, `phase09_runtime_memory.png`).

### 2. Measured Before-and-After Results (8 Channels, `seed=42`)
- **Autoencoder Scoring Variants**: `standardized_all` achieved **13/13 (100%) event recall** with lower mean detection delay (`12.98` vs `21.00` steps) than `target_col` (`12/13`), whereas naive `mean_all` increased false alarms (`3,090` / `69.98` FA/1k vs `2,137` / `48.39` FA/1k).
- **Post-Processing (`rolling_median(5)` + `merge_gap=2` + `min_segment_length=3`) on `target_col`**: Cut false alarms by **72.4%** (`2,137` -> `589`; `48.39` -> `13.34` FA/1k) and raised pointwise micro F1 (`0.2808` -> `0.2902`), trading 1 missed event (`11/13` vs `12/13`).

### 3. Testing
- Added `tests/unit/test_phase09_ml.py` (7 test cases); full suite: **59 passed**; `ruff check`: **All checks passed**.

---

## Entry 11 — 2026-12-17 | Phase 10: Production Deployment & Operational Engineering

### 1. What Was Implemented
- **Backend Lifecycle & Operational Monitoring (`api/dependencies.py`, `api/main.py`, `api/routes/health.py`, `api/schemas.py`)**: Added FastAPI `lifespan` startup/shutdown logging and `LRUModelCache.clear()` cleanup, `app_version`, `uptime_seconds`, registry artifact verification counts (`verified_models`, `missing_artifacts`), and bounded `recent_failures` (`deque(maxlen=10)`).
- **Phase 09 ML Controls End-to-End (`services/inference_service.py`, `api/routes/predictions.py`, `frontend/src/pages/AnomalyDetectionPage.tsx`, `frontend/src/types/api.ts`)**: Added server-validated `score_mode` (autoencoder-only), `smoothing_method` (`none`, `rolling_median`, `ewma`), `rolling_window`, `smoothing_alpha`, `min_segment_length`, and `merge_gap` controls in the Deep Space UI.
- **System Health UI (`frontend/src/pages/SystemHealthPage.tsx`)**: Added version/uptime, registry verification ratio, and the Recent Operational Failures panel.
- **Optional Batch Eval & Free Deployment Templates**: Created `scripts/run_batch_eval.py` (bounded, checkpoint-resumable, never modifies promoted registry), `Dockerfile`, `.dockerignore`, `render.yaml`, `.github/workflows/deploy-pages.yml`, and `frontend/.env.example`.

### 2. Verification
- Verified Ruff, Pytest (`tests/unit/test_phase10_deployment.py` + full suite), Vitest, TypeScript (`tsc -b`), and Vite production build.

---

## Entry 12 — 2026-12-17 | Phase 11: Final Engineering, Documentation & Portfolio Release

### 1. What Was Implemented
- **Standardized Autoencoder Calibration Persistence (`scripts/run_autoencoder.py`, `scripts/audit_registry.py`, `src/spacecraft_ai/services/inference_service.py`)**: Persisted validation-only `feature_error_center` and `feature_error_scale` in both `calibration.json` and `registry.json` (`calibration_config`), backfilled all 8 registered `lstm_autoencoder` models, and added dimension/finiteness/positive-scale validation with `calibration.json` backward-compatibility fallback.
- **Model Registry & Batch Eval Audits (`scripts/audit_registry.py`, `scripts/run_batch_eval.py`, `reports/final/registry_audit.json`)**: Verified **32/32** registered models across all 4 families (SHA-256, lazy loading, inference compatibility, and `standardized_all`), added per-channel failure recovery to `run_batch_eval.py`, and smoke-tested `P-1` and `S-1`.
- **Final Release Report & Docs (`reports/final/PROJECT_RELEASE_REPORT.md`, `docs/PROJECT_MASTERY_GUIDE.md`, `README.md`)**: Completed the 24-component engineering guide, final release report, and Git readiness check.

### 2. Verification
- `ruff check src tests scripts`: **All checks passed**.
- `pytest`: **61 passed, 0 failed**.
- `vitest run`: **5 passed**; `tsc -b && vite build`: **succeeded**.
- Live 6-route browser E2E against `uvicorn` + `vite`: **0 console errors, 0 HTTP 4xx/5xx errors**.
