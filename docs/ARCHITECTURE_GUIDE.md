# Architecture Guide — SPACECRAFT AI

## 1. Architectural Philosophy

**SPACECRAFT AI** is designed as a **Modular Monolith** optimized for:
- **Zero budget (₹0)** using 100% free and open-source tools.
- **CPU-only execution on 8 GB RAM** (Windows + Python 3.12).
- **Clear separation of concerns** so ML pipelines, REST API, persistence, and frontend can be developed and tested independently without microservice overhead (no message brokers, no Kubernetes, no distributed object stores).

```
+-----------------------------------------------------------------------+
|                        SPACECRAFT AI PLATFORM                         |
|                                                                       |
|  +-------------------+        +------------------------------------+  |
|  |   React + Vite    | HTTP/  |          FastAPI Backend           |  |
|  |  Frontend (SPA)   | JSON   |  (Routers, Pydantic Schemas, DI)   |  |
|  |  Plotly Charts    +------->+                                    |  |
|  +-------------------+        +---------+----------------+---------+  |
|                                         |                |            |
|                                         v                v            |
|  +----------------------------------+  +---------------------------+  |
|  |        Core ML & Data Engine     |  |    SQLite Persistence     |  |
|  |  1. Acquisition & Validation     |  |  - Channel metadata       |  |
|  |  2. Preprocessing & Features     |  |  - Model registry/runs    |  |
|  |  3. Baselines / IsoForest / LSTM |  |  - Threshold configs      |  |
|  |  4. Dynamic Thresholding & Eval  |  |  - Detected anomalies     |  |
|  |  5. Inference Service            |  |  - Inference history      |  |
|  +----------------+-----------------+  +---------------------------+  |
|                   |                                                   |
|                   v                                                   |
|  +-----------------------------------------------------------------+  |
|  |                 Local Filesystem Storage                        |  |
|  |  data/raw/ (.npy, csv) | data/processed/ | models/artifacts/    |  |
|  +-----------------------------------------------------------------+  |
+-----------------------------------------------------------------------+
```

---

## 2. Dataset Provenance & Structure (NASA SMAP & MSL)

- **Primary Research Paper**: *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding* (Hundman et al., NASA JPL / Caltech, ACM SIGKDD 2018).
- **Official Codebase**: `khundman/telemanom` (Caltech permissive open-source / Apache-2.0-compatible license).
- **Official Free Acquisition**:
  - Telemetry arrays: `https://s3-us-west-2.amazonaws.com/telemanom/data.zip` (~85.9 MB).
  - Ground-truth labels: `https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv`.
  - *Note*: These are the original NASA JPL Telemanom sources; third-party Kaggle/HuggingFace copies are mirrors and should not be treated as primary.
- **Dataset Scale**:
  - **SMAP** (Soil Moisture Active Passive satellite): **55** channels, **69** anomaly sequences (43 point, 26 contextual), **429,735** test values.
  - **MSL** (Mars Science Laboratory / Curiosity rover): **27** channels, **36** anomaly sequences (19 point, 17 contextual), **66,709** test values.
  - **Total**: **82** channels, **105** expert-labeled anomaly sequences, **496,444** evaluated values.
- **Format**: Per-channel `train/<channel_id>.npy` and `test/<channel_id>.npy` arrays of shape `(n_timesteps, n_features)`, where column `0` is the continuous telemetry value and remaining columns are one-hot encoded spacecraft command vectors. `labeled_anomalies.csv` maps `chan_id`, `spacecraft`, `anomaly_sequences` (start/end index pairs), `class` (`point` / `contextual`), and `num_values`.

---

## 3. All 19 System Components & Communication

| # | Component | Responsibility | Inputs / Outputs | Independent Dev? |
|---|---|---|---|---|
| 1 | **Data Acquisition** | Idempotent download & checksum/file verification of `data.zip` and `labeled_anomalies.csv` | URLs → `data/raw/` | Yes (CLI script) |
| 2 | **Data Ingestion** | Load `.npy` arrays and parse `labeled_anomalies.csv` into typed channel manifests | `data/raw/` → `ChannelDataset` objects | Yes (Python module) |
| 3 | **Data Validation** | Verify array shapes, `NaN`/`Inf` checks, dtype, non-empty streams, label index bounds | Raw arrays → Validation report / exceptions | Yes (Python module) |
| 4 | **Preprocessing** | Train-only scaling (MinMax/Standard), sliding-window sequence generation `(N, window, features)` | Validated arrays → `data/processed/` or lazy generators | Yes (Python module) |
| 5 | **Feature Engineering** | Rolling stats (mean, std, diff, EWMA) for tabular models (Isolation Forest); command-feature selection | Scaled series → Feature matrices | Yes (Python module) |
| 6 | **Exploratory Analysis** | Channel statistics, stationarity/variance checks, anomaly class distribution, sample plots | `data/raw/` → Notebooks / summary JSON | Yes (Jupyter + helper) |
| 7 | **Statistical Baselines** | Z-score, rolling Z-score, IQR, EWMA residual detectors (fast, interpretable baselines) | Scaled series → Anomaly scores | Yes (Model interface) |
| 8 | **Isolation Forest** | Tree-based multivariate outlier detection on engineered lag/rolling features | Feature matrix → Anomaly scores | Yes (Model interface) |
| 9 | **LSTM Forecaster** | Multi-step telemetry predictor (`khundman/telemanom` paradigm) + nonparametric dynamic thresholding | Sequences → Prediction errors & scores | Yes (Model interface) |
| 10 | **LSTM Autoencoder** | Sequence reconstruction model for channels with weak command-driven predictability | Sequences → Reconstruction MSE & scores | Yes (Model interface) |
| 11 | **Evaluation** | Point-wise & event/segment-based Precision, Recall, F1, false-alarm rate, latency | Predicted intervals vs `labeled_anomalies.csv` | Yes (Eval module) |
| 12 | **Model Management** | Save/load weights (`.pt`, `.joblib`), scalers, hyperparameters, and metrics manifest | Trained models ↔ `models/artifacts/` + SQLite | Yes (Registry module) |
| 13 | **Inference** | Load registered model + scaler, score new/replay telemetry windows, apply configured threshold | Telemetry window → Score, `is_anomaly`, severity | Depends on 4, 12 |
| 14 | **Backend (FastAPI)** | REST endpoints for channels, telemetry slices, model runs, inference, threshold tuning | HTTP/JSON ↔ Inference + Persistence | Depends on 12, 13, 16 |
| 15 | **Frontend (React)** | Interactive dashboard: channel selector, telemetry + anomaly overlay charts, model comparison | HTTP/JSON ↔ FastAPI | Yes (via OpenAPI contract) |
| 16 | **Persistence (SQLite)** | Lightweight relational store for channel metadata, experiment runs, anomaly events, thresholds | SQLAlchemy / sqlite3 ↔ `spacecraft.db` | Yes (Schema + DAO) |
| 17 | **Testing** | Unit tests (validation, windowing, metrics), API integration tests, synthetic smoke tests | `tests/` via `pytest` | Continuous per phase |
| 18 | **Deployment** | Local reproducible startup scripts (`uvicorn` + Vite build), optional Dockerfile when Docker available | Repo → Local/free-tier runtime | Late phase |
| 19 | **Monitoring** | Structured JSON/console logging, inference latency tracking, threshold drift / alert counts | App logs + `/health` + `/metrics` summary | Integrated in Backend |

### Component Communication Pattern
- **ML Pipeline ↔ Storage**: Python modules communicate via typed dataclasses/Pydantic models and read/write `data/` and `models/artifacts/` on disk. No long-running ML daemon is required during training.
- **Backend ↔ ML Engine**: FastAPI imports the `src/spacecraft_ai` package directly (in-process modular monolith) and caches loaded inference models in an LRU cache (bounded to protect 8 GB RAM).
- **Backend ↔ Frontend**: Strict REST/JSON contract documented automatically by FastAPI's OpenAPI (`/docs`). Frontend is a decoupled SPA in `frontend/` that talks only to `/api/v1/*`.

---

## 4. Repository Structure

```text
spacecraft-telemetry-anomaly-detection/
├── .github/
│   └── workflows/              # GitHub Actions CI (lint + pytest)
├── data/
│   ├── raw/                    # Ignored by git; SMAP/MSL .npy & labeled_anomalies.csv
│   └── processed/              # Ignored by git; cached windows/scalers if needed
├── docs/                       # Mandatory learning & architecture documentation (9 guides)
├── experiments/
│   └── runs/                   # Ignored by git; experiment outputs/plots
├── frontend/                   # React + TypeScript + Tailwind + Plotly SPA
├── models/
│   └── artifacts/              # Ignored by git; saved .pt, .joblib, scaler & config JSON
├── notebooks/                  # Exploratory data analysis (EDA) & prototyping notebooks
├── scripts/                    # CLI utilities (download_data.py, train.py, evaluate.py)
├── src/
│   └── spacecraft_ai/          # Core Python package (modular monolith)
│       ├── config/             # Settings, paths, logging setup
│       ├── data/               # Acquisition, ingestion, validation, preprocessing, features
│       ├── models/             # Statistical, Isolation Forest, LSTM, LSTM-AE, thresholding
│       ├── evaluation/         # Segment-aware & point-wise metrics
│       ├── registry/           # Model artifact save/load & metadata tracking
│       ├── inference/          # Scoring pipeline & LRU model cache
│       ├── persistence/        # SQLite schema & repositories
│       └── api/                # FastAPI app, routers, schemas
├── tests/                      # Unit, integration, and API tests (pytest)
├── .env.example                # Safe template for environment config
├── .gitignore                  # Excludes data, artifacts, venvs, DBs, node_modules
├── pyproject.toml              # Project metadata, dependencies, ruff/pytest config
└── README.md                   # Project overview & quickstart
```

---

## 5. Phased Development Roadmap

| Phase | Name | Objectives | Key Deliverables | Testing & Acceptance | Learning Outcomes & Doc Updates |
|---|---|---|---|---|---|
| **0** | **Foundation & Architecture** *(Current)* | Inspect repo, research SMAP/MSL, design architecture & standards | `.gitignore`, 9 `docs/*.md` files | Verify all docs & git cleanliness | System architecture, NASA Telemanom provenance; initial `PROJECT_LEARNING_JOURNAL.md` |
| **1** | **Environment & Data Acquisition** | Setup Python 3.12 venv, download & validate SMAP/MSL | `pyproject.toml`, `scripts/download_data.py`, `data/` ingestion & validation | `pytest` on schema, shapes, NaN/bounds; 82 channels verified | `numpy` `.npy` format, data validation, reproducible Python packaging; update Walkthrough & Journal |
| **2** | **EDA & Preprocessing** | Explore channels, build train-only scalers & sliding windows | `notebooks/01_eda.ipynb`, `preprocessing.py`, `features.py` | Unit tests for zero data leakage & window shapes | Point vs contextual anomalies, time-series windowing; update ML Concepts & Journal |
| **3** | **Baselines & Evaluation Engine** | Build segment-aware evaluator + statistical & Isolation Forest baselines | `evaluation/`, `statistical.py`, `isolation_forest.py` | Unit tests for event-based F1 & baseline smoke tests | Precision/Recall on intervals, tree-based outlier detection; update Journal & Interview Prep |
| **4** | **LSTM & Dynamic Thresholding** *(Completed)* | Implement CPU-friendly PyTorch LSTM forecaster + EVT/nonparametric thresholding | `models/lstm_forecaster.py`, `training/`, `detection/`, `scripts/run_lstm.py` | 37 tests passing (`test_lstm_model.py`, `test_dynamic_thresholding.py`, `test_phase04_lstm.py`), 8-channel CPU benchmark | PyTorch `nn.LSTM`, BPTT, early stopping, dynamic thresholding; updated Journal & ML Concepts |
| **5** | **LSTM Autoencoder & Model Registry** *(Completed)* | Add LSTM-AE where justified; unified model comparison & artifact registry | `models/lstm_autoencoder.py`, `registry/`, `autoencoder_trainer.py`, `scripts/run_autoencoder.py` | 43 tests passing, SHA-256 registry integrity, fair 7-model comparison | Reconstruction scoring, validation calibration, registry design; updated all docs |
| **6** | **Persistence, Inference & FastAPI** *(Completed)* | Build SQLite schema, LRU inference service, and REST API | `persistence/`, `services/`, `api/`, `scripts/run_api.py` | 50 tests passing, live `uvicorn` E2E verified, bounded LRU cache | SQLite FKs/transactions, FastAPI DI, LRU serving; updated all docs |
| **7** | **Frontend Dashboard** *(Completed)* | Build React + TypeScript + Tailwind + Plotly telemetry monitoring UI | `frontend/`, `GET /channels/{id}/telemetry` | 5 Vitest + 51 Pytest passing, `vite build` green, live 6-page browser E2E verified | React/TS/Tailwind/Plotly SPA, centralized Fetch API client; updated all docs |
| **8** | **CI/CD, Hardening & Deployment** *(Completed)* | Add GitHub Actions CI, API security hardening, PS 5.1 scripts, final docs | `.github/workflows/ci.yml`, `.env.example`, `scripts/ps/*.ps1`, `README.md` | Full `pytest` + `ruff` + `vitest` + `vite build` + YAML/PS1 checks | CI/CD, API hardening, deployment readiness; finalized all docs |
| **9** | **Advanced ML Eval & Optimization** *(Completed)* | Multi-feature AE scoring, temporal alignment audit, 4-family registry & benchmark | `autoencoder_trainer.py`, `postprocessing.py`, `baselines/serialization.py`, `scripts/run_phase09.py`, `reports/phase09/*` | **59 Pytest passed**, Ruff clean, 32 models registered across 4 families | Standardized AE scoring, EWMA tail decay vs rolling median, 4-family serving; updated all docs |
| **10** | **Production Deployment & Ops** *(Completed)* | Lifespan shutdown, `/health` ops telemetry, UI ML controls, batch eval CLI, free deploy templates | `main.py`, `health.py`, `AnomalyDetectionPage.tsx`, `SystemHealthPage.tsx`, `run_batch_eval.py`, `Dockerfile`, `render.yaml`, `deploy-pages.yml` | **60 Pytest + 5 Vitest + tsc/vite build + Ruff green** | Free-tier persistence limits, graceful shutdown, operational monitoring; updated all docs |
