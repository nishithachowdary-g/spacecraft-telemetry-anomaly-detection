# SPACECRAFT AI

**Intelligent Spacecraft Telemetry Anomaly Detection & Monitoring Platform** built on authentic NASA **SMAP** (Soil Moisture Active Passive satellite) and **MSL** (Mars Science Laboratory / *Curiosity* rover) telemetry.

Engineered for **₹0 budget**, **CPU-only PyTorch**, **Windows + Python 3.12**, and **8 GB RAM**, combining leakage-safe time-series ML, FastAPI + SQLite serving, and a Deep Space 3D React + Three.js + GSAP + Plotly monitoring interface.

---

## Problem Statement

Spacecraft missions transmit continuous multivariate telemetry alongside discrete command vectors. Static out-of-limits alarms fail on **contextual anomalies** (values within nominal bounds that violate temporal or command-driven dynamics) and generate excessive false alarms at scale. SPACECRAFT AI compares statistical, tree-based, and deep sequence detectors under a unified, leakage-safe evaluation engine and serves verified models through a bounded-memory REST API and interactive dashboard.

---

## Key Features

- **Idempotent Data Pipeline**: Streaming dataset acquisition, ZIP CRC & path-traversal protection, channel-by-channel validation, and JSON inventory reporting (`scripts/download_data.py`).
- **Leakage-Safe Preprocessing & Causal Features**: Per-channel `float32` scaling fit strictly on chronological training splits, lazy `SlidingWindowSequence` batching, and causal rolling/lag features (`src/spacecraft_ai/preprocessing/`).
- **7 Evaluated Anomaly Detectors**:
  - Statistical Baselines: `ZScoreDetector` (`standard` & `robust`), causal `RollingIQRDetector`, causal `EWMADetector`
  - Classical ML: `IsolationForestDetector` (scikit-learn on causal features, validation-only quantile calibration)
  - Deep Learning (CPU PyTorch): `LSTMForecaster` + Telemanom-inspired nonparametric dynamic thresholding, and `LSTMAutoencoder` with overlapping-window error averaging & validation `robust_mad` calibration
- **Segment-Aware Evaluation Engine**: Pointwise and interval-overlap event metrics with Micro/Macro aggregation and explicit union merging of the duplicate `P-2` ground-truth intervals (`src/spacecraft_ai/evaluation/`).
- **Unified Model Registry & Bounded Serving**: SHA-256 artifact verification, protocol-locked `best_model()`, thread-safe `LRUModelCache(max_size=4)`, causal post-processing, and SQLite ACID persistence.
- **Deep Space 3D Frontend**: React 18 + TypeScript + Tailwind CSS v4 + Three.js (procedural planet, Fresnel atmosphere, orbiting satellite, starfield, WebGL fallback) + GSAP ScrollTrigger choreography + Plotly interactive charts across 6 routes.

---

## Architecture Overview

```text
+-------------------------------------------------------------------------+
|                   React 18 + TypeScript + Three.js + GSAP               |
|         (Overview | Explorer | Detection | Registry | History | Health) |
+------------------------------------+------------------------------------+
                                     | HTTP / JSON (CORS + Optional X-API-Key)
                                     v
+-------------------------------------------------------------------------+
|                       FastAPI Backend (uvicorn)                         |
|  Routes: /health  /channels  /models  /telemetry  /predict  /predictions|
+------------------+----------------------------------+-------------------+
                   |                                  |
                   v                                  v
+----------------------------------+  +-----------------------------------+
|      InferenceService            |  |      SQLite Persistence (v1)      |
|  - LRUModelCache (max 4 models)  |  |  - channels                       |
|  - torch.inference_mode()        |  |  - inference_runs                 |
|  - Causal EWMA + Gap Merge       |  |  - anomaly_detections (FKs)       |
+------------------+---------------+  +-----------------------------------+
                   |
                   v
+-------------------------------------------------------------------------+
|                ModelRegistry (SHA-256 Verified JSON)                    |
|     artifacts/models/{lstm_forecaster,lstm_autoencoder}/<chan_id>/      |
+-------------------------------------------------------------------------+
```

---

## Dataset Provenance & Limitations

- **Original Research**: Hundman et al., *"Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding"* (NASA JPL / Caltech, ACM SIGKDD 2018) and [`khundman/telemanom`](https://github.com/khundman/telemanom).
- **Acquisition**:
  - `labeled_anomalies.csv` is fetched directly from `khundman/telemanom`.
  - Because the legacy S3 bucket (`s3-us-west-2.amazonaws.com/telemanom/data.zip`) returns `403 Forbidden`, `scripts/download_data.py` falls back to the Telemanom-recommended Kaggle mirror (`patrickfleith/nasa-anomaly-detection-dataset-smap-msl`).
- **Verified Statistics**:
  - **82** CSV rows (**81** unique channels due to duplicate `P-2` rows; merged into **104** evaluation events: `68` SMAP, `36` MSL).
  - **SMAP**: 55 rows (54 unique), 25 features (`col 0` telemetry + 24 one-hot commands).
  - **MSL**: 27 channels, 55 features (`col 0` telemetry + 54 one-hot commands).
  - **14** channels have constant (`std == 0`) training streams (guarded during scaling).

---

## Verified 8-Channel Benchmark Results

Evaluated on `P-1, S-1, E-1, P-2, M-6, M-1, T-4, F-7` with chronological `85%/15%` train/val split and `P-2` union merging:

| Model | Eval Steps | Runtime (s) | PW Micro F1 | Event Micro P | Event Micro R | Event Micro F1 | Micro FA / 1k |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lstm_forecaster` | 43,358 | 432.64 | 0.1772 | **0.6000** | 0.4615 | **0.5217** | **0.092** |
| `lstm_autoencoder` | 44,158 | 133.33 | 0.2808 | 0.0891 | **0.9231** | 0.1625 | 48.394 |
| `isolation_forest` | 44,006 | 3.66 | **0.3668** | 0.0221 | 0.7692 | 0.0429 | 10.067 |
| `ewma` | 43,998 | 0.26 | 0.3235 | 0.0167 | **0.9231** | 0.0328 | 16.046 |
| `zscore_robust` | 44,158 | 0.01 | 0.3088 | 0.0156 | 0.3077 | 0.0297 | 5.707 |
| `zscore_standard` | 44,158 | 0.01 | 0.3195 | 0.0124 | 0.2308 | 0.0235 | 5.412 |
| `rolling_iqr` | 43,766 | 0.19 | 0.0490 | 0.0051 | 0.7692 | 0.0102 | 44.190 |

> **Evaluation Caveat**: These 8-channel results do not automatically generalize to all 81 channels. `lstm_forecaster` used Telemanom dynamic thresholding on prediction errors, whereas `lstm_autoencoder` used raw pointwise `robust_mad` validation thresholding (producing high recall `12/13` but fragmented intervals prior to Phase 06 post-processing).

---

## Setup & Local Execution (Windows + Python 3.12)

### 1. Python Environment
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

### 2. Optional: Download Dataset & Run Pipelines
```powershell
.\.venv\Scripts\python.exe scripts/download_data.py
.\.venv\Scripts\python.exe scripts/run_eda.py
.\.venv\Scripts\python.exe scripts/run_baselines.py --all-channels
.\.venv\Scripts\python.exe scripts/run_lstm.py
.\.venv\Scripts\python.exe scripts/run_autoencoder.py
```

### 3. Frontend Setup
```powershell
npm --prefix frontend install
```

### 4. Start Backend & Frontend (PowerShell 5.1)
```powershell
.\scripts\ps\start_backend.ps1
.\scripts\ps\start_frontend.ps1
# Or launch both together:
.\scripts\ps\start_dev.ps1
```
- Backend API & OpenAPI docs: `http://127.0.0.1:8000/docs`
- Frontend Deep Space UI: `http://localhost:5173`

---

## Testing & CI

```powershell
# Python lint & tests
.\.venv\Scripts\python.exe -m ruff check src tests scripts
.\.venv\Scripts\python.exe -m pytest

# Frontend unit tests & production build
npm --prefix frontend test
npm --prefix frontend run build
```

GitHub Actions CI (`.github/workflows/ci.yml`) automatically runs Ruff, Pytest, Vitest, TypeScript checks, and Vite production builds on pushes and PRs to `main`.

---

## Known Limitations

- Only the 8-channel benchmark subset has trained deep-learning checkpoints registered by default; training all 81 channels on CPU takes ~60–75 minutes for forecasting.
- Optional `X-API-Key` protection (`SPACECRAFT_API_KEY`) is disabled when unset for local development; set `SPACECRAFT_API_KEY` before exposing POST endpoints beyond localhost.
- `plotly.js-dist-min` (~4.9 MB) is a large client charting dependency, isolated into its own Vite chunk.

---

## Phase 09 Benchmark Summary (8 Labelled Channels, CPU-Only)

Reproducible 8-channel (`P-1, S-1, E-1, P-2, M-6, M-1, T-4, F-7`) comparison generated by `scripts/run_phase09.py` (`reports/phase09/phase09_comparison.csv`), with **32 models** registered across all 4 families (`statistical`, `isolation_forest`, `lstm_forecaster`, `lstm_autoencoder`):

| Model | Pw Micro F1 | Event Micro F1 | Event Macro F1 | Events Detected | FA / 1k Steps | Infer Time (s) |
|---|---|---|---|---|---|---|
| `zscore_robust` | 0.3088 | 0.3907 | 0.3565 | 4 / 13 | 2.69 | 0.0124 |
| `rolling_iqr` | 0.0490 | 0.0955 | 0.2476 | 10 / 13 | 42.16 | 0.2442 |
| `ewma` | 0.3235 | 0.1988 | 0.3072 | 12 / 13 | 14.50 | 1.5696 |
| `isolation_forest` | 0.3668 | 0.2064 | 0.1760 | 10 / 13 | 9.07 | 1.2975 |
| `lstm_forecaster` | 0.1772 | 0.5217 | 0.6000 | 6 / 13 | 0.09 | 21.5610 |
| `lstm_ae__target_col` | 0.2808 | 0.1625 | 0.3247 | 12 / 13 | 48.39 | 11.9711 |
| `lstm_ae__standardized_all` | 0.2614 | 0.1554 | 0.1852 | **13 / 13** | 62.55 | 12.3580 |
| `lstm_ae__target_col_postproc` | 0.2902 | 0.1335 | 0.2893 | 11 / 13 | 13.34 | 12.0311 |

---

## Phase 10 — Deployment Strategy & Operational Engineering (₹0 Budget)

### Free Hosting Evaluation & Architectural Trade-Offs
- **Frontend (`frontend/`)**: Static Vite/React bundle deployable for ₹0 via GitHub Pages (`.github/workflows/deploy-pages.yml`, manual `workflow_dispatch`), configured at build time via `VITE_API_BASE_URL` (`frontend/.env.example`) with zero API secrets in client code.
- **Backend (`src/spacecraft_ai/api/`)**: Optional `Dockerfile` (`python:3.12-slim`, CPU PyTorch) and `render.yaml` blueprint for Render's free tier. **Free-tier limitations**: Render's free tier provides 512 MB RAM (requiring `SPACECRAFT_MAX_CACHED_MODELS=1`), sleeps after 15 minutes of inactivity, and uses an **ephemeral filesystem** (SQLite history and untracked weights reset on container restart). Consequently, local Windows PowerShell execution (`scripts/ps/start_dev.ps1`) remains the primary persistent deployment for full 82-channel telemetry and SQLite history.
- **Optional 81-Channel Batch Evaluation**: Run `.\.venv\Scripts\python.exe scripts/run_batch_eval.py --offset 0 --max-channels 10` for bounded, checkpoint-resumable CPU baseline evaluation (`reports/batch_eval/`) without altering `artifacts/registry/registry.json`.

---

## Phase 11 — Final Portfolio Release & Audit

- **Registry Audit (`scripts/audit_registry.py`)**: **32 / 32** models verified across all 4 families (`statistical`, `isolation_forest`, `lstm_forecaster`, `lstm_autoencoder`), including validation-only `feature_error_center` / `feature_error_scale` for live `standardized_all` autoencoder inference.
- **Final Release Report**: See [PROJECT_RELEASE_REPORT.md](reports/final/PROJECT_RELEASE_REPORT.md).
- **Testing**: `61` Pytest tests, Ruff lint checks, `5` Vitest tests, `tsc -b && vite build`, and live 6-route browser E2E verification all passed locally. (Remote GitHub Actions execution requires pushing to GitHub.)
