# Project Mastery Guide — SPACECRAFT AI

> **Purpose**: A complete beginner-to-advanced engineering reference for **SPACECRAFT AI**. Explains every subsystem, how data flows end-to-end, why each design decision was made, and how to articulate the architecture in technical interviews.

---

## 1. End-to-End Architecture & Data Flow

```text
[1] NASA SMAP/MSL (.npy + labeled_anomalies.csv)
        │  scripts/download_data.py (streaming + CRC + path-traversal guard)
        ▼
[2] Validation & Inventory (src/spacecraft_ai/data/)
        │  1 channel at a time, float32, NaN/Inf & interval bounds checks
        ▼
[3] Preprocessing & Features (src/spacecraft_ai/preprocessing/)
        │  Chronological 85/15 split → train-only ChannelPreprocessor → lazy windows / causal features
        ▼
[4] Models & Thresholding (baselines/ | models/ | training/ | detection/)
        │  Z-Score, Rolling IQR, EWMA, Isolation Forest, LSTM Forecaster, LSTM Autoencoder
        ▼
[5] Evaluation & Registry (evaluation/ | registry/)
        │  Pointwise & segment-overlap event metrics (P-2 union) → SHA-256 JSON ModelRegistry
        ▼
[6] Serving & Persistence (services/ | persistence/ | api/)
        │  LRUModelCache(max=4) → torch.inference_mode() → causal post-processing → SQLite v1 → FastAPI
        ▼
[7] Deep Space 3D Frontend (frontend/)
           Three.js + GSAP ScrollTrigger + React 18 + TypeScript + Tailwind v4 + Plotly
```

---

## 2. Subsystem Deep Dives

### 2.1 Data Acquisition, Validation & Provenance (`src/spacecraft_ai/data/`)
- **Why**: Real spacecraft data (`85.9 MB` archive) must be acquired safely without loading the archive into RAM or trusting ZIP member paths.
- **How**: `download_data.py` streams into `.part` files, verifies ZIP CRCs (`testzip()`), blocks `../` path traversal (`_resolve_safe_target`), and validates one channel at a time (`float32`).
- **Key Quirk**: `labeled_anomalies.csv` contains duplicate `P-2` rows and unquoted `[point, contextual]` class lists; `T-10.npy` exists in the archive without CSV labels.

### 2.2 Leakage-Safe Preprocessing & Sliding Windows (`src/spacecraft_ai/preprocessing/`)
- **Why**: Fitting a scaler on test data or shuffling time-series leaks future anomalies into training.
- **How**: `split_train_validation` splits chronologically (`85%` train, `15%` val). `ChannelPreprocessor` fits `RobustScaler` (with `std == 0` guard for 14 constant channels like `M-6`) strictly on `tr_split` and leaves binary `{0, 1}` command columns unscaled.
- **Lazy Windowing**: `SlidingWindowSequence` and `AutoencoderWindowSequence` slice `arr[start:end]` on demand in `float32` instead of materializing gigabytes of 3D arrays on 8 GB RAM.

### 2.3 Statistical Baselines & Isolation Forest (`src/spacecraft_ai/baselines/`)
- **Z-Score (`standard` / `robust`)**: Fast pointwise baseline ($O(1)$ per step); great on sharp spikes, blind to temporal context.
- **Rolling IQR & EWMA**: Causal trailing detectors with explicit `valid_mask` warm-up exclusion so warm-up steps are never silently counted as normal.
- **Isolation Forest**: Trained on causal rolling/lag features (`extract_causal_features`); scores `-score_samples(X)` so higher = more anomalous; threshold calibrated on validation quantiles only.

### 2.4 LSTM Forecaster & Nonparametric Dynamic Thresholding (`models/`, `training/`, `detection/`)
- **LSTM Forecaster**: 2-layer `nn.LSTM(hidden_dim=64)` reads `(B, 100, F)` and predicts `horizon=1` via `nn.Linear(64, 1)`. Trained with `MSELoss`, `Adam`, `clip_grad_norm_(1.0)`, and validation early stopping.
- **Dynamic Thresholding**: Smooths residuals causally via EWMA, searches $\epsilon = \mu + z\sigma$ maximizing $(\Delta\mu + \Delta\sigma)/(|e_a| + |E_{seq}|^2)$, and applies Telemanom `p=0.13` peak-drop pruning. Achieved `0.5217` Event Micro F1 and `0.092` FA/1k on the 8-channel benchmark.

### 2.5 LSTM Autoencoder & Model Registry (`models/lstm_autoencoder.py`, `registry/`)
- **LSTM Autoencoder**: Encodes `(B, 50, F)` into latent `z` `(B, 16)` and decodes back to `(B, 50, F)`. `reconstruct_and_score` averages overlapping window squared errors per timestep. Calibrated strictly on validation errors via `robust_mad`.
- **ModelRegistry**: Stores `ModelRecord` metadata in `artifacts/registry/registry.json`, verifies SHA-256 checksums before loading (`weights_only=True`), and enforces matching `evaluation_protocol` in `best_model()`.

### 2.6 Persistence, Inference Service & FastAPI (`persistence/`, `services/`, `api/`)
- **SQLite v1**: `channels`, `inference_runs`, `anomaly_detections`, `schema_version` with foreign keys, WAL mode, and atomic transactions.
- **LRUModelCache**: Bounds memory to `max_size=4` models with per-`model_id` load locks and `gc.collect()` on eviction.
- **Post-Processing**: Causal EWMA + gap merging (`merge_gap=2`) + minimum segment length (`min_segment_length=3`) reduces raw Autoencoder fragmentation while preserving `raw_scores` and `raw_predictions`.
- **FastAPI Hardening**: Sync `def` `/predict` route executes in AnyIO threadpool, Pydantic v2 bounds sequences (`<= 20,000`), security headers middleware, `5 MB` body limit (`413`), and optional `X-API-Key` guard (`401`).

### 2.7 Deep Space 3D Frontend (`frontend/`)
- **Three.js (`SpaceCanvas.tsx`)**: Procedural planet + geodesic wireframe + Fresnel steel-blue atmosphere + orbiting satellite + 900 stars + 240 dust particles, with WebGL fallback and `prefers-reduced-motion` static mode.
- **GSAP ScrollTrigger (`useScrollChoreography.ts`)**: Perspective 3D card entrances, staggered reveals, and parallax depth layers inside `gsap.matchMedia()`.

---

## 3. Engineering Standards Summary

- **Style & Types**: PEP 8 via `ruff`, strict TypeScript (`tsc -b`), Pydantic v2 schemas.
- **Testing**: `pytest` (unit + integration), `vitest` + Testing Library, live browser E2E.
- **CI/CD**: `.github/workflows/ci.yml` runs `ruff`, `pytest`, `vitest`, `tsc -b`, and `vite build` on every push/PR to `main`.

---

## 4. Learning Mastery Tracker

> **Honest Assessment**: Concepts implemented by AI are marked `Encountered` or `Understood` until you personally review, modify, and practice them independently.

| Concept | Phase | Status | What to Practice Next |
|---|---|---|---|
| Modular Monolith & 8 GB RAM Strategy | 00 | Understood | Trace `AppContainer` DI wiring |
| Safe ZIP Extraction & Path Traversal | 01 | Understood | Review `_resolve_safe_target` in `archive.py` |
| Channel-by-Channel Validation & `float32` | 01 | Understood | Inspect `validation.py` |
| EDA & Train-vs-Test Shift Inspection | 02 | Understood | Review `reports/eda/*.png` |
| Leakage-Safe Per-Channel Scaling | 02 | Practiced | Review `ChannelPreprocessor.fit()` |
| Lazy Sliding Windows & Causal Features | 02 | Encountered | Trace `SlidingWindowSequence` & `extract_causal_features` |
| Pointwise vs. Event-Level Evaluation & `P-2` Union | 03 | Understood | Review `evaluation/metrics.py` |
| Statistical Baselines & Isolation Forest | 03 | Encountered | Compare `baseline_per_channel.csv` |
| PyTorch CPU `nn.LSTM`, BPTT & Early Stopping | 04 | Encountered | Trace `train_channel_forecaster` |
| Telemanom Dynamic Thresholding (`p=0.13`) | 04 | Encountered | Step through `DynamicThresholder.apply` |
| LSTM Autoencoder & Overlapping Scoring | 05 | Encountered | Trace `reconstruct_and_score` |
| ModelRegistry & SHA-256 Verification | 05 | Encountered | Review `model_registry.py` |
| SQLite FKs, Transactions & LRU Serving | 06 | Encountered | Trace `InferenceService.run_inference` |
| FastAPI Security, Three.js & GSAP ScrollTrigger | 07–08 | Encountered | Review `main.py`, `SpaceCanvas.tsx`, `useScrollChoreography.ts` |
| Multi-Feature AE Scoring & EWMA Tail Decay | 09 | Understood | Inspect `reports/phase09/phase09_comparison.csv` & `test_phase09_ml.py` |
| 4-Family Registry & Serialization | 09 | Understood | Review `baselines/serialization.py` & `ModelRegistry.load_artifact()` |
| Lifespan Shutdown & Operational `/health` Telemetry | 10 | Understood | Inspect `main.py` lifespan & `routes/health.py` |
| Free-Tier Deployment Trade-Offs (Ephemeral Disk / 512 MB) | 10 | Understood | Review `render.yaml`, `Dockerfile`, `.github/workflows/deploy-pages.yml` |

---

## 5. Complete 24-Component End-to-End Engineering Map (Phases 00–11)

| # | Component | Purpose & How It Works | Primary Implementation |
|---|---|---|---|
| 1 | Problem Definition | Unsupervised/semi-supervised anomaly detection on spacecraft telemetry | `docs/ARCHITECTURE_GUIDE.md` |
| 2 | Dataset Acquisition | Streaming download, safe ZIP extraction (path-traversal guard), inventory | `scripts/download_data.py`, `src/spacecraft_ai/data/archive.py` |
| 3 | Exploratory Data Analysis | Memory-safe channel stats, shift inspection, Matplotlib diagnostics | `src/spacecraft_ai/eda/`, `scripts/run_eda.py` |
| 4 | Data Preprocessing | Train-only `ChannelPreprocessor`, chronological 85/15 split, `float32` | `src/spacecraft_ai/preprocessing/scaling.py` |
| 5 | Statistical Baselines | Train-only `ZScoreDetector` (`standard`/`robust`), `RollingIQR`, `EWMA` | `src/spacecraft_ai/baselines/statistical.py` |
| 6 | Isolation Forest | Causal rolling/lag features + sklearn Isolation Forest + val quantile calibration | `src/spacecraft_ai/baselines/isolation_forest.py` |
| 7 | LSTM Forecasting | CPU `nn.LSTM` next-step forecaster + early stopping + gradient clipping | `src/spacecraft_ai/models/lstm_forecaster.py`, `training/trainer.py` |
| 8 | LSTM Autoencoder | Encoder-latent-decoder sequence reconstruction model (`float32` CPU) | `src/spacecraft_ai/models/lstm_autoencoder.py`, `training/autoencoder_trainer.py` |
| 9 | Reconstruction Error | Overlapping-window MSE averaged per exact timestep (`error_sum / count`) | `reconstruct_and_score()` in `autoencoder_trainer.py` |
| 10 | Multi-Feature Scoring | `target_col`, `mean_all`, `standardized_all` (train/val MAD), `weighted_target_cmd` | `fit_feature_error_stats()`, `reconstruct_and_score()` |
| 11 | Dynamic Thresholding | Telemanom-inspired nonparametric thresholding with `p=0.13` pruning | `src/spacecraft_ai/detection/dynamic_threshold.py` |
| 12 | Temporal Post-Processing | `none` / `rolling_median` / `ewma` smoothing + gap merge + min segment length | `src/spacecraft_ai/services/postprocessing.py` |
| 13 | Evaluation Metrics | Pointwise + event-level metrics, `P-2` union deduplication, macro/micro | `src/spacecraft_ai/evaluation/metrics.py`, `intervals.py` |
| 14 | Model Registry | 4-family JSON index (`32` models), `best_model()` protocol guard | `src/spacecraft_ai/registry/model_registry.py` |
| 15 | Artifact Verification | SHA-256 checksum verification + `weights_only=True` safe loading | `ModelRegistry.verify_artifacts()`, `scripts/audit_registry.py` |
| 16 | SQLite Persistence | ACID schema v1 (`channels`, `inference_runs`, `anomaly_detections`), WAL, FKs | `src/spacecraft_ai/persistence/database.py`, `repositories.py` |
| 17 | FastAPI Backend | Lifespan shutdown, security headers, 5 MB limit, optional `X-API-Key`, CORS | `src/spacecraft_ai/api/main.py`, `routes/*.py` |
| 18 | Inference Service | Bounded `LRUModelCache(max_size=4)`, 4-family CPU inference, calibration validation | `src/spacecraft_ai/services/inference_service.py`, `model_cache.py` |
| 19 | React & TypeScript UI | 6-route SPA, centralized `Fetch` client, `ErrorBoundary`, Plotly charts | `frontend/src/pages/*.tsx`, `services/api.ts` |
| 20 | Three.js Deep Space | Rotating orbital planet + starfield with `dispose()` cleanup & WebGL fallback | `frontend/src/components/SpaceCanvas.tsx` |
| 21 | GSAP ScrollTrigger | Spatial card choreography with `gsap.context()` cleanup & reduced-motion guard | `frontend/src/hooks/useScrollChoreography.ts` |
| 22 | CI/CD Pipelines | GitHub Actions (`python-ci` + `frontend-ci`) + manual Pages deploy workflow | `.github/workflows/ci.yml`, `deploy-pages.yml` |
| 23 | Deployment Architecture | Optional `Dockerfile`, `render.yaml` (512 MB RAM note), PS 5.1 startup scripts | `Dockerfile`, `render.yaml`, `scripts/ps/*.ps1` |
| 24 | Testing & Reproducibility | `61` Pytest tests, Ruff, `5` Vitest tests, `tsc -b`, batch eval CLI | `tests/`, `scripts/run_batch_eval.py` |

| Standardized AE Calibration Persistence & `audit_registry.py` | 11 | Understood | Inspect `audit_registry.py` & `reports/final/PROJECT_RELEASE_REPORT.md` |
