# Code Walkthrough — SPACECRAFT AI

> **Current Phase**: Phase 08 (CI/CD, Production Hardening & Documentation) Complete.

---

## Implemented Files (Phases 00–08)

| File | Purpose |
|---|---|
| `README.md` | Initial repository title and one-line project summary (187 bytes). |
| `.gitignore` | Prevents committing raw/processed datasets, trained model weights, virtual environments, SQLite databases, Node modules, logs, and OS/IDE files. |
| `pyproject.toml` | Package metadata, Phase 01–02 dependencies (`matplotlib`, `numpy`, `pandas`, `requests`, `pytest`, `ruff`), pytest & ruff config. |
| `scripts/download_data.py` | Streaming dataset acquisition, `.part` atomic writes, fallback mirror handling, safe extraction, validation, and JSON inventory generation. |
| `scripts/run_eda.py` | Reproducible EDA entry point generating `reports/eda/eda_summary.json` and 6 Matplotlib plots. |
| `src/spacecraft_ai/data/` | `archive.py`, `ingestion.py`, `validation.py`, `inventory.py` for safe ZIP extraction, `float32` loading, and channel-by-channel validation. |
| `src/spacecraft_ai/eda/` | `statistics.py` and `plots.py` for per-channel & SMAP-vs-MSL EDA summaries and headless `Agg` visualizations. |
| `src/spacecraft_ai/preprocessing/` | `scaling.py` (train-only `ChannelPreprocessor`, `impute_missing_values`, chronological `split_train_validation`), `windowing.py` (lazy `SlidingWindowSequence`), `features.py` (causal rolling/lag `extract_causal_features`). |
| `src/spacecraft_ai/evaluation/` | `intervals.py` (inclusive interval merging, `P-2` union deduplication) and `metrics.py` (pointwise & event-level metrics, micro/macro aggregation). |
| `src/spacecraft_ai/baselines/` | `base.py` (`BaseDetector`, `DetectionOutput`), `statistical.py` (`ZScoreDetector`, `RollingIQRDetector`, `EWMADetector`), `isolation_forest.py` (`IsolationForestDetector`). |
| `src/spacecraft_ai/models/` | `lstm_forecaster.py` and `lstm_autoencoder.py` (CPU PyTorch models + safe `weights_only=True` checkpointing). |
| `src/spacecraft_ai/training/` | `trainer.py`, `forecasting.py`, and `autoencoder_trainer.py` (lazy batching, overlapping reconstruction averaging, validation-only calibration). |
| `src/spacecraft_ai/detection/` | `dynamic_threshold.py` (Telemanom-inspired causal EWMA smoothing, nonparametric `z_range` search, `p=0.13` pruning). |
| `src/spacecraft_ai/registry/` | `model_registry.py` (`ModelRecord`, `ModelRegistry` with SHA-256 integrity checks, protocol-safe `best_model()`, lazy loading). |
| `src/spacecraft_ai/persistence/` | `database.py` (SQLite schema v1, FKs, WAL, `quick_check`), `repositories.py` (parameterized CRUD for channels, runs, anomalies). |
| `src/spacecraft_ai/services/` | `model_cache.py` (thread-safe `LRUModelCache`), `postprocessing.py` (causal EWMA + gap merge + min duration), `inference_service.py`. |
| `src/spacecraft_ai/api/` | `main.py`, `dependencies.py`, `schemas.py`, `routes/` (`health`, `channels`, `models`, `telemetry`, `predictions`). |
| `scripts/run_api.py` | Local `uvicorn` server launcher (`127.0.0.1:8000`). |
| `scripts/ps/*.ps1` | PowerShell 5.1 startup scripts (`start_backend.ps1`, `start_frontend.ps1`, `start_dev.ps1`). |
| `.github/workflows/ci.yml` | GitHub Actions CI running Ruff, Pytest, Vitest, `tsc -b`, and `vite build`. |
| `.env.example` | Safe environment variable template for DB, registry, CORS, body limit, and optional API key. |
| `frontend/src/` | React 18 + TypeScript + Tailwind v4 + Three.js + GSAP + Plotly Deep Space SPA. |
| `tests/unit/` | 43 Python unit tests + 5 Vitest frontend unit tests (`frontend/src/test/App.test.tsx`). |
| `tests/integration/` | 8 Python integration tests verifying the dataset, Phases 02–06, and `GET /channels/{id}/telemetry`. |
| `docs/*.md` | The 10 learning, dataset, architecture, standards, and journal documents. |

---

## Planned Module Map (Phases 1–8)

1. `scripts/download_data.py` *(Phase 1)*: Downloads `data.zip` from NASA JPL's Telemanom S3 bucket and `labeled_anomalies.csv` from `khundman/telemanom`, verifies extracted `.npy` files.
2. `src/spacecraft_ai/data/` *(Phases 1–2)*:
   - `ingestion.py`: Loads `train/<chan>.npy`, `test/<chan>.npy`, and `labeled_anomalies.csv`.
   - `validation.py`: Checks array dimensions, `NaN`/`Inf`, and label index bounds.
   - `preprocessing.py`: Train-only scaling and memory-safe sliding window generation (`float32`).
   - `features.py`: Rolling/lag feature builder for Isolation Forest.
3. `src/spacecraft_ai/evaluation/` *(Phase 3)*: Segment-level and point-wise Precision, Recall, F1.
4. `src/spacecraft_ai/models/` *(Phases 3–5)*:
   - `base.py`: Common detector interface (`fit`, `score`, `predict`).
   - `statistical.py`: Z-score, rolling IQR, EWMA baselines.
   - `isolation_forest.py`: Scikit-learn Isolation Forest wrapper.
   - `lstm_forecaster.py`: PyTorch CPU LSTM predictor.
   - `thresholding.py`: Nonparametric dynamic thresholding.
   - `lstm_autoencoder.py`: PyTorch CPU LSTM Autoencoder.
5. `src/spacecraft_ai/registry/` & `inference/` & `persistence/` & `api/` *(Phases 5–6)*: Artifact management, LRU-cached scoring, SQLite storage, and FastAPI endpoints.
6. `frontend/` *(Phase 7)*: React + TypeScript + Tailwind + Plotly dashboard.
7. **Phase 09 Additions**:
   - `src/spacecraft_ai/training/autoencoder_trainer.py`: `ScoreMode`, `FeatureErrorStats`, `fit_feature_error_stats()`, multi-feature `reconstruct_and_score()`.
   - `src/spacecraft_ai/services/postprocessing.py`: `SmoothingMethod` (`"none"`, `"ewma"`, `"rolling_median"`), `_causal_rolling_median()`.
   - `src/spacecraft_ai/baselines/serialization.py`: `save/load_statistical_detector`, `save/load_isolation_forest_detector`.
   - `scripts/run_phase09.py`: Reproducible 8-channel, 4-family benchmark & registry population (`32` models).
