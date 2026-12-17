# SPACECRAFT AI — Final Project Release Report (Phase 11)

**Release Date:** 2026-12-17
**Target Environment:** Windows / Python 3.12.10 (CPU-only PyTorch, 8 GB RAM)
**Budget:** ₹0 (100% free and open-source stack)

---

## 1. Project Completion Summary

SPACECRAFT AI is a complete, reproducible, CPU-compatible spacecraft telemetry anomaly detection and monitoring platform built on the NASA SMAP/MSL Telemanom benchmark (`82` total channels, `81` labelled channels after `T-10`, `105` anomaly sequences). All 12 phases (Phases 00–11) have been implemented and locally verified.

---

## 2. Architecture Overview

- **Modular Monolith (`src/spacecraft_ai/`)**:
  - `data/`: Safe ZIP extraction (`archive.py`), channel-by-channel validation (`validation.py`), and manifest ingestion (`ingestion.py`) with `P-2` overlapping interval union deduplication.
  - `eda/`: Memory-conscious summary statistics and Matplotlib visual diagnostics (`reports/eda/`).
  - `preprocessing/`: Leakage-safe per-channel scalers (`ChannelPreprocessor`), chronological 85/15 train/val splits, lazy sliding windows (`SlidingWindowSequence`), and causal rolling/lag features.
  - `evaluation/`: Pointwise metrics and event/segment-aware evaluation with zero-based inclusive intervals and macro/micro aggregation.
  - `baselines/`: Train-only `ZScoreDetector` (`standard`/`robust`), `RollingIQRDetector`, `EWMADetector`, `IsolationForestDetector`, and JSON/joblib serialization (`serialization.py`).
  - `models/` & `training/` & `detection/`: CPU-only PyTorch `LSTMForecaster` + Telemanom-inspired `DynamicThresholder`, and `LSTMAutoencoder` + `fit_feature_error_stats` (`target_col`, `mean_all`, `standardized_all`, `weighted_target_cmd`).
  - `registry/`: `ModelRegistry` (`artifacts/registry/registry.json`) with SHA-256 artifact verification, lazy CPU loading, and `evaluation_protocol` guards.
  - `persistence/` & `services/` & `api/`: SQLite (`schema_version=1`, WAL, FKs), bounded `LRUModelCache(max_size=4)`, `InferenceService` (supporting all 4 model families + configurable post-processing), and FastAPI REST API with `lifespan` shutdown, security headers, `5 MB` body limit, and optional `X-API-Key`.
- **Deep Space 3D Frontend (`frontend/`)**:
  - React 18, TypeScript 5.7, Vite 6.4, Tailwind CSS v4, React Router v7, `plotly.js-dist-min`, `Three.js` (`SpaceCanvas`), and `GSAP ScrollTrigger` (`useScrollChoreography`).
  - Six live backend-integrated routes: Overview (`/`), Telemetry Explorer (`/telemetry`), Anomaly Detection (`/detect`), Model Registry (`/models`), Prediction History (`/history`), and System Health (`/health`).

---

## 3. Model Registry Audit (`reports/final/registry_audit.json`)

- **Total Registered Models:** **32 / 32 passed** (`0` failed)
- **Supported Model Families (8 channels × 4 families):**
  - `statistical` (`zscore_robust`): 8 models (`P-1, S-1, E-1, P-2, M-6, M-1, T-4, F-7`)
  - `isolation_forest`: 8 models
  - `lstm_forecaster`: 8 models
  - `lstm_autoencoder`: 8 models (all 8 backfilled with validation-only `feature_error_center` and `feature_error_scale` in `calibration_config` and `calibration.json`)
- **Verification Scope:** SHA-256 artifact integrity, lazy loading, and live inference compatibility (including `standardized_all` on all 8 autoencoders).

---

## 4. Verified 8-Channel Benchmark Metrics (`reports/phase09/phase09_comparison.csv`)

| Model | Pw Micro F1 | Event Micro F1 | Event Macro F1 | Events Detected | FA / 1k Steps | Infer Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| `zscore_robust` | 0.3088 | 0.3907 | 0.3565 | 4 / 13 | 2.69 | 0.0124 |
| `rolling_iqr` | 0.0490 | 0.0955 | 0.2476 | 10 / 13 | 42.16 | 0.2442 |
| `ewma` | 0.3235 | 0.1988 | 0.3072 | 12 / 13 | 14.50 | 1.5696 |
| `isolation_forest` | 0.3668 | 0.2064 | 0.1760 | 10 / 13 | 9.07 | 1.2975 |
| `lstm_forecaster` | 0.1772 | 0.5217 | 0.6000 | 6 / 13 | 0.09 | 21.5610 |
| `lstm_ae__target_col` | 0.2808 | 0.1625 | 0.3247 | 12 / 13 | 48.39 | 11.9711 |
| `lstm_ae__standardized_all` | 0.2614 | 0.1554 | 0.1852 | **13 / 13** | 62.55 | 12.3580 |
| `lstm_ae__target_col_postproc` | 0.2902 | 0.1335 | 0.2893 | 11 / 13 | 13.34 | 12.0311 |

---

## 5. Final Verification Results

- **Python (`ruff check src tests scripts`):** `All checks passed!`
- **Python (`pytest`):** **61 passed, 0 failed** (unit + integration tests across Phases 01–11).
- **Batch Evaluation CLI (`scripts/run_batch_eval.py --channels P-1 S-1`):** Passed cleanly (`P-1` in `0.32s`, `S-1` in `0.30s`) with checkpoint recovery and zero modification to the promoted registry.
- **Frontend (`vitest run`):** **5 passed, 0 failed**.
- **Frontend (`tsc -b && vite build`):** Exited `0` in `2m 28s` with code-split chunks (`Three.js` 527.13 kB, `GSAP` 70.90 kB, `Plotly` 4,697.22 kB).
- **Live Browser E2E (all 6 routes):** Verified against live `uvicorn` (`:8000`) + `vite` (`:5173`) with `0` console errors and `0` HTTP 4xx/5xx responses, including live `standardized_all` + `rolling_median` inference on `P-1`.

---

## 6. Deployment Readiness & Known Limitations

- **Deployment Templates:** `Dockerfile`, `render.yaml`, `.github/workflows/ci.yml`, and `.github/workflows/deploy-pages.yml` are ready. Remote GitHub Actions and public cloud deployment were **not** executed automatically (no unauthorized push or remote deploy).
- **Free-Tier Limitations:** Render's free tier uses an ephemeral filesystem (resetting SQLite on restart) and 512 MB RAM (`SPACECRAFT_MAX_CACHED_MODELS=1`). Persistent local operation via `scripts/ps/start_dev.ps1` remains recommended for full 82-channel exploration and SQLite history.
- **Channel Coverage:** 81 labelled channels are available in `data/raw/` and supported by `scripts/run_batch_eval.py`; 8 benchmark channels have trained deep-learning checkpoints registered (`32` total models).
