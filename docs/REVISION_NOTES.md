# Revision Notes — SPACECRAFT AI

Quick-review summary updated after every phase.

---

## Phase 0 Key Facts

- **Dataset**: NASA **SMAP** (55 channels, 69 anomalies, 429,735 test points) + **MSL** (27 channels, 36 anomalies, 66,709 test points) = **82 channels, 105 anomalies, 496,444 values**.
- **Paper**: Hundman et al. (NASA JPL, KDD 2018) — *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding* (`khundman/telemanom`).
- **Data Format**: `.npy` arrays `(n_timesteps, n_features)` where col `0` = continuous telemetry value and remaining cols = one-hot encoded commands. `labeled_anomalies.csv` stores `chan_id`, `spacecraft`, `anomaly_sequences`, `class` (`point`/`contextual`), `num_values`.
- **Architecture**: Modular Monolith (Python 3.12 + PyTorch CPU + Scikit-learn + FastAPI + SQLite + React/TypeScript/Tailwind/Plotly).
- **8 GB RAM Rules**: Use `float32`, per-channel training, lazy `Dataset` windowing, and bounded LRU model caching in FastAPI.
- **Zero Data Leakage**: Fit scalers and thresholds **only** on training/validation data, never on test data.

---

## Phase 03 Key Facts

- **P-2 Union Policy**: `[(5350, 6575), (5300, 6420)]` → merged to `[(5300, 6575)]` before evaluation (81 unique channels).
- **Warm-up Masking**: Rolling IQR (`W=50`), EWMA (`warmup=20`), and Isolation Forest (`warmup=20`) mark warm-up steps `valid_mask=False` so they are excluded from evaluation rather than silently treated as normal.
- **Leakage Rules**: `fit()` uses `tr_split` (85% train); `calibrate_threshold()` uses `val_split` (15% val); `score()` evaluates `test_raw` against ground truth without refitting.

---

## Phase 04 Key Facts

- **LSTM Shapes**: Input `(B, W, F)` → LSTM `(L, B, H)` → Head `Linear(H, horizon)` → Output `(B, horizon)` in `float32`.
- **Safe Checkpoints**: `weights.pt` (`state_dict`) + `metadata.json`, loaded with `weights_only=True` on CPU.
- **Dynamic Thresholding**: Causal EWMA smoothing + `z_range` search maximizing $(\Delta\mu + \Delta\sigma)/(|e_a| + |E_{seq}|^2)$ + `p=0.13` pruning.

---

## Phase 05 Key Facts

- **Autoencoder Shapes**: `(B, L, F)` → latent `(B, latent_dim)` → `(B, L, F)` (`float32`).
- **Overlapping Aggregation**: Average reconstruction MSE per timestep across covering windows; `valid_mask[t] = count[t] > 0`.
- **Registry**: `artifacts/registry/registry.json` with SHA-256 integrity checks, lazy single-model loading, and `evaluation_protocol` matching.

---

## Phase 06 Key Facts

- **SQLite Schema v1**: `schema_version`, `channels`, `inference_runs`, `anomaly_detections` (with FKs, indexes, WAL, `PRAGMA quick_check`).
- **LRU Cache**: `max_size=4` with per-`model_id` loading locks and `gc.collect()` on eviction.
- **Endpoints**: `/health`, `/channels`, `/channels/{id}`, `/models`, `/models/{id}`, `/telemetry`, `/predict`, `/predictions`, `/predictions/{run_id}`, `/predictions/{run_id}/anomalies`.

---

## Phase 07 Key Facts

- **Stack**: React 18.3 + TypeScript 5.7 + Vite 6.4 + Tailwind CSS v4 + `plotly.js-dist-min` + React Router v7.
- **New Backend Route**: `GET /channels/{channel_id}/telemetry` (memory-mapped `.npy` slice, `limit<=2000`, `features<=10`).
- **6 Pages**: Overview (`/`), Telemetry Explorer (`/telemetry`), Anomaly Detection (`/detect`), Model Registry (`/models`), Prediction History (`/history`), System Health (`/health`).

---

## Phase 08 Key Facts

- **CI/CD**: `.github/workflows/ci.yml` (`python-ci` + `frontend-ci`, `permissions: contents: read`).
- **API Security**: Security headers, `5 MB` body limit (`413`), configurable `SPACECRAFT_CORS_ORIGINS`, optional `SPACECRAFT_API_KEY` (`401` via `secrets.compare_digest`).
- **Startup Scripts**: PowerShell 5.1 compatible `scripts/ps/{start_backend,start_frontend,start_dev}.ps1`.

---

## Phase 09 Key Facts

- **Temporal Alignment Root Cause**: `reconstruct_and_score` has zero window spillover; EWMA(`0.25`) tail decay caused `[30, 39]` -> `[30, 55]`. Default `smoothing_method` is now `"none"`, with `"rolling_median"` available.
- **AE Scoring (`ScoreMode`)**: `target_col`, `mean_all`, `standardized_all` (`13/13` = 100% event recall, `12.98` mean delay), `weighted_target_cmd`.
- **Post-Processing Trade-off**: `rolling_median(5)` + `merge_gap=2` + `min_segment_length=3` reduced AE false alarms by `72.4%` (`2,137` -> `589`).
- **4-Family Registry**: `32` models registered across `statistical`, `isolation_forest`, `lstm_forecaster`, and `lstm_autoencoder` (`reports/phase09/`).
