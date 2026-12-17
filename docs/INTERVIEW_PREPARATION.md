# Interview Preparation — SPACECRAFT AI

Use these questions to practice explaining your architecture and ML engineering decisions clearly in technical interviews.

---

### 1. System Design & Architecture
- **Q: Why did you choose a modular monolith instead of microservices?**
  - **A**: The project targets single-node CPU execution on 8 GB RAM with a ₹0 budget. Microservices (separate ML service, message queue, external DB) add network serialization latency, deployment complexity, and gigabytes of RAM overhead without solving a real scaling bottleneck. A modular monolith separates `data/`, `models/`, `inference/`, `persistence/`, and `api/` cleanly in Python packages while sharing one process and an in-memory LRU model cache.
- **Q: How do you prevent OOM crashes on an 8 GB RAM machine when working with 82 telemetry channels?**
  - **A**: (1) Cast arrays to `float32` instead of `float64` (50% memory reduction), (2) train one channel at a time instead of loading all 82 channels into RAM, (3) use lazy PyTorch `Dataset` indexing for sliding windows rather than materializing huge 3D arrays, and (4) bound the FastAPI inference model cache with an LRU eviction policy.

### 2. Machine Learning & Domain
- **Q: What is the difference between point anomalies and contextual anomalies in spacecraft telemetry?**
  - **A**: Point anomalies are single extreme spikes outside normal bounds (easily caught by Z-score/IQR). Contextual anomalies are values that look normal individually but are abnormal given temporal history or recent spacecraft commands (e.g., a temperature staying flat when a heater command fired). Contextual anomalies require sequence models like LSTMs.
- **Q: Why does Telemanom include one-hot encoded command vectors alongside sensor values?**
  - **A**: Ground commands intentionally change spacecraft state (e.g., turning on an instrument causes current draw to rise). Without command context, an LSTM would flag normal command-driven transitions as anomalies (false positives).
- **Q: Why use nonparametric dynamic thresholding instead of a fixed threshold?**
  - **A**: Different telemetry channels have vastly different noise floors and scales. Dynamic thresholding inspects the smoothed prediction error sequence and selects a threshold that maximizes separation of anomalous peaks relative to the remaining error distribution, without assuming Gaussian errors or manual per-channel tuning.
- **Q: Why evaluate with event/segment-based F1 instead of raw point-by-point accuracy?**
  - **A**: Anomalies are rare (<5% of timesteps), so a trivial "predict all normal" model gets >95% accuracy. Furthermore, operators care about detecting an *anomaly event* (overlapping the ground-truth interval) without flooding them with false alarms, making event-based Precision, Recall, and F1 the meaningful metrics.

### 3. Phase 03: Baselines, Isolation Forest & Evaluation
- **Q: How does `IsolationForest.score_samples` relate to `decision_function`, and why did you negate it?**
  - **A**: In scikit-learn, `score_samples(X)` returns the negative average path length (more negative = easier to isolate = more anomalous), and `decision_function(X) = score_samples(X) - offset_`. Negating `score_samples(X)` gives a positive-oriented anomaly score where higher values consistently mean more anomalous, matching Z-score, Rolling IQR, and EWMA.
- **Q: How do you calibrate thresholds without validation labels?**
  - **A**: Using an unsupervised validation-score quantile (e.g., 99th percentile of validation scores on the held-out 15% chronological tail of `train/*.npy`). We never tune thresholds by maximizing test F1, which would leak test information.
- **Q: Why report both Macro and Micro averages?**
  - **A**: Micro aggregation pools `TP/FP/FN` across all channels (dominated by long SMAP streams), whereas Macro averages per-channel F1 equally (giving 27 shorter MSL channels equal voice with 54 SMAP channels).

### 4. Phase 04: LSTM Forecaster & Dynamic Thresholding
- **Q: Why does an LSTM need both a cell state ($c_t$) and a hidden state ($h_t$)?**
  - **A**: The cell state $c_t$ carries long-term context with additive gate updates (mitigating vanishing gradients across 100+ timesteps), while $h_t$ acts as the short-term working representation passed to the output projection head.
- **Q: How does Telemanom's nonparametric dynamic thresholding work without assuming Gaussian errors?**
  - **A**: Instead of assuming $e_t \sim \mathcal{N}(\mu, \sigma^2)$ and fixing $z=3$, it searches candidate thresholds $\epsilon = \mu + z\sigma$ and picks the one that maximizes the relative drop in mean and variance of the *remaining* non-anomalous errors, penalized by the number of anomalous points and fragmented segments ($|e_a| + |E_{seq}|^2$), followed by `p=0.13` peak-drop pruning.
- **Q: How do you safely load PyTorch checkpoints?**
  - **A**: Store `model.state_dict()` in `weights.pt` and architecture/training config in `metadata.json`, and load with `torch.load(..., map_location="cpu", weights_only=True)` to prevent arbitrary pickle code execution.

### 5. Phase 05: LSTM Autoencoder & Model Registry
- **Q: How do you map overlapping sliding-window autoencoder errors back to original timesteps?**
  - **A**: Accumulate per-timestep squared errors across every window covering timestep $t$ and divide by the coverage count (`error_sum[t] / count[t]`), setting `valid_mask[t] = (count[t] > 0)`.
- **Q: Why did the LSTM Autoencoder get 92.3% event recall (`12/13` events, including `3/3` on `P-1` and `F-7`) yet lower event precision (`0.089`) than the LSTM Forecaster (`0.600`)?**
  - **A**: The Forecaster used Telemanom's dynamic thresholding with EWMA smoothing and `p=0.13` pruning, which suppresses fragmented spikes (`0.092` FA/1k). The Autoencoder used raw pointwise `robust_mad` validation thresholding without post-hoc segment merging/pruning, so single-step threshold crossings fragmented into many short false-alarm intervals (`48.39` FA/1k).

### 6. Phase 06: Persistence, Inference Service & FastAPI
- **Q: Why use synchronous `def` instead of `async def` for CPU PyTorch `/predict` routes in FastAPI?**
  - **A**: FastAPI runs synchronous `def` routes in an AnyIO worker threadpool automatically, preventing CPU-bound PyTorch inference from blocking the main asyncio event loop (which would stall `/health` and other requests).
- **Q: How does `LRUModelCache` protect an 8 GB RAM machine from concurrent requests?**
  - **A**: It bounds the number of in-memory models (`max_size=4`), evicts the least-recently-used model with `gc.collect()`, and uses per-`model_id` locks so two simultaneous requests for the same uncached model load it only once.

### 7. Phase 07: React + TypeScript + Plotly Frontend
- **Q: How does the Telemetry Explorer avoid loading an entire 8,505-step `.npy` file into memory on every chart pan?**
  - **A**: The backend `GET /channels/{id}/telemetry` endpoint opens `.npy` with `np.load(..., mmap_mode="r")` and slices only `[offset : offset + limit]` (max 2,000 points, max 10 features), keeping both server RAM and browser Plotly rendering fast.
- **Q: How do you prevent frontend/backend type drift and handle backend disconnection cleanly?**
  - **A**: `frontend/src/types/api.ts` mirrors FastAPI's Pydantic schemas, `services/api.ts` centralizes `fetch` with `AbortController` timeouts (`VITE_API_BASE_URL`), `useBackendHealth` polls `/health` to drive the `Backend Disconnected` banner, and `ErrorBoundary` + `EmptyState` handle UI/API failures gracefully.

### 8. Phase 08: CI/CD & Production Hardening
- **Q: How did you harden the FastAPI backend without breaking local development or introducing paid auth providers?**
  - **A**: Added security response headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Cache-Control: no-store` on `/predict`), a `Content-Length` payload size guard (`413`), configurable CORS origins, and an optional `SPACECRAFT_API_KEY` (`X-API-Key` verified with `secrets.compare_digest`, `401`) that stays open for localhost dev when unset.
- **Q: How does the GitHub Actions CI workflow keep CPU/memory fast and deterministic?**
  - **A**: It splits `python-ci` (Python 3.12 + CPU PyTorch wheel index + `ruff` + `pytest`) and `frontend-ci` (Node 22 + `npm ci` + `vitest` + `tsc -b && vite build`) with pip/npm caching, `contents: read` minimal permissions, and explicit job timeouts.

### 9. Phase 09: Advanced ML Evaluation & Optimization
- **Q: Why did a `[30, 39]` synthetic spike produce a `[30, 55]` reported interval in Phase 06?**
  - **A**: Controlled verification proved `reconstruct_and_score()` had zero window spillover (`[30..39]` exact). The extension came 100% from causal EWMA smoothing (`alpha=0.25`) decaying exponentially after index 39 (`238.28 * 0.75^16 > 2.2191`). Switching the default `smoothing_method` to `"none"` (or `"rolling_median"`) eliminates exponential tail smear while `merge_gap` + `min_segment_length` cuts autoencoder false alarms by **72.4%**.
- **Q: Why did naive multi-feature MSE averaging (`mean_all`) perform worse than `target_col`, whereas `standardized_all` improved event recall to 100%?**
  - **A**: Command indicator columns have different error scales and noise floors; naive averaging raised false alarms from `2,137` to `3,090`. Standardizing each feature's error using train/val median and `1.4826 * MAD` (with a `min_scale=1e-3` guard for constant features) prevented noisy columns from dominating and achieved **13/13** event recall with lower mean detection delay (`12.98` vs `21.00` steps).

### 10. Phase 10: Production Deployment & Operational Engineering
- **Q: Why does a free static host (GitHub Pages) + free web service (Render) require careful handling of SQLite and API keys?**
  - **A**: Static frontends ship all JS to the browser, so `SPACECRAFT_API_KEY` must never be placed in `VITE_*` variables. Meanwhile, free backend tiers have ephemeral disks (resetting SQLite on restart) and 512 MB RAM caps, so `SPACECRAFT_MAX_CACHED_MODELS=1` is set in `render.yaml` and persistent local execution is explicitly documented.
- **Q: How are Phase 09 ML controls exposed safely in the UI?**
  - **A**: `AnomalyDetectionPage` only renders `score_mode` (`target_col`, `mean_all`, `standardized_all`, `weighted_target_cmd`) when the selected registered model has `model_family === "lstm_autoencoder"`, and `InferenceService.run_inference()` enforces the same rule server-side (`422` otherwise).
