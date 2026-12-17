# Technology Stack Guide — SPACECRAFT AI

Every technology is evaluated against the project's non-negotiable constraints: **₹0 budget**, **free & open-source**, **Windows + Python 3.12**, **Intel Core i7 + 8 GB RAM (CPU-only ML)**, and **high learning/engineering value**.

---

## Evaluation Matrix

| Technology | Decision | Justification | 8 GB RAM / Windows Fit |
|---|---|---|---|
| **Python 3.12** | **SELECTED** (`3.12.10` in `.venv`) | Industry standard for ML; broad prebuilt binary wheel support for PyTorch, NumPy, and scikit-learn on Windows (unlike bleeding-edge 3.15 which may lack wheels). | Native, minimal overhead |
| **NumPy** | **SELECTED** (`2.2.6` installed) | Native format of NASA SMAP/MSL (`.npy`); vectorized C-backed array math essential for sliding windows and `float32` scaling (pure NumPy scalers used in Phase 02 to avoid `float64` overhead). | Very low memory when using `float32` |
| **Matplotlib** | **SELECTED** (`3.10.9` installed in Phase 02) | Lightweight static plotting for EDA reports (`Agg` backend, zero GUI overhead). | Minimal RAM when figures are closed immediately |
| **Pandas** | **SELECTED** (`2.3.3` installed) | Ideal for parsing `labeled_anomalies.csv`, experiment comparison tables, and rolling feature engineering. | Lightweight for 496k rows (~20–50 MB) |
| **Scikit-learn** | **SELECTED** (`1.5–1.6` installed in Phase 03) | Provides `IsolationForest` with deterministic `random_state` and single-process `n_jobs=1` CPU execution. | Low memory; single-process CPU |
| **PyTorch (CPU)** | **SELECTED** (`2.15.0+cpu` installed in Phase 04) | Cleanest framework for custom LSTM forecasters and LSTM Autoencoders; eager execution simplifies debugging and learning; official CPU-only wheels avoid multi-GB CUDA downloads. | Good if batch size (e.g., 64) and hidden units (e.g., 64–128) are bounded |
| **FastAPI** | **SELECTED** (`0.119.1` + `uvicorn 0.35.0` installed in Phase 06) | Modern, fast, type-safe Python web framework with automatic OpenAPI (`/docs`) and Pydantic v2 validation. | Minimal RAM (~50–100 MB idle) |
| **SQLite** | **SELECTED** (Python stdlib `sqlite3`, schema v1 in Phase 06) | Zero-cost, zero-server, file-based relational DB built into Python's standard library. Perfect for metadata, runs, thresholds, and anomaly logs. | Near-zero RAM overhead |
| **Pytest** | **SELECTED** | Standard Python testing framework with fixtures, parametrization, and FastAPI `TestClient` compatibility. | Runs in seconds |
| **React + TypeScript** | **SELECTED** (`React 18.3`, `TS 5.7`, `Vite 6.4` in Phase 07) | Industry-standard frontend stack; TypeScript prevents API payload mismatches; Node v26 + npm 11 are already installed locally. | Dev server + build run comfortably in < 500 MB |
| **Tailwind CSS** | **SELECTED** (`4.1` via `@tailwindcss/vite` in Phase 07) | Rapid, consistent utility-first styling for engineering dashboards without heavy UI component library bloat. | Compile-time CSS, zero runtime bloat |
| **Plotly (`plotly.js` / `react-plotly.js`)** | **SELECTED** (`plotly.js-dist-min 2.35` + `react-plotly.js 2.6`) | Built-in zoom, pan, hover inspection, and shaded anomaly-interval overlays—critical for time-series telemetry analysis. | Renders bounded slices (`<=2000` pts) smoothly |
| **GitHub Actions** | **SELECTED** (`.github/workflows/ci.yml` in Phase 08) | Free CI/CD for public GitHub repos; automates Ruff, Pytest, Vitest, TypeScript, and Vite production builds on push/PR. | Runs in cloud, 0 local RAM |
| **Three.js + GSAP** | **SELECTED** (`three`, `gsap` in Phase 07/08) | Lightweight procedural 3D deep-space scene + `ScrollTrigger` choreography with WebGL fallback and `prefers-reduced-motion`. | Code-split chunks; bounded particles |
| **Docker** | **DEFERRED (Phase 8)** | Valuable for deployment packaging, but **not currently installed** locally and Docker Desktop consumes 2–4 GB RAM on Windows (risky on 8 GB RAM during ML training). Will add a `Dockerfile` in Phase 8 for optional/cloud deployment without requiring local Docker Desktop during development. | High local RAM cost on Windows; defer |

---

## Explicitly Rejected Alternatives (Why Not?)

- **TensorFlow / Keras**: Heavier install footprint on Windows and less Pythonic debugging than PyTorch; PyTorch CPU wheels are leaner and preferred in modern ML engineering.
- **PostgreSQL / Redis / Celery**: Unnecessary operational and RAM overhead for a single-node ₹0 project; SQLite + in-process FastAPI covers all persistence and inference needs.
- **Kafka / Spark**: Over-engineering for an 85.9 MB static benchmark dataset; violates the modular monolith principle.
- **Paid Cloud GPUs / Hosted Vector DBs**: Violates the ₹0 budget and no-credit-card constraints.

---

## Memory Budget Strategy (8 GB RAM)

1. Use `float32` instead of `float64` for PyTorch tensors and windowed arrays (cuts RAM in half).
2. Train **one channel (or small batch) at a time** rather than loading all 82 channels into memory simultaneously.
3. Use `torch.utils.data.Dataset` with lazy window indexing instead of materializing all overlapping 3D windows in RAM at once.
4. Bound FastAPI's in-memory model cache (e.g., max 3–5 loaded models via `functools.lru_cache`).

---

## Phase 10: Deployment & Operational Tooling
- **Containerization (Optional)**: `Dockerfile` (`python:3.12-slim`, CPU PyTorch wheel, non-root `appuser`, `/health` check) + `.dockerignore`. Not required for local Windows execution.
- **Free-Tier Blueprints**: `render.yaml` (free backend blueprint with `SPACECRAFT_MAX_CACHED_MODELS=1` for 512 MB RAM) and `.github/workflows/deploy-pages.yml` (manual static frontend deployment to GitHub Pages).
- **Operational Monitoring**: FastAPI `lifespan` cleanup (`cache.clear()` + `gc.collect()`), `uptime_seconds`, `app_version`, registry artifact verification counts, and bounded `recent_failures` (`deque(maxlen=10)`).
