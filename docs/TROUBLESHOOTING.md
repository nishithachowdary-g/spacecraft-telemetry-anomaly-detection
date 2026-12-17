# Troubleshooting Guide — SPACECRAFT AI

Common issues and verified fixes for Windows + Python 3.12 + 8 GB RAM.

---

### 1. Wrong Python Version on PATH (`Python 3.15.2` detected instead of `3.12`)
- **Symptom**: `python --version` shows `Python 3.15.2` (or `py -0p` reports no installed Pythons), and `pip install torch` fails to find prebuilt wheels.
- **Why**: Bleeding-edge Python versions (like 3.15) often lack prebuilt binary wheels for PyTorch, NumPy, or scikit-learn on Windows.
- **Fix (Phase 1)**: Install Python 3.12 (via `winget install Python.Python.3.12` or `uv python install 3.12`) and create the project virtual environment explicitly with Python 3.12:
  ```powershell
  uv venv .venv --python 3.12
  # or: C:\Path\To\Python312\python.exe -m venv .venv
  ```

### 2. Docker Not Installed Locally
- **Symptom**: `docker --version` fails (`command not found`).
- **Context**: Docker Desktop on Windows also reserves 2–4 GB RAM, which can starve PyTorch training on an 8 GB RAM laptop.
- **Fix**: Develop and run natively in `.venv` (FastAPI + Vite). Docker packaging is deferred to Phase 8 for optional/cloud deployment.

### 3. Out-of-Memory (OOM) During Sliding-Window Preprocessing
- **Symptom**: `MemoryError` or severe Windows pagefile thrashing when creating `(N, 250, 55)` windows.
- **Fix**: Never materialize all 82 channels at once; convert arrays to `np.float32` and use a PyTorch `Dataset` that slices `arr[idx : idx + window_size]` on demand.

### 4. S3 Dataset Download Fails or Corrupts
- **Symptom**: `https://s3-us-west-2.amazonaws.com/telemanom/data.zip` returns `403 Client Error: Forbidden`.
- **Why**: The legacy NASA Telemanom S3 bucket is no longer publicly accessible.
- **Fix**: `scripts/download_data.py` automatically falls back to the Telemanom-recommended Kaggle mirror (`https://www.kaggle.com/api/v1/datasets/download/patrickfleith/nasa-anomaly-detection-dataset-smap-msl`) while still fetching `labeled_anomalies.csv` from `khundman/telemanom`.

### 5. `labeled_anomalies.csv` Parsing & Duplicate `P-2` Row
- **Symptom**: `ast.literal_eval` fails on `class` values like `[point, contextual]`, and `P-2` appears twice in `labeled_anomalies.csv`.
- **Fix**: `parse_anomaly_classes()` parses unquoted bracketed lists safely, and `validate_dataset(..., allow_duplicate_chan_ids=True)` records known duplicate `P-2` metadata in `ValidationSummary` without hiding it.

### 6. Constant Training Channels (`std == 0`) During Scaling
- **Symptom**: `NaN` or `Inf` after dividing by `std` or `IQR` on channels like `M-6` or `D-2` (14 channels in SMAP/MSL have constant training `col 0`).
- **Fix**: `ChannelPreprocessor.fit()` guards `scale <= eps` by replacing zero scale with `1.0`.

### 7. Matplotlib Hanging on Headless/Windows CLI
- **Symptom**: `plt.show()` blocks or fails when running `scripts/run_eda.py` in background/CLI tasks.
- **Fix**: `plots.py` sets `matplotlib.use("Agg")` before importing `pyplot` and calls `plt.close(fig)` after every `savefig()`.

### 8. Long `pip install scikit-learn` Unpacking on Windows
- **Symptom**: `pip install` pauses for ~1–2 minutes during `Installing collected packages: scipy, scikit-learn` on Windows.
- **Why**: `scipy` (~36.7 MB wheel) contains many compiled `.pyd` binaries scanned by Windows Defender during extraction.
- **Fix**: Allow sufficient wait time (`120s+`) rather than interrupting the install mid-write.

### 9. Slow `pip install torch` Unpacking on Windows
- **Symptom**: `torch-*-cpu-win_amd64.whl` (~126 MB) pauses for ~2–3 minutes during `Installing collected packages: ... torch`.
- **Why**: Windows Defender scans the extracted C++ DLLs (`torch_cpu.dll`, `libiomp5md.dll`) inside `.venv/Lib/site-packages/torch/lib/`.
- **Fix**: Use `--index-url https://download.pytorch.org/whl/cpu` to avoid multi-GB CUDA wheels and allow 3–4 minutes for extraction.

### 10. High False-Alarm Fragmentation on Raw Pointwise Reconstruction Thresholds
- **Symptom**: High event recall (`92.3%`) alongside many short false-alarm segments (`48.39` FA/1k).
- **Why**: Raw pointwise thresholding (`error > thresh`) without EWMA smoothing or minimum-gap segment merging splits noisy regions into dozens of 1-step intervals.
- **Mitigation**: Apply causal smoothing or minimum-duration/gap filtering in inference/post-processing when deploying reconstruction detectors.

### 11. Ruff `B008` on FastAPI `Depends(...)` / `Query(...)`
- **Symptom**: `ruff check` flags `B008 Do not perform function call Depends/Query in parameter defaults`.
- **Fix**: Add `extend-immutable-calls = ["fastapi.Depends", "fastapi.Query"]` under `[tool.ruff.lint.flake8-bugbear]` in `pyproject.toml`.

### 12. `react-plotly.js` in TypeScript & Vitest `jsdom`
- **Symptom**: `tsc -b` reports missing declarations for `react-plotly.js/factory` and `plotly.js-dist-min`, and Vitest `jsdom` throws `URL.createObjectURL is not a function` when importing `plotly.min.js`.
- **Fix**: Add `declare module "react-plotly.js/factory";` and `declare module "plotly.js-dist-min";` in `src/vite-env.d.ts`, and mock both modules in `src/test/setup.ts`.

### 13. PowerShell 5.1 Compatibility Issues
- **Symptom**: Startup scripts fail on Windows PowerShell 5.1 if `&&`, `||`, or `??` operators are used.
- **Fix**: `scripts/ps/*.ps1` use standard PowerShell 5.1 syntax (`$ErrorActionPreference = "Stop"`, `Join-Path`, `Test-Path`, `Start-Process`).

### 14. Synthetic Spike Interval Extending Beyond Ground Truth (`[30, 39]` -> `[30, 55]`)
- **Symptom**: A sharp 10-step spike `[30, 39]` is reported as `[30, 55]` after post-processing.
- **Why**: Causal EWMA (`smoothing_method="ewma"`, `alpha=0.25`) decays exponentially (`e_peak * 0.75^k`) and remains above threshold for ~16 steps after the spike ends.
- **Fix**: Keep `smoothing_method="none"` (new default) or use `"rolling_median"` with `merge_gap` and `min_segment_length` when sharp interval boundaries matter.

### 15. Free-Tier Backend Restart Resets SQLite History or OOMs on 512 MB RAM
- **Symptom**: On free container hosts (e.g., Render free tier), prediction history disappears after restart or loading multiple PyTorch models triggers OOM.
- **Why**: Free tiers use ephemeral filesystems (no persistent disk) and cap RAM at ~512 MB.
- **Mitigation**: Set `SPACECRAFT_MAX_CACHED_MODELS=1` in cloud blueprints (`render.yaml`), and use local deployment (`scripts/ps/start_dev.ps1`) when persistent SQLite history and full 82-channel `.npy` exploration are required.
