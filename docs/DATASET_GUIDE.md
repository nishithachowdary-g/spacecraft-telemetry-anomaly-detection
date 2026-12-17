# Dataset Guide — NASA SMAP & MSL Telemetry

## 1. Provenance & Official Sources

- **Research Paper**: *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding* (Kyle Hundman, Valentino Constantinou, Christopher Laporte, Ian Colwell, Tom Söderström — NASA Jet Propulsion Laboratory / Caltech, ACM SIGKDD 2018).
- **Official Repository**: `khundman/telemanom` (Caltech permissive open-source / Apache-2.0-compatible license).
- **Primary Acquisition URLs**:
  - Telemetry Archive (`data.zip`): `https://s3-us-west-2.amazonaws.com/telemanom/data.zip`
  - Ground-Truth Labels (`labeled_anomalies.csv`): `https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv`
- **Mirrors vs. Originals**: Third-party Kaggle or HuggingFace copies are mirrors. This project acquires directly from the original NASA JPL Telemanom S3 bucket and GitHub repository.

---

## 2. Directory & File Structure (`data/raw/`)

```text
data/raw/
├── data.zip                    # Original Telemanom archive (~85.9 MB)
├── labeled_anomalies.csv       # Ground-truth anomaly intervals & classes
├── dataset_inventory.json      # Machine-readable validation & stats report
└── data/                       # Extracted archive contents
    ├── train/<chan_id>.npy     # Unlabeled normal training sequences
    └── test/<chan_id>.npy      # Test sequences with expert-labeled anomalies
```

---

## 3. Telemetry Array Format (`.npy`)

- Each `.npy` file is a 2D NumPy array of shape `(n_timesteps, n_features)`.
- **Column `0`**: Continuous normalized telemetry sensor measurement for that channel.
- **Columns `1..n_features-1`**: One-hot encoded spacecraft command vectors sent/received during that timestep, providing operational context so models can distinguish command-driven shifts from true anomalies.
- Ingested as `float32` to halve RAM consumption on 8 GB systems.

---

## 4. Label Metadata (`labeled_anomalies.csv`)

| Column | Description |
|---|---|
| `chan_id` | Anonymized channel ID (e.g., `P-1`, `S-1`, `E-1`; prefix letter denotes subsystem). |
| `spacecraft` | Mission source: `SMAP` or `MSL`. |
| `anomaly_sequences` | List of `[start, end]` index pairs in the corresponding `test/<chan_id>.npy` stream. |
| `class` | Per-sequence expert label: `point` (sudden spike/drop) or `contextual` (abnormal temporal pattern). |
| `num_values` | Expected number of timesteps in `test/<chan_id>.npy`. |

---

## 5. Measured Phase 01 Dataset Report (`2026-12-14`)

- **Primary S3 URL**: `https://s3-us-west-2.amazonaws.com/telemanom/data.zip` — returned `403 Forbidden` (bucket made private/deprecated).
- **Archive URL Used**: `https://www.kaggle.com/api/v1/datasets/download/patrickfleith/nasa-anomaly-detection-dataset-smap-msl` (Telemanom-recommended mirror) — `86,004,011` bytes (~82.02 MB), `SHA-256: 6084d3ee3906381f2c98aa3773b6b2d77c82413503faa78f962196582e873733`.
- **Labels URL Used**: `https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv` — `3,956` bytes, `SHA-256: 057ce2d6c8875982bf4e5404aefea14efdcbce413d80826d2b737c95b59b7539`.
- **Acquired Timestamp (UTC)**: `2026-12-14T18:06:11.678067+00:00`
- **Channel Counts**:
  - Total label rows: **82** (`81` unique `chan_id`s; `P-2` appears twice in `labeled_anomalies.csv` with distinct anomaly intervals on the same `8209`-step stream).
  - **SMAP**: `55` rows (`54` unique), **25** features per timestep.
  - **MSL**: `27` rows, **55** features per timestep.
  - **Unlabeled `.npy` pair in archive**: `train/T-10.npy` and `test/T-10.npy` (present in archive, absent from `labeled_anomalies.csv`).
- **Array & Label Statistics**:
  - Raw on-disk dtype: `float64` (cast to `float32` on ingestion).
  - Total train timesteps (across 82 entries): `199,142`; total test timesteps: `517,764`.
  - Total anomaly sequences: **105** (`62` `point`, `43` `contextual`).
  - Missing / non-finite / mismatched files: **0** (`is_valid: true`).

---

## 6. Verified Data-Quality & Provenance Findings (Phase 02)

1. **Why `517,764` vs. `496,444` Test Timesteps?**
   - Raw `test/*.npy` summed across all 82 rows of `labeled_anomalies.csv` = **`517,764`** (`444,035` SMAP + `73,729` MSL; `509,555` across 81 unique `chan_id`s because `P-2` is listed twice).
   - Hundman et al. (KDD 2018) reported **`496,444`** *Telemetry Values Evaluated* (`429,735` SMAP + `66,709` MSL). The exact difference is **`82 * 260 = 21,320`** (`55 * 260 = 14,300` for SMAP and `27 * 260 = 7,020` for MSL), corresponding to Telemanom's `l_s = 250` lookback window + `n_predictions = 10` initial unpredicted steps per channel.
2. **Kaggle Archive vs. Telemanom Structure**: The Kaggle archive (`data/data/train/` and `data/data/test/`) contains 82 `.npy` pairs matching the expected 81 labeled channels + `T-10`, with 25 features (SMAP) and 55 features (MSL).
3. **`P-2` Duplicate Handling**: Both `P-2` intervals (`[5350, 6575]` and `[5300, 6420]`, both `point`, `num_values=8209`) are preserved in `ChannelManifest` list iteration and `ValidationSummary.duplicate_chan_ids`.
4. **`T-10` Unlabeled Channel**: `train/T-10.npy` `(425, 55)` and `test/T-10.npy` `(670, 55)` exist in the archive without an entry in `labeled_anomalies.csv` and are flagged in `unlabeled_files`.
5. **Inclusive Endpoints**: 11 intervals in `labeled_anomalies.csv` have `end == num_values - 1` (and 0 have `end >= num_values`), confirming **0-based inclusive `[start, end]`** indexing (`arr[start : end + 1]`).
6. **Pre-Applied Scaling in Distributed `.npy` Files**: Nominal training values in `col 0` lie within `[-1.0, 1.0]` while test anomalies spike well outside `[-1, 1]` (e.g., `M-6` is constant `-1.0` in train and spikes to `258.1081` in test), indicating the distributed archive was already min-max scaled prior to release. Command columns (`1..n-1`) are binary `{0.0, 1.0}`.



### 7. Phase 03 Evaluation Convention (`P-2` Union)
- In `evaluate_channel` / `deduplicate_manifests`, the two `P-2` rows (`[5350, 6575]` and `[5300, 6420]`) are merged into their inclusive union `[(5300, 6575)]` so overlapping ground-truth timesteps are never double-counted, yielding **81 unique channels** and **104** merged ground-truth anomaly events (`68` SMAP + `36` MSL).
