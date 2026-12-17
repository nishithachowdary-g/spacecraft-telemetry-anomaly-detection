# ML Concepts Guide — SPACECRAFT AI

## 1. The Spacecraft Telemetry Anomaly Detection Problem

Spacecraft like NASA's **SMAP** (Soil Moisture Active Passive satellite) and **MSL** (Curiosity Mars rover) transmit thousands of sensor readings (temperatures, voltages, currents, wheel speeds, radiation). Traditional monitoring uses **static out-of-limits (OOL)** thresholds, which fail on:
- **Contextual anomalies**: A value is within normal min/max bounds, but abnormal given recent history or spacecraft commands.
- **Scale**: Hundreds of channels cannot be manually tuned by flight engineers.

### Point vs. Contextual Anomalies
- **Point Anomaly**: A single timestep (or brief spike) that lies far outside the normal range of that channel. Easily caught by Z-score or IQR.
- **Contextual Anomaly**: A sequence that looks normal in isolation (e.g., flatlining, phase shift, or unexpected oscillation) but violates temporal dynamics or command context. Requires sequence models like **LSTMs**.

---

## 2. Model Progression (Simple → Complex)

We follow a disciplined engineering ladder—never jumping straight to deep learning without strong baselines:

### Stage A: Statistical Baselines
- **Global / Rolling Z-Score**: $z_t = \frac{x_t - \mu_t}{\sigma_t + \epsilon}$. Flags points where $|z_t| > k$ (e.g., $k=3$).
- **Rolling IQR**: Robust to skewed distributions and outliers in the baseline window using median and interquartile range ($Q_3 - Q_1$).
- **EWMA (Exponentially Weighted Moving Average)**: Tracks slow telemetry drifts and flags large residuals $|x_t - \text{EWMA}_t|$.

### Stage B: Isolation Forest (Unsupervised Tabular ML)
- **How it works**: Randomly partitions feature space using decision trees. Anomalies are few and different, so they require **fewer splits (shorter average path length)** to isolate.
- **Time-series adaptation**: Since Isolation Forest is not natively sequential, we engineer **lag features and rolling statistics** (rolling mean, std, min, max, first-order difference) over a lookback window.

### Stage C: LSTM Forecaster + Nonparametric Dynamic Thresholding (Telemanom Paradigm)
- **Core Idea (Hundman et al., KDD 2018)**: Train an LSTM on normal training telemetry + one-hot encoded command vectors to predict the next $h$ steps of the primary telemetry channel.
- **Prediction Error**: $e_t = |y_t - \hat{y}_t|$, smoothed with EWMA to reduce single-step noise.
- **Why Dynamic Thresholding?** Static error thresholds fail across channels with different noise levels. Telemanom searches for a threshold $\epsilon = \mu(e_s) + z \cdot \sigma(e_s)$ that maximizes anomaly separation while pruning false positives using the relative decrease in mean/variance when anomalous points are removed (nonparametric, no Gaussian assumption required).

### Stage D: LSTM Autoencoder (Where Justified)
- **Core Idea**: An encoder LSTM compresses a sequence $X_{t-W:t}$ into a fixed latent vector, and a decoder LSTM reconstructs it ($\hat{X}_{t-W:t}$).
- **Anomaly Score**: Reconstruction error $\|X - \hat{X}\|_2^2$.
- **When Justified**: Useful when forecasting future steps is inherently noisy/stochastic or when we want to model joint multivariate patterns without relying on future-step predictability.

---

## 3. Evaluation in Time-Series Anomaly Detection

Standard point-by-point accuracy is **misleading** because anomalies are rare (<5% of points) and occur as **contiguous intervals** (`anomaly_sequences` in `labeled_anomalies.csv`).

1. **Event-Based (Segment-Level) Metrics**:
   - **True Positive (TP)**: A predicted anomaly sequence overlaps with a ground-truth anomaly interval.
   - **False Positive (FP)**: A predicted anomaly sequence does not overlap any ground-truth interval.
   - **False Negative (FN)**: A ground-truth anomaly interval has zero overlap with any prediction.
2. **Precision, Recall, and F1**:
   - $\text{Precision} = \frac{TP}{TP + FP}$ (minimizes false alarms for flight operators).
   - $\text{Recall} = \frac{TP}{TP + FN}$ (ensures real spacecraft faults are not missed).
   - $F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$.
3. **Zero Data Leakage Rule**: Scalers (`MinMaxScaler`, `StandardScaler`) and thresholds must be fit **strictly on training data** (or validation error sequences), never on the full test set.

---

## 4. Phase 02 Concepts: Preprocessing, Windowing & Causal Features

### 4.1 Sliding Window vs. Sequence vs. Timestep vs. Prediction Target
- **Timestep ($t$)**: A single discrete observation vector $x_t \in \mathbb{R}^F$ (telemetry value + command flags).
- **Sequence**: An ordered 2D time-series array $X \in \mathbb{R}^{T \times F}$ belonging to a single channel and split.
- **Sliding Window**: A fixed-length contiguous slice $X_{t : t+W} \in \mathbb{R}^{W \times F}$ extracted with a configurable `stride` ($S$).
- **Prediction Target**: The future telemetry value $y = X_{t + W + H - 1, \text{target\_col}}$ at horizon $H \ge 1$.

### 4.2 Leakage-Safe Per-Channel Scaling
- Each channel has its own physical scale and noise floor, so scalers are fit **per channel** and **strictly on the training split** (`ChannelPreprocessor.fit(train_split)`), never on validation, test, or anomaly labels.
- **Why `RobustScaler` (default)**: Resistant to occasional nominal spikes in training data; falls back to `std` then `1.0` for constant training channels (14 channels in SMAP/MSL, including `M-6`), preventing division by zero. Command columns (`{0.0, 1.0}`) remain unscaled.

### 4.3 Causal Feature Engineering
- Classical models (e.g., Isolation Forest) need tabular summaries at each timestep $t$: rolling mean/std/min/max/range, first/abs differences, guarded rate of change, lags, and command activity count.
- **Causality**: At index $t$, features only read $[t - w + 1, t]$. The first `warmup_steps` rows are explicitly dropped so incomplete windows never bias training.

### 4.4 What Phase 02 EDA Visualizations Reveal (and Do Not Prove)
- `01_smap_vs_msl_overview.png`: Reveals dataset imbalance (55 SMAP vs 27 MSL; 62 point vs 43 contextual), not model difficulty.
- `02_channel_lengths_and_anomaly_rates.png`: Reveals ~12% average anomalous test coverage and variable channel lengths (requiring per-channel window counts), not anomaly severity.
- `03_train_vs_test_distributions.png`: Reveals mean/std shift between train and test on several channels and highlights constant-train channels; does not prove whether shifts are anomalies or normal regime changes.
- `04_point_anomaly_examples.png` & `05_contextual_anomaly_examples.png`: Illustrate sharp spikes (`M-6`, `S-1`) vs. temporal/contextual anomalies (`P-1`, `M-1`) that stay within `[-1, 1]`.
- `06_normal_vs_anomalous_density.png`: Shows that for contextual channels (`P-1`), normal and anomalous value histograms overlap heavily—proving static thresholds alone cannot separate them.

---

## 5. Phase 03 Concepts: Baselines, Isolation Forest & Evaluation

### 5.1 Statistical Baselines (Single-Channel)
- **Z-Score (`standard` & `robust`)**: Measures normalized deviation $|x_t - c| / s$ using **training-only** center/scale (`mean/std` or `median/1.4826*MAD`). Zero-variance training channels guard `scale=1.0` so spikes are scored by raw deviation rather than `NaN`. Fast and interpretable, but blind to temporal context.
- **Rolling IQR (Causal)**: Computes trailing median and IQR over $[t - W + 1, t]$. Adapts to slow regime drifts, but warm-up indices $[0, W-2]$ cannot be scored and are explicitly masked (`valid_mask=False`).
- **EWMA (Causal)**: $s_t = \alpha x_t + (1 - \alpha) s_{t-1}$ with residual $r_t = |x_t - s_{t-1}|$ normalized by training residual scale. Captures local trend changes with $O(1)$ memory, though sensitive to $\alpha$ and step-change adaptation (rapidly absorbs prolonged anomalies).

### 5.2 Isolation Forest & Scoring Convention
- **Intuition**: Randomly splits feature space; anomalies are sparse and isolated in **fewer splits (shorter average path length)**.
- **Scikit-learn Scoring**: `score_samples(X)` returns negative average path length (lower = more anomalous), and `decision_function(X) = score_samples(X) - offset_`. We negate `score_samples(X)` (`-score_samples(X)`) so **higher = more anomalous** across all detectors.
- **Unsupervised Validation Calibration**: Since SMAP/MSL has no anomaly labels in `train/*.npy`, thresholds are calibrated via an upper quantile (e.g., `0.99`) of **validation** scores—never test labels.

### 5.3 Pointwise vs. Event-Level Evaluation & Macro vs. Micro
- **Pointwise**: Evaluates every valid timestep (`TP, FP, TN, FN, Precision, Recall, F1, Specificity, FPR`).
- **Event/Segment-Aware**: Converts predictions into contiguous inclusive `[start, end]` intervals and marks a ground-truth event detected if any predicted interval overlaps it ($p_s \le g_e$ and $p_e \ge g_s$). Tracks detection delay and false alarms per 1,000 timesteps.
- **Macro vs. Micro**: **Macro** averages metrics equally across all channels (treats short MSL channels and long SMAP channels equally). **Micro** pools raw `TP/FP/TN/FN` (or event counts) before dividing (weights longer channels / event-rich channels proportionally).

---

## 6. Phase 04 Concepts: Deep Learning, LSTM Forecaster & Dynamic Thresholding

### 6.1 Neural Networks, RNNs, and LSTMs
- **Neural Network**: Composes affine layers ($Wx + b$) with nonlinear activations to learn complex input-output mappings via gradient-based optimization.
- **Recurrent Neural Network (RNN)**: Processes sequences step by step by maintaining a hidden state $h_t$, but suffers from vanishing/exploding gradients over long horizons (e.g., 100–250 telemetry steps).
- **LSTM Architecture**: Introduces a **cell state ($c_t$)** acting as a protected memory highway alongside **hidden state ($h_t$)**, controlled by three sigmoid/tanh gates:
  - **Forget Gate ($f_t$)**: Decides what fraction of previous $c_{t-1}$ to discard.
  - **Input Gate ($i_t$)**: Decides what new candidate information $\tilde{c}_t$ to write into $c_t$.
  - **Output Gate ($o_t$)**: Controls what part of $c_t$ is exposed as $h_t$.
- **Why Suitable for Telemetry**: Captures long-range temporal dependencies AND responds to one-hot command transitions (`col 1..n-1`) without manual feature engineering.

### 6.2 Forward Pass, BPTT, Loss, Optimizer, Epochs & Early Stopping
- **Forward Propagation**: Input `(B, W, F)` passes through `nn.LSTM(batch_first=True)` → final step `lstm_out[:, -1, :]` `(B, H)` → `nn.Linear(H, horizon)` → `(B, horizon)`.
- **Backpropagation Through Time (BPTT)**: Unrolls gradients across the `W` timesteps; stabilized with `clip_grad_norm_(max_norm=1.0)` to prevent exploding gradients.
- **Loss & Optimizer**: `MSELoss` (or `HuberLoss`) minimized by `Adam(lr=1e-3)` over mini-batches (`batch_size=64`) per epoch; **Early Stopping** monitors chronological validation loss and restores the best checkpoint.

### 6.3 Forecasting Residuals & Telemanom Dynamic Thresholding
- **Prediction Residuals**: $e_t = |y_t - \hat{y}_t|$ (and $e_t^2$), aligned strictly to `target_index`, with unpredicted warm-up indices `[0 .. W + H - 2]` masked as `valid_mask=False`.
- **Nonparametric Dynamic Thresholding (`DynamicThresholder`)**:
  1. Smooths $e_t$ causally via EWMA ($e_s$).
  2. Searches $\epsilon = \mu + z\sigma$ over $z \in [2.5, 10.0]$ maximizing $\frac{\Delta\mu + \Delta\sigma}{|e_a| + |E_{seq}|^2}$.
  3. **False-Positive Pruning (`p=0.13`)**: Ranks anomalous segments by peak error and prunes trailing segments that do not drop by $\ge 13\%$ from the prior peak or stand $\ge 13\%$ above normal max.
- **Faithful Reproduction vs. Adaptation**: Preserves Telemanom's EWMA error smoothing, nonparametric $(\Delta\mu + \Delta\sigma)/(|e_a| + |E_{seq}|^2)$ objective, and `p=0.13` pruning; adapts `window_size=100`, `hidden_dim=64`, and chronological validation reference statistics for 8 GB RAM CPU efficiency.

---

## 7. Phase 05 Concepts: LSTM Autoencoder & Unified Model Registry

### 7.1 Autoencoders, Encoder/Decoder, and Latent Space
- **Autoencoder**: Unsupervised neural network trained to reconstruct its own input sequence $X \approx \hat{X}$ through an information bottleneck (**latent representation** $z \in \mathbb{R}^{d_z}$).
- **Encoder**: `nn.LSTM` reads `(B, L, F)` and projects final hidden state $h_L$ to $z$.
- **Decoder**: Projects $z$ back to hidden space, repeats across `L` steps, and runs `nn.LSTM` + `nn.Linear` to output `(B, L, F)`.
- **Reconstruction-Based Anomaly Detection**: Normal patterns compress cleanly (low MSE); unseen anomalies fail to reconstruct accurately (high MSE).

### 7.2 Overlapping Window Aggregation & Boundary Coverage
- With `stride=1` and `sequence_length=L`, each interior timestep $t$ appears in up to $L$ overlapping windows, while endpoints $0$ and $N-1$ appear in $1$ window.
- `reconstruct_and_score` averages per-timestep squared errors across all covering windows (`error_sum[t] / count[t]`) and sets `valid_mask[t] = (count[t] > 0)`, achieving `44,158` evaluated steps across the 8 channels (same as full-stream Z-score; `800` more than `lstm_forecaster` which masks `100` warm-up steps per channel).

### 7.3 Validation-Only Threshold Calibration vs. Dynamic Thresholding
- Forecasting errors (`lstm_forecaster`) used Telemanom's dynamic thresholding over test error curves with validation reference stats.
- For reconstruction errors (`lstm_autoencoder`), we use strictly **validation-only** `robust_mad` ($\text{median}(e_{\text{val}}) + k \cdot 1.4826 \cdot \text{MAD}(e_{\text{val}})$, $k=4.0$, guarded by `min_scale=1e-4`), touching zero test data or test labels. Without post-hoc segment merging/pruning, raw pointwise thresholding achieves high event recall (`12/13` = `92.3%`) but higher false-alarm fragmentation (`48.39` FA/1k).

### 7.4 Unified Model Registry & Evaluation Fairness
- `ModelRegistry` (`artifacts/registry/registry.json`) tracks all 4 model families with SHA-256 artifact integrity checks, lazy single-model loading (`weights_only=True`), and `evaluation_protocol` guards in `best_model()` so incompatible protocols are never silently mixed.

---

## 8. Phase 06 Concepts: Persistence, Model Serving & REST APIs

- **SQLite & Relational Schemas**: File-based ACID relational database (`channels`, `inference_runs`, `anomaly_detections`, `schema_version`) using foreign keys (`PRAGMA foreign_keys = ON`), indexes, and atomic transactions (commit or rollback).
- **FastAPI, REST & Pydantic**: Type-safe HTTP/JSON endpoints with automatic OpenAPI docs, Pydantic v2 input validation (sequence bounds, finite floats), dependency injection (`AppContainer`), and synchronous `def` inference routes executed in FastAPI's threadpool so CPU PyTorch inference does not block the async event loop.
- **LRU Model Caching**: `LRUModelCache(max_size=4)` with per-`model_id` load locks ensures bounded RAM on 8 GB systems and prevents duplicate concurrent loads.
- **Raw vs. Post-Processed Detections**: Raw scores and raw pointwise threshold crossings (`raw_scores`, `raw_predictions`) are preserved alongside post-processed intervals (causal EWMA + gap merging + minimum segment length) to eliminate fragmentation without hiding raw model behavior.


---

## 9. Phase 09 Concepts: Multi-Feature Reconstruction Scoring & Temporal Alignment

### 9.1 Multi-Feature Error Standardization
- In multivariate spacecraft telemetry (`P-1` has 25 features: 1 telemetry value + 24 binary command indicators), naive feature averaging (`mean_all`) lets noisy or uninformative command channels dilute/corrupt the anomaly score (`3,090` false alarms vs `2,137` for `target_col`).
- `standardized_all` fits per-feature `median` and `1.4826 * MAD` strictly on train/val reconstruction errors (`fit_feature_error_stats`), clamping constant features with `min_scale=1e-3`, then averages `max(0, (e_j - center_j) / scale_j)`. On the 8-channel benchmark this achieved **13/13 (100%) event recall** and reduced mean detection delay from `21.00` to `12.98` timesteps.

### 9.2 Temporal Alignment vs. Causal EWMA Tail Decay
- `reconstruct_and_score` averages overlapping window errors per exact timestep (`error_sum[t] / count[t]`), introducing **zero** window spillover: an injected `[30, 39]` spike scores `> threshold` on exact indices `[30..39]`.
- Causal EWMA (`s_t = alpha * e_t + (1 - alpha) * s_{t-1}`) introduces exponential tail decay after sharp spikes (`e_peak * (1 - alpha)^k > threshold`), extending `[30, 39]` to `[30, 55]` at `alpha=0.25`. Switching default `smoothing_method` to `"none"` or `"rolling_median"` preserves sharp boundaries while `merge_gap` + `min_segment_length` cuts autoencoder false alarms by **72.4%** (`48.39` -> `13.34` FA/1k).
