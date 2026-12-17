"""CPU-friendly LSTM Autoencoder training, reconstruction scoring, and calibration."""

from __future__ import annotations

import copy
import platform
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import nn

from spacecraft_ai.models.lstm_autoencoder import (
    LSTMAutoencoder,
    LSTMAutoencoderConfig,
    save_autoencoder_checkpoint,
)
from spacecraft_ai.preprocessing.scaling import (
    ChannelPreprocessor,
    PreprocessingConfig,
    split_train_validation,
)
from spacecraft_ai.training.trainer import set_reproducible_seed

ScoreMode = Literal["target_col", "mean_all", "standardized_all", "weighted_target_cmd"]
CalibrationMethod = Literal["val_quantile", "robust_mad"]


@dataclass(frozen=True)
class FeatureErrorStats:
    """Per-feature reconstruction error center and scale fit on train/val only."""

    center: np.ndarray
    scale: np.ndarray


@dataclass(frozen=True)
class AutoencoderTrainingConfig:
    """Reproducible CPU training configuration for LSTM Autoencoder."""

    sequence_length: int = 50
    stride: int = 1
    hidden_dim: int = 32
    latent_dim: int = 16
    num_layers: int = 1
    dropout: float = 0.0
    batch_size: int = 64
    epochs: int = 15
    lr: float = 1e-3
    grad_clip: float = 1.0
    patience: int = 3
    val_fraction: float = 0.15
    seed: int = 42


@dataclass
class AutoencoderTrainingResult:
    """Trained autoencoder, fitted preprocessor, and epoch loss history."""

    chan_id: str
    model: LSTMAutoencoder
    preprocessor: ChannelPreprocessor
    train_losses: list[float]
    val_losses: list[float]
    best_epoch: int
    best_val_loss: float
    train_length: int
    val_length: int
    duration_sec: float
    checkpoint_dir: Path | None = None


@dataclass(frozen=True)
class ReconstructionOutput:
    """Aligned per-timestep reconstruction errors and valid coverage mask."""

    chan_id: str
    split_name: str
    timestamps: np.ndarray
    errors: np.ndarray
    valid_mask: np.ndarray
    overlap_counts: np.ndarray
    score_mode: ScoreMode


class AutoencoderWindowSequence:
    """Lazy, channel-isolated sliding-window generator for sequence reconstruction."""

    def __init__(self, data: np.ndarray, *, sequence_length: int = 50, stride: int = 1) -> None:
        if data.ndim != 2:
            raise ValueError(f"Expected 2D array, got {data.ndim}D")
        if sequence_length < 2 or stride < 1:
            raise ValueError("sequence_length must be >= 2 and stride >= 1")
        self.data = np.asarray(data, dtype=np.float32)
        self.sequence_length = sequence_length
        self.stride = stride
        if len(self.data) < sequence_length:
            self._num_windows = 0
        else:
            self._num_windows = ((len(self.data) - sequence_length) // stride) + 1

    def __len__(self) -> int:
        return self._num_windows

    def start_index(self, idx: int) -> int:
        return idx * self.stride

    def iter_batches(self, batch_size: int = 64) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield (X_batch, start_indices) in float32 without materializing all windows."""
        for b_start in range(0, self._num_windows, batch_size):
            b_end = min(b_start + batch_size, self._num_windows)
            actual = b_end - b_start
            x_batch = np.empty(
                (actual, self.sequence_length, self.data.shape[1]), dtype=np.float32
            )
            starts = np.empty((actual,), dtype=np.int64)
            for offset, win_idx in enumerate(range(b_start, b_end)):
                s = win_idx * self.stride
                x_batch[offset] = self.data[s : s + self.sequence_length]
                starts[offset] = s
            yield x_batch, starts


def _evaluate_ae_loss(
    model: LSTMAutoencoder,
    seq: AutoencoderWindowSequence,
    criterion: nn.Module,
    batch_size: int,
) -> float:
    if len(seq) == 0:
        return float("nan")
    model.eval()
    total_loss = 0.0
    total_count = 0
    with torch.no_grad():
        for x_np, _ in seq.iter_batches(batch_size=batch_size):
            x_t = torch.from_numpy(x_np)
            recon = model(x_t)
            loss = criterion(recon, x_t)
            total_loss += float(loss.item()) * len(x_np)
            total_count += len(x_np)
    return total_loss / max(total_count, 1)


def train_channel_autoencoder(
    train_raw: np.ndarray,
    *,
    chan_id: str,
    config: AutoencoderTrainingConfig | None = None,
    prep_config: PreprocessingConfig | None = None,
    artifact_dir: Path | None = None,
) -> AutoencoderTrainingResult:
    """Train an LSTMAutoencoder strictly on train_raw using chronological train/val split."""
    cfg = config or AutoencoderTrainingConfig()
    p_cfg = prep_config or PreprocessingConfig(val_fraction=cfg.val_fraction)
    set_reproducible_seed(cfg.seed)
    t0 = time.perf_counter()

    tr_split, val_split = split_train_validation(train_raw, val_fraction=cfg.val_fraction)
    prep = ChannelPreprocessor(chan_id, p_cfg).fit(tr_split)
    tr_scaled = prep.transform(tr_split)
    val_scaled = prep.transform(val_split) if len(val_split) > 0 else val_split

    tr_seq = AutoencoderWindowSequence(
        tr_scaled, sequence_length=cfg.sequence_length, stride=cfg.stride
    )
    val_seq = AutoencoderWindowSequence(
        val_scaled, sequence_length=cfg.sequence_length, stride=cfg.stride
    )

    if len(tr_seq) == 0:
        raise ValueError(
            f"[{chan_id}] Training split too short ({len(tr_scaled)}) "
            f"for sequence_length={cfg.sequence_length}."
        )

    model_cfg = LSTMAutoencoderConfig(
        input_dim=int(tr_scaled.shape[1]),
        hidden_dim=cfg.hidden_dim,
        latent_dim=cfg.latent_dim,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
        sequence_length=cfg.sequence_length,
    )
    model = LSTMAutoencoder(model_cfg)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    train_losses: list[float] = []
    val_losses: list[float] = []
    best_val = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_samples = 0

        for x_np, _ in tr_seq.iter_batches(batch_size=cfg.batch_size):
            x_t = torch.from_numpy(x_np)
            optimizer.zero_grad(set_to_none=True)
            recon = model(x_t)
            loss = criterion(recon, x_t)
            loss.backward()
            if cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip)
            optimizer.step()

            epoch_loss += float(loss.item()) * len(x_np)
            n_samples += len(x_np)

        tr_loss = epoch_loss / max(n_samples, 1)
        val_loss = _evaluate_ae_loss(model, val_seq, criterion, cfg.batch_size)
        monitor_loss = val_loss if np.isfinite(val_loss) else tr_loss

        train_losses.append(tr_loss)
        val_losses.append(val_loss)

        if monitor_loss < best_val - 1e-6:
            best_val = monitor_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    duration = time.perf_counter() - t0

    ckpt_dir: Path | None = None
    if artifact_dir is not None:
        ckpt_dir = artifact_dir / chan_id
        prep.save(ckpt_dir / "preprocessor.json")
        save_autoencoder_checkpoint(
            ckpt_dir,
            model,
            metadata={
                "chan_id": chan_id,
                "seed": cfg.seed,
                "python_version": platform.python_version(),
                "torch_version": torch.__version__,
                "training_config": asdict(cfg),
                "preprocessing_config": asdict(p_cfg),
                "train_length": len(tr_split),
                "val_length": len(val_split),
                "best_epoch": best_epoch,
                "best_val_loss": best_val,
                "duration_sec": round(duration, 4),
                "train_losses": train_losses,
                "val_losses": val_losses,
            },
        )

    return AutoencoderTrainingResult(
        chan_id=chan_id,
        model=model,
        preprocessor=prep,
        train_losses=train_losses,
        val_losses=val_losses,
        best_epoch=best_epoch,
        best_val_loss=best_val,
        train_length=len(tr_split),
        val_length=len(val_split),
        duration_sec=duration,
        checkpoint_dir=ckpt_dir,
    )


def fit_feature_error_stats(
    model: LSTMAutoencoder,
    preprocessor: ChannelPreprocessor,
    train_or_val_raw: np.ndarray,
    *,
    stride: int = 1,
    batch_size: int = 128,
    min_scale: float = 1e-3,
) -> FeatureErrorStats:
    """Fit per-feature robust error normalization strictly on train/val data."""
    scaled = preprocessor.transform(train_or_val_raw)
    seq_len = model.config.sequence_length
    seq = AutoencoderWindowSequence(scaled, sequence_length=seq_len, stride=stride)
    n_feat = scaled.shape[1]
    if len(seq) == 0:
        return FeatureErrorStats(
            center=np.zeros(n_feat, dtype=np.float32),
            scale=np.ones(n_feat, dtype=np.float32),
        )

    feat_sum = np.zeros((len(scaled), n_feat), dtype=np.float64)
    counts = np.zeros(len(scaled), dtype=np.int64)
    model.eval()
    with torch.no_grad():
        for x_np, starts in seq.iter_batches(batch_size=batch_size):
            recon_np = model(torch.from_numpy(x_np)).cpu().numpy().astype(np.float32, copy=False)
            sq_err = (x_np - recon_np) ** 2
            for b_idx, start in enumerate(starts):
                s = int(start)
                feat_sum[s : s + seq_len] += sq_err[b_idx]
                counts[s : s + seq_len] += 1

    valid = counts > 0
    per_step_err = (feat_sum[valid] / counts[valid][:, None]).astype(np.float32)
    med = np.median(per_step_err, axis=0).astype(np.float32)
    mad = np.median(np.abs(per_step_err - med), axis=0).astype(np.float32)
    scale = (1.4826 * mad).astype(np.float32)
    low_scale = scale <= min_scale
    if np.any(low_scale):
        std = np.std(per_step_err, axis=0).astype(np.float32)
        scale = np.where(low_scale, np.maximum(std, np.float32(min_scale)), scale)
    return FeatureErrorStats(center=med, scale=scale.astype(np.float32))


def reconstruct_and_score(
    model: LSTMAutoencoder,
    preprocessor: ChannelPreprocessor,
    raw_arr: np.ndarray,
    *,
    chan_id: str,
    split_name: str = "test",
    stride: int = 1,
    batch_size: int = 128,
    score_mode: ScoreMode = "target_col",
    feature_stats: FeatureErrorStats | None = None,
) -> ReconstructionOutput:
    """Reconstruct overlapping windows and average per-timestep squared errors in float32."""
    n = len(raw_arr)
    scaled = preprocessor.transform(raw_arr)
    seq_len = model.config.sequence_length
    seq = AutoencoderWindowSequence(scaled, sequence_length=seq_len, stride=stride)

    error_sum = np.zeros(n, dtype=np.float64)
    counts = np.zeros(n, dtype=np.int64)

    if len(seq) > 0:
        model.eval()
        with torch.no_grad():
            for x_np, starts in seq.iter_batches(batch_size=batch_size):
                x_t = torch.from_numpy(x_np)
                recon_np = model(x_t).cpu().numpy().astype(np.float32, copy=False)
                sq_err = (x_np - recon_np) ** 2  # (B, L, F)

                if score_mode == "target_col":
                    step_err = sq_err[:, :, 0]  # (B, L)
                elif score_mode == "mean_all":
                    step_err = np.mean(sq_err, axis=2)  # (B, L)
                elif score_mode == "standardized_all":
                    if feature_stats is None:
                        raise ValueError("feature_stats required for score_mode='standardized_all'")
                    norm_err = np.maximum(
                        0.0, (sq_err - feature_stats.center) / feature_stats.scale
                    )
                    step_err = np.mean(norm_err, axis=2)
                elif score_mode == "weighted_target_cmd":
                    if sq_err.shape[2] > 1:
                        cmd_err = np.mean(sq_err[:, :, 1:], axis=2)
                        step_err = 0.8 * sq_err[:, :, 0] + 0.2 * cmd_err
                    else:
                        step_err = sq_err[:, :, 0]
                else:
                    raise ValueError(f"Unsupported score_mode: {score_mode!r}")

                for b_idx, start in enumerate(starts):
                    end = int(start) + seq_len
                    error_sum[int(start) : end] += step_err[b_idx]
                    counts[int(start) : end] += 1

    valid_mask = counts > 0
    errors = np.zeros(n, dtype=np.float32)
    errors[valid_mask] = (error_sum[valid_mask] / counts[valid_mask]).astype(np.float32)

    return ReconstructionOutput(
        chan_id=chan_id,
        split_name=split_name,
        timestamps=np.arange(n, dtype=np.int64),
        errors=errors,
        valid_mask=valid_mask,
        overlap_counts=counts,
        score_mode=score_mode,
    )


def calibrate_reconstruction_threshold(
    val_errors: np.ndarray,
    val_valid_mask: np.ndarray,
    *,
    method: CalibrationMethod = "robust_mad",
    quantile: float = 0.99,
    mad_k: float = 4.0,
    min_scale: float = 1e-4,
) -> float:
    """Calibrate an anomaly threshold strictly from validation reconstruction errors.

    Handles short or constant validation sequences gracefully without touching test labels.
    """
    valid = np.asarray(val_errors, dtype=np.float32)[np.asarray(val_valid_mask, dtype=bool)]
    if len(valid) < 5:
        return float(max(min_scale, float(np.max(valid)) if len(valid) > 0 else min_scale))

    if method == "val_quantile":
        q_val = float(np.quantile(valid, quantile))
        return float(max(q_val, min_scale))

    if method == "robust_mad":
        med = float(np.median(valid))
        mad = float(np.median(np.abs(valid - med)))
        scale = 1.4826 * mad
        if scale <= min_scale:
            std = float(np.std(valid))
            scale = max(std, min_scale)
        return float(med + mad_k * scale)

    raise ValueError(f"Unsupported calibration method: {method!r}")
