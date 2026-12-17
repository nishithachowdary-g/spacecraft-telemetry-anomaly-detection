"""Channel-specific CPU LSTM training with early stopping and lazy batching."""

from __future__ import annotations

import copy
import platform
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import nn

from spacecraft_ai.models.lstm_forecaster import (
    LSTMForecaster,
    LSTMForecasterConfig,
    save_lstm_checkpoint,
)
from spacecraft_ai.preprocessing.scaling import (
    ChannelPreprocessor,
    PreprocessingConfig,
    split_train_validation,
)
from spacecraft_ai.preprocessing.windowing import SlidingWindowSequence, WindowConfig


@dataclass(frozen=True)
class TrainingConfig:
    """Reproducible CPU training configuration."""

    window_size: int = 100
    stride: int = 1
    horizon: int = 1
    hidden_dim: int = 64
    num_layers: int = 2
    dropout: float = 0.2
    batch_size: int = 64
    epochs: int = 15
    lr: float = 1e-3
    grad_clip: float = 1.0
    patience: int = 3
    val_fraction: float = 0.15
    seed: int = 42
    loss_type: Literal["mse", "huber"] = "mse"


@dataclass
class TrainingResult:
    """Trained model, fitted preprocessor, and training/validation history."""

    chan_id: str
    model: LSTMForecaster
    preprocessor: ChannelPreprocessor
    train_losses: list[float]
    val_losses: list[float]
    best_epoch: int
    best_val_loss: float
    train_length: int
    val_length: int
    duration_sec: float
    checkpoint_dir: Path | None = None


def set_reproducible_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch CPU seeds for deterministic execution."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _evaluate_loss(
    model: LSTMForecaster,
    seq: SlidingWindowSequence,
    criterion: nn.Module,
    batch_size: int,
) -> float:
    if len(seq) == 0:
        return float("nan")
    model.eval()
    total_loss = 0.0
    total_count = 0
    with torch.no_grad():
        for x_np, y_np, _ in seq.iter_batches(batch_size=batch_size):
            x_t = torch.from_numpy(x_np)
            y_t = torch.from_numpy(y_np).unsqueeze(-1)
            preds = model(x_t)
            loss = criterion(preds, y_t)
            total_loss += float(loss.item()) * len(x_np)
            total_count += len(x_np)
    return total_loss / max(total_count, 1)


def train_channel_forecaster(
    train_raw: np.ndarray,
    *,
    chan_id: str,
    config: TrainingConfig | None = None,
    prep_config: PreprocessingConfig | None = None,
    artifact_dir: Path | None = None,
) -> TrainingResult:
    """Train an LSTMForecaster strictly on train_raw (chronological train/val split)."""
    cfg = config or TrainingConfig()
    p_cfg = prep_config or PreprocessingConfig(val_fraction=cfg.val_fraction)
    set_reproducible_seed(cfg.seed)
    t0 = time.perf_counter()

    tr_split, val_split = split_train_validation(train_raw, val_fraction=cfg.val_fraction)
    prep = ChannelPreprocessor(chan_id, p_cfg).fit(tr_split)
    tr_scaled = prep.transform(tr_split)
    val_scaled = prep.transform(val_split) if len(val_split) > 0 else val_split

    win_cfg = WindowConfig(
        window_size=cfg.window_size, stride=cfg.stride, horizon=cfg.horizon, target_col=0
    )
    tr_seq = SlidingWindowSequence(tr_scaled, chan_id=chan_id, split_name="train", config=win_cfg)
    val_seq = SlidingWindowSequence(val_scaled, chan_id=chan_id, split_name="val", config=win_cfg)

    if len(tr_seq) == 0:
        raise ValueError(
            f"[{chan_id}] Training split too short ({len(tr_scaled)}) "
            f"for window_size={cfg.window_size} + horizon={cfg.horizon}."
        )

    model_cfg = LSTMForecasterConfig(
        input_dim=int(tr_scaled.shape[1]),
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
        horizon=cfg.horizon,
    )
    model = LSTMForecaster(model_cfg)
    criterion: nn.Module = nn.MSELoss() if cfg.loss_type == "mse" else nn.HuberLoss()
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

        for x_np, y_np, _ in tr_seq.iter_batches(batch_size=cfg.batch_size):
            x_t = torch.from_numpy(x_np)
            y_t = torch.from_numpy(y_np).unsqueeze(-1)
            optimizer.zero_grad(set_to_none=True)
            preds = model(x_t)
            loss = criterion(preds, y_t)
            loss.backward()
            if cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip)
            optimizer.step()

            epoch_loss += float(loss.item()) * len(x_np)
            n_samples += len(x_np)

        tr_loss = epoch_loss / max(n_samples, 1)
        val_loss = _evaluate_loss(model, val_seq, criterion, cfg.batch_size)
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
        save_lstm_checkpoint(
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

    return TrainingResult(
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
