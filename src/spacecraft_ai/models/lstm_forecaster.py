"""Configurable PyTorch CPU LSTM forecaster and safe checkpoint persistence."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True)
class LSTMForecasterConfig:
    """Architecture configuration for CPU-friendly LSTM telemetry forecasting."""

    input_dim: int
    hidden_dim: int = 64
    num_layers: int = 2
    dropout: float = 0.2
    horizon: int = 1

    def __post_init__(self) -> None:
        if self.input_dim < 1:
            raise ValueError(f"input_dim must be >= 1, got {self.input_dim}")
        if self.hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {self.hidden_dim}")
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}")
        if self.horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {self.horizon}")


class LSTMForecaster(nn.Module):
    """Batch-first multi-layer LSTM predicting future telemetry values from history.

    Input shape:  (batch_size, window_size, input_dim), dtype=float32
    Hidden shape: (num_layers, batch_size, hidden_dim) for both h_n and c_n
    Output shape: (batch_size, horizon), dtype=float32
    """

    def __init__(self, config: LSTMForecasterConfig) -> None:
        super().__init__()
        self.config = config
        effective_dropout = config.dropout if config.num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=config.input_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=effective_dropout,
        )
        self.head = nn.Linear(config.hidden_dim, config.horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input (B, W, F), got shape {tuple(x.shape)}")
        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]
        return self.head(last_hidden)


def save_lstm_checkpoint(
    checkpoint_dir: Path,
    model: LSTMForecaster,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Safely save model state_dict and JSON metadata without custom pickled objects."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    weights_path = checkpoint_dir / "weights.pt"
    meta_path = checkpoint_dir / "metadata.json"

    torch.save(model.state_dict(), weights_path)
    payload = {
        "model_config": asdict(model.config),
        "metadata": metadata or {},
    }
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return checkpoint_dir


def load_lstm_checkpoint(checkpoint_dir: Path) -> tuple[LSTMForecaster, dict[str, Any]]:
    """Safely load LSTMForecaster on CPU using weights_only=True."""
    weights_path = checkpoint_dir / "weights.pt"
    meta_path = checkpoint_dir / "metadata.json"
    if not weights_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"Incomplete checkpoint in {checkpoint_dir}")

    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    cfg = LSTMForecasterConfig(**payload["model_config"])
    model = LSTMForecaster(cfg)
    state_dict = torch.load(weights_path, map_location=torch.device("cpu"), weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model, payload.get("metadata", {})
