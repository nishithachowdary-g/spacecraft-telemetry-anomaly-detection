"""CPU-friendly LSTM Autoencoder for sequence reconstruction and anomaly scoring."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True)
class LSTMAutoencoderConfig:
    """Architecture configuration for CPU-friendly LSTM Autoencoder."""

    input_dim: int
    hidden_dim: int = 32
    latent_dim: int = 16
    num_layers: int = 1
    dropout: float = 0.0
    sequence_length: int = 50

    def __post_init__(self) -> None:
        if self.input_dim < 1:
            raise ValueError(f"input_dim must be >= 1, got {self.input_dim}")
        if self.hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {self.hidden_dim}")
        if self.latent_dim < 1:
            raise ValueError(f"latent_dim must be >= 1, got {self.latent_dim}")
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}")
        if self.sequence_length < 2:
            raise ValueError(f"sequence_length must be >= 2, got {self.sequence_length}")


class LSTMAutoencoder(nn.Module):
    """Sequence-to-sequence LSTM Autoencoder for telemetry reconstruction.

    Input shape:  (batch_size, sequence_length, input_dim), dtype=float32
    Latent shape: (batch_size, latent_dim)
    Output shape: (batch_size, sequence_length, input_dim), dtype=float32
    """

    def __init__(self, config: LSTMAutoencoderConfig) -> None:
        super().__init__()
        self.config = config
        effective_dropout = config.dropout if config.num_layers > 1 else 0.0

        self.encoder = nn.LSTM(
            input_size=config.input_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=effective_dropout,
        )
        self.to_latent = nn.Linear(config.hidden_dim, config.latent_dim)
        self.from_latent = nn.Linear(config.latent_dim, config.hidden_dim)
        self.decoder = nn.LSTM(
            input_size=config.hidden_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=effective_dropout,
        )
        self.output_proj = nn.Linear(config.hidden_dim, config.input_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input sequence (B, L, F) into latent representation (B, latent_dim)."""
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input (B, L, F), got {tuple(x.shape)}")
        _, (h_n, _) = self.encoder(x)
        # Final layer hidden state: (B, hidden_dim)
        return self.to_latent(h_n[-1])

    def decode(self, z: torch.Tensor, seq_len: int) -> torch.Tensor:
        """Reconstruct sequence (B, seq_len, input_dim) from latent vector (B, latent_dim)."""
        dec_in = torch.tanh(self.from_latent(z)).unsqueeze(1).repeat(1, seq_len, 1)
        dec_out, _ = self.decoder(dec_in)
        return self.output_proj(dec_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode(x)
        return self.decode(z, x.shape[1])


def save_autoencoder_checkpoint(
    checkpoint_dir: Path,
    model: LSTMAutoencoder,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Safely save autoencoder state_dict and JSON metadata."""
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


def load_autoencoder_checkpoint(checkpoint_dir: Path) -> tuple[LSTMAutoencoder, dict[str, Any]]:
    """Safely load LSTMAutoencoder on CPU using weights_only=True."""
    weights_path = checkpoint_dir / "weights.pt"
    meta_path = checkpoint_dir / "metadata.json"
    if not weights_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"Incomplete autoencoder checkpoint in {checkpoint_dir}")

    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    cfg = LSTMAutoencoderConfig(**payload["model_config"])
    model = LSTMAutoencoder(cfg)
    state_dict = torch.load(weights_path, map_location=torch.device("cpu"), weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model, payload.get("metadata", {})
