"""Channel-aware, leakage-safe scaling, imputation, and train/val splitting."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np

ScalerMethod = Literal["robust", "standard", "minmax"]


@dataclass(frozen=True)
class PreprocessingConfig:
    """Reproducible configuration for channel-aware preprocessing."""

    scaler_method: ScalerMethod = "robust"
    scale_command_features: bool = False
    val_fraction: float = 0.15
    eps: float = 1e-8


def impute_missing_values(arr: np.ndarray) -> np.ndarray:
    """Replace non-finite values (NaN/Inf) causally via forward-fill then backward-fill.

    Returns a float32 array without mutating the input array.
    """
    out = np.array(arr, dtype=np.float32, copy=True)
    if out.ndim != 2:
        raise ValueError(f"Expected 2D array for imputation, got {out.ndim}D")

    if np.isfinite(out).all():
        return out

    n_rows, n_cols = out.shape
    for col in range(n_cols):
        series = out[:, col]
        finite_mask = np.isfinite(series)
        if not finite_mask.any():
            out[:, col] = 0.0
            continue
        if finite_mask.all():
            continue

        # Forward-fill then backward-fill leading non-finite values
        last_valid = np.nan
        first_valid_idx = int(np.argmax(finite_mask))
        first_val = series[first_valid_idx]
        for i in range(n_rows):
            if np.isfinite(series[i]):
                last_valid = series[i]
            else:
                series[i] = first_val if i < first_valid_idx else last_valid
    return out


def split_train_validation(
    train_arr: np.ndarray, *, val_fraction: float = 0.15
) -> tuple[np.ndarray, np.ndarray]:
    """Chronologically split training telemetry into train and validation partitions.

    Never shuffles time-series observations; preserves temporal order.
    """
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in [0.0, 1.0), got {val_fraction}")
    if val_fraction == 0.0 or len(train_arr) < 2:
        return train_arr, train_arr[:0]

    split_idx = int(len(train_arr) * (1.0 - val_fraction))
    split_idx = max(1, min(split_idx, len(train_arr) - 1))
    return train_arr[:split_idx], train_arr[split_idx:]


class ChannelPreprocessor:
    """Channel-specific scaler fit strictly on training data and serialized as JSON."""

    def __init__(self, chan_id: str, config: PreprocessingConfig | None = None) -> None:
        self.chan_id = chan_id
        self.config = config or PreprocessingConfig()
        self.center_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.n_features_: int | None = None

    def _target_columns(self, n_features: int) -> slice:
        return slice(0, n_features) if self.config.scale_command_features else slice(0, 1)

    def fit(self, train_arr: np.ndarray) -> ChannelPreprocessor:
        """Fit scaling parameters strictly on training data (never val/test)."""
        if train_arr.ndim != 2 or train_arr.shape[0] == 0:
            raise ValueError(f"[{self.chan_id}] Cannot fit on shape {train_arr.shape}")

        clean = impute_missing_values(train_arr)
        self.n_features_ = int(clean.shape[1])
        cols = self._target_columns(self.n_features_)
        subset = clean[:, cols].astype(np.float32, copy=False)

        method = self.config.scaler_method
        if method == "robust":
            q25, med, q75 = np.percentile(subset, [25.0, 50.0, 75.0], axis=0)
            center = med.astype(np.float32)
            scale = (q75 - q25).astype(np.float32)
            # Fallback to std if IQR is 0 (e.g., sparse spikes), then 1.0 if constant
            zero_iqr = scale <= self.config.eps
            if np.any(zero_iqr):
                std = np.std(subset, axis=0).astype(np.float32)
                scale = np.where(zero_iqr, std, scale)
        elif method == "standard":
            center = np.mean(subset, axis=0).astype(np.float32)
            scale = np.std(subset, axis=0).astype(np.float32)
        elif method == "minmax":
            c_min = np.min(subset, axis=0).astype(np.float32)
            c_max = np.max(subset, axis=0).astype(np.float32)
            center = c_min
            scale = (c_max - c_min).astype(np.float32)
        else:
            raise ValueError(f"Unsupported scaler_method: {method!r}")

        # Guard constant channels (e.g., M-6 train) against division by zero
        scale = np.where(scale <= self.config.eps, np.float32(1.0), scale).astype(np.float32)
        self.center_ = center
        self.scale_ = scale
        return self

    def transform(self, arr: np.ndarray) -> np.ndarray:
        """Apply training-fitted transformation and return a float32 array."""
        if self.center_ is None or self.scale_ is None or self.n_features_ is None:
            raise RuntimeError(
                f"[{self.chan_id}] ChannelPreprocessor must be fit before transform."
            )
        if arr.ndim != 2 or arr.shape[1] != self.n_features_:
            raise ValueError(
                f"[{self.chan_id}] Expected {self.n_features_} features, got {arr.shape}"
            )

        out = impute_missing_values(arr)
        cols = self._target_columns(self.n_features_)
        out[:, cols] = ((out[:, cols] - self.center_) / self.scale_).astype(np.float32)
        return out

    def fit_transform(self, train_arr: np.ndarray) -> np.ndarray:
        """Fit on train_arr and return transformed float32 train_arr."""
        return self.fit(train_arr).transform(train_arr)

    def save(self, path: Path) -> Path:
        """Persist fitted preprocessing state as JSON."""
        if self.center_ is None or self.scale_ is None or self.n_features_ is None:
            raise RuntimeError("Cannot save unfitted ChannelPreprocessor.")
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "chan_id": self.chan_id,
            "config": asdict(self.config),
            "n_features": self.n_features_,
            "center": self.center_.tolist(),
            "scale": self.scale_.tolist(),
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> ChannelPreprocessor:
        """Restore a fitted ChannelPreprocessor from JSON."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        cfg = PreprocessingConfig(**payload["config"])
        obj = cls(chan_id=str(payload["chan_id"]), config=cfg)
        obj.n_features_ = int(payload["n_features"])
        obj.center_ = np.asarray(payload["center"], dtype=np.float32)
        obj.scale_ = np.asarray(payload["scale"], dtype=np.float32)
        return obj
