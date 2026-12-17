"""Causal feature engineering for classical ML anomaly detectors (e.g., Isolation Forest)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FeatureConfig:
    """Configuration for causal rolling and lag feature extraction."""

    windows: tuple[int, ...] = (5, 20, 60)
    lags: tuple[int, ...] = (1, 5)
    target_col: int = 0
    include_command_activity: bool = True
    drop_warmup: bool = True
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if any(w < 2 for w in self.windows):
            raise ValueError(f"All rolling windows must be >= 2, got {self.windows}")
        if any(lag < 1 for lag in self.lags):
            raise ValueError(f"All lags must be >= 1, got {self.lags}")

    @property
    def warmup_steps(self) -> int:
        max_win = max(self.windows) - 1 if self.windows else 0
        max_lag = max(self.lags) if self.lags else 0
        return max(1, max_win, max_lag)


@dataclass(frozen=True)
class FeatureMatrix:
    """Channel-isolated float32 feature matrix with preserved timestamps and names."""

    chan_id: str
    split_name: str
    features: np.ndarray
    timestamps: np.ndarray
    feature_names: tuple[str, ...]
    warmup_steps: int


def extract_causal_features(
    arr: np.ndarray,
    *,
    chan_id: str,
    split_name: str,
    config: FeatureConfig | None = None,
) -> FeatureMatrix:
    """Extract strictly causal rolling, difference, and lag features in float32.

    At timestep t, only observations <= t are used (never t + 1).
    """
    cfg = config or FeatureConfig()
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"[{chan_id}] Expected non-empty 2D array, got {arr.shape}")
    if cfg.target_col >= arr.shape[1]:
        raise ValueError(f"[{chan_id}] target_col={cfg.target_col} out of range")

    n_steps = arr.shape[0]
    series = pd.Series(arr[:, cfg.target_col].astype(np.float32, copy=False))
    cols: list[np.ndarray] = [series.to_numpy(dtype=np.float32)]
    names: list[str] = ["value"]

    # First difference, absolute difference, and guarded rate of change
    first_diff = series.diff(1).to_numpy(dtype=np.float32)
    abs_diff = np.abs(first_diff).astype(np.float32)
    prev = series.shift(1).to_numpy(dtype=np.float32)
    denom = np.where(np.abs(prev) > cfg.eps, np.abs(prev), np.float32(1.0))
    rate_of_change = (first_diff / denom).astype(np.float32)
    cols.extend([first_diff, abs_diff, rate_of_change])
    names.extend(["first_diff", "abs_diff", "rate_of_change"])

    # Causal lags
    for lag in cfg.lags:
        cols.append(series.shift(lag).to_numpy(dtype=np.float32))
        names.append(f"lag_{lag}")

    # Causal rolling statistics (pandas Rolling is trailing/causal by default: [t-w+1 .. t])
    for w in cfg.windows:
        roll = series.rolling(window=w, min_periods=w)
        r_mean = roll.mean().to_numpy(dtype=np.float32)
        r_std = roll.std(ddof=0).to_numpy(dtype=np.float32)
        r_min = roll.min().to_numpy(dtype=np.float32)
        r_max = roll.max().to_numpy(dtype=np.float32)
        r_range = (r_max - r_min).astype(np.float32)
        cols.extend([r_mean, r_std, r_min, r_max, r_range])
        names.extend(
            [
                f"roll_mean_{w}",
                f"roll_std_{w}",
                f"roll_min_{w}",
                f"roll_max_{w}",
                f"roll_range_{w}",
            ]
        )

    # Optional command activity summary (avoids exploding 24-54 sparse columns)
    if cfg.include_command_activity and arr.shape[1] > 1:
        cmd_sum = np.sum(arr[:, 1:], axis=1, dtype=np.float32)
        cols.append(cmd_sum)
        names.append("cmd_active_count")

    matrix = np.column_stack(cols).astype(np.float32, copy=False)
    timestamps = np.arange(n_steps, dtype=np.int64)
    warmup = cfg.warmup_steps

    if cfg.drop_warmup:
        if n_steps <= warmup:
            matrix = np.empty((0, matrix.shape[1]), dtype=np.float32)
            timestamps = np.empty((0,), dtype=np.int64)
        else:
            matrix = matrix[warmup:]
            timestamps = timestamps[warmup:]

    return FeatureMatrix(
        chan_id=chan_id,
        split_name=split_name,
        features=matrix,
        timestamps=timestamps,
        feature_names=tuple(names),
        warmup_steps=warmup,
    )
