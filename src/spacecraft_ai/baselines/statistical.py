"""Statistical anomaly-detection baselines: Z-score, Rolling IQR, and EWMA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from spacecraft_ai.baselines.base import BaseDetector, DetectionOutput


@dataclass(frozen=True)
class ZScoreConfig:
    """Configuration for train-fitted Z-score detector."""

    variant: Literal["standard", "robust"] = "standard"
    threshold: float = 3.0
    target_col: int = 0
    eps: float = 1e-8


class ZScoreDetector(BaseDetector):
    """Pointwise Z-score detector fit strictly on training statistics."""

    name = "zscore"

    def __init__(self, chan_id: str, config: ZScoreConfig | None = None) -> None:
        self.chan_id = chan_id
        self.config = config or ZScoreConfig()
        self.center_: float | None = None
        self.scale_: float | None = None
        self.threshold_: float = self.config.threshold

    def fit(self, train_arr: np.ndarray) -> ZScoreDetector:
        if train_arr.ndim != 2 or train_arr.shape[0] == 0:
            raise ValueError(
                f"[{self.chan_id}] Expected non-empty 2D train_arr, got {train_arr.shape}"
            )
        vals = train_arr[:, self.config.target_col].astype(np.float32, copy=False)

        if self.config.variant == "standard":
            center = float(np.mean(vals))
            scale = float(np.std(vals))
        elif self.config.variant == "robust":
            center = float(np.median(vals))
            mad = float(np.median(np.abs(vals - center)))
            scale = 1.4826 * mad
            if scale <= self.config.eps:
                scale = float(np.std(vals))
        else:
            raise ValueError(f"Unsupported Z-score variant: {self.config.variant!r}")

        self.center_ = center
        # Zero-variance guard: scale=1.0 measures raw absolute deviation from constant center
        self.scale_ = scale if scale > self.config.eps else 1.0
        return self

    def calibrate_threshold(self, val_arr: np.ndarray, *, quantile: float = 0.995) -> float:
        """Unsupervised threshold calibration using validation score distribution only."""
        if len(val_arr) == 0:
            return self.threshold_
        val_out = self.score(val_arr, split_name="val")
        valid_scores = val_out.scores[val_out.valid_mask]
        if len(valid_scores) > 0:
            self.threshold_ = max(self.config.threshold, float(np.quantile(valid_scores, quantile)))
        return self.threshold_

    def score(self, arr: np.ndarray, *, split_name: str = "test") -> DetectionOutput:
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError(f"[{self.chan_id}] ZScoreDetector must be fit before scoring.")
        vals = arr[:, self.config.target_col].astype(np.float32, copy=False)
        scores = (np.abs(vals - np.float32(self.center_)) / np.float32(self.scale_)).astype(
            np.float32
        )
        valid_mask = np.ones(len(vals), dtype=bool)
        preds = scores > np.float32(self.threshold_)
        return DetectionOutput(
            chan_id=self.chan_id,
            split_name=split_name,
            timestamps=np.arange(len(vals), dtype=np.int64),
            scores=scores,
            predictions=preds,
            valid_mask=valid_mask,
            threshold=float(self.threshold_),
        )


@dataclass(frozen=True)
class RollingIQRConfig:
    """Configuration for causal Rolling IQR detector."""

    window_size: int = 50
    multiplier: float = 3.0
    target_col: int = 0
    eps: float = 1e-8

    def __post_init__(self) -> None:
        if self.window_size < 4:
            raise ValueError(f"window_size must be >= 4, got {self.window_size}")


class RollingIQRDetector(BaseDetector):
    """Causal rolling median/IQR detector with explicit warm-up masking."""

    name = "rolling_iqr"

    def __init__(self, chan_id: str, config: RollingIQRConfig | None = None) -> None:
        self.chan_id = chan_id
        self.config = config or RollingIQRConfig()
        self.fallback_scale_: float | None = None
        self.threshold_: float = self.config.multiplier

    def fit(self, train_arr: np.ndarray) -> RollingIQRDetector:
        if train_arr.ndim != 2 or train_arr.shape[0] == 0:
            raise ValueError(
                f"[{self.chan_id}] Expected non-empty 2D train_arr, got {train_arr.shape}"
            )
        vals = train_arr[:, self.config.target_col].astype(np.float32, copy=False)
        std = float(np.std(vals))
        self.fallback_scale_ = std if std > self.config.eps else 1.0
        return self

    def score(self, arr: np.ndarray, *, split_name: str = "test") -> DetectionOutput:
        if self.fallback_scale_ is None:
            raise RuntimeError(f"[{self.chan_id}] RollingIQRDetector must be fit before scoring.")
        vals = arr[:, self.config.target_col].astype(np.float32, copy=False)
        n = len(vals)
        w = self.config.window_size
        series = pd.Series(vals)

        # Trailing/causal rolling quantiles: at t, uses [t - w + 1 .. t]
        roll = series.rolling(window=w, min_periods=w)
        q25 = roll.quantile(0.25).to_numpy(dtype=np.float32)
        med = roll.median().to_numpy(dtype=np.float32)
        q75 = roll.quantile(0.75).to_numpy(dtype=np.float32)
        iqr = (q75 - q25).astype(np.float32)

        valid_mask = np.zeros(n, dtype=bool)
        if n >= w:
            valid_mask[w - 1 :] = True

        safe_iqr = np.where(
            iqr > np.float32(self.config.eps), iqr, np.float32(self.fallback_scale_)
        )
        scores = np.zeros(n, dtype=np.float32)
        scores[valid_mask] = (
            np.abs(vals[valid_mask] - med[valid_mask]) / safe_iqr[valid_mask]
        ).astype(np.float32)

        preds = np.zeros(n, dtype=bool)
        preds[valid_mask] = scores[valid_mask] > np.float32(self.threshold_)

        return DetectionOutput(
            chan_id=self.chan_id,
            split_name=split_name,
            timestamps=np.arange(n, dtype=np.int64),
            scores=scores,
            predictions=preds,
            valid_mask=valid_mask,
            threshold=float(self.threshold_),
        )


@dataclass(frozen=True)
class EWMAConfig:
    """Configuration for causal one-step-ahead EWMA residual detector."""

    alpha: float = 0.2
    warmup_steps: int = 20
    threshold: float = 3.0
    target_col: int = 0
    eps: float = 1e-8

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha}")
        if self.warmup_steps < 1:
            raise ValueError(f"warmup_steps must be >= 1, got {self.warmup_steps}")


class EWMADetector(BaseDetector):
    """Causal EWMA detector scoring |x_t - ewma_{t-1}| normalized by train residual scale."""

    name = "ewma"

    def __init__(self, chan_id: str, config: EWMAConfig | None = None) -> None:
        self.chan_id = chan_id
        self.config = config or EWMAConfig()
        self.residual_scale_: float | None = None
        self.threshold_: float = self.config.threshold

    def _compute_causal_residuals(self, vals: np.ndarray) -> np.ndarray:
        n = len(vals)
        residuals = np.zeros(n, dtype=np.float32)
        if n == 0:
            return residuals

        alpha = np.float32(self.config.alpha)
        one_minus = np.float32(1.0) - alpha
        ewma = vals[0]
        for t in range(1, n):
            # Predict x_t strictly from s_{t-1}
            residuals[t] = np.abs(vals[t] - ewma)
            ewma = alpha * vals[t] + one_minus * ewma
        return residuals

    def fit(self, train_arr: np.ndarray) -> EWMADetector:
        if train_arr.ndim != 2 or train_arr.shape[0] == 0:
            raise ValueError(
                f"[{self.chan_id}] Expected non-empty 2D train_arr, got {train_arr.shape}"
            )
        vals = train_arr[:, self.config.target_col].astype(np.float32, copy=False)
        res = self._compute_causal_residuals(vals)
        start = min(self.config.warmup_steps, len(res) - 1) if len(res) > 1 else 0
        post_warmup = res[start:]
        scale = float(np.std(post_warmup)) if len(post_warmup) > 0 else 0.0
        self.residual_scale_ = scale if scale > self.config.eps else 1.0
        return self

    def calibrate_threshold(self, val_arr: np.ndarray, *, quantile: float = 0.995) -> float:
        """Unsupervised threshold calibration using validation residuals only."""
        if len(val_arr) <= self.config.warmup_steps:
            return self.threshold_
        val_out = self.score(val_arr, split_name="val")
        valid_scores = val_out.scores[val_out.valid_mask]
        if len(valid_scores) > 0:
            self.threshold_ = max(self.config.threshold, float(np.quantile(valid_scores, quantile)))
        return self.threshold_

    def score(self, arr: np.ndarray, *, split_name: str = "test") -> DetectionOutput:
        if self.residual_scale_ is None:
            raise RuntimeError(f"[{self.chan_id}] EWMADetector must be fit before scoring.")
        vals = arr[:, self.config.target_col].astype(np.float32, copy=False)
        n = len(vals)
        res = self._compute_causal_residuals(vals)
        scores = (res / np.float32(self.residual_scale_)).astype(np.float32)

        valid_mask = np.zeros(n, dtype=bool)
        if n > self.config.warmup_steps:
            valid_mask[self.config.warmup_steps :] = True

        preds = np.zeros(n, dtype=bool)
        preds[valid_mask] = scores[valid_mask] > np.float32(self.threshold_)

        return DetectionOutput(
            chan_id=self.chan_id,
            split_name=split_name,
            timestamps=np.arange(n, dtype=np.int64),
            scores=scores,
            predictions=preds,
            valid_mask=valid_mask,
            threshold=float(self.threshold_),
        )
