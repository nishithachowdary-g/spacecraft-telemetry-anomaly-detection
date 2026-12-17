"""Configurable post-processing to reduce false-positive fragmentation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from spacecraft_ai.evaluation.intervals import predictions_to_intervals

SmoothingMethod = Literal["none", "ewma", "rolling_median"]


@dataclass(frozen=True)
class PostProcessingConfig:
    """Parameters for smoothing, gap merging, and minimum segment filtering.

    Note: Causal EWMA (`smoothing_method='ewma'`) smooths noisy oscillations but introduces
    exponential tail decay after sharp spikes (extending interval end indices). Using
    `smoothing_method='none'` or `'rolling_median'` with `merge_gap` + `min_segment_length`
    prevents fragmentation without exponential tail smear.
    """

    enabled: bool = True
    smoothing_method: SmoothingMethod = "none"
    smoothing_alpha: float = 0.25
    rolling_window: int = 5
    min_segment_length: int = 3
    merge_gap: int = 2

    def __post_init__(self) -> None:
        if not 0.0 < self.smoothing_alpha <= 1.0:
            raise ValueError(f"smoothing_alpha must be in (0, 1], got {self.smoothing_alpha}")
        if self.rolling_window < 1:
            raise ValueError(f"rolling_window must be >= 1, got {self.rolling_window}")
        if self.min_segment_length < 1:
            raise ValueError(f"min_segment_length must be >= 1, got {self.min_segment_length}")
        if self.merge_gap < 0:
            raise ValueError(f"merge_gap must be >= 0, got {self.merge_gap}")


@dataclass(frozen=True)
class PostProcessedInterval:
    """Anomalous interval with summary score statistics and severity label."""

    start_idx: int
    end_idx: int
    peak_score: float
    mean_score: float
    severity: str


def _causal_ewma(scores: np.ndarray, valid_mask: np.ndarray, alpha: float) -> np.ndarray:
    out = np.zeros(len(scores), dtype=np.float32)
    a = np.float32(alpha)
    one_minus = np.float32(1.0) - a
    initialized = False
    prev = np.float32(0.0)
    for i, valid in enumerate(valid_mask):
        if not valid:
            continue
        val = np.float32(scores[i])
        if not initialized:
            prev = val
            initialized = True
        else:
            prev = a * val + one_minus * prev
        out[i] = prev
    return out


def _causal_rolling_median(scores: np.ndarray, valid_mask: np.ndarray, window: int) -> np.ndarray:
    out = np.zeros(len(scores), dtype=np.float32)
    if not valid_mask.any():
        return out
    series = pd.Series(scores[valid_mask], dtype=np.float32)
    med = series.rolling(window=window, min_periods=1).median().to_numpy(dtype=np.float32)
    out[valid_mask] = med
    return out


def _classify_severity(peak_score: float, threshold: float) -> str:
    ratio = peak_score / max(threshold, 1e-6)
    if ratio >= 3.0:
        return "critical"
    if ratio >= 2.0:
        return "high"
    if ratio >= 1.3:
        return "medium"
    return "low"


def postprocess_anomaly_scores(
    raw_scores: np.ndarray,
    valid_mask: np.ndarray,
    threshold: float,
    *,
    config: PostProcessingConfig | None = None,
) -> list[PostProcessedInterval]:
    """Convert raw scores into post-processed intervals without mutating raw scores/predictions."""
    cfg = config or PostProcessingConfig()
    if not cfg.enabled:
        raw_preds = (raw_scores > np.float32(threshold)) & valid_mask
        raw_ivs = predictions_to_intervals(raw_preds, valid_mask=valid_mask)
        return [
            PostProcessedInterval(
                start_idx=s,
                end_idx=e,
                peak_score=float(np.max(raw_scores[s : e + 1])),
                mean_score=float(np.mean(raw_scores[s : e + 1])),
                severity=_classify_severity(float(np.max(raw_scores[s : e + 1])), threshold),
            )
            for s, e in raw_ivs
        ]

    if cfg.smoothing_method == "ewma":
        effective = _causal_ewma(raw_scores, valid_mask, cfg.smoothing_alpha)
    elif cfg.smoothing_method == "rolling_median":
        effective = _causal_rolling_median(raw_scores, valid_mask, cfg.rolling_window)
    else:
        effective = raw_scores

    candidate_preds = (effective > np.float32(threshold)) & valid_mask
    candidate_ivs = predictions_to_intervals(candidate_preds, valid_mask=valid_mask)
    if not candidate_ivs:
        return []

    merged: list[tuple[int, int]] = [candidate_ivs[0]]
    for start, end in candidate_ivs[1:]:
        prev_s, prev_e = merged[-1]
        if start - prev_e - 1 <= cfg.merge_gap:
            merged[-1] = (prev_s, max(prev_e, end))
        else:
            merged.append((start, end))

    filtered = [(s, e) for s, e in merged if (e - s + 1) >= cfg.min_segment_length]
    return [
        PostProcessedInterval(
            start_idx=s,
            end_idx=e,
            peak_score=float(np.max(raw_scores[s : e + 1])),
            mean_score=float(np.mean(raw_scores[s : e + 1])),
            severity=_classify_severity(float(np.max(raw_scores[s : e + 1])), threshold),
        )
        for s, e in filtered
    ]
