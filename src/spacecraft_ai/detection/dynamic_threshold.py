"""Telemanom-inspired nonparametric dynamic thresholding and false-positive pruning."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from spacecraft_ai.evaluation.intervals import intervals_to_mask, predictions_to_intervals


@dataclass(frozen=True)
class DynamicThresholdConfig:
    """Configuration for nonparametric dynamic error thresholding (Hundman et al., 2018)."""

    smoothing_alpha: float = 0.2
    z_min: float = 2.5
    z_max: float = 10.0
    z_step: float = 0.5
    min_percent_decrease: float = 0.13
    min_error_std: float = 1e-6

    def __post_init__(self) -> None:
        if not 0.0 < self.smoothing_alpha <= 1.0:
            raise ValueError(f"smoothing_alpha must be in (0, 1], got {self.smoothing_alpha}")
        if self.z_step <= 0 or self.z_max < self.z_min:
            raise ValueError("Invalid z_min/z_max/z_step range")
        if not 0.0 <= self.min_percent_decrease < 1.0:
            raise ValueError("min_percent_decrease must be in [0.0, 1.0)")


@dataclass(frozen=True)
class DynamicThresholdResult:
    """Output of dynamic thresholding on a prediction-error sequence."""

    threshold: float
    z_selected: float
    smoothed_errors: np.ndarray
    intervals: list[tuple[int, int]]
    predictions: np.ndarray
    valid_mask: np.ndarray


class DynamicThresholder:
    """Unsupervised nonparametric dynamic thresholder with Telemanom-style pruning.

    Algorithm:
      1. Apply causal EWMA smoothing to valid prediction errors e_t -> e_s.
      2. Search candidate thresholds epsilon = mu + z * sigma over z in [z_min, z_max],
         maximizing (delta_mu + delta_sigma) / (|e_a| + |E_seq|^2).
      3. Prune false-positive segments whose peak error does not exceed the remaining
         non-anomalous peak (or preceding peak) by min_percent_decrease (p=0.13).
    """

    def __init__(self, config: DynamicThresholdConfig | None = None) -> None:
        self.config = config or DynamicThresholdConfig()

    def smooth_errors(self, errors: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
        """Apply causal EWMA smoothing strictly over valid_mask=True indices."""
        n = len(errors)
        smoothed = np.zeros(n, dtype=np.float32)
        if n == 0 or not valid_mask.any():
            return smoothed

        alpha = np.float32(self.config.smoothing_alpha)
        one_minus = np.float32(1.0) - alpha
        initialized = False
        prev = np.float32(0.0)
        for i in range(n):
            if not valid_mask[i]:
                continue
            val = np.float32(errors[i])
            if not initialized:
                prev = val
                initialized = True
            else:
                prev = alpha * val + one_minus * prev
            smoothed[i] = prev
        return smoothed

    def apply(
        self,
        errors: np.ndarray,
        valid_mask: np.ndarray,
        *,
        val_errors: np.ndarray | None = None,
        val_valid_mask: np.ndarray | None = None,
    ) -> DynamicThresholdResult:
        """Find nonparametric threshold on smoothed errors and prune false positives."""
        n = len(errors)
        vm = np.asarray(valid_mask, dtype=bool)
        smoothed = self.smooth_errors(errors, vm)
        valid_vals = smoothed[vm]

        # Handle short or degenerate error sequences gracefully
        if len(valid_vals) < 5:
            return DynamicThresholdResult(
                threshold=float("inf"),
                z_selected=self.config.z_max,
                smoothed_errors=smoothed,
                intervals=[],
                predictions=np.zeros(n, dtype=bool),
                valid_mask=vm,
            )

        # Baseline distribution statistics: use validation errors if provided, else current valid
        if val_errors is not None and val_valid_mask is not None and val_valid_mask.any():
            val_smoothed = self.smooth_errors(val_errors, val_valid_mask)
            ref_vals = val_smoothed[val_valid_mask]
        else:
            ref_vals = valid_vals

        mu = float(np.mean(ref_vals))
        sigma = float(np.std(ref_vals))
        if sigma <= self.config.min_error_std:
            # Degenerate constant error distribution: only flag extreme deviations > 1e-3
            thresh = mu + max(self.config.z_max * self.config.min_error_std, 1e-3)
            raw_preds = np.zeros(n, dtype=bool)
            raw_preds[vm] = smoothed[vm] > np.float32(thresh)
            intervals = predictions_to_intervals(raw_preds, valid_mask=vm)
            return DynamicThresholdResult(
                threshold=float(thresh),
                z_selected=self.config.z_max,
                smoothed_errors=smoothed,
                intervals=intervals,
                predictions=raw_preds,
                valid_mask=vm,
            )

        best_score = -1.0
        best_eps = mu + self.config.z_max * sigma
        best_z = self.config.z_max

        cur_mu = float(np.mean(valid_vals))
        cur_sigma = float(np.std(valid_vals))
        z_values = np.arange(
            self.config.z_min, self.config.z_max + 1e-9, self.config.z_step
        )

        for z in z_values:
            eps = mu + float(z) * sigma
            anom_mask = vm & (smoothed > np.float32(eps))
            n_anom = int(anom_mask.sum())
            if n_anom == 0 or n_anom >= len(valid_vals):
                continue

            normal_vals = smoothed[vm & (~anom_mask)]
            if len(normal_vals) == 0:
                continue

            delta_mu = (cur_mu - float(np.mean(normal_vals))) / (cur_mu + 1e-8)
            delta_sigma = (cur_sigma - float(np.std(normal_vals))) / (cur_sigma + 1e-8)
            if delta_mu <= 0 and delta_sigma <= 0:
                continue

            n_seqs = len(predictions_to_intervals(anom_mask, valid_mask=vm))
            score = (delta_mu + delta_sigma) / (n_anom + (n_seqs**2))
            if score > best_score:
                best_score = score
                best_eps = eps
                best_z = float(z)

        raw_preds = np.zeros(n, dtype=bool)
        raw_preds[vm] = smoothed[vm] > np.float32(best_eps)
        candidate_intervals = predictions_to_intervals(raw_preds, valid_mask=vm)

        pruned_intervals = self._prune_intervals(
            smoothed=smoothed,
            valid_mask=vm,
            intervals=candidate_intervals,
            min_percent_decrease=self.config.min_percent_decrease,
        )
        final_preds = intervals_to_mask(n, pruned_intervals) & vm

        return DynamicThresholdResult(
            threshold=float(best_eps),
            z_selected=best_z,
            smoothed_errors=smoothed,
            intervals=pruned_intervals,
            predictions=final_preds,
            valid_mask=vm,
        )

    @staticmethod
    def _prune_intervals(
        *,
        smoothed: np.ndarray,
        valid_mask: np.ndarray,
        intervals: list[tuple[int, int]],
        min_percent_decrease: float,
    ) -> list[tuple[int, int]]:
        """Telemanom-inspired false-positive pruning based on consecutive peak drop."""
        if len(intervals) <= 1 or min_percent_decrease <= 0.0:
            return intervals

        # Rank segments by peak smoothed error descending
        peaks = [
            (float(np.max(smoothed[s : e + 1])), (s, e)) for s, e in intervals
        ]
        peaks.sort(key=lambda item: item[0], reverse=True)

        anom_mask = intervals_to_mask(len(smoothed), intervals)
        non_anom_vals = smoothed[valid_mask & (~anom_mask)]
        baseline_max = float(np.max(non_anom_vals)) if len(non_anom_vals) > 0 else 0.0

        kept: list[tuple[int, int]] = [peaks[0][1]]
        for idx in range(1, len(peaks)):
            prev_peak = peaks[idx - 1][0]
            cur_peak, cur_iv = peaks[idx]
            pct_decrease = (prev_peak - cur_peak) / (prev_peak + 1e-8)
            # Keep if it drops sharply from higher anomaly OR stands well above normal max
            above_baseline = (cur_peak - baseline_max) / (cur_peak + 1e-8)
            if pct_decrease >= min_percent_decrease and above_baseline >= min_percent_decrease:
                kept.append(cur_iv)
            else:
                break

        kept.sort(key=lambda iv: iv[0])
        return kept
