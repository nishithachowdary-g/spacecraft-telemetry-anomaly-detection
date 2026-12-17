"""CPU forecasting inference and prediction-error alignment utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from spacecraft_ai.models.lstm_forecaster import LSTMForecaster
from spacecraft_ai.preprocessing.scaling import ChannelPreprocessor
from spacecraft_ai.preprocessing.windowing import SlidingWindowSequence, WindowConfig


@dataclass(frozen=True)
class ForecastOutput:
    """Aligned forecast predictions and residual errors in float32."""

    chan_id: str
    split_name: str
    timestamps: np.ndarray
    predictions: np.ndarray
    actuals: np.ndarray
    abs_errors: np.ndarray
    sq_errors: np.ndarray
    valid_mask: np.ndarray


def forecast_and_score(
    model: LSTMForecaster,
    preprocessor: ChannelPreprocessor,
    raw_arr: np.ndarray,
    *,
    chan_id: str,
    split_name: str = "test",
    window_size: int = 100,
    horizon: int = 1,
    batch_size: int = 128,
    error_agg: Literal["mean", "max"] = "mean",
) -> ForecastOutput:
    """Run CPU inference on raw_arr without refitting preprocessor, aligning errors to timestamps.

    Unpredicted warm-up indices [0 .. window_size + horizon - 2] keep valid_mask=False.
    """
    n = len(raw_arr)
    scaled = preprocessor.transform(raw_arr)
    win_cfg = WindowConfig(window_size=window_size, stride=1, horizon=horizon, target_col=0)
    seq = SlidingWindowSequence(scaled, chan_id=chan_id, split_name=split_name, config=win_cfg)

    preds = np.zeros(n, dtype=np.float32)
    actuals = scaled[:, 0].astype(np.float32, copy=True)
    abs_errors = np.zeros(n, dtype=np.float32)
    sq_errors = np.zeros(n, dtype=np.float32)
    valid_mask = np.zeros(n, dtype=bool)

    if len(seq) == 0:
        return ForecastOutput(
            chan_id=chan_id,
            split_name=split_name,
            timestamps=np.arange(n, dtype=np.int64),
            predictions=preds,
            actuals=actuals,
            abs_errors=abs_errors,
            sq_errors=sq_errors,
            valid_mask=valid_mask,
        )

    model.eval()
    with torch.no_grad():
        for x_np, y_np, t_idx in seq.iter_batches(batch_size=batch_size):
            x_t = torch.from_numpy(x_np)
            out_np = model(x_t).cpu().numpy().astype(np.float32, copy=False)

            # For horizon=1, out_np has shape (B, 1); for horizon > 1, aggregate across steps
            if out_np.shape[1] == 1:
                pred_scalar = out_np[:, 0]
            elif error_agg == "max":
                pred_scalar = np.max(out_np, axis=1)
            else:
                pred_scalar = np.mean(out_np, axis=1)

            diff = y_np - pred_scalar
            preds[t_idx] = pred_scalar
            abs_errors[t_idx] = np.abs(diff)
            sq_errors[t_idx] = diff * diff
            valid_mask[t_idx] = True

    return ForecastOutput(
        chan_id=chan_id,
        split_name=split_name,
        timestamps=np.arange(n, dtype=np.int64),
        predictions=preds,
        actuals=actuals,
        abs_errors=abs_errors,
        sq_errors=sq_errors,
        valid_mask=valid_mask,
    )
