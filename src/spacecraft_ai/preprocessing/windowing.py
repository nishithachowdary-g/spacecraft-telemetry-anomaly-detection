"""Memory-efficient lazy sliding-window sequence generation for time-series models."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WindowConfig:
    """Configuration for causal sliding-window sequence generation."""

    window_size: int = 250
    stride: int = 1
    horizon: int = 1
    target_col: int = 0

    def __post_init__(self) -> None:
        if self.window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {self.window_size}")
        if self.stride < 1:
            raise ValueError(f"stride must be >= 1, got {self.stride}")
        if self.horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {self.horizon}")
        if self.target_col < 0:
            raise ValueError(f"target_col must be >= 0, got {self.target_col}")


class SlidingWindowSequence:
    """Lazy, channel-isolated sliding-window view over a single split (train, val, or test).

    Never crosses split boundaries and avoids materializing 3D window arrays in RAM.
    For window index i with start = i * stride:
      - X = data[start : start + window_size]
      - y = data[start + window_size + horizon - 1, target_col]
    """

    def __init__(
        self,
        data: np.ndarray,
        *,
        chan_id: str,
        split_name: str,
        config: WindowConfig | None = None,
    ) -> None:
        if data.ndim != 2:
            raise ValueError(f"[{chan_id}] Expected 2D array, got {data.ndim}D")
        self.config = config or WindowConfig()
        if data.shape[1] > 0 and self.config.target_col >= data.shape[1]:
            raise ValueError(
                f"[{chan_id}] target_col={self.config.target_col} out of bounds "
                f"for {data.shape[1]} features"
            )

        self.chan_id = chan_id
        self.split_name = split_name
        self.data = np.asarray(data, dtype=np.float32)

        min_required = self.config.window_size + self.config.horizon
        if len(self.data) < min_required:
            self._num_windows = 0
        else:
            available = len(self.data) - min_required
            self._num_windows = (available // self.config.stride) + 1

    def __len__(self) -> int:
        return self._num_windows

    def target_index(self, idx: int) -> int:
        """Return the exact timestep index of the prediction target for window idx."""
        if idx < 0 or idx >= self._num_windows:
            raise IndexError(f"Window index {idx} out of range [0, {self._num_windows})")
        start = idx * self.config.stride
        return start + self.config.window_size + self.config.horizon - 1

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.float32]:
        if idx < 0:
            idx += self._num_windows
        if idx < 0 or idx >= self._num_windows:
            raise IndexError(f"Window index {idx} out of range [0, {self._num_windows})")
        start = idx * self.config.stride
        end = start + self.config.window_size
        target_pos = end + self.config.horizon - 1
        x_win = self.data[start:end]
        y_val = np.float32(self.data[target_pos, self.config.target_col])
        return x_win, y_val

    def iter_batches(
        self, batch_size: int = 64
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Yield (X_batch, y_batch, target_indices) in float32 without full materialization."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        for batch_start in range(0, self._num_windows, batch_size):
            batch_end = min(batch_start + batch_size, self._num_windows)
            actual = batch_end - batch_start
            x_batch = np.empty(
                (actual, self.config.window_size, self.data.shape[1]), dtype=np.float32
            )
            y_batch = np.empty((actual,), dtype=np.float32)
            t_indices = np.empty((actual,), dtype=np.int64)

            for offset, win_idx in enumerate(range(batch_start, batch_end)):
                x_win, y_val = self[win_idx]
                x_batch[offset] = x_win
                y_batch[offset] = y_val
                t_indices[offset] = self.target_index(win_idx)

            yield x_batch, y_batch, t_indices


def materialize_windows(
    data: np.ndarray,
    *,
    chan_id: str = "synthetic",
    split_name: str = "train",
    config: WindowConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Materialize all windows for small arrays/testing; returns (X, y, target_indices)."""
    seq = SlidingWindowSequence(data, chan_id=chan_id, split_name=split_name, config=config)
    n_win = len(seq)
    n_feat = data.shape[1] if data.ndim == 2 else 0
    if n_win == 0:
        cfg = config or WindowConfig()
        return (
            np.empty((0, cfg.window_size, n_feat), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

    x_all = np.empty((n_win, seq.config.window_size, n_feat), dtype=np.float32)
    y_all = np.empty((n_win,), dtype=np.float32)
    t_all = np.empty((n_win,), dtype=np.int64)
    for i in range(n_win):
        x_all[i], y_all[i] = seq[i]
        t_all[i] = seq.target_index(i)
    return x_all, y_all, t_all
