"""Common interfaces and output structures for anomaly detectors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DetectionOutput:
    """Standardized per-channel detector output."""

    chan_id: str
    split_name: str
    timestamps: np.ndarray
    scores: np.ndarray
    predictions: np.ndarray
    valid_mask: np.ndarray
    threshold: float


class BaseDetector(ABC):
    """Abstract base class for single-channel anomaly detectors."""

    name: str

    @abstractmethod
    def fit(self, train_arr: np.ndarray) -> BaseDetector:
        """Fit detector parameters strictly on training data."""

    @abstractmethod
    def score(self, arr: np.ndarray, *, split_name: str = "test") -> DetectionOutput:
        """Compute continuous anomaly scores and binary predictions without refitting."""
