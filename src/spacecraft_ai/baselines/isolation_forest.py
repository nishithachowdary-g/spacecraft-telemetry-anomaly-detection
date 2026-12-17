"""Isolation Forest anomaly detector on causal rolling/lag features."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import IsolationForest

from spacecraft_ai.baselines.base import BaseDetector, DetectionOutput
from spacecraft_ai.preprocessing.features import FeatureConfig, extract_causal_features


@dataclass(frozen=True)
class IsolationForestConfig:
    """Configuration for channel-isolated Isolation Forest detector."""

    n_estimators: int = 100
    contamination: str | float = "auto"
    max_samples: str | int = 256
    random_state: int = 42
    calibration_quantile: float = 0.99
    feature_config: FeatureConfig = field(
        default_factory=lambda: FeatureConfig(windows=(5, 20), lags=(1, 5), drop_warmup=True)
    )


class IsolationForestDetector(BaseDetector):
    """Scikit-learn Isolation Forest trained strictly on causal training features.

    Scoring convention:
      scikit-learn's `score_samples(X)` returns negative average path length (lower = more
      anomalous). We negate it (`score = -score_samples(X)`) so higher scores consistently
      indicate stronger anomaly likelihood.
    """

    name = "isolation_forest"

    def __init__(self, chan_id: str, config: IsolationForestConfig | None = None) -> None:
        self.chan_id = chan_id
        self.config = config or IsolationForestConfig()
        self.model_: IsolationForest | None = None
        self.threshold_: float | None = None
        self.feature_names_: tuple[str, ...] | None = None

    def fit(self, train_arr: np.ndarray) -> IsolationForestDetector:
        fm = extract_causal_features(
            train_arr,
            chan_id=self.chan_id,
            split_name="train",
            config=self.config.feature_config,
        )
        if len(fm.features) == 0:
            raise ValueError(
                f"[{self.chan_id}] Training array too short ({len(train_arr)}) "
                f"for feature warmup ({fm.warmup_steps})."
            )

        self.feature_names_ = fm.feature_names
        model = IsolationForest(
            n_estimators=self.config.n_estimators,
            contamination=self.config.contamination,
            max_samples=self.config.max_samples,
            random_state=self.config.random_state,
            n_jobs=1,  # Keep single-process for predictable 8 GB RAM footprint
        )
        model.fit(fm.features)
        self.model_ = model
        # Default threshold from sklearn offset_ (-offset_ in negated score space)
        self.threshold_ = float(-model.offset_)
        return self

    def calibrate_threshold(
        self, val_arr: np.ndarray, *, quantile: float | None = None
    ) -> float:
        """Unsupervised threshold calibration using validation feature scores only."""
        if self.model_ is None:
            raise RuntimeError(f"[{self.chan_id}] Model must be fit before calibration.")
        q = self.config.calibration_quantile if quantile is None else quantile
        val_out = self.score(val_arr, split_name="val")
        valid_scores = val_out.scores[val_out.valid_mask]
        if len(valid_scores) > 0:
            self.threshold_ = float(np.quantile(valid_scores, q))
        return float(self.threshold_)

    def score(self, arr: np.ndarray, *, split_name: str = "test") -> DetectionOutput:
        if self.model_ is None or self.threshold_ is None:
            raise RuntimeError(
                f"[{self.chan_id}] IsolationForestDetector must be fit before scoring."
            )

        n = len(arr)
        fm = extract_causal_features(
            arr,
            chan_id=self.chan_id,
            split_name=split_name,
            config=self.config.feature_config,
        )
        if self.feature_names_ is not None and fm.feature_names != self.feature_names_:
            raise ValueError(
                f"[{self.chan_id}] Feature schema mismatch: "
                f"expected {self.feature_names_}, got {fm.feature_names}"
            )

        scores = np.zeros(n, dtype=np.float32)
        valid_mask = np.zeros(n, dtype=bool)
        preds = np.zeros(n, dtype=bool)

        if len(fm.features) > 0:
            raw_scores = (-self.model_.score_samples(fm.features)).astype(np.float32)
            scores[fm.timestamps] = raw_scores
            valid_mask[fm.timestamps] = True
            preds[fm.timestamps] = raw_scores > np.float32(self.threshold_)

        return DetectionOutput(
            chan_id=self.chan_id,
            split_name=split_name,
            timestamps=np.arange(n, dtype=np.int64),
            scores=scores,
            predictions=preds,
            valid_mask=valid_mask,
            threshold=float(self.threshold_),
        )
