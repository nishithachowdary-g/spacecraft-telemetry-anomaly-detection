"""Statistical and classical ML anomaly-detection baselines."""

from spacecraft_ai.baselines.base import BaseDetector, DetectionOutput
from spacecraft_ai.baselines.isolation_forest import (
    IsolationForestConfig,
    IsolationForestDetector,
)
from spacecraft_ai.baselines.serialization import (
    load_isolation_forest_detector,
    load_statistical_detector,
    save_isolation_forest_detector,
    save_statistical_detector,
)
from spacecraft_ai.baselines.statistical import (
    EWMAConfig,
    EWMADetector,
    RollingIQRConfig,
    RollingIQRDetector,
    ZScoreConfig,
    ZScoreDetector,
)

__all__ = [
    "BaseDetector",
    "DetectionOutput",
    "EWMAConfig",
    "EWMADetector",
    "IsolationForestConfig",
    "IsolationForestDetector",
    "RollingIQRConfig",
    "RollingIQRDetector",
    "ZScoreConfig",
    "ZScoreDetector",
    "load_isolation_forest_detector",
    "load_statistical_detector",
    "save_isolation_forest_detector",
    "save_statistical_detector",
]
