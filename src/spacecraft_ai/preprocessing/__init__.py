"""Leakage-safe preprocessing, lazy sliding windows, and causal feature engineering."""

from spacecraft_ai.preprocessing.features import (
    FeatureConfig,
    FeatureMatrix,
    extract_causal_features,
)
from spacecraft_ai.preprocessing.scaling import (
    ChannelPreprocessor,
    PreprocessingConfig,
    ScalerMethod,
    impute_missing_values,
    split_train_validation,
)
from spacecraft_ai.preprocessing.windowing import (
    SlidingWindowSequence,
    WindowConfig,
    materialize_windows,
)

__all__ = [
    "ChannelPreprocessor",
    "FeatureConfig",
    "FeatureMatrix",
    "PreprocessingConfig",
    "ScalerMethod",
    "SlidingWindowSequence",
    "WindowConfig",
    "extract_causal_features",
    "impute_missing_values",
    "materialize_windows",
    "split_train_validation",
]
