"""CPU-friendly LSTM training and forecasting inference pipelines."""

from spacecraft_ai.training.autoencoder_trainer import (
    AutoencoderTrainingConfig,
    AutoencoderTrainingResult,
    AutoencoderWindowSequence,
    FeatureErrorStats,
    ReconstructionOutput,
    calibrate_reconstruction_threshold,
    fit_feature_error_stats,
    reconstruct_and_score,
    train_channel_autoencoder,
)
from spacecraft_ai.training.forecasting import ForecastOutput, forecast_and_score
from spacecraft_ai.training.trainer import (
    TrainingConfig,
    TrainingResult,
    set_reproducible_seed,
    train_channel_forecaster,
)

__all__ = [
    "AutoencoderTrainingConfig",
    "AutoencoderTrainingResult",
    "AutoencoderWindowSequence",
    "FeatureErrorStats",
    "ForecastOutput",
    "ReconstructionOutput",
    "TrainingConfig",
    "TrainingResult",
    "calibrate_reconstruction_threshold",
    "fit_feature_error_stats",
    "forecast_and_score",
    "reconstruct_and_score",
    "set_reproducible_seed",
    "train_channel_autoencoder",
    "train_channel_forecaster",
]
