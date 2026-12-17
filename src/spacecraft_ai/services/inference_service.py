"""Unified CPU inference service integrating registry, LRU cache, and SQLite."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from spacecraft_ai.detection.dynamic_threshold import DynamicThresholder
from spacecraft_ai.persistence.repositories import TelemetryRepository
from spacecraft_ai.registry.model_registry import ModelRegistry
from spacecraft_ai.services.model_cache import LRUModelCache
from spacecraft_ai.services.postprocessing import (
    PostProcessedInterval,
    PostProcessingConfig,
    postprocess_anomaly_scores,
)
from spacecraft_ai.training.autoencoder_trainer import (
    FeatureErrorStats,
    ScoreMode,
    reconstruct_and_score,
)
from spacecraft_ai.training.forecasting import forecast_and_score


class InferenceError(Exception):
    """Base error for inference service failures."""


class ValidationInputError(InferenceError):
    """Raised when telemetry input fails shape, length, or finiteness checks."""


class ModelChannelMismatchError(InferenceError):
    """Raised when the requested model_id belongs to a different channel."""


@dataclass(frozen=True)
class InferenceResult:
    """Consistent inference response across all model families."""

    run_id: str | None
    chan_id: str
    model_id: str
    model_family: str
    evaluated_timesteps: int
    raw_scores: list[float]
    raw_predictions: list[bool]
    valid_mask: list[bool]
    post_processed_intervals: list[PostProcessedInterval]
    applied_threshold: float
    runtime_sec: float


class InferenceService:
    """Executes bounded-memory CPU inference and persists results to SQLite."""

    def __init__(
        self,
        registry: ModelRegistry,
        repository: TelemetryRepository,
        *,
        cache: LRUModelCache | None = None,
    ) -> None:
        self.registry = registry
        self.repository = repository
        self.cache = cache or LRUModelCache(max_size=4)

    def run_inference(
        self,
        *,
        chan_id: str,
        model_id: str,
        telemetry: np.ndarray,
        score_mode: ScoreMode | None = None,
        postprocessing_config: PostProcessingConfig | None = None,
        persist: bool = True,
    ) -> InferenceResult:
        """Validate telemetry, load model via LRU cache, score, post-process, and persist."""
        t0 = time.perf_counter()

        arr = np.asarray(telemetry, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValidationInputError(f"Telemetry must be non-empty 2D array, got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValidationInputError("Telemetry contains NaN or Inf values.")

        entry = self.cache.get_or_load(model_id, self.registry.load_artifact)
        record = entry.record
        if record.chan_id != chan_id:
            raise ModelChannelMismatchError(
                f"Model {model_id!r} is registered for channel {record.chan_id!r}, "
                f"not {chan_id!r}."
            )

        expected_dim = record.model_config.get("input_dim")
        if expected_dim is not None and arr.shape[1] != int(expected_dim):
            raise ValidationInputError(
                f"Expected {expected_dim} features for model {model_id!r}, got {arr.shape[1]}."
            )

        family = record.model_family
        if score_mode is not None and family != "lstm_autoencoder":
            raise ValidationInputError(
                f"score_mode={score_mode!r} is only supported for lstm_autoencoder models, "
                f"not {family!r}."
            )
        raw_scores: np.ndarray
        valid_mask: np.ndarray
        raw_preds: np.ndarray
        threshold: float

        with torch.inference_mode():
            if family == "lstm_autoencoder":
                if entry.preprocessor is None:
                    raise InferenceError(f"Missing preprocessor for {model_id!r}")
                seq_len = int(record.model_config.get("sequence_length", 50))
                if len(arr) < seq_len:
                    raise ValidationInputError(
                        f"Sequence length {len(arr)} is shorter than model "
                        f"sequence_length={seq_len}."
                    )
                resolved_mode: ScoreMode = (
                    score_mode
                    if score_mode is not None
                    else record.calibration_config.get("score_mode", "target_col")
                )
                feat_stats: FeatureErrorStats | None = None
                if resolved_mode == "standardized_all":
                    centers = record.calibration_config.get("feature_error_center")
                    scales = record.calibration_config.get("feature_error_scale")
                    ckpt_str = record.artifact_paths.get("checkpoint_dir")
                    if (centers is None or scales is None) and ckpt_str is not None:
                        cal_file = Path(ckpt_str) / "calibration.json"
                        if cal_file.exists():
                            cal_data = json.loads(cal_file.read_text(encoding="utf-8"))
                            centers = cal_data.get("feature_error_center")
                            scales = cal_data.get("feature_error_scale")
                    if centers is None or scales is None:
                        raise ValidationInputError(
                            f"Model {model_id!r} lacks train/val feature_error_center/"
                            "feature_error_scale in calibration_config for 'standardized_all'."
                        )
                    center_arr = np.asarray(centers, dtype=np.float32)
                    scale_arr = np.asarray(scales, dtype=np.float32)
                    n_feats = arr.shape[1]
                    if (
                        center_arr.ndim != 1
                        or scale_arr.ndim != 1
                        or len(center_arr) != n_feats
                        or len(scale_arr) != n_feats
                    ):
                        raise ValidationInputError(
                            f"Calibration dimension mismatch for {model_id!r}: "
                            f"expected {n_feats}, got center={len(center_arr)}, "
                            f"scale={len(scale_arr)}."
                        )
                    if not np.isfinite(center_arr).all() or not np.isfinite(scale_arr).all():
                        raise ValidationInputError(
                            f"Non-finite calibration statistics in {model_id!r}."
                        )
                    if np.any(scale_arr <= 0.0):
                        raise ValidationInputError(
                            f"Calibration feature_error_scale must be strictly > 0 in {model_id!r}."
                        )
                    feat_stats = FeatureErrorStats(center=center_arr, scale=scale_arr)
                rec_out = reconstruct_and_score(
                    entry.model,
                    entry.preprocessor,
                    arr,
                    chan_id=chan_id,
                    split_name="inference",
                    score_mode=resolved_mode,
                    feature_stats=feat_stats,
                )
                raw_scores = rec_out.errors
                valid_mask = rec_out.valid_mask
                threshold = float(record.calibration_config.get("threshold", 1.0))
                raw_preds = (raw_scores > np.float32(threshold)) & valid_mask

            elif family == "lstm_forecaster":
                if entry.preprocessor is None:
                    raise InferenceError(f"Missing preprocessor for {model_id!r}")
                win_size = int(record.training_config.get("window_size", 100))
                horizon = int(record.model_config.get("horizon", 1))
                if len(arr) < win_size + horizon:
                    raise ValidationInputError(
                        f"Sequence length {len(arr)} is shorter than window_size+horizon="
                        f"{win_size + horizon}."
                    )
                fc_out = forecast_and_score(
                    entry.model,
                    entry.preprocessor,
                    arr,
                    chan_id=chan_id,
                    split_name="inference",
                    window_size=win_size,
                    horizon=horizon,
                )
                raw_scores = fc_out.abs_errors
                valid_mask = fc_out.valid_mask
                if "threshold" in record.calibration_config:
                    threshold = float(record.calibration_config["threshold"])
                    raw_preds = (raw_scores > np.float32(threshold)) & valid_mask
                else:
                    dyn = DynamicThresholder().apply(raw_scores, valid_mask)
                    threshold = float(dyn.threshold)
                    raw_preds = dyn.predictions
            elif family in ("statistical", "isolation_forest"):
                det_out = entry.model.score(arr, split_name="inference")
                raw_scores = det_out.scores
                valid_mask = det_out.valid_mask
                threshold = float(det_out.threshold)
                raw_preds = det_out.predictions
            else:
                raise InferenceError(f"Unsupported serving model_family: {family!r}")

        pp_cfg = postprocessing_config or PostProcessingConfig()
        intervals = postprocess_anomaly_scores(
            raw_scores, valid_mask, threshold, config=pp_cfg
        )
        runtime_sec = time.perf_counter() - t0
        evaluated_steps = int(valid_mask.sum())
        raw_anom_count = int(raw_preds.sum())

        run_id: str | None = None
        if persist:
            # Ensure channel row exists for FK integrity
            if self.repository.get_channel(chan_id) is None:
                self.repository.upsert_channel(
                    chan_id=chan_id,
                    spacecraft="UNKNOWN",
                    feature_count=int(arr.shape[1]),
                    metadata={"auto_registered": True},
                )
            run_id = uuid.uuid4().hex
            self.repository.save_inference_result(
                run_id=run_id,
                chan_id=chan_id,
                model_id=model_id,
                model_family=family,
                evaluated_timesteps=evaluated_steps,
                raw_anomaly_count=raw_anom_count,
                applied_threshold=threshold,
                runtime_sec=runtime_sec,
                summary={
                    "postprocessing": asdict(pp_cfg),
                    "sequence_length": int(len(arr)),
                    "feature_count": int(arr.shape[1]),
                },
                anomaly_intervals=[asdict(iv) for iv in intervals],
            )

        return InferenceResult(
            run_id=run_id,
            chan_id=chan_id,
            model_id=model_id,
            model_family=family,
            evaluated_timesteps=evaluated_steps,
            raw_scores=[float(x) for x in raw_scores],
            raw_predictions=[bool(x) for x in raw_preds],
            valid_mask=[bool(x) for x in valid_mask],
            post_processed_intervals=intervals,
            applied_threshold=threshold,
            runtime_sec=runtime_sec,
        )
