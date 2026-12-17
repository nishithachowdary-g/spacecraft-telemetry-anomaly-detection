"""Pydantic v2 request and response schemas for SPACECRAFT AI REST API."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

MAX_SEQUENCE_LENGTH = 20_000
MAX_FEATURE_COUNT = 256


def _validate_telemetry_matrix(matrix: list[list[float]]) -> list[list[float]]:
    if not matrix:
        raise ValueError("Telemetry sequence cannot be empty.")
    if len(matrix) > MAX_SEQUENCE_LENGTH:
        raise ValueError(
            f"Telemetry sequence length {len(matrix)} exceeds limit {MAX_SEQUENCE_LENGTH}."
        )
    expected_cols = len(matrix[0])
    if expected_cols == 0:
        raise ValueError("Telemetry rows must contain at least 1 feature.")
    if expected_cols > MAX_FEATURE_COUNT:
        raise ValueError(f"Feature count {expected_cols} exceeds limit {MAX_FEATURE_COUNT}.")

    for r_idx, row in enumerate(matrix):
        if len(row) != expected_cols:
            raise ValueError(
                f"Inconsistent feature dimension at row {r_idx}: "
                f"expected {expected_cols}, got {len(row)}."
            )
        for c_idx, val in enumerate(row):
            if not math.isfinite(val):
                raise ValueError(f"Non-finite value at ({r_idx}, {c_idx}): {val}")
    return matrix


class ErrorResponse(BaseModel):
    error_code: str
    detail: str


class HealthResponse(BaseModel):
    status: str
    app_version: str = "0.1.0"
    uptime_seconds: float = 0.0
    database: dict[str, Any]
    registry: dict[str, Any]
    cache: dict[str, Any]
    cpu_inference_available: bool
    recent_failures: list[dict[str, str]] = Field(default_factory=list)


class ChannelSummary(BaseModel):
    chan_id: str
    spacecraft: str
    feature_count: int
    metadata: dict[str, Any]
    updated_at_utc: str


class ChannelListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    channels: list[ChannelSummary]


class ChannelTelemetryResponse(BaseModel):
    chan_id: str
    spacecraft: str
    split: str
    offset: int
    limit: int
    total_timesteps: int
    feature_count: int
    selected_features: list[int]
    timestamps: list[int]
    series: dict[str, list[float]]
    anomaly_sequences: list[list[int]] = Field(default_factory=list)


class ModelSummary(BaseModel):
    model_id: str
    model_family: str
    algorithm_name: str
    chan_id: str
    created_at_utc: str
    val_loss: float | None = None
    evaluation_protocol: str
    evaluation_metrics: dict[str, Any]


class ModelDetailResponse(ModelSummary):
    model_config_data: dict[str, Any] = Field(alias="model_config")
    training_config: dict[str, Any]
    preprocessing_config: dict[str, Any]
    calibration_config: dict[str, Any]
    artifact_paths: dict[str, str]
    artifact_status: str
    software_versions: dict[str, str]


class TelemetryValidateRequest(BaseModel):
    chan_id: str = Field(..., min_length=1, max_length=64)
    telemetry: list[list[float]]

    @field_validator("telemetry")
    @classmethod
    def check_matrix(cls, v: list[list[float]]) -> list[list[float]]:
        return _validate_telemetry_matrix(v)


class TelemetryValidateResponse(BaseModel):
    chan_id: str
    valid: bool
    sequence_length: int
    feature_count: int
    channel_known: bool


class PostProcessingParams(BaseModel):
    enabled: bool = True
    smoothing_method: Literal["none", "ewma", "rolling_median"] = "none"
    smoothing_alpha: float = Field(default=0.25, gt=0.0, le=1.0)
    rolling_window: int = Field(default=5, ge=1, le=101)
    min_segment_length: int = Field(default=3, ge=1, le=500)
    merge_gap: int = Field(default=2, ge=0, le=100)


class PredictRequest(BaseModel):
    chan_id: str = Field(..., min_length=1, max_length=64)
    model_id: str = Field(..., min_length=1, max_length=128)
    telemetry: list[list[float]]
    score_mode: (
        Literal["target_col", "mean_all", "standardized_all", "weighted_target_cmd"] | None
    ) = None
    postprocessing: PostProcessingParams = Field(default_factory=PostProcessingParams)

    @field_validator("telemetry")
    @classmethod
    def check_matrix(cls, v: list[list[float]]) -> list[list[float]]:
        return _validate_telemetry_matrix(v)


class AnomalyIntervalSchema(BaseModel):
    start_idx: int
    end_idx: int
    peak_score: float
    mean_score: float
    severity: str


class PredictResponse(BaseModel):
    run_id: str | None
    chan_id: str
    model_id: str
    model_family: str
    evaluated_timesteps: int
    raw_scores: list[float]
    raw_predictions: list[bool]
    valid_mask: list[bool]
    post_processed_intervals: list[AnomalyIntervalSchema]
    applied_threshold: float
    runtime_sec: float


class InferenceRunSummary(BaseModel):
    run_id: str
    chan_id: str
    model_id: str
    model_family: str
    executed_at_utc: str
    evaluated_timesteps: int
    raw_anomaly_count: int
    interval_count: int
    applied_threshold: float
    runtime_sec: float
    summary: dict[str, Any]


class InferenceRunListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    runs: list[InferenceRunSummary]


class AnomalyDetectionResponse(BaseModel):
    detection_id: int
    run_id: str
    chan_id: str
    start_idx: int
    end_idx: int
    peak_score: float
    mean_score: float
    applied_threshold: float
    severity: str
