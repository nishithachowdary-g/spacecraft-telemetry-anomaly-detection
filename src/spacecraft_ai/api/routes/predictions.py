"""Prediction execution and historical inference retrieval endpoints."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query

from spacecraft_ai.api.dependencies import AppContainer, get_container
from spacecraft_ai.api.schemas import (
    AnomalyDetectionResponse,
    AnomalyIntervalSchema,
    InferenceRunListResponse,
    InferenceRunSummary,
    PredictRequest,
    PredictResponse,
)
from spacecraft_ai.services.postprocessing import PostProcessingConfig

router = APIRouter(tags=["predictions"])


@router.post("/predict", response_model=PredictResponse)
def create_prediction(
    payload: PredictRequest,
    container: AppContainer = Depends(get_container),
) -> PredictResponse:
    """Run CPU inference (sync route runs in FastAPI threadpool) and persist to SQLite."""
    telemetry_arr = np.asarray(payload.telemetry, dtype=np.float32)
    pp_cfg = PostProcessingConfig(
        enabled=payload.postprocessing.enabled,
        smoothing_method=payload.postprocessing.smoothing_method,
        smoothing_alpha=payload.postprocessing.smoothing_alpha,
        rolling_window=payload.postprocessing.rolling_window,
        min_segment_length=payload.postprocessing.min_segment_length,
        merge_gap=payload.postprocessing.merge_gap,
    )
    result = container.inference_service.run_inference(
        chan_id=payload.chan_id,
        model_id=payload.model_id,
        telemetry=telemetry_arr,
        score_mode=payload.score_mode,
        postprocessing_config=pp_cfg,
        persist=True,
    )
    return PredictResponse(
        run_id=result.run_id,
        chan_id=result.chan_id,
        model_id=result.model_id,
        model_family=result.model_family,
        evaluated_timesteps=result.evaluated_timesteps,
        raw_scores=result.raw_scores,
        raw_predictions=result.raw_predictions,
        valid_mask=result.valid_mask,
        post_processed_intervals=[
            AnomalyIntervalSchema(**asdict(iv)) for iv in result.post_processed_intervals
        ],
        applied_threshold=result.applied_threshold,
        runtime_sec=result.runtime_sec,
    )


@router.get("/predictions", response_model=InferenceRunListResponse)
def list_predictions(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    chan_id: str | None = Query(default=None),
    model_id: str | None = Query(default=None),
    container: AppContainer = Depends(get_container),
) -> InferenceRunListResponse:
    runs = container.repository.list_inference_runs(
        limit=limit, offset=offset, chan_id=chan_id, model_id=model_id
    )
    return InferenceRunListResponse(
        total=len(runs),
        limit=limit,
        offset=offset,
        runs=[InferenceRunSummary(**r) for r in runs],
    )


@router.get("/predictions/{run_id}", response_model=InferenceRunSummary)
def get_prediction_run(
    run_id: str,
    container: AppContainer = Depends(get_container),
) -> InferenceRunSummary:
    run = container.repository.get_inference_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Inference run not found: {run_id!r}")
    return InferenceRunSummary(**run)


@router.get("/predictions/{run_id}/anomalies", response_model=list[AnomalyDetectionResponse])
def get_prediction_anomalies(
    run_id: str,
    container: AppContainer = Depends(get_container),
) -> list[AnomalyDetectionResponse]:
    run = container.repository.get_inference_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Inference run not found: {run_id!r}")
    rows = container.repository.get_run_anomalies(run_id)
    return [AnomalyDetectionResponse(**r) for r in rows]
