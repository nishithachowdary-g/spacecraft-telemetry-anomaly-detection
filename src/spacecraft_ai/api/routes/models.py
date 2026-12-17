"""Model registry endpoints (metadata only; never loads all weights into RAM)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from spacecraft_ai.api.dependencies import AppContainer, get_container
from spacecraft_ai.api.schemas import ModelDetailResponse, ModelSummary
from spacecraft_ai.registry.model_registry import ArtifactIntegrityError, ModelFamily

router = APIRouter(prefix="/models", tags=["models"])


@router.get("", response_model=list[ModelSummary])
def list_models(
    family: ModelFamily | None = Query(default=None),
    chan_id: str | None = Query(default=None),
    container: AppContainer = Depends(get_container),
) -> list[ModelSummary]:
    records = container.registry.filter_models(family=family, chan_id=chan_id)
    return [
        ModelSummary(
            model_id=r.model_id,
            model_family=r.model_family,
            algorithm_name=r.algorithm_name,
            chan_id=r.chan_id,
            created_at_utc=r.created_at_utc,
            val_loss=r.val_loss,
            evaluation_protocol=r.evaluation_protocol,
            evaluation_metrics=r.evaluation_metrics,
        )
        for r in records
    ]


@router.get("/{model_id}", response_model=ModelDetailResponse)
def get_model_detail(
    model_id: str,
    container: AppContainer = Depends(get_container),
) -> ModelDetailResponse:
    record = container.registry.get(model_id)
    try:
        container.registry.verify_artifacts(model_id)
        artifact_status = "verified"
    except ArtifactIntegrityError as exc:
        artifact_status = f"invalid: {exc}"

    return ModelDetailResponse(
        model_id=record.model_id,
        model_family=record.model_family,
        algorithm_name=record.algorithm_name,
        chan_id=record.chan_id,
        created_at_utc=record.created_at_utc,
        val_loss=record.val_loss,
        evaluation_protocol=record.evaluation_protocol,
        evaluation_metrics=record.evaluation_metrics,
        model_config=record.model_config,
        training_config=record.training_config,
        preprocessing_config=record.preprocessing_config,
        calibration_config=record.calibration_config,
        artifact_paths=record.artifact_paths,
        artifact_status=artifact_status,
        software_versions=record.software_versions,
    )
