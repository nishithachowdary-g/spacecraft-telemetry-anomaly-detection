"""Telemetry validation endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from spacecraft_ai.api.dependencies import AppContainer, get_container
from spacecraft_ai.api.schemas import TelemetryValidateRequest, TelemetryValidateResponse

router = APIRouter(prefix="/telemetry", tags=["telemetry"])


@router.post("", response_model=TelemetryValidateResponse)
def validate_telemetry(
    payload: TelemetryValidateRequest,
    container: AppContainer = Depends(get_container),
) -> TelemetryValidateResponse:
    seq_len = len(payload.telemetry)
    feat_count = len(payload.telemetry[0])
    ch = container.repository.get_channel(payload.chan_id)
    if ch is not None and ch["feature_count"] > 0 and feat_count != ch["feature_count"]:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Feature count mismatch for channel {payload.chan_id!r}: "
                f"expected {ch['feature_count']}, got {feat_count}."
            ),
        )
    return TelemetryValidateResponse(
        chan_id=payload.chan_id,
        valid=True,
        sequence_length=seq_len,
        feature_count=feat_count,
        channel_known=ch is not None,
    )
