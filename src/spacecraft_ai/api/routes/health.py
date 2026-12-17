"""Health endpoint reporting DB, registry, cache, and CPU inference availability."""

from __future__ import annotations

import time
from pathlib import Path

import torch
from fastapi import APIRouter, Depends

from spacecraft_ai import __version__ as PACKAGE_VERSION
from spacecraft_ai.api.dependencies import AppContainer, get_container
from spacecraft_ai.api.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(container: AppContainer = Depends(get_container)) -> HealthResponse:
    db_status = container.db.health_check()
    try:
        reg_models = container.registry.list_models()
        verified_count = sum(
            1
            for rec in reg_models
            if all(Path(p).exists() for p in rec.artifact_paths.values())
        )
        missing_count = len(reg_models) - verified_count
        reg_status = {
            "status": "ok" if missing_count == 0 else "degraded",
            "registered_models": len(reg_models),
            "verified_models": verified_count,
            "missing_artifacts": missing_count,
        }
    except Exception as exc:
        reg_status = {"status": "error", "error": str(exc)}

    cpu_ok = torch.tensor([1.0], device="cpu").device.type == "cpu"
    overall = (
        "ok"
        if db_status.get("status") == "ok" and reg_status.get("status") == "ok" and cpu_ok
        else "degraded"
    )
    return HealthResponse(
        status=overall,
        app_version=PACKAGE_VERSION,
        uptime_seconds=round(time.monotonic() - container.start_monotonic, 2),
        database=db_status,
        registry=reg_status,
        cache=container.cache.stats(),
        cpu_inference_available=cpu_ok,
        recent_failures=list(container.recent_failures),
    )
