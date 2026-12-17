"""FastAPI application factory, security middleware, and structured exception handlers."""

from __future__ import annotations

import logging
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from spacecraft_ai import __version__ as PACKAGE_VERSION
from spacecraft_ai.api.dependencies import AppContainer
from spacecraft_ai.api.routes import channels, health, models, predictions, telemetry
from spacecraft_ai.persistence.database import DatabaseError
from spacecraft_ai.registry.model_registry import ArtifactIntegrityError, RegistryError
from spacecraft_ai.services.inference_service import (
    InferenceError,
    ModelChannelMismatchError,
    ValidationInputError,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("spacecraft_ai.api")

DEFAULT_CORS_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"
DEFAULT_MAX_BODY_BYTES = 5 * 1024 * 1024  # 5 MB


def _parse_cors_origins(raw: str | None) -> list[str]:
    text = raw if raw is not None else DEFAULT_CORS_ORIGINS
    return [origin.strip() for origin in text.split(",") if origin.strip()]


def create_app(
    *,
    db_path: Path | None = None,
    registry_path: Path | None = None,
    inventory_path: Path | None = None,
    max_cached_models: int | None = None,
    api_key: str | None = None,
    max_body_bytes: int | None = None,
) -> FastAPI:
    """Create and configure the SPACECRAFT AI FastAPI application."""
    resolved_db = db_path or Path(os.getenv("SPACECRAFT_DB_PATH", "data/spacecraft_ai.db"))
    resolved_reg = registry_path or Path(
        os.getenv("SPACECRAFT_REGISTRY_PATH", "artifacts/registry/registry.json")
    )
    resolved_inv = inventory_path or Path(
        os.getenv("SPACECRAFT_INVENTORY_PATH", "data/raw/dataset_inventory.json")
    )
    resolved_cache_size = (
        max_cached_models
        if max_cached_models is not None
        else int(os.getenv("SPACECRAFT_MAX_CACHED_MODELS", "4"))
    )
    resolved_api_key = (
        api_key if api_key is not None else os.getenv("SPACECRAFT_API_KEY", "").strip()
    )
    resolved_max_bytes = (
        max_body_bytes
        if max_body_bytes is not None
        else int(os.getenv("SPACECRAFT_MAX_BODY_BYTES", str(DEFAULT_MAX_BODY_BYTES)))
    )

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        logger.info(
            "SPACECRAFT AI API starting (version=%s, db=%s, registry=%s, cache_max=%d)",
            PACKAGE_VERSION,
            resolved_db,
            resolved_reg,
            resolved_cache_size,
        )
        yield
        logger.info("SPACECRAFT AI API shutting down; clearing LRU model cache.")
        app_instance.state.container.shutdown()

    app = FastAPI(
        title="SPACECRAFT AI Telemetry Anomaly Detection API",
        version=PACKAGE_VERSION,
        description=(
            "Modular CPU-friendly REST API for spacecraft telemetry anomaly detection, "
            "backed by ModelRegistry and SQLite persistence."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_parse_cors_origins(os.getenv("SPACECRAFT_CORS_ORIGINS")),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Authorization", "X-API-Key"],
    )

    @app.middleware("http")
    async def security_and_limits_middleware(request: Request, call_next):
        # 1. Payload size guard via Content-Length
        content_length = request.headers.get("content-length")
        if content_length and content_length.isdigit() and int(content_length) > resolved_max_bytes:
            return JSONResponse(
                status_code=413,
                content={
                    "error_code": "PAYLOAD_TOO_LARGE",
                    "detail": f"Request body exceeds {resolved_max_bytes} bytes limit.",
                },
            )

        # 2. Optional API key guard for write/inference POST endpoints when configured
        if resolved_api_key and request.method == "POST":
            provided = request.headers.get("x-api-key", "")
            if not provided or not secrets.compare_digest(provided, resolved_api_key):
                return JSONResponse(
                    status_code=401,
                    content={
                        "error_code": "UNAUTHORIZED",
                        "detail": "Valid X-API-Key header required.",
                    },
                )

        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        if request.url.path.startswith("/predict"):
            response.headers["Cache-Control"] = "no-store"
        return response

    app.state.container = AppContainer.create(
        db_path=resolved_db,
        registry_path=resolved_reg,
        inventory_path=resolved_inv,
        max_cached_models=resolved_cache_size,
    )

    @app.exception_handler(ArtifactIntegrityError)
    def handle_artifact_error(req: Request, exc: ArtifactIntegrityError) -> JSONResponse:
        logger.warning("Artifact integrity error: %s", exc)
        req.app.state.container.record_failure("ARTIFACT_INTEGRITY_ERROR", str(exc))
        return JSONResponse(
            status_code=500,
            content={"error_code": "ARTIFACT_INTEGRITY_ERROR", "detail": str(exc)},
        )

    @app.exception_handler(RegistryError)
    def handle_registry_error(_: Request, exc: RegistryError) -> JSONResponse:
        return JSONResponse(
            status_code=404,
            content={"error_code": "MODEL_NOT_FOUND", "detail": str(exc)},
        )

    @app.exception_handler(ModelChannelMismatchError)
    def handle_mismatch_error(req: Request, exc: ModelChannelMismatchError) -> JSONResponse:
        req.app.state.container.record_failure("MODEL_CHANNEL_MISMATCH", str(exc))
        return JSONResponse(
            status_code=422,
            content={"error_code": "MODEL_CHANNEL_MISMATCH", "detail": str(exc)},
        )

    @app.exception_handler(ValidationInputError)
    def handle_validation_error(req: Request, exc: ValidationInputError) -> JSONResponse:
        req.app.state.container.record_failure("INVALID_TELEMETRY_INPUT", str(exc))
        return JSONResponse(
            status_code=422,
            content={"error_code": "INVALID_TELEMETRY_INPUT", "detail": str(exc)},
        )

    @app.exception_handler(InferenceError)
    def handle_inference_error(req: Request, exc: InferenceError) -> JSONResponse:
        logger.error("Inference failure: %s", exc)
        req.app.state.container.record_failure("INFERENCE_ERROR", str(exc))
        return JSONResponse(
            status_code=400,
            content={"error_code": "INFERENCE_ERROR", "detail": str(exc)},
        )

    @app.exception_handler(DatabaseError)
    def handle_db_error(req: Request, exc: DatabaseError) -> JSONResponse:
        logger.error("Database failure: %s", exc)
        req.app.state.container.record_failure("DATABASE_ERROR", "Persistence operation failed.")
        return JSONResponse(
            status_code=500,
            content={"error_code": "DATABASE_ERROR", "detail": "Persistence operation failed."},
        )

    @app.exception_handler(Exception)
    def handle_unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled API error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"error_code": "INTERNAL_SERVER_ERROR", "detail": "Internal server error."},
        )

    app.include_router(health.router)
    app.include_router(channels.router)
    app.include_router(models.router)
    app.include_router(telemetry.router)
    app.include_router(predictions.router)
    return app


app = create_app()
