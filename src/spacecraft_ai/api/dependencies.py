"""Dependency injection container for FastAPI routes."""

from __future__ import annotations

import gc
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from fastapi import Request

from spacecraft_ai.persistence.database import DatabaseManager
from spacecraft_ai.persistence.repositories import TelemetryRepository
from spacecraft_ai.registry.model_registry import ModelRegistry
from spacecraft_ai.services.inference_service import InferenceService
from spacecraft_ai.services.model_cache import LRUModelCache


@dataclass
class AppContainer:
    """Holds initialized persistence, registry, cache, and inference service."""

    db: DatabaseManager
    repository: TelemetryRepository
    registry: ModelRegistry
    cache: LRUModelCache
    inference_service: InferenceService
    started_at_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    start_monotonic: float = field(default_factory=time.monotonic)
    recent_failures: deque[dict[str, str]] = field(default_factory=lambda: deque(maxlen=10))

    def record_failure(self, error_code: str, detail: str) -> None:
        """Record a lightweight operational failure summary without storing raw telemetry."""
        self.recent_failures.appendleft(
            {
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "error_code": error_code,
                "detail": detail[:240],
            }
        )

    def shutdown(self) -> None:
        """Release cached model weights cleanly on application shutdown."""
        self.cache.clear()
        gc.collect()

    @classmethod
    def create(
        cls,
        *,
        db_path: Path = Path("data/spacecraft_ai.db"),
        registry_path: Path = Path("artifacts/registry/registry.json"),
        inventory_path: Path = Path("data/raw/dataset_inventory.json"),
        max_cached_models: int = 4,
    ) -> AppContainer:
        db = DatabaseManager(db_path)
        db.initialize()
        repo = TelemetryRepository(db)
        repo.sync_channels_from_inventory(inventory_path)
        registry = ModelRegistry(registry_path)
        cache = LRUModelCache(max_size=max_cached_models)
        service = InferenceService(registry, repo, cache=cache)
        return cls(
            db=db,
            repository=repo,
            registry=registry,
            cache=cache,
            inference_service=service,
        )


def get_container(request: Request) -> AppContainer:
    return request.app.state.container
