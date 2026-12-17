"""Thread-safe bounded LRU cache for loaded ML/DL models."""

from __future__ import annotations

import gc
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from spacecraft_ai.preprocessing.scaling import ChannelPreprocessor
from spacecraft_ai.registry.model_registry import ModelRecord


@dataclass
class CachedModelEntry:
    """In-memory entry for one loaded model, its preprocessor, and metadata."""

    model_id: str
    model: Any
    preprocessor: ChannelPreprocessor | None
    record: ModelRecord


class LRUModelCache:
    """Bounded LRU cache preventing unbounded RAM growth on 8 GB systems."""

    def __init__(self, max_size: int = 4) -> None:
        if max_size < 1:
            raise ValueError(f"max_size must be >= 1, got {max_size}")
        self.max_size = max_size
        self._cache: OrderedDict[str, CachedModelEntry] = OrderedDict()
        self._lock = threading.Lock()
        self._load_locks: dict[str, threading.Lock] = {}
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def _get_load_lock(self, model_id: str) -> threading.Lock:
        with self._lock:
            if model_id not in self._load_locks:
                self._load_locks[model_id] = threading.Lock()
            return self._load_locks[model_id]

    def get_or_load(
        self,
        model_id: str,
        loader_fn: Callable[[str], tuple[Any, ChannelPreprocessor | None, ModelRecord]],
    ) -> CachedModelEntry:
        """Return cached entry or load once via loader_fn, evicting LRU if full."""
        with self._lock:
            if model_id in self._cache:
                self.hits += 1
                self._cache.move_to_end(model_id)
                return self._cache[model_id]

        # Per-model lock avoids duplicate concurrent loads of the same model_id
        load_lock = self._get_load_lock(model_id)
        with load_lock:
            with self._lock:
                if model_id in self._cache:
                    self.hits += 1
                    self._cache.move_to_end(model_id)
                    return self._cache[model_id]

            model, prep, record = loader_fn(model_id)
            entry = CachedModelEntry(
                model_id=model_id,
                model=model,
                preprocessor=prep,
                record=record,
            )
            evicted_entry: CachedModelEntry | None = None
            with self._lock:
                self.misses += 1
                if len(self._cache) >= self.max_size:
                    _, evicted_entry = self._cache.popitem(last=False)
                    self.evictions += 1
                self._cache[model_id] = entry
                self._cache.move_to_end(model_id)

            if evicted_entry is not None:
                del evicted_entry
                gc.collect()
            return entry

    def size(self) -> int:
        with self._lock:
            return len(self._cache)

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
        gc.collect()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "loaded_count": len(self._cache),
                "max_size": self.max_size,
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
                "cached_model_ids": list(self._cache.keys()),
            }
