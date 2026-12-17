"""JSON-backed unified model registry with artifact integrity checks and lazy loading."""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import sklearn
import torch

from spacecraft_ai import __version__ as PACKAGE_VERSION
from spacecraft_ai.baselines.serialization import (
    load_isolation_forest_detector,
    load_statistical_detector,
)
from spacecraft_ai.models.lstm_autoencoder import load_autoencoder_checkpoint
from spacecraft_ai.models.lstm_forecaster import load_lstm_checkpoint
from spacecraft_ai.preprocessing.scaling import ChannelPreprocessor

ModelFamily = Literal[
    "statistical",
    "isolation_forest",
    "lstm_forecaster",
    "lstm_autoencoder",
]
VALID_MODEL_FAMILIES: frozenset[str] = frozenset(
    {"statistical", "isolation_forest", "lstm_forecaster", "lstm_autoencoder"}
)


class RegistryError(Exception):
    """Raised on invalid registry queries, unknown IDs, or incompatible protocols."""


class ArtifactIntegrityError(RegistryError):
    """Raised when a registered artifact is missing or fails SHA-256 verification."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_software_versions() -> dict[str, str]:
    """Capture current runtime and ML dependency versions for reproducibility."""
    return {
        "python": platform.python_version(),
        "spacecraft_ai": PACKAGE_VERSION,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "torch": torch.__version__,
    }


@dataclass(frozen=True)
class ModelRecord:
    """Complete metadata record for a trained spacecraft anomaly-detection model."""

    model_id: str
    model_family: ModelFamily
    algorithm_name: str
    chan_id: str
    created_at_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    model_config: dict[str, Any] = field(default_factory=dict)
    training_config: dict[str, Any] = field(default_factory=dict)
    dataset_version: str = ""
    preprocessing_config: dict[str, Any] = field(default_factory=dict)
    val_loss: float | None = None
    calibration_config: dict[str, Any] = field(default_factory=dict)
    evaluation_metrics: dict[str, Any] = field(default_factory=dict)
    evaluation_protocol: str = "default"
    artifact_paths: dict[str, str] = field(default_factory=dict)
    artifact_sha256: dict[str, str] = field(default_factory=dict)
    random_seed: int | None = None
    software_versions: dict[str, str] = field(default_factory=collect_software_versions)

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise RegistryError("model_id must be non-empty.")
        if self.model_family not in VALID_MODEL_FAMILIES:
            raise RegistryError(
                f"Invalid model_family {self.model_family!r}; "
                f"expected one of {sorted(VALID_MODEL_FAMILIES)}"
            )


class ModelRegistry:
    """File-backed JSON model registry that loads individual model artifacts lazily."""

    def __init__(self, registry_path: Path = Path("artifacts/registry/registry.json")) -> None:
        self.registry_path = registry_path

    def _load_raw(self) -> dict[str, dict[str, Any]]:
        if not self.registry_path.is_file():
            return {}
        data = json.loads(self.registry_path.read_text(encoding="utf-8"))
        return dict(data.get("models", {}))

    def _save_raw(self, models_map: dict[str, dict[str, Any]]) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "updated_at_utc": datetime.now(UTC).isoformat(),
            "count": len(models_map),
            "models": models_map,
        }
        tmp_path = self.registry_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_path.replace(self.registry_path)

    def register(self, record: ModelRecord, *, verify_files: bool = True) -> ModelRecord:
        """Register or update a model record, computing SHA-256 digests for artifacts."""
        hashes = dict(record.artifact_sha256)
        for key, raw_path in record.artifact_paths.items():
            p = Path(raw_path)
            if p.is_file():
                hashes.setdefault(key, _sha256_file(p))
            elif verify_files and not p.is_dir():
                raise ArtifactIntegrityError(
                    f"[{record.model_id}] Artifact {key!r} does not exist: {p}"
                )

        final_record = ModelRecord(
            model_id=record.model_id,
            model_family=record.model_family,
            algorithm_name=record.algorithm_name,
            chan_id=record.chan_id,
            created_at_utc=record.created_at_utc,
            model_config=record.model_config,
            training_config=record.training_config,
            dataset_version=record.dataset_version,
            preprocessing_config=record.preprocessing_config,
            val_loss=record.val_loss,
            calibration_config=record.calibration_config,
            evaluation_metrics=record.evaluation_metrics,
            evaluation_protocol=record.evaluation_protocol,
            artifact_paths=record.artifact_paths,
            artifact_sha256=hashes,
            random_seed=record.random_seed,
            software_versions=record.software_versions,
        )
        models_map = self._load_raw()
        models_map[final_record.model_id] = asdict(final_record)
        self._save_raw(models_map)
        return final_record

    def get(self, model_id: str) -> ModelRecord:
        """Retrieve a single ModelRecord by ID."""
        models_map = self._load_raw()
        if model_id not in models_map:
            raise RegistryError(f"Model ID not found in registry: {model_id!r}")
        return ModelRecord(**models_map[model_id])

    def list_models(self) -> list[ModelRecord]:
        """List all registered models."""
        return [ModelRecord(**item) for item in self._load_raw().values()]

    def filter_models(
        self,
        *,
        family: ModelFamily | None = None,
        chan_id: str | None = None,
        algorithm_name: str | None = None,
    ) -> list[ModelRecord]:
        """Filter registered models by family, channel ID, or algorithm name."""
        records = self.list_models()
        if family is not None:
            records = [r for r in records if r.model_family == family]
        if chan_id is not None:
            records = [r for r in records if r.chan_id == chan_id]
        if algorithm_name is not None:
            records = [r for r in records if r.algorithm_name == algorithm_name]
        return records

    def verify_artifacts(self, model_id: str) -> bool:
        """Verify that all registered artifact paths exist and match recorded SHA-256 digests."""
        record = self.get(model_id)
        for key, raw_path in record.artifact_paths.items():
            p = Path(raw_path)
            if not p.exists():
                raise ArtifactIntegrityError(f"[{model_id}] Missing artifact {key!r}: {p}")
            expected_hash = record.artifact_sha256.get(key)
            if expected_hash is not None and p.is_file():
                actual_hash = _sha256_file(p)
                if actual_hash != expected_hash:
                    raise ArtifactIntegrityError(
                        f"[{model_id}] Checksum mismatch for {key!r}: "
                        f"expected {expected_hash}, got {actual_hash}"
                    )
        return True

    def load_artifact(
        self, model_id: str
    ) -> tuple[Any, ChannelPreprocessor | None, ModelRecord]:
        """Lazily load a single model's weights and optional preprocessor on CPU."""
        self.verify_artifacts(model_id)
        record = self.get(model_id)

        prep: ChannelPreprocessor | None = None
        if "preprocessor" in record.artifact_paths:
            prep = ChannelPreprocessor.load(Path(record.artifact_paths["preprocessor"]))

        ckpt_dir_str = record.artifact_paths.get("checkpoint_dir")
        if record.model_family == "lstm_forecaster":
            if ckpt_dir_str is None:
                raise ArtifactIntegrityError(f"[{model_id}] Missing 'checkpoint_dir' path.")
            model, _ = load_lstm_checkpoint(Path(ckpt_dir_str))
            return model, prep, record

        if record.model_family == "lstm_autoencoder":
            if ckpt_dir_str is None:
                raise ArtifactIntegrityError(f"[{model_id}] Missing 'checkpoint_dir' path.")
            model, _ = load_autoencoder_checkpoint(Path(ckpt_dir_str))
            return model, prep, record

        if record.model_family == "statistical":
            det_path = record.artifact_paths.get("detector")
            if det_path is None:
                raise ArtifactIntegrityError(f"[{model_id}] Missing 'detector' artifact path.")
            return load_statistical_detector(Path(det_path)), prep, record

        if record.model_family == "isolation_forest":
            if ckpt_dir_str is None:
                raise ArtifactIntegrityError(f"[{model_id}] Missing 'checkpoint_dir' path.")
            return load_isolation_forest_detector(Path(ckpt_dir_str)), prep, record

        raise RegistryError(f"Unsupported model_family for loading: {record.model_family!r}")

    def best_model(
        self,
        metric: str,
        *,
        evaluation_protocol: str,
        family: ModelFamily | None = None,
        chan_id: str | None = None,
        higher_is_better: bool = True,
    ) -> ModelRecord:
        """Select the best model for a metric within a single compatible evaluation_protocol."""
        candidates = self.filter_models(family=family, chan_id=chan_id)
        compatible = [
            r
            for r in candidates
            if r.evaluation_protocol == evaluation_protocol and metric in r.evaluation_metrics
        ]
        if not compatible:
            raise RegistryError(
                f"No models found with metric={metric!r} and "
                f"evaluation_protocol={evaluation_protocol!r}"
            )
        return (max if higher_is_better else min)(
            compatible, key=lambda r: float(r.evaluation_metrics[metric])
        )
