"""Unit tests for the unified JSON ModelRegistry, integrity checks, and lazy loading."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from spacecraft_ai.models.lstm_autoencoder import (
    LSTMAutoencoder,
    LSTMAutoencoderConfig,
    save_autoencoder_checkpoint,
)
from spacecraft_ai.preprocessing.scaling import ChannelPreprocessor
from spacecraft_ai.registry.model_registry import (
    ArtifactIntegrityError,
    ModelRecord,
    ModelRegistry,
    RegistryError,
)


def _create_dummy_ae_artifacts(root: Path, chan_id: str) -> dict[str, str]:
    ckpt_dir = root / chan_id
    model = LSTMAutoencoder(
        LSTMAutoencoderConfig(input_dim=3, hidden_dim=8, latent_dim=4, sequence_length=6)
    )
    save_autoencoder_checkpoint(ckpt_dir, model, metadata={"chan_id": chan_id})
    prep = ChannelPreprocessor(chan_id).fit(np.ones((10, 3), dtype=np.float32))
    prep.save(ckpt_dir / "preprocessor.json")
    return {
        "checkpoint_dir": str(ckpt_dir),
        "weights": str(ckpt_dir / "weights.pt"),
        "metadata": str(ckpt_dir / "metadata.json"),
        "preprocessor": str(ckpt_dir / "preprocessor.json"),
    }


def test_registry_register_filter_best_and_lazy_load(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path / "registry.json")
    arts_p1 = _create_dummy_ae_artifacts(tmp_path / "artifacts", "P-1")
    arts_m1 = _create_dummy_ae_artifacts(tmp_path / "artifacts", "M-1")

    reg.register(
        ModelRecord(
            model_id="ae_p1_v1",
            model_family="lstm_autoencoder",
            algorithm_name="lstm_autoencoder",
            chan_id="P-1",
            evaluation_metrics={"ev_f1": 0.45},
            evaluation_protocol="proto_v1",
            artifact_paths=arts_p1,
        )
    )
    reg.register(
        ModelRecord(
            model_id="ae_m1_v1",
            model_family="lstm_autoencoder",
            algorithm_name="lstm_autoencoder",
            chan_id="M-1",
            evaluation_metrics={"ev_f1": 0.85},
            evaluation_protocol="proto_v1",
            artifact_paths=arts_m1,
        )
    )

    assert len(reg.list_models()) == 2
    assert len(reg.filter_models(family="lstm_autoencoder", chan_id="P-1")) == 1
    assert reg.verify_artifacts("ae_p1_v1") is True

    best = reg.best_model("ev_f1", evaluation_protocol="proto_v1")
    assert best.model_id == "ae_m1_v1"

    model, prep, rec = reg.load_artifact("ae_p1_v1")
    assert isinstance(model, LSTMAutoencoder)
    assert isinstance(prep, ChannelPreprocessor)
    assert rec.chan_id == "P-1"


def test_registry_integrity_and_validation_errors(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path / "registry.json")
    arts = _create_dummy_ae_artifacts(tmp_path / "artifacts", "P-1")

    with pytest.raises(RegistryError, match="Invalid model_family"):
        ModelRecord(
            model_id="bad",
            model_family="unknown_family",  # type: ignore[arg-type]
            algorithm_name="x",
            chan_id="P-1",
        )

    reg.register(
        ModelRecord(
            model_id="ae_p1",
            model_family="lstm_autoencoder",
            algorithm_name="lstm_autoencoder",
            chan_id="P-1",
            evaluation_metrics={"ev_f1": 0.5},
            evaluation_protocol="proto_v1",
            artifact_paths=arts,
        )
    )

    # Incompatible protocol raises rather than silently mixing
    with pytest.raises(RegistryError, match="No models found"):
        reg.best_model("ev_f1", evaluation_protocol="proto_v2")

    # Tampered weights fail SHA-256 verification
    Path(arts["weights"]).write_bytes(b"corrupted-weights")
    with pytest.raises(ArtifactIntegrityError, match="Checksum mismatch"):
        reg.verify_artifacts("ae_p1")

    # Missing file fails
    Path(arts["weights"]).unlink()
    with pytest.raises(ArtifactIntegrityError, match="Missing artifact"):
        reg.verify_artifacts("ae_p1")
