"""Unit tests for LRUModelCache, post-processing, and InferenceService."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from spacecraft_ai.models.lstm_autoencoder import (
    LSTMAutoencoder,
    LSTMAutoencoderConfig,
    save_autoencoder_checkpoint,
)
from spacecraft_ai.persistence.database import DatabaseManager
from spacecraft_ai.persistence.repositories import TelemetryRepository
from spacecraft_ai.preprocessing.scaling import ChannelPreprocessor
from spacecraft_ai.registry.model_registry import ModelRecord, ModelRegistry
from spacecraft_ai.services.inference_service import (
    InferenceService,
    ModelChannelMismatchError,
    ValidationInputError,
)
from spacecraft_ai.services.model_cache import LRUModelCache
from spacecraft_ai.services.postprocessing import PostProcessingConfig, postprocess_anomaly_scores


def _register_synthetic_ae(
    reg: ModelRegistry, root: Path, chan_id: str, *, seq_len: int = 10, input_dim: int = 3
) -> str:
    ckpt_dir = root / chan_id
    model = LSTMAutoencoder(
        LSTMAutoencoderConfig(
            input_dim=input_dim, hidden_dim=8, latent_dim=4, sequence_length=seq_len
        )
    )
    save_autoencoder_checkpoint(ckpt_dir, model)
    prep = ChannelPreprocessor(chan_id).fit(np.zeros((20, input_dim), dtype=np.float32))
    prep.save(ckpt_dir / "preprocessor.json")

    model_id = f"ae_{chan_id}"
    reg.register(
        ModelRecord(
            model_id=model_id,
            model_family="lstm_autoencoder",
            algorithm_name="lstm_autoencoder",
            chan_id=chan_id,
            model_config=asdict(model.config),
            calibration_config={
                "method": "robust_mad",
                "threshold": 0.5,
                "score_mode": "target_col",
            },
            artifact_paths={
                "checkpoint_dir": str(ckpt_dir),
                "weights": str(ckpt_dir / "weights.pt"),
                "preprocessor": str(ckpt_dir / "preprocessor.json"),
            },
        )
    )
    return model_id


def test_lru_cache_eviction_and_hit_tracking(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path / "reg.json")
    m1 = _register_synthetic_ae(reg, tmp_path / "arts", "C1")
    m2 = _register_synthetic_ae(reg, tmp_path / "arts", "C2")
    m3 = _register_synthetic_ae(reg, tmp_path / "arts", "C3")

    cache = LRUModelCache(max_size=2)
    cache.get_or_load(m1, reg.load_artifact)
    cache.get_or_load(m2, reg.load_artifact)
    assert cache.size() == 2

    # Touch m1 so m2 becomes least recently used
    cache.get_or_load(m1, reg.load_artifact)
    assert cache.hits == 1

    # Loading m3 must evict m2
    cache.get_or_load(m3, reg.load_artifact)
    stats = cache.stats()
    assert stats["loaded_count"] == 2
    assert stats["evictions"] == 1
    assert set(stats["cached_model_ids"]) == {m1, m3}


def test_postprocessing_merges_gaps_and_filters_short_spikes() -> None:
    scores = np.zeros(30, dtype=np.float32)
    valid = np.ones(30, dtype=bool)
    scores[5] = 5.0  # 1-step transient spike
    scores[15:18] = 5.0
    scores[19:22] = 5.0  # gap of 1 step between [15..17] and [19..21]

    ivs = postprocess_anomaly_scores(
        scores,
        valid,
        threshold=1.0,
        config=PostProcessingConfig(
            enabled=True, smoothing_alpha=1.0, min_segment_length=3, merge_gap=2
        ),
    )
    assert len(ivs) == 1
    assert (ivs[0].start_idx, ivs[0].end_idx) == (15, 21)


def test_inference_service_and_error_guards(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "inf.db")
    db.initialize()
    repo = TelemetryRepository(db)
    reg = ModelRegistry(tmp_path / "reg.json")
    m_id = _register_synthetic_ae(reg, tmp_path / "arts", "P-1", seq_len=10, input_dim=3)

    svc = InferenceService(reg, repo, cache=LRUModelCache(max_size=2))
    tel = np.zeros((25, 3), dtype=np.float32)
    tel[12:18, 0] = 8.0

    res = svc.run_inference(chan_id="P-1", model_id=m_id, telemetry=tel)
    assert res.run_id is not None
    assert res.evaluated_timesteps == 25
    assert len(res.raw_scores) == 25
    assert repo.get_inference_run(res.run_id) is not None

    with pytest.raises(ModelChannelMismatchError):
        svc.run_inference(chan_id="M-6", model_id=m_id, telemetry=tel)

    with pytest.raises(ValidationInputError, match="Expected 3 features"):
        svc.run_inference(
            chan_id="P-1", model_id=m_id, telemetry=np.zeros((25, 5), dtype=np.float32)
        )
