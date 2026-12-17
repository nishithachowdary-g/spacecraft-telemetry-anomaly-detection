"""Unit and integration tests for Phase 09 scoring, post-processing, and 4-family registry."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from spacecraft_ai.baselines import (
    IsolationForestConfig,
    IsolationForestDetector,
    ZScoreConfig,
    ZScoreDetector,
    load_isolation_forest_detector,
    load_statistical_detector,
    save_isolation_forest_detector,
    save_statistical_detector,
)
from spacecraft_ai.models import LSTMAutoencoder, LSTMAutoencoderConfig
from spacecraft_ai.persistence import DatabaseManager, TelemetryRepository
from spacecraft_ai.preprocessing import ChannelPreprocessor, FeatureConfig, PreprocessingConfig
from spacecraft_ai.registry import ModelRecord, ModelRegistry
from spacecraft_ai.services import (
    InferenceService,
    PostProcessingConfig,
    postprocess_anomaly_scores,
)
from spacecraft_ai.training.autoencoder_trainer import (
    FeatureErrorStats,
    fit_feature_error_stats,
    reconstruct_and_score,
)


def _build_synthetic_ae(input_dim: int = 4, seq_len: int = 10):
    cfg = LSTMAutoencoderConfig(
        input_dim=input_dim,
        hidden_dim=8,
        latent_dim=4,
        num_layers=1,
        dropout=0.0,
        sequence_length=seq_len,
    )
    model = LSTMAutoencoder(cfg)
    model.eval()
    return model


def test_fit_feature_error_stats_constant_feature_guard() -> None:
    """Constant features must be clamped by min_scale and never produce NaN/Inf."""
    rng = np.random.default_rng(7)
    train_raw = np.zeros((60, 4), dtype=np.float32)
    train_raw[:, 0] = rng.normal(0.0, 0.2, size=60).astype(np.float32)
    # Column 1 is strictly constant (zero variance / zero MAD)
    train_raw[:, 1] = 1.0
    train_raw[:, 2] = rng.normal(0.0, 0.05, size=60).astype(np.float32)
    train_raw[:, 3] = 0.0

    prep = ChannelPreprocessor("SYN-AE", PreprocessingConfig(scaler_method="standard"))
    prep.fit(train_raw)
    model = _build_synthetic_ae(input_dim=4, seq_len=10)

    stats = fit_feature_error_stats(model, prep, train_raw, min_scale=1e-3)
    assert isinstance(stats, FeatureErrorStats)
    assert stats.center.shape == (4,)
    assert stats.scale.shape == (4,)
    assert np.all(np.isfinite(stats.center))
    assert np.all(np.isfinite(stats.scale))
    assert np.all(stats.scale >= 1e-3)


@pytest.mark.parametrize(
    "score_mode",
    ["target_col", "mean_all", "standardized_all", "weighted_target_cmd"],
)
def test_reconstruct_and_score_modes_shapes_and_spike(score_mode: str) -> None:
    """All four autoencoder scoring modes produce finite scores and spike at anomaly."""
    rng = np.random.default_rng(11)
    train_raw = rng.normal(0.0, 0.05, size=(60, 4)).astype(np.float32)
    test_raw = rng.normal(0.0, 0.05, size=(70, 4)).astype(np.float32)
    test_raw[30:40, 0] += 8.0

    prep = ChannelPreprocessor("SYN-AE", PreprocessingConfig(scaler_method="standard"))
    prep.fit(train_raw)
    model = _build_synthetic_ae(input_dim=4, seq_len=10)
    stats = fit_feature_error_stats(model, prep, train_raw)

    out = reconstruct_and_score(
        model,
        prep,
        test_raw,
        chan_id="SYN-AE",
        split_name="test",
        score_mode=score_mode,  # type: ignore[arg-type]
        feature_stats=stats,
    )
    assert out.errors.shape == (70,)
    assert out.valid_mask.shape == (70,)
    assert np.all(out.valid_mask)
    assert np.all(np.isfinite(out.errors))
    # Anomaly region [30..39] must have higher mean score than surrounding normal region [15..25]
    assert float(np.mean(out.errors[30:40])) > float(np.mean(out.errors[15:25]))


def test_temporal_alignment_no_ewma_tail_extension() -> None:
    """Verify [30, 39] spike stays [30, 39] under smoothing_method='none' and 'rolling_median',
    whereas EWMA(0.25) extends the tail beyond 39."""
    scores = np.full(80, 0.2, dtype=np.float32)
    scores[30:40] = 200.0
    valid_mask = np.ones(80, dtype=bool)
    threshold = 2.0

    none_intervals = postprocess_anomaly_scores(
        scores,
        valid_mask,
        threshold,
        config=PostProcessingConfig(
            enabled=True,
            smoothing_method="none",
            min_segment_length=3,
            merge_gap=2,
        ),
    )
    assert len(none_intervals) == 1
    assert (none_intervals[0].start_idx, none_intervals[0].end_idx) == (30, 39)

    median_intervals = postprocess_anomaly_scores(
        scores,
        valid_mask,
        threshold,
        config=PostProcessingConfig(
            enabled=True,
            smoothing_method="rolling_median",
            rolling_window=5,
            min_segment_length=3,
            merge_gap=2,
        ),
    )
    assert len(median_intervals) == 1
    # Causal rolling median(5) starts responding once 3 of 5 points are high (idx 32)
    # and drops back to 0.2 once 3 points after 39 are 0.2 (idx 42), so end_idx <= 42.
    assert median_intervals[0].start_idx >= 30
    assert median_intervals[0].end_idx <= 42

    ewma_intervals = postprocess_anomaly_scores(
        scores,
        valid_mask,
        threshold,
        config=PostProcessingConfig(
            enabled=True,
            smoothing_method="ewma",
            smoothing_alpha=0.25,
            min_segment_length=3,
            merge_gap=2,
        ),
    )
    assert len(ewma_intervals) == 1
    assert ewma_intervals[0].start_idx == 30
    assert ewma_intervals[0].end_idx > 45


def test_four_family_registry_and_inference_statistical_and_iforest(tmp_path: Path) -> None:
    """Verify save/load, SHA-256 verification, ModelRegistry, and InferenceService."""
    rng = np.random.default_rng(42)
    train_raw = rng.normal(0.0, 0.1, size=(120, 4)).astype(np.float32)
    test_raw = rng.normal(0.0, 0.1, size=(80, 4)).astype(np.float32)
    test_raw[40:50, 0] += 6.0

    # 1. Statistical detector
    z_det = ZScoreDetector("SYN-1", ZScoreConfig(variant="robust", threshold=3.5))
    z_det.fit(train_raw)
    z_path = save_statistical_detector(tmp_path / "stat" / "SYN-1", z_det, input_dim=4)
    z_loaded = load_statistical_detector(z_path)
    assert isinstance(z_loaded, ZScoreDetector)

    # 2. Isolation Forest detector
    if_det = IsolationForestDetector(
        "SYN-1",
        IsolationForestConfig(
            n_estimators=25,
            contamination=0.05,
            random_state=42,
            feature_config=FeatureConfig(windows=(5,), lags=(1,), drop_warmup=True),
        ),
    )
    if_det.fit(train_raw)
    if_path = save_isolation_forest_detector(tmp_path / "iforest" / "SYN-1", if_det, input_dim=4)
    if_loaded = load_isolation_forest_detector(if_path)
    assert isinstance(if_loaded, IsolationForestDetector)

    registry = ModelRegistry(tmp_path / "registry.json")
    z_rec = ModelRecord(
        model_id="zscore_robust__SYN-1__test",
        model_family="statistical",
        algorithm_name="zscore_robust",
        chan_id="SYN-1",
        artifact_paths={"detector": str(z_path)},
        model_config={"robust": True, "threshold": 3.5},
        preprocessing_config={"input_dim": 4},
        calibration_config={"threshold": 3.5},
    )
    if_rec = ModelRecord(
        model_id="isolation_forest__SYN-1__test",
        model_family="isolation_forest",
        algorithm_name="isolation_forest",
        chan_id="SYN-1",
        artifact_paths={"checkpoint_dir": str(if_path)},
        model_config={"n_estimators": 25, "contamination": 0.05},
        preprocessing_config={"input_dim": 4},
        calibration_config={"threshold": float(if_det.threshold_ or 0.0)},
    )
    registry.register(z_rec)
    registry.register(if_rec)

    assert registry.verify_artifacts("zscore_robust__SYN-1__test")
    assert registry.verify_artifacts("isolation_forest__SYN-1__test")

    db = DatabaseManager(tmp_path / "app.db")
    db.initialize()
    service = InferenceService(registry=registry, repository=TelemetryRepository(db))

    z_res = service.run_inference(
        chan_id="SYN-1",
        model_id="zscore_robust__SYN-1__test",
        telemetry=test_raw,
        persist=True,
    )
    assert z_res.model_family == "statistical"
    assert z_res.evaluated_timesteps == 80
    assert len(z_res.post_processed_intervals) >= 1

    if_res = service.run_inference(
        chan_id="SYN-1",
        model_id="isolation_forest__SYN-1__test",
        telemetry=test_raw,
        persist=True,
    )
    assert if_res.model_family == "isolation_forest"
    assert if_res.evaluated_timesteps > 0
    assert len(if_res.post_processed_intervals) >= 1
