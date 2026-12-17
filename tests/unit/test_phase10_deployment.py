"""Phase 10 tests for operational health, ML control validation, and batch eval CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from spacecraft_ai.api.main import create_app
from spacecraft_ai.baselines import ZScoreConfig, ZScoreDetector, save_statistical_detector
from spacecraft_ai.models import LSTMAutoencoder, LSTMAutoencoderConfig
from spacecraft_ai.preprocessing import ChannelPreprocessor, PreprocessingConfig
from spacecraft_ai.registry import ModelRecord, ModelRegistry
from spacecraft_ai.training.autoencoder_trainer import save_autoencoder_checkpoint


def test_health_operational_fields_and_score_mode_validation(tmp_path: Path) -> None:
    """Verify /health operational metrics, AE score_mode, rolling_median, and failure tracking."""
    rng = np.random.default_rng(7)
    train_raw = rng.normal(0.0, 0.1, size=(60, 4)).astype(np.float32)

    # Register an autoencoder model
    prep = ChannelPreprocessor("P-1", PreprocessingConfig(scaler_method="standard")).fit(train_raw)
    ae = LSTMAutoencoder(
        LSTMAutoencoderConfig(
            input_dim=4, hidden_dim=8, latent_dim=4, num_layers=1, dropout=0.0, sequence_length=10
        )
    )
    ae_dir = tmp_path / "ae"
    save_autoencoder_checkpoint(ae_dir, ae, metadata={"epochs": 1})
    prep.save(ae_dir / "preprocessor.json")

    # Register a statistical model
    z_det = ZScoreDetector("P-1", ZScoreConfig(variant="robust", threshold=3.5)).fit(train_raw)
    z_path = save_statistical_detector(tmp_path / "stat", z_det, input_dim=4)

    reg_path = tmp_path / "registry.json"
    reg = ModelRegistry(reg_path)
    reg.register(
        ModelRecord(
            model_id="lstm_ae__P-1__test",
            model_family="lstm_autoencoder",
            algorithm_name="lstm_autoencoder",
            chan_id="P-1",
            model_config={"input_dim": 4, "sequence_length": 10},
            calibration_config={
                "threshold": 5.0,
                "score_mode": "target_col",
                "feature_error_center": [0.0, 0.0, 0.0, 0.0],
                "feature_error_scale": [1.0, 1.0, 1.0, 1.0],
            },
            artifact_paths={
                "checkpoint_dir": str(ae_dir),
                "preprocessor": str(ae_dir / "preprocessor.json"),
            },
        )
    )
    reg.register(
        ModelRecord(
            model_id="zscore__P-1__test",
            model_family="statistical",
            algorithm_name="zscore_robust",
            chan_id="P-1",
            model_config={"input_dim": 4},
            calibration_config={"threshold": 3.5},
            artifact_paths={"detector": str(z_path)},
        )
    )

    app = create_app(
        db_path=tmp_path / "test.db",
        registry_path=reg_path,
        inventory_path=tmp_path / "missing_inv.json",
    )
    with TestClient(app) as client:
        h = client.get("/health").json()
        assert h["status"] == "ok"
        assert h["uptime_seconds"] >= 0.0
        assert h["registry"]["verified_models"] == 2
        assert h["registry"]["missing_artifacts"] == 0
        assert h["recent_failures"] == []

        seq = rng.normal(0.0, 0.1, size=(20, 4)).tolist()
        ok_resp = client.post(
            "/predict",
            json={
                "chan_id": "P-1",
                "model_id": "lstm_ae__P-1__test",
                "telemetry": seq,
                "score_mode": "standardized_all",
                "postprocessing": {
                    "enabled": True,
                    "smoothing_method": "rolling_median",
                    "rolling_window": 5,
                    "min_segment_length": 2,
                    "merge_gap": 1,
                },
            },
        )
        assert ok_resp.status_code == 200

        # score_mode is rejected server-side for non-autoencoder models
        bad_resp = client.post(
            "/predict",
            json={
                "chan_id": "P-1",
                "model_id": "zscore__P-1__test",
                "telemetry": seq,
                "score_mode": "mean_all",
            },
        )
        assert bad_resp.status_code == 422

        h2 = client.get("/health").json()
        assert len(h2["recent_failures"]) == 1
        assert h2["recent_failures"][0]["error_code"] == "INVALID_TELEMETRY_INPUT"
