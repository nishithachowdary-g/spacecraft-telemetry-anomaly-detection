"""Phase 11 tests for standardized autoencoder calibration persistence and validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from spacecraft_ai.api.main import create_app
from spacecraft_ai.models import LSTMAutoencoder, LSTMAutoencoderConfig
from spacecraft_ai.preprocessing import ChannelPreprocessor, PreprocessingConfig
from spacecraft_ai.registry import ModelRecord, ModelRegistry
from spacecraft_ai.training.autoencoder_trainer import (
    fit_feature_error_stats,
    save_autoencoder_checkpoint,
)


def _setup_ae_app(
    tmp_path: Path,
    calibration_config: dict[str, object],
    *,
    write_cal_json: bool = False,
) -> TestClient:
    rng = np.random.default_rng(19)
    train_raw = rng.normal(0.0, 0.1, size=(60, 4)).astype(np.float32)
    prep = ChannelPreprocessor("P-1", PreprocessingConfig(scaler_method="standard")).fit(train_raw)
    ae = LSTMAutoencoder(
        LSTMAutoencoderConfig(
            input_dim=4,
            hidden_dim=8,
            latent_dim=4,
            num_layers=1,
            dropout=0.0,
            sequence_length=10,
        )
    )
    stats = fit_feature_error_stats(ae, prep, train_raw)
    ae_dir = tmp_path / "ae"
    save_autoencoder_checkpoint(ae_dir, ae, metadata={"epochs": 1})
    prep.save(ae_dir / "preprocessor.json")
    if write_cal_json:
        (ae_dir / "calibration.json").write_text(
            json.dumps(
                {
                    "feature_error_center": [float(x) for x in stats.center],
                    "feature_error_scale": [float(x) for x in stats.scale],
                }
            ),
            encoding="utf-8",
        )

    reg_path = tmp_path / "registry.json"
    reg = ModelRegistry(reg_path)
    reg.register(
        ModelRecord(
            model_id="lstm_ae__P-1__p11",
            model_family="lstm_autoencoder",
            algorithm_name="lstm_autoencoder",
            chan_id="P-1",
            model_config={"input_dim": 4, "sequence_length": 10},
            calibration_config=calibration_config,
            artifact_paths={
                "checkpoint_dir": str(ae_dir),
                "preprocessor": str(ae_dir / "preprocessor.json"),
            },
        )
    )
    app = create_app(
        db_path=tmp_path / "app.db",
        registry_path=reg_path,
        inventory_path=tmp_path / "missing.json",
    )
    return TestClient(app)


def test_calibration_json_backward_compatibility_and_validation_guards(tmp_path: Path) -> None:
    """Verify calibration.json fallback works and invalid dimensions/scales return 422."""
    seq = np.zeros((20, 4), dtype=np.float32).tolist()

    # 1. Backward compatibility: missing from calibration_config, present in calibration.json
    with _setup_ae_app(
        tmp_path / "compat", {"threshold": 2.0}, write_cal_json=True
    ) as client:
        resp = client.post(
            "/predict",
            json={
                "chan_id": "P-1",
                "model_id": "lstm_ae__P-1__p11",
                "telemetry": seq,
                "score_mode": "standardized_all",
            },
        )
        assert resp.status_code == 200

    # 2. Dimension mismatch -> 422
    with _setup_ae_app(
        tmp_path / "dim",
        {
            "threshold": 2.0,
            "feature_error_center": [0.0, 0.0],
            "feature_error_scale": [1.0, 1.0],
        },
    ) as client:
        resp = client.post(
            "/predict",
            json={
                "chan_id": "P-1",
                "model_id": "lstm_ae__P-1__p11",
                "telemetry": seq,
                "score_mode": "standardized_all",
            },
        )
        assert resp.status_code == 422

    # 3. Non-positive scale -> 422
    with _setup_ae_app(
        tmp_path / "scale",
        {
            "threshold": 2.0,
            "feature_error_center": [0.0, 0.0, 0.0, 0.0],
            "feature_error_scale": [1.0, 0.0, 1.0, 1.0],
        },
    ) as client:
        resp = client.post(
            "/predict",
            json={
                "chan_id": "P-1",
                "model_id": "lstm_ae__P-1__p11",
                "telemetry": seq,
                "score_mode": "standardized_all",
            },
        )
        assert resp.status_code == 422
