"""Integration tests for FastAPI endpoints, validation, persistence, and LRU cache."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from spacecraft_ai.api.main import create_app
from spacecraft_ai.models.lstm_autoencoder import (
    LSTMAutoencoder,
    LSTMAutoencoderConfig,
    save_autoencoder_checkpoint,
)
from spacecraft_ai.preprocessing.scaling import ChannelPreprocessor
from spacecraft_ai.registry.model_registry import ModelRecord, ModelRegistry


def _setup_test_client(tmp_path: Path) -> tuple[TestClient, str]:
    reg_path = tmp_path / "registry.json"
    db_path = tmp_path / "api.db"
    inv_path = tmp_path / "missing_inventory.json"

    ckpt_dir = tmp_path / "artifacts" / "P-1"
    model = LSTMAutoencoder(
        LSTMAutoencoderConfig(input_dim=4, hidden_dim=8, latent_dim=4, sequence_length=8)
    )
    save_autoencoder_checkpoint(ckpt_dir, model)
    prep = ChannelPreprocessor("P-1").fit(np.zeros((16, 4), dtype=np.float32))
    prep.save(ckpt_dir / "preprocessor.json")

    reg = ModelRegistry(reg_path)
    model_id = "ae_p1_api"
    reg.register(
        ModelRecord(
            model_id=model_id,
            model_family="lstm_autoencoder",
            algorithm_name="lstm_autoencoder",
            chan_id="P-1",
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

    app = create_app(
        db_path=db_path, registry_path=reg_path, inventory_path=inv_path, max_cached_models=2
    )
    app.state.container.repository.upsert_channel(
        chan_id="P-1", spacecraft="SMAP", feature_count=4, metadata={}
    )
    return TestClient(app), model_id


def test_api_end_to_end_health_channels_models_telemetry_predict(tmp_path: Path) -> None:
    client, model_id = _setup_test_client(tmp_path)

    # 1. Health
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"
    assert h.json()["cache"]["loaded_count"] == 0

    # 2. Channels & Models
    assert client.get("/channels").status_code == 200
    assert client.get("/channels/P-1").status_code == 200
    assert client.get("/channels/NOPE").status_code == 404

    models_resp = client.get("/models?family=lstm_autoencoder&chan_id=P-1")
    assert models_resp.status_code == 200
    assert len(models_resp.json()) == 1

    detail_resp = client.get(f"/models/{model_id}")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["artifact_status"] == "verified"

    # 3. Telemetry validation
    tel = np.zeros((20, 4), dtype=np.float32)
    tel[10:15, 0] = 6.0
    t_ok = client.post("/telemetry", json={"chan_id": "P-1", "telemetry": tel.tolist()})
    assert t_ok.status_code == 200
    assert t_ok.json()["valid"] is True

    # 4. Predict + SQLite persistence + retrieval
    p_resp = client.post(
        "/predict",
        json={"chan_id": "P-1", "model_id": model_id, "telemetry": tel.tolist()},
    )
    assert p_resp.status_code == 200
    pdata = p_resp.json()
    run_id = pdata["run_id"]
    assert run_id is not None
    assert pdata["evaluated_timesteps"] == 20
    assert len(pdata["post_processed_intervals"]) >= 1

    # Cache now holds 1 model
    assert client.get("/health").json()["cache"]["loaded_count"] == 1

    # Retrieve persisted run & anomalies
    assert client.get("/predictions").json()["total"] == 1
    assert client.get(f"/predictions/{run_id}").status_code == 200
    anoms = client.get(f"/predictions/{run_id}/anomalies")
    assert anoms.status_code == 200
    assert len(anoms.json()) >= 1


def test_api_error_handling_and_input_validation(tmp_path: Path) -> None:
    client, model_id = _setup_test_client(tmp_path)

    # Empty telemetry
    assert client.post("/telemetry", json={"chan_id": "P-1", "telemetry": []}).status_code == 422
    # Unknown model ID
    r_missing = client.post(
        "/predict",
        json={"chan_id": "P-1", "model_id": "missing_model", "telemetry": [[0.0, 0.0, 0.0, 0.0]]},
    )
    assert r_missing.status_code == 404
    # Wrong feature dim
    r_dim = client.post(
        "/predict",
        json={"chan_id": "P-1", "model_id": model_id, "telemetry": [[0.0, 0.0]] * 10},
    )
    assert r_dim.status_code == 422


def test_api_channel_telemetry_endpoint(tmp_path: Path, monkeypatch) -> None:
    client, _ = _setup_test_client(tmp_path)
    raw_dir = tmp_path / "raw_data"
    (raw_dir / "test").mkdir(parents=True)
    (raw_dir / "train").mkdir(parents=True)
    arr = np.arange(80, dtype=np.float32).reshape(20, 4)
    np.save(raw_dir / "test" / "P-1.npy", arr)
    np.save(raw_dir / "train" / "P-1.npy", arr)
    monkeypatch.setenv("SPACECRAFT_RAW_DATA_DIR", str(raw_dir))

    resp = client.get("/channels/P-1/telemetry?split=test&offset=5&limit=10&features=0,1")
    assert resp.status_code == 200
    data = resp.json()
    assert data["chan_id"] == "P-1"
    assert data["total_timesteps"] == 20
    assert data["timestamps"] == list(range(5, 15))
    assert len(data["series"]["f0"]) == 10
    assert len(data["series"]["f1"]) == 10

    # Out-of-bounds feature index returns 422
    bad = client.get("/channels/P-1/telemetry?split=test&features=99")
    assert bad.status_code == 422


def test_api_security_headers_api_key_and_payload_limit(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "sec.db",
        registry_path=tmp_path / "reg.json",
        inventory_path=tmp_path / "missing.json",
        api_key="test-secret-key",
        max_body_bytes=120,
    )
    client = TestClient(app)

    # Security headers present on GET /health
    health = client.get("/health")
    assert health.status_code == 200
    assert health.headers["x-content-type-options"] == "nosniff"
    assert health.headers["x-frame-options"] == "DENY"

    # Missing or invalid API key on POST /telemetry -> 401
    unauth = client.post("/telemetry", json={"chan_id": "P-1", "telemetry": [[0.1]]})
    assert unauth.status_code == 401

    # Valid API key succeeds
    ok = client.post(
        "/telemetry",
        headers={"X-API-Key": "test-secret-key"},
        json={"chan_id": "P-1", "telemetry": [[0.1]]},
    )
    assert ok.status_code == 200

    # Oversized payload (> 120 bytes) -> 413
    big_payload = {"chan_id": "P-1", "telemetry": [[0.1] * 10] * 10}
    too_big = client.post("/telemetry", headers={"X-API-Key": "test-secret-key"}, json=big_payload)
    assert too_big.status_code == 413
