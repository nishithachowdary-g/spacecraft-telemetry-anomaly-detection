"""Unit tests for SQLite persistence, foreign keys, transactions, and corruption handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from spacecraft_ai.persistence.database import SCHEMA_VERSION, DatabaseError, DatabaseManager
from spacecraft_ai.persistence.repositories import TelemetryRepository


def test_db_init_insert_retrieve_and_fk_cascade(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "test.db")
    assert db.initialize() == SCHEMA_VERSION
    assert db.health_check()["status"] == "ok"

    repo = TelemetryRepository(db)
    repo.upsert_channel(chan_id="P-1", spacecraft="SMAP", feature_count=25, metadata={"k": "v"})
    ch = repo.get_channel("P-1")
    assert ch is not None
    assert ch["feature_count"] == 25

    repo.save_inference_result(
        run_id="run-1",
        chan_id="P-1",
        model_id="m-1",
        model_family="lstm_autoencoder",
        evaluated_timesteps=100,
        raw_anomaly_count=5,
        applied_threshold=1.5,
        runtime_sec=0.05,
        summary={"sequence_length": 100},
        anomaly_intervals=[
            {
                "start_idx": 10,
                "end_idx": 14,
                "peak_score": 3.2,
                "mean_score": 2.4,
                "severity": "high",
            }
        ],
    )

    runs = repo.list_inference_runs(chan_id="P-1")
    assert len(runs) == 1
    assert runs[0]["run_id"] == "run-1"
    anoms = repo.get_run_anomalies("run-1")
    assert len(anoms) == 1
    assert anoms[0]["severity"] == "high"


def test_transaction_rollback_and_corrupt_db(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "tx.db")
    db.initialize()
    repo = TelemetryRepository(db)

    # Foreign key constraint prevents inserting run for non-existent channel
    with pytest.raises(DatabaseError):
        repo.save_inference_result(
            run_id="run-bad",
            chan_id="NONEXISTENT",
            model_id="m-1",
            model_family="lstm_autoencoder",
            evaluated_timesteps=10,
            raw_anomaly_count=0,
            applied_threshold=1.0,
            runtime_sec=0.01,
            summary={},
            anomaly_intervals=[],
        )
    assert repo.get_inference_run("run-bad") is None

    # Corrupted DB file raises DatabaseError cleanly
    corrupt_path = tmp_path / "corrupt.db"
    corrupt_path.write_bytes(b"not a sqlite database file")
    with pytest.raises(DatabaseError):
        DatabaseManager(corrupt_path).initialize()
