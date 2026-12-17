"""Parameterized SQLite repositories for channels, inference runs, and anomaly intervals."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from spacecraft_ai.persistence.database import DatabaseManager


class TelemetryRepository:
    """Data access layer backed by DatabaseManager."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def upsert_channel(
        self,
        *,
        chan_id: str,
        spacecraft: str,
        feature_count: int,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        meta_str = json.dumps(metadata or {})
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO channels (
                    chan_id, spacecraft, feature_count, metadata_json, updated_at_utc
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(chan_id) DO UPDATE SET
                    spacecraft = excluded.spacecraft,
                    feature_count = excluded.feature_count,
                    metadata_json = excluded.metadata_json,
                    updated_at_utc = excluded.updated_at_utc;
                """,
                (chan_id, spacecraft, feature_count, meta_str, now),
            )

    def sync_channels_from_inventory(self, inventory_path: Path) -> int:
        """Populate channels table from dataset_inventory.json if it exists."""
        if not inventory_path.is_file():
            return 0
        payload = json.loads(inventory_path.read_text(encoding="utf-8"))
        seen: set[str] = set()
        now = datetime.now(UTC).isoformat()
        count = 0
        with self.db.transaction() as conn:
            for ch in payload.get("channels", []):
                cid = str(ch["chan_id"])
                if cid in seen:
                    continue
                seen.add(cid)
                test_shape = ch.get("test_shape", [0, 0])
                feat_count = int(test_shape[1]) if len(test_shape) > 1 else 0
                meta = {
                    "train_shape": ch.get("train_shape"),
                    "test_shape": test_shape,
                    "num_anomalies": ch.get("num_anomalies"),
                    "anomaly_classes": ch.get("anomaly_classes"),
                }
                conn.execute(
                    """
                    INSERT INTO channels
                        (chan_id, spacecraft, feature_count, metadata_json, updated_at_utc)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(chan_id) DO UPDATE SET
                        spacecraft = excluded.spacecraft,
                        feature_count = excluded.feature_count,
                        metadata_json = excluded.metadata_json,
                        updated_at_utc = excluded.updated_at_utc;
                    """,
                    (cid, str(ch["spacecraft"]), feat_count, json.dumps(meta), now),
                )
                count += 1
        return count

    def list_channels(
        self, *, limit: int = 100, offset: int = 0, spacecraft: str | None = None
    ) -> list[dict[str, Any]]:
        with self.db.read_connection() as conn:
            if spacecraft is not None:
                rows = conn.execute(
                    "SELECT * FROM channels WHERE spacecraft = ? "
                    "ORDER BY chan_id LIMIT ? OFFSET ?;",
                    (spacecraft, limit, offset),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM channels ORDER BY chan_id LIMIT ? OFFSET ?;",
                    (limit, offset),
                ).fetchall()
        return [
            {
                "chan_id": r["chan_id"],
                "spacecraft": r["spacecraft"],
                "feature_count": r["feature_count"],
                "metadata": json.loads(r["metadata_json"]),
                "updated_at_utc": r["updated_at_utc"],
            }
            for r in rows
        ]

    def get_channel(self, chan_id: str) -> dict[str, Any] | None:
        with self.db.read_connection() as conn:
            row = conn.execute(
                "SELECT * FROM channels WHERE chan_id = ?;", (chan_id,)
            ).fetchone()
        if row is None:
            return None
        return {
            "chan_id": row["chan_id"],
            "spacecraft": row["spacecraft"],
            "feature_count": row["feature_count"],
            "metadata": json.loads(row["metadata_json"]),
            "updated_at_utc": row["updated_at_utc"],
        }

    def save_inference_result(
        self,
        *,
        run_id: str,
        chan_id: str,
        model_id: str,
        model_family: str,
        evaluated_timesteps: int,
        raw_anomaly_count: int,
        applied_threshold: float,
        runtime_sec: float,
        summary: dict[str, Any],
        anomaly_intervals: list[dict[str, Any]],
    ) -> None:
        """Persist an inference run and its detected intervals in one atomic transaction."""
        now = datetime.now(UTC).isoformat()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO inference_runs (
                    run_id, chan_id, model_id, model_family, executed_at_utc,
                    evaluated_timesteps, raw_anomaly_count, interval_count,
                    applied_threshold, runtime_sec, summary_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    run_id,
                    chan_id,
                    model_id,
                    model_family,
                    now,
                    evaluated_timesteps,
                    raw_anomaly_count,
                    len(anomaly_intervals),
                    applied_threshold,
                    runtime_sec,
                    json.dumps(summary),
                ),
            )
            for iv in anomaly_intervals:
                conn.execute(
                    """
                    INSERT INTO anomaly_detections (
                        run_id, chan_id, start_idx, end_idx,
                        peak_score, mean_score, applied_threshold, severity
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        run_id,
                        chan_id,
                        int(iv["start_idx"]),
                        int(iv["end_idx"]),
                        float(iv["peak_score"]),
                        float(iv["mean_score"]),
                        applied_threshold,
                        str(iv["severity"]),
                    ),
                )

    def list_inference_runs(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        chan_id: str | None = None,
        model_id: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if chan_id is not None:
            clauses.append("chan_id = ?")
            params.append(chan_id)
        if model_id is not None:
            clauses.append("model_id = ?")
            params.append(model_id)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT * FROM inference_runs {where} "
            "ORDER BY executed_at_utc DESC LIMIT ? OFFSET ?;"
        )
        params.extend([limit, offset])

        with self.db.read_connection() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [self._row_to_run(r) for r in rows]

    def get_inference_run(self, run_id: str) -> dict[str, Any] | None:
        with self.db.read_connection() as conn:
            row = conn.execute(
                "SELECT * FROM inference_runs WHERE run_id = ?;", (run_id,)
            ).fetchone()
        return self._row_to_run(row) if row is not None else None

    def get_run_anomalies(self, run_id: str) -> list[dict[str, Any]]:
        with self.db.read_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM anomaly_detections WHERE run_id = ? ORDER BY start_idx ASC;",
                (run_id,),
            ).fetchall()
        return [
            {
                "detection_id": r["detection_id"],
                "run_id": r["run_id"],
                "chan_id": r["chan_id"],
                "start_idx": r["start_idx"],
                "end_idx": r["end_idx"],
                "peak_score": r["peak_score"],
                "mean_score": r["mean_score"],
                "applied_threshold": r["applied_threshold"],
                "severity": r["severity"],
            }
            for r in rows
        ]

    @staticmethod
    def _row_to_run(row: Any) -> dict[str, Any]:
        return {
            "run_id": row["run_id"],
            "chan_id": row["chan_id"],
            "model_id": row["model_id"],
            "model_family": row["model_family"],
            "executed_at_utc": row["executed_at_utc"],
            "evaluated_timesteps": row["evaluated_timesteps"],
            "raw_anomaly_count": row["raw_anomaly_count"],
            "interval_count": row["interval_count"],
            "applied_threshold": row["applied_threshold"],
            "runtime_sec": row["runtime_sec"],
            "summary": json.loads(row["summary_json"]),
        }
