"""SQLite database manager with schema versioning, foreign keys, and safe transactions."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

SCHEMA_VERSION = 1


class DatabaseError(Exception):
    """Raised when SQLite initialization, integrity checks, or transactions fail."""


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY,
    applied_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS channels (
    chan_id TEXT PRIMARY KEY,
    spacecraft TEXT NOT NULL,
    feature_count INTEGER NOT NULL,
    metadata_json TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS inference_runs (
    run_id TEXT PRIMARY KEY,
    chan_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    model_family TEXT NOT NULL,
    executed_at_utc TEXT NOT NULL,
    evaluated_timesteps INTEGER NOT NULL,
    raw_anomaly_count INTEGER NOT NULL,
    interval_count INTEGER NOT NULL,
    applied_threshold REAL NOT NULL,
    runtime_sec REAL NOT NULL,
    summary_json TEXT NOT NULL,
    FOREIGN KEY (chan_id) REFERENCES channels(chan_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS anomaly_detections (
    detection_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    chan_id TEXT NOT NULL,
    start_idx INTEGER NOT NULL,
    end_idx INTEGER NOT NULL,
    peak_score REAL NOT NULL,
    mean_score REAL NOT NULL,
    applied_threshold REAL NOT NULL,
    severity TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES inference_runs(run_id) ON DELETE CASCADE,
    FOREIGN KEY (chan_id) REFERENCES channels(chan_id) ON DELETE RESTRICT
);

CREATE INDEX IF NOT EXISTS idx_runs_chan_id ON inference_runs(chan_id);
CREATE INDEX IF NOT EXISTS idx_runs_model_id ON inference_runs(model_id);
CREATE INDEX IF NOT EXISTS idx_runs_executed ON inference_runs(executed_at_utc DESC);
CREATE INDEX IF NOT EXISTS idx_anom_run_id ON anomaly_detections(run_id);
CREATE INDEX IF NOT EXISTS idx_anom_chan_id ON anomaly_detections(chan_id);
"""


class DatabaseManager:
    """Thread-safe SQLite connection and transaction manager."""

    def __init__(self, db_path: Path = Path("data/spacecraft_ai.db")) -> None:
        self.db_path = db_path

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            conn = sqlite3.connect(self.db_path, timeout=15.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            return conn
        except sqlite3.Error as exc:
            raise DatabaseError(f"Failed connecting to SQLite DB {self.db_path}: {exc}") from exc

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Yield a SQLite connection wrapped in an atomic commit/rollback transaction."""
        conn = self._connect()
        try:
            conn.execute("BEGIN;")
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            raise DatabaseError(f"SQLite transaction failed: {exc}") from exc
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @contextmanager
    def read_connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a read-only connection that closes cleanly."""
        conn = self._connect()
        try:
            yield conn
        finally:
            conn.close()

    def initialize(self) -> int:
        """Create schema if missing, verify integrity, and record schema_version."""
        try:
            with self.transaction() as conn:
                check_row = conn.execute("PRAGMA quick_check;").fetchone()
                if check_row is None or check_row[0] != "ok":
                    raise DatabaseError(f"SQLite integrity check failed: {check_row}")
                conn.executescript(_SCHEMA_SQL)
                existing = conn.execute("SELECT MAX(version) AS v FROM schema_version;").fetchone()
                current_v = int(existing["v"]) if existing and existing["v"] is not None else 0
                if current_v < SCHEMA_VERSION:
                    conn.execute(
                        "INSERT OR REPLACE INTO schema_version (version, applied_at_utc) "
                        "VALUES (?, ?);",
                        (SCHEMA_VERSION, datetime.now(UTC).isoformat()),
                    )
                return SCHEMA_VERSION
        except sqlite3.Error as exc:
            raise DatabaseError(
                f"Database initialization failed for {self.db_path}: {exc}"
            ) from exc

    def health_check(self) -> dict[str, object]:
        """Verify database accessibility and return schema version."""
        try:
            with self.read_connection() as conn:
                row = conn.execute("SELECT MAX(version) AS v FROM schema_version;").fetchone()
                return {
                    "status": "ok",
                    "schema_version": int(row["v"]) if row and row["v"] is not None else 0,
                    "path": str(self.db_path),
                }
        except Exception as exc:
            return {"status": "error", "error": str(exc), "path": str(self.db_path)}
