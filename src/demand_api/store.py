"""SQLite store for served predictions and the actual counts that arrive later.

Two tables, and their column names are a contract: the monitoring job reads
this file directly.

    predictions  one row per prediction served, with the exact feature row
                 the model saw
    actuals      the observed rentals for an hour, delivered after the fact

`timestamp` in both tables is the naive local hour, `YYYY-MM-DDTHH:00:00`.
That format sorts as text in time order, so range queries compare strings.
`logged_at` and `received_at` are UTC.

Threading: FastAPI runs sync endpoints in a thread pool. Each thread gets its
own connection. WAL mode lets readers proceed while another thread writes,
and `busy_timeout` makes a second writer wait instead of failing.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from demand_api.features import level_window

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    request_id    TEXT PRIMARY KEY,
    logged_at     TEXT NOT NULL,
    timestamp     TEXT NOT NULL,
    model_version TEXT NOT NULL,
    features      TEXT NOT NULL,
    prediction    REAL NOT NULL,
    level_source  TEXT NOT NULL CHECK (level_source IN ('observed', 'fallback'))
);
CREATE INDEX IF NOT EXISTS predictions_timestamp ON predictions (timestamp);
CREATE TABLE IF NOT EXISTS actuals (
    timestamp   TEXT PRIMARY KEY,
    rentals     INTEGER NOT NULL CHECK (rentals >= 0),
    received_at TEXT NOT NULL
);
"""

BUSY_TIMEOUT_MS = 5000


def hour_key(timestamp: datetime) -> str:
    """The text key for an hour. Callers pass naive, hour-aligned datetimes."""
    if timestamp.tzinfo is not None:
        raise ValueError("timestamps in the store are naive local time")
    if timestamp.minute or timestamp.second or timestamp.microsecond:
        raise ValueError("timestamps in the store are aligned to the hour")
    return timestamp.isoformat(timespec="seconds")


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class PredictionRecord:
    request_id: str
    timestamp: datetime
    model_version: str
    features: dict[str, Any]
    prediction: float
    level_source: str


class Store:
    def __init__(self, path: str | Path) -> None:
        self._path = str(path)
        if self._path != ":memory:":
            Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._connections: list[sqlite3.Connection] = []
        self._connections_lock = threading.Lock()
        self._closed = False
        with self._conn() as conn:
            conn.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            if self._closed:
                raise RuntimeError("store is closed")
            # check_same_thread=False only so close() can run from another
            # thread; a connection is never used by two threads at once.
            conn = sqlite3.connect(self._path, check_same_thread=False)
            conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
            conn.execute("PRAGMA journal_mode = WAL")
            # NORMAL in WAL mode keeps the file consistent after a crash; the
            # last few commits can be lost on power failure, which is an
            # acceptable price for not fsyncing on every prediction.
            conn.execute("PRAGMA synchronous = NORMAL")
            self._local.conn = conn
            with self._connections_lock:
                self._connections.append(conn)
        return conn

    def close(self) -> None:
        with self._connections_lock:
            self._closed = True
            for conn in self._connections:
                conn.close()
            self._connections.clear()
        self._local = threading.local()

    def ping(self) -> None:
        self._conn().execute("SELECT 1").fetchone()

    # actuals -----------------------------------------------------------

    def upsert_actuals(self, rows: Iterable[tuple[datetime, int]]) -> int:
        """Insert or overwrite observed counts. Returns the number of rows written."""
        received_at = utc_now()
        params = [(hour_key(ts), int(rentals), received_at) for ts, rentals in rows]
        with self._conn() as conn:  # one transaction for the whole batch
            conn.executemany(
                "INSERT INTO actuals (timestamp, rentals, received_at) VALUES (?, ?, ?) "
                "ON CONFLICT (timestamp) DO UPDATE SET "
                "rentals = excluded.rentals, received_at = excluded.received_at",
                params,
            )
        return len(params)

    def level_stats(self, timestamp: datetime) -> tuple[float | None, int]:
        """(mean, count) of the actuals in the level window of `timestamp`.

        The window is `features.level_window`: exclusive start, inclusive end.
        The mean is None when the window holds no actuals.
        """
        start, end = level_window(timestamp)
        mean, count = (
            self._conn()
            .execute(
                "SELECT AVG(rentals), COUNT(*) FROM actuals WHERE timestamp > ? AND timestamp <= ?",
                (hour_key(start), hour_key(end)),
            )
            .fetchone()
        )
        return mean, count

    def count_actuals(self) -> int:
        return self._conn().execute("SELECT COUNT(*) FROM actuals").fetchone()[0]

    # predictions -------------------------------------------------------

    def log_predictions(self, records: Sequence[PredictionRecord]) -> None:
        logged_at = utc_now()
        params = [
            (
                r.request_id,
                logged_at,
                hour_key(r.timestamp),
                r.model_version,
                json.dumps(r.features),
                float(r.prediction),
                r.level_source,
            )
            for r in records
        ]
        with self._conn() as conn:
            conn.executemany(
                "INSERT INTO predictions (request_id, logged_at, timestamp, model_version, "
                "features, prediction, level_source) VALUES (?, ?, ?, ?, ?, ?, ?)",
                params,
            )

    def count_predictions(self) -> int:
        return self._conn().execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
