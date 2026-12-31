"""Point-in-time Feature Store with anti-leakage temporal joins (SQLite-backed)."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class FeatureRow:
    entity_id: str
    feature_name: str
    value: float
    event_timestamp: float  # when the feature value became true in the source system
    created_timestamp: float  # when the feature store ingested it


class PointInTimeFeatureStore:
    """Stores historical feature values and serves point-in-time correct training sets.

    A feature value is visible to an observation at time T only when both
    event_timestamp <= T and created_timestamp <= T, which prevents future leakage and
    late-arriving backfill leakage."""

    def __init__(self, database: str = ":memory:") -> None:
        self._conn = sqlite3.connect(database)
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS feature_values (
                   entity_id TEXT NOT NULL,
                   feature_name TEXT NOT NULL,
                   value REAL NOT NULL,
                   event_timestamp REAL NOT NULL,
                   created_timestamp REAL NOT NULL
               )"""
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_feature_lookup ON feature_values (entity_id, feature_name, event_timestamp)"
        )

    def ingest(self, rows: Iterable[FeatureRow]) -> int:
        payload = [(r.entity_id, r.feature_name, float(r.value), float(r.event_timestamp), float(r.created_timestamp)) for r in rows]
        self._conn.executemany("INSERT INTO feature_values VALUES (?, ?, ?, ?, ?)", payload)
        self._conn.commit()
        return len(payload)

    def get_online_features(self, entity_id: str, feature_names: list[str], as_of: float) -> dict[str, float | None]:
        return {name: self._latest(entity_id, name, as_of) for name in feature_names}

    def _latest(self, entity_id: str, feature_name: str, as_of: float) -> float | None:
        row = self._conn.execute(
            """SELECT value FROM feature_values
               WHERE entity_id = ? AND feature_name = ? AND event_timestamp <= ? AND created_timestamp <= ?
               ORDER BY event_timestamp DESC, created_timestamp DESC LIMIT 1""",
            (entity_id, feature_name, as_of, as_of),
        ).fetchone()
        return None if row is None else float(row[0])

    def point_in_time_join(self, observations: list[dict[str, Any]], feature_names: list[str]) -> list[dict[str, Any]]:
        """Join each observation {entity_id, event_timestamp, ...} with the latest valid feature values."""
        joined = []
        for obs in observations:
            record = dict(obs)
            record.update(self.get_online_features(str(obs["entity_id"]), feature_names, float(obs["event_timestamp"])))
            joined.append(record)
        return joined

    def naive_latest_join(self, observations: list[dict[str, Any]], feature_names: list[str]) -> list[dict[str, Any]]:
        """Leaky baseline: always uses the newest stored value regardless of time (for comparison only)."""
        joined = []
        for obs in observations:
            record = dict(obs)
            for name in feature_names:
                row = self._conn.execute(
                    "SELECT value FROM feature_values WHERE entity_id = ? AND feature_name = ? ORDER BY event_timestamp DESC LIMIT 1",
                    (str(obs["entity_id"]), name),
                ).fetchone()
                record[name] = None if row is None else float(row[0])
            joined.append(record)
        return joined

    def count(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM feature_values").fetchone()[0])
