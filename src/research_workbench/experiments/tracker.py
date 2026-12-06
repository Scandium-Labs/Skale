"""SQLite-backed experiment tracking.

SQLite is used deliberately: it is a single file, requires no service, and keeps
the workflow usable offline.  The full experiment record is stored as JSON, with
a few columns duplicated for querying.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from ..exceptions import ExperimentError
from .experiment import Experiment

__all__ = ["ExperimentTracker"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL,
    seed INTEGER NOT NULL,
    dataset_hash TEXT,
    code_version TEXT,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_experiments_name ON experiments(name);
CREATE INDEX IF NOT EXISTS idx_experiments_created ON experiments(created_at);
CREATE TABLE IF NOT EXISTS schema_info (version INTEGER NOT NULL);
"""


class ExperimentTracker:
    def __init__(self, path: str | Path = "outputs/experiments.sqlite") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(_SCHEMA)
            row = connection.execute("SELECT version FROM schema_info").fetchone()
            if row is None:
                connection.execute("INSERT INTO schema_info (version) VALUES (1)")
            elif int(row[0]) > 1:
                raise ExperimentError(
                    f"unsupported registry schema version: {row[0]} (this library supports 1)"
                )

    @property
    def schema_version(self) -> int:
        with self._connect() as connection:
            row = connection.execute("SELECT version FROM schema_info").fetchone()
        return int(row[0]) if row else 0

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.path)
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def log(self, experiment: Experiment) -> str:
        payload = experiment.to_json()
        with self._connect() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO experiments "
                "(id, name, created_at, status, seed, dataset_hash, code_version, payload) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    experiment.id,
                    experiment.name,
                    experiment.created_at,
                    experiment.status,
                    experiment.seed,
                    experiment.dataset_hash,
                    experiment.code_version,
                    payload,
                ),
            )
        return experiment.id

    def get(self, experiment_id: str) -> Experiment:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT payload FROM experiments WHERE id = ?", (experiment_id,)
            ).fetchone()
        if row is None:
            raise ExperimentError(f"experiment not found: {experiment_id}")
        return Experiment.from_dict(json.loads(row[0]))

    def list(self, limit: int = 50, name: str | None = None) -> list[Experiment]:
        query = "SELECT payload FROM experiments"
        parameters: list[object] = []
        if name is not None:
            query += " WHERE name = ?"
            parameters.append(name)
        query += " ORDER BY created_at DESC LIMIT ?"
        parameters.append(limit)
        with self._connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [Experiment.from_dict(json.loads(row[0])) for row in rows]

    def delete(self, experiment_id: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute("DELETE FROM experiments WHERE id = ?", (experiment_id,))
        return cursor.rowcount > 0

    def count(self) -> int:
        with self._connect() as connection:
            row = connection.execute("SELECT COUNT(*) FROM experiments").fetchone()
        return int(row[0])

    def __len__(self) -> int:
        return self.count()
