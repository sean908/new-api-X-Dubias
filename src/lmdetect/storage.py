from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any


class HistoryStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=20)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with closing(self._connect()) as connection, connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    target_model TEXT NOT NULL,
                    channel_id INTEGER NOT NULL,
                    observed_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    classification TEXT NOT NULL,
                    target_probability REAL,
                    data_json TEXT NOT NULL,
                    UNIQUE(run_id, target_model, channel_id)
                );
                CREATE INDEX IF NOT EXISTS detections_history
                    ON detections(target_model, channel_id, id DESC);
                CREATE TABLE IF NOT EXISTS changes (
                    change_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    channel_id INTEGER NOT NULL,
                    kind TEXT NOT NULL,
                    before_json TEXT NOT NULL,
                    after_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    rolled_back_at TEXT
                );
                """
            )

    def history(
        self,
        channel_id: int,
        target_model: str,
        *,
        exclude_run_id: str | None = None,
    ) -> list[dict[str, Any]]:
        query = """
            SELECT data_json FROM detections
            WHERE channel_id = ? AND target_model = ?
        """
        params: list[Any] = [channel_id, target_model]
        if exclude_run_id is not None:
            query += " AND run_id != ?"
            params.append(exclude_run_id)
        query += " ORDER BY id DESC"
        with closing(self._connect()) as connection, connection:
            rows = connection.execute(query, params).fetchall()
        return [json.loads(row["data_json"]) for row in rows]

    def record_observations(
        self,
        *,
        run_id: str,
        target_model: str,
        observed_at: str,
        observations: list[dict[str, Any]],
    ) -> None:
        with closing(self._connect()) as connection, connection:
            for observation in observations:
                connection.execute(
                    """
                    INSERT OR REPLACE INTO detections
                        (run_id, target_model, channel_id, observed_at, status,
                         classification, target_probability, data_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        target_model,
                        int(observation["channel_id"]),
                        observed_at,
                        str(observation.get("status", "unscored")),
                        str(observation.get("classification", "unscored")),
                        observation.get("target_probability"),
                        json.dumps(observation, ensure_ascii=False, sort_keys=True),
                    ),
                )

    def record_change(
        self,
        *,
        change_id: str,
        run_id: str,
        channel_id: int,
        kind: str,
        before: dict[str, Any],
        after: dict[str, Any],
        created_at: str,
    ) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute(
                """
                INSERT INTO changes
                    (change_id, run_id, channel_id, kind, before_json,
                     after_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    change_id,
                    run_id,
                    channel_id,
                    kind,
                    json.dumps(before, ensure_ascii=False, sort_keys=True),
                    json.dumps(after, ensure_ascii=False, sort_keys=True),
                    created_at,
                ),
            )

    def get_change(self, change_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as connection, connection:
            row = connection.execute(
                "SELECT * FROM changes WHERE change_id = ?",
                (change_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "change_id": row["change_id"],
            "run_id": row["run_id"],
            "channel_id": row["channel_id"],
            "kind": row["kind"],
            "before": json.loads(row["before_json"]),
            "after": json.loads(row["after_json"]),
            "created_at": row["created_at"],
            "rolled_back_at": row["rolled_back_at"],
        }

    def latest_change(
        self,
        *,
        channel_id: int,
        kind: str,
    ) -> dict[str, Any] | None:
        with closing(self._connect()) as connection, connection:
            row = connection.execute(
                """
                SELECT change_id FROM changes
                WHERE channel_id = ? AND kind = ? AND rolled_back_at IS NULL
                ORDER BY created_at DESC LIMIT 1
                """,
                (channel_id, kind),
            ).fetchone()
        return self.get_change(row["change_id"]) if row is not None else None

    def mark_rolled_back(self, change_id: str, rolled_back_at: str) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "UPDATE changes SET rolled_back_at = ? WHERE change_id = ?",
                (rolled_back_at, change_id),
            )
