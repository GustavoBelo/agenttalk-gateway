"""SQLite session and authorized-context store with strict channel isolation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import secrets
import sqlite3
import threading
from typing import Sequence


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class SessionRecord:
    session_id: str
    subject: str
    channel: str
    agent: str
    backend_session_id: str | None
    status: str
    title: str
    shared_context_channels: tuple[str, ...]
    turn_count: int
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class TurnRecord:
    turn_id: str
    session_id: str
    subject: str
    channel: str
    user_text: str
    reply_text: str
    sensitivity: str
    status: str
    interrupted: bool
    duration_ms: int
    created_at: str


class SessionStore:
    """Thread-safe SQLite store for sessions, turns, and channel summaries."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                subject TEXT NOT NULL,
                channel TEXT NOT NULL,
                agent TEXT NOT NULL,
                backend_session_id TEXT,
                status TEXT NOT NULL DEFAULT 'active',
                title TEXT NOT NULL DEFAULT '',
                shared_context_channels TEXT NOT NULL DEFAULT '[]',
                turn_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_sessions_owner_channel
                ON sessions (subject, channel, updated_at DESC);

            CREATE TABLE IF NOT EXISTS turns (
                turn_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                subject TEXT NOT NULL,
                channel TEXT NOT NULL,
                user_text TEXT NOT NULL,
                reply_text TEXT NOT NULL,
                sensitivity TEXT NOT NULL,
                status TEXT NOT NULL,
                interrupted INTEGER NOT NULL DEFAULT 0,
                duration_ms INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_turns_subject_channel
                ON turns (subject, channel, created_at DESC);
            """
        )
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _row_to_session(self, row: sqlite3.Row) -> SessionRecord:
        shared = tuple(json.loads(row["shared_context_channels"] or "[]"))
        return SessionRecord(
            session_id=row["session_id"],
            subject=row["subject"],
            channel=row["channel"],
            agent=row["agent"],
            backend_session_id=row["backend_session_id"],
            status=row["status"],
            title=row["title"],
            shared_context_channels=shared,
            turn_count=int(row["turn_count"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def create_session(
        self,
        *,
        subject: str,
        channel: str,
        agent: str,
        title: str = "",
        shared_context_channels: Sequence[str] = (),
    ) -> SessionRecord:
        now = _utc_now()
        session_id = f"sess_{secrets.token_hex(12)}"
        shared_json = json.dumps(list(shared_context_channels))
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO sessions (
                    session_id, subject, channel, agent, backend_session_id,
                    status, title, shared_context_channels, turn_count, created_at, updated_at
                ) VALUES (?, ?, ?, ?, NULL, 'active', ?, ?, 0, ?, ?)
                """,
                (session_id, subject, channel, agent, title, shared_json, now, now),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        return self._row_to_session(row)

    def get_session(self, session_id: str) -> SessionRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        return self._row_to_session(row) if row is not None else None

    def update_backend_session_id(self, session_id: str, backend_session_id: str) -> None:
        if not backend_session_id:
            return
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET backend_session_id = ?, updated_at = ? WHERE session_id = ?",
                (backend_session_id, now, session_id),
            )
            self._conn.commit()

    def update_shared_context_channels(self, session_id: str, channels: Sequence[str]) -> SessionRecord:
        now = _utc_now()
        shared_json = json.dumps(list(channels))
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET shared_context_channels = ?, updated_at = ? WHERE session_id = ?",
                (shared_json, now, session_id),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        return self._row_to_session(row)

    def close_session(self, session_id: str) -> SessionRecord | None:
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET status = 'closed', updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        return self._row_to_session(row) if row is not None else None

    def record_turn(
        self,
        *,
        turn_id: str,
        session_id: str,
        subject: str,
        channel: str,
        user_text: str,
        reply_text: str,
        sensitivity: str,
        status: str,
        interrupted: bool,
        duration_ms: int,
    ) -> TurnRecord:
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO turns (
                    turn_id, session_id, subject, channel, user_text, reply_text,
                    sensitivity, status, interrupted, duration_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    turn_id,
                    session_id,
                    subject,
                    channel,
                    user_text,
                    reply_text,
                    sensitivity,
                    status,
                    1 if interrupted else 0,
                    int(duration_ms),
                    now,
                ),
            )
            self._conn.execute(
                "UPDATE sessions SET turn_count = turn_count + 1, updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )
            self._conn.commit()
        return TurnRecord(
            turn_id=turn_id,
            session_id=session_id,
            subject=subject,
            channel=channel,
            user_text=user_text,
            reply_text=reply_text,
            sensitivity=sensitivity,
            status=status,
            interrupted=interrupted,
            duration_ms=int(duration_ms),
            created_at=now,
        )

    def get_authorized_context_excerpts(
        self,
        *,
        subject: str,
        source_channels: Sequence[str],
        include_personal: bool,
        limit: int = 3,
    ) -> list[tuple[str, str]]:
        """Return bounded recent excerpts strictly from authorized source channels."""
        if not source_channels:
            return []
        placeholders = ",".join("?" for _ in source_channels)
        params: list[object] = [subject, *source_channels]
        sensitivity_clause = ""
        if not include_personal:
            sensitivity_clause = "AND sensitivity = 'general'"
        sql = f"""
            SELECT channel, user_text, reply_text
            FROM turns
            WHERE subject = ?
              AND channel IN ({placeholders})
              AND status = 'completed'
              {sensitivity_clause}
            ORDER BY created_at DESC
            LIMIT ?
        """
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        excerpts: list[tuple[str, str]] = []
        for row in reversed(rows):
            user_snippet = row["user_text"].strip().replace("\n", " ")[:140]
            reply_snippet = row["reply_text"].strip().replace("\n", " ")[:180]
            excerpts.append((row["channel"], f"User: {user_snippet} | Reply: {reply_snippet}"))
        return excerpts
