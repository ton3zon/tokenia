"""SQLite storage for sessions and response records.

Response text is stored only for background responses, and is cleared when
its TTL expires. Everything else kept here is metadata; a response's record is
deleted some days after it finished.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from .formats import ERROR_TEXT

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    name TEXT UNIQUE,
    vendor TEXT NOT NULL,
    workspace TEXT NOT NULL,
    scope TEXT NOT NULL,
    instructions TEXT,
    backend_session_id TEXT,
    thread_instructions TEXT,
    mcp_servers TEXT,
    instruction_files TEXT,
    shared TEXT,
    permission_tool TEXT,
    tools TEXT,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS responses (
    id TEXT PRIMARY KEY,
    session_id TEXT,
    model TEXT NOT NULL,
    background INTEGER NOT NULL,
    status TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    completed_at INTEGER,
    usage TEXT,
    output_text TEXT,
    error TEXT,
    error_info TEXT,
    expires_at INTEGER
);
CREATE INDEX IF NOT EXISTS responses_session ON responses(session_id);
"""


def now() -> int:
    return int(time.time())


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.executescript(SCHEMA)
        for file in (path, path.with_name(path.name + "-wal"), path.with_name(path.name + "-shm")):
            if file.exists():
                file.chmod(0o600)  # SQLite gives the -wal and -shm files the database's mode

    def _exec(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._db.execute(sql, params)

    # Sessions -------------------------------------------------------------

    @staticmethod
    def _session(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        value = dict(row)
        value["scope"] = json.loads(value["scope"])
        value["mcp_servers"] = json.loads(value["mcp_servers"] or "{}")
        value["instruction_files"] = json.loads(value["instruction_files"] or "[]")
        value["permission_tool"] = json.loads(value["permission_tool"]) if value.get("permission_tool") else None
        value["tools"] = json.loads(value["tools"]) if value.get("tools") else None  # None: mcp.toml's [attach]
        # Taken over from the CLI: its conversation isn't Tokenia's, so deleting the session keeps it.
        value["shared"] = value.get("shared") != "0"
        return value

    def create_session(self, session: dict[str, Any]) -> None:
        self._exec(
            "INSERT INTO sessions (id, name, vendor, workspace, scope, instructions, backend_session_id,"
            " mcp_servers, instruction_files, shared, permission_tool, tools, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                session["id"], session["name"], session["vendor"], session["workspace"],
                json.dumps(session["scope"]), session["instructions"], session.get("backend_session_id"),
                json.dumps(session.get("mcp_servers") or {}), json.dumps(session.get("instruction_files") or []),
                "1" if session.get("shared") else "0",
                json.dumps(session["permission_tool"]) if session.get("permission_tool") else None,
                json.dumps(session["tools"]) if session.get("tools") is not None else None,
                session["created_at"], session["updated_at"],
            ),
        )

    def get_session(self, key: str) -> dict[str, Any] | None:
        """Look a session up by id (<vendor>:<its CLI conversation id>), else by name."""
        row = self._exec("SELECT * FROM sessions WHERE id = ?", (key,)).fetchone()
        if row is None:
            row = self._exec("SELECT * FROM sessions WHERE name = ?", (key,)).fetchone()
        return self._session(row)

    def last_model(self, session_id: str) -> str | None:
        """The model of the session's latest turn still on record."""
        row = self._exec("SELECT model FROM responses WHERE session_id = ? ORDER BY created_at DESC, rowid DESC LIMIT 1",
                         (session_id,)).fetchone()
        return row["model"] if row else None

    def last_context(self, session_id: str) -> dict[str, Any] | None:
        """How full the session's context was after its latest turn that said so (and whose record
        is still kept): {"tokens", "window", "model", "at"}; tokens None just after a compaction."""
        rows = self._exec("SELECT model, usage, completed_at FROM responses WHERE session_id = ? AND usage LIKE ? "
                          "ORDER BY created_at DESC, rowid DESC LIMIT 1", (session_id, '%"context_tokens"%')).fetchall()
        for row in rows:
            usage = json.loads(row["usage"])
            return {"tokens": usage.get("context_tokens"), "window": usage.get("context_window"),
                    "model": row["model"], "at": row["completed_at"]}
        return None

    def list_sessions(self) -> list[dict[str, Any]]:
        rows = self._exec("SELECT * FROM sessions ORDER BY created_at").fetchall()
        return [self._session(row) for row in rows]  # type: ignore[misc]

    def update_session(self, session_id: str, **fields: Any) -> None:
        for name in ("scope", "mcp_servers", "instruction_files"):
            if name in fields:
                fields[name] = json.dumps(fields[name])
        if "tools" in fields:
            fields["tools"] = json.dumps(fields["tools"]) if fields["tools"] is not None else None
        if "permission_tool" in fields:
            fields["permission_tool"] = json.dumps(fields["permission_tool"]) if fields["permission_tool"] else None
        fields["updated_at"] = now()
        columns = ", ".join(f"{name} = ?" for name in fields)
        self._exec(f"UPDATE sessions SET {columns} WHERE id = ?", (*fields.values(), session_id))

    def delete_session(self, session_id: str) -> None:
        self._exec("DELETE FROM sessions WHERE id = ?", (session_id,))

    # Responses ------------------------------------------------------------

    def insert_response(self, record: dict[str, Any]) -> None:
        self._exec(
            "INSERT INTO responses (id, session_id, model, background, status, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (record["id"], record["session_id"], record["model"], int(record["background"]),
             record["status"], record["created_at"]),
        )

    def update_response(self, response_id: str, **fields: Any) -> None:
        for name in ("usage", "error_info"):
            if name in fields and fields[name] is not None:
                fields[name] = json.dumps(fields[name])
        columns = ", ".join(f"{name} = ?" for name in fields)
        self._exec(f"UPDATE responses SET {columns} WHERE id = ?", (*fields.values(), response_id))

    def get_response(self, response_id: str) -> dict[str, Any] | None:
        row = self._exec("SELECT * FROM responses WHERE id = ?", (response_id,)).fetchone()
        if row is None:
            return None
        value = dict(row)
        value["usage"] = json.loads(value["usage"]) if value["usage"] else None
        value["error_info"] = json.loads(value["error_info"]) if value.get("error_info") else None
        value["background"] = bool(value["background"])
        return value

    def delete_response(self, response_id: str) -> bool:
        return self._exec("DELETE FROM responses WHERE id = ?", (response_id,)).rowcount > 0

    def mark_interrupted(self) -> None:
        self._exec(
            "UPDATE responses SET status = 'failed', error = ?, error_info = ?, completed_at = ?"
            " WHERE status IN ('queued', 'in_progress')",
            (ERROR_TEXT["interrupted"], json.dumps({"code": "interrupted"}), now()),
        )

    def purge_expired(self, record_ttl: int) -> int:
        """Erase background results past their TTL, and finished records older than ``record_ttl`` seconds."""
        cursor = self._exec(
            "UPDATE responses SET output_text = NULL, error = NULL WHERE expires_at IS NOT NULL"
            " AND expires_at < ? AND (output_text IS NOT NULL OR error IS NOT NULL)",
            (now(),),
        )
        old = self._exec(
            "DELETE FROM responses WHERE status NOT IN ('queued', 'in_progress')"
            " AND COALESCE(completed_at, created_at) < ?",
            (now() - record_ttl,),
        )
        return cursor.rowcount + old.rowcount
