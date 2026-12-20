"""Local SQLite store: parts catalogue, event log and human review queue.

This is the only "database" in the system and lives on the edge box.
Tables
  parts         catalogue (part_id, name, description from parent, status, ...)
  events        everything the system did autonomously (log / flag)
  review_queue  everything it refused to act on (low confidence, unknown, error)
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS parts (
    part_id        TEXT PRIMARY KEY,
    name           TEXT NOT NULL,
    category       TEXT NOT NULL,
    description    TEXT NOT NULL,
    status         TEXT NOT NULL CHECK (status IN ('active','recalled','quarantine','discontinued')),
    restricted     INTEGER NOT NULL DEFAULT 0,
    handling_notes TEXT NOT NULL DEFAULT '',
    bin_location   TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          REAL NOT NULL,
    frame_id    TEXT NOT NULL,
    box_id      INTEGER NOT NULL,
    part_id     TEXT,
    action      TEXT NOT NULL,
    reason      TEXT NOT NULL,
    payload     TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS review_queue (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          REAL NOT NULL,
    frame_id    TEXT NOT NULL,
    box_id      INTEGER NOT NULL,
    stage       TEXT NOT NULL,
    reason      TEXT NOT NULL,
    payload     TEXT NOT NULL,
    crop_b64    TEXT,
    resolved    INTEGER NOT NULL DEFAULT 0
);
"""

PART_FIELDS = ("part_id", "name", "category", "description", "status",
               "restricted", "handling_notes", "bin_location")


# Columns returned by recent(); also the allow-list of tables it may read.
RECENT_COLUMNS = {
    "events": "id, ts, frame_id, box_id, part_id, action, reason",
    "review_queue": "id, ts, frame_id, box_id, stage, reason, resolved",
}


class Catalogue:
    """Thread-safe thin wrapper. One connection per process; every read and
    write holds the same lock, because a sqlite3 connection shared across
    FastAPI worker threads is not safe for concurrent use."""

    def __init__(self, path: Path | str):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)

    def _fetchall(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def _fetchone(self, sql: str, params: tuple = ()) -> Optional[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchone()

    # ---- catalogue ---------------------------------------------------------
    def upsert_part(self, part: dict[str, Any]) -> None:
        vals = [part.get(f, "" if f != "restricted" else 0) for f in PART_FIELDS]
        with self._lock:
            self._conn.execute(
                f"INSERT OR REPLACE INTO parts ({','.join(PART_FIELDS)}) VALUES ({','.join('?' * len(PART_FIELDS))})",
                vals)
            self._conn.commit()

    def lookup_part(self, part_id: Optional[str]) -> dict[str, Any]:
        """The tool exposed to the Decide child. Returns a record or an error dict."""
        if not part_id:
            return {"error": "no_part_id"}
        row = self._fetchone("SELECT * FROM parts WHERE part_id = ?", (part_id,))
        if row is None:
            return {"error": "not_found", "part_id": part_id}
        rec = dict(row)
        rec["restricted"] = bool(rec["restricted"])
        return rec

    def all_parts(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._fetchall("SELECT * FROM parts ORDER BY part_id")]

    def part_name(self, part_id: Optional[str]) -> Optional[str]:
        if not part_id:
            return None
        row = self._fetchone("SELECT name FROM parts WHERE part_id = ?", (part_id,))
        return row["name"] if row else None

    # ---- actions -----------------------------------------------------------
    def log_event(self, frame_id: str, box_id: int, part_id: Optional[str], action: str,
                  reason: str, payload: dict) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO events (ts, frame_id, box_id, part_id, action, reason, payload) VALUES (?,?,?,?,?,?,?)",
                (time.time(), frame_id, box_id, part_id, action, reason, json.dumps(payload)))
            self._conn.commit()
            return int(cur.lastrowid or 0)

    def enqueue_review(self, frame_id: str, box_id: int, stage: str, reason: str,
                       payload: dict, crop_b64: Optional[str] = None) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO review_queue (ts, frame_id, box_id, stage, reason, payload, crop_b64) VALUES (?,?,?,?,?,?,?)",
                (time.time(), frame_id, box_id, stage, reason, json.dumps(payload), crop_b64))
            self._conn.commit()
            return int(cur.lastrowid or 0)

    def recent(self, table: str, limit: int = 50) -> list[dict[str, Any]]:
        if table not in RECENT_COLUMNS:  # explicit check: an assert is stripped under python -O
            raise ValueError(f"unknown table {table!r}")
        sql = f"SELECT {RECENT_COLUMNS[table]} FROM {table} ORDER BY id DESC LIMIT ?"
        return [dict(r) for r in self._fetchall(sql, (int(limit),))]
