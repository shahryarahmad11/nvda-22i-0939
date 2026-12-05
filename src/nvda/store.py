"""Durable state (SQLite in STATE_PATH): submissions, evidence queue, agent state.

The exact prediction envelope is persisted *before* it is sent, so after a
crash/restart the same bytes are retried and an accepted decision is never
changed. Valid bar history is kept separately from raw snapshots.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

import pandas as pd

from .data import REQUIRED_COLUMNS

SCHEMA = """
CREATE TABLE IF NOT EXISTS submissions (
    session_id TEXT, event_id TEXT, payload TEXT NOT NULL,
    status TEXT NOT NULL,              -- PENDING | ACCEPTED | FAILED
    receipt TEXT, http_status INTEGER, error TEXT,
    created_utc TEXT, updated_utc TEXT,
    PRIMARY KEY (session_id, event_id));
CREATE TABLE IF NOT EXISTS evidence (
    evidence_id TEXT PRIMARY KEY, payload TEXT NOT NULL,
    status TEXT NOT NULL,              -- PENDING | ACCEPTED | FAILED
    receipt TEXT, http_status INTEGER, error TEXT, attempts INTEGER DEFAULT 0,
    created_utc TEXT);
CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS bars (
    date TEXT PRIMARY KEY, open REAL, high REAL, low REAL, close REAL, volume INTEGER);
"""


class Store:
    def __init__(self, state_path: str | Path):
        Path(state_path).mkdir(parents=True, exist_ok=True)
        self.path = Path(state_path) / "agent.sqlite"
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)

    # ---- key/value -----------------------------------------------------------
    def get(self, k: str, default: Any = None) -> Any:
        with self._lock:
            row = self._db.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
        return json.loads(row[0]) if row else default

    def set(self, k: str, v: Any) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO kv VALUES (?,?)", (k, json.dumps(v)))

    # ---- submissions ---------------------------------------------------------
    def submission(self, session_id: str, event_id: str) -> dict[str, Any] | None:
        with self._lock:
            r = self._db.execute(
                "SELECT payload,status,receipt,http_status,error FROM submissions "
                "WHERE session_id=? AND event_id=?", (session_id, event_id)).fetchone()
        if not r:
            return None
        return {"payload": json.loads(r[0]), "payload_text": r[0], "status": r[1],
                "receipt": json.loads(r[2]) if r[2] else None, "http_status": r[3], "error": r[4]}

    def save_pending(self, payload: dict[str, Any], now: str) -> str:
        """Persist the exact envelope once; returns the stored canonical text."""
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        with self._lock:
            self._db.execute(
                "INSERT OR IGNORE INTO submissions(session_id,event_id,payload,status,created_utc,updated_utc) "
                "VALUES (?,?,?,?,?,?)", (payload["session_id"], payload["event_id"], text, "PENDING", now, now))
        return self.submission(payload["session_id"], payload["event_id"])["payload_text"]

    def mark_submission(self, session_id: str, event_id: str, status: str, now: str,
                        receipt: dict | None = None, http_status: int | None = None,
                        error: str | None = None) -> None:
        with self._lock:
            self._db.execute(
                "UPDATE submissions SET status=?, receipt=?, http_status=?, error=?, updated_utc=? "
                "WHERE session_id=? AND event_id=?",
                (status, json.dumps(receipt) if receipt else None, http_status, error, now,
                 session_id, event_id))

    def submissions(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute("SELECT payload,status,receipt FROM submissions ORDER BY created_utc").fetchall()
        return [{"payload": json.loads(p), "status": s, "receipt": json.loads(r) if r else None}
                for p, s, r in rows]

    # ---- evidence queue ------------------------------------------------------
    def enqueue_evidence(self, payload: dict[str, Any], now: str) -> None:
        with self._lock:
            self._db.execute("INSERT OR IGNORE INTO evidence(evidence_id,payload,status,created_utc) VALUES (?,?,?,?)",
                             (payload["evidence_id"], json.dumps(payload, sort_keys=True, separators=(",", ":")),
                              "PENDING", now))

    def pending_evidence(self, limit: int = 20) -> list[tuple[str, str]]:
        with self._lock:
            return self._db.execute("SELECT evidence_id,payload FROM evidence WHERE status='PENDING' "
                                    "ORDER BY created_utc LIMIT ?", (limit,)).fetchall()

    def mark_evidence(self, evidence_id: str, status: str, receipt=None, http_status=None, error=None) -> None:
        with self._lock:
            self._db.execute("UPDATE evidence SET status=?, receipt=?, http_status=?, error=?, attempts=attempts+1 "
                             "WHERE evidence_id=?", (status, json.dumps(receipt) if receipt else None,
                                                     http_status, error, evidence_id))

    # ---- valid bar history ---------------------------------------------------
    def load_history(self) -> pd.DataFrame:
        with self._lock:
            df = pd.read_sql_query("SELECT * FROM bars ORDER BY date", self._db)
        return df[REQUIRED_COLUMNS] if len(df) else pd.DataFrame(columns=REQUIRED_COLUMNS)

    def replace_history(self, df: pd.DataFrame) -> None:
        with self._lock:
            self._db.execute("BEGIN")
            self._db.execute("DELETE FROM bars")
            self._db.executemany("INSERT INTO bars VALUES (?,?,?,?,?,?)",
                                 [(r.date, float(r.open), float(r.high), float(r.low), float(r.close), int(r.volume))
                                  for r in df.itertuples(index=False)])
            self._db.execute("COMMIT")
