"""
session_log.py — Append-Only SQLite SessionEvent Log, Spill Store, Branching & OTel Trace Spans.

Clones the core state & observability architecture of DeepSeek Harness (dsh) + Langfuse:
  - Everything is an immutable SessionEvent row in SQLite WAL.
  - Oversized payloads (> 4 KB) automatically spill to jinxai_data/spills/<sha256>.txt.
  - Session branching / forking is a pure projection on (session_id, parent_event_id).
  - Every LLM turn, SD render, tool call, and agent step records a nested trace span with
    acceleration tier, latency_ms, tokens, and live RT5370 RF sweep correlation.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
import uuid
from typing import Dict, List, Optional

from jinxai_core.guardrails import scrub_secrets

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "jinxai_data")
SPILL_DIR = os.path.join(DATA_DIR, "spills")
os.makedirs(SPILL_DIR, exist_ok=True)
DB_PATH = os.path.join(DATA_DIR, "jinxai_monolith.db")

SPILL_THRESHOLD_BYTES = 4096


class SessionLogStore:
    def __init__(self, db_path: str = DB_PATH) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.db_path, timeout=15.0)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL;")
        c.execute("PRAGMA synchronous=NORMAL;")
        return c

    def _init_db(self) -> None:
        with self._lock, self._conn() as c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    parent_session_id TEXT,
                    fork_event_id INTEGER,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS session_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    spill_ref TEXT,
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    rf_sweep INTEGER DEFAULT 0,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_events_session ON session_events(session_id, id);

                CREATE TABLE IF NOT EXISTS trace_spans (
                    span_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    category TEXT NOT NULL,
                    accel_tier TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    tokens INTEGER DEFAULT 0,
                    rf_sweep INTEGER DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'ok',
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_spans_ts ON trace_spans(created_at DESC);
                """
            )
            # Ensure default main session exists
            c.execute(
                "INSERT OR IGNORE INTO sessions(session_id, title, created_at) VALUES (?, ?, ?)",
                ("main", "Primary Conduit", time.time()),
            )

    def _maybe_spill(self, content: str) -> tuple[str, Optional[str]]:
        clean = scrub_secrets(content)
        raw = clean.encode("utf-8", errors="replace")
        if len(raw) <= SPILL_THRESHOLD_BYTES:
            return clean, None
        digest = hashlib.sha256(raw).hexdigest()[:16]
        fname = f"spill_{digest}.txt"
        fpath = os.path.join(SPILL_DIR, fname)
        if not os.path.exists(fpath):
            with open(fpath, "wb") as f:
                f.write(raw)
        preview = clean[:900] + f"\n... [SPILLED {len(raw)} bytes -> {fname}]"
        return preview, fname

    def append_event(
        self,
        session_id: str,
        kind: str,
        role: str,
        content: str,
        meta: Optional[Dict] = None,
        rf_sweep: int = 0,
    ) -> int:
        preview, spill_ref = self._maybe_spill(content)
        now = time.time()
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT OR IGNORE INTO sessions(session_id, title, created_at) VALUES (?, ?, ?)",
                (session_id, f"Session {session_id}", now),
            )
            cur = c.execute(
                """
                INSERT INTO session_events(session_id, kind, role, content, spill_ref, meta_json, rf_sweep, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, kind, role, preview, spill_ref, json.dumps(meta or {}), int(rf_sweep or 0), now),
            )
            return int(cur.lastrowid)

    def list_sessions(self) -> List[Dict]:
        with self._lock, self._conn() as c:
            rows = c.execute(
                """
                SELECT s.session_id, s.title, s.parent_session_id, s.fork_event_id, s.created_at,
                       COUNT(e.id) AS event_count
                FROM sessions s
                LEFT JOIN session_events e ON s.session_id = e.session_id
                GROUP BY s.session_id
                ORDER BY s.created_at DESC
                LIMIT 30
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def get_events(self, session_id: str = "main", limit: int = 50) -> List[Dict]:
        with self._lock, self._conn() as c:
            rows = c.execute(
                """
                SELECT id, session_id, kind, role, content, spill_ref, meta_json, rf_sweep, created_at
                FROM session_events
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, int(limit)),
            ).fetchall()
            out = []
            for r in reversed(rows):
                d = dict(r)
                try:
                    d["meta"] = json.loads(d.pop("meta_json") or "{}")
                except Exception:
                    d["meta"] = {}
                out.append(d)
            return out

    def fork_session(self, source_session: str = "main", title: Optional[str] = None) -> Dict:
        new_id = f"fork-{uuid.uuid4().hex[:6]}"
        now = time.time()
        with self._lock, self._conn() as c:
            rows = c.execute(
                "SELECT id, kind, role, content, spill_ref, meta_json, rf_sweep, created_at FROM session_events WHERE session_id = ? ORDER BY id ASC",
                (source_session,),
            ).fetchall()
            last_id = rows[-1]["id"] if rows else 0
            c.execute(
                "INSERT INTO sessions(session_id, title, parent_session_id, fork_event_id, created_at) VALUES (?, ?, ?, ?, ?)",
                (new_id, title or f"Fork of {source_session} (@#{last_id})", source_session, last_id, now),
            )
            for r in rows:
                c.execute(
                    """
                    INSERT INTO session_events(session_id, kind, role, content, spill_ref, meta_json, rf_sweep, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (new_id, r["kind"], r["role"], r["content"], r["spill_ref"], r["meta_json"], r["rf_sweep"], r["created_at"]),
                )
        return {"session_id": new_id, "parent_session_id": source_session, "copied_events": len(rows)}

    def record_span(
        self,
        name: str,
        category: str,
        accel_tier: str,
        latency_ms: float,
        tokens: int = 0,
        rf_sweep: int = 0,
        status: str = "ok",
        meta: Optional[Dict] = None,
        session_id: str = "main",
    ) -> str:
        span_id = uuid.uuid4().hex[:12]
        with self._lock, self._conn() as c:
            c.execute(
                """
                INSERT INTO trace_spans(span_id, session_id, name, category, accel_tier, latency_ms, tokens, rf_sweep, status, meta_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    span_id,
                    session_id,
                    name,
                    category,
                    accel_tier,
                    round(float(latency_ms), 2),
                    int(tokens),
                    int(rf_sweep or 0),
                    status,
                    json.dumps(meta or {}),
                    time.time(),
                ),
            )
        return span_id

    def list_traces(self, limit: int = 35) -> List[Dict]:
        with self._lock, self._conn() as c:
            rows = c.execute(
                """
                SELECT span_id, session_id, name, category, accel_tier, latency_ms, tokens, rf_sweep, status, meta_json, created_at
                FROM trace_spans
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                try:
                    d["meta"] = json.loads(d.pop("meta_json") or "{}")
                except Exception:
                    d["meta"] = {}
                out.append(d)
            return out


session_log = SessionLogStore()
