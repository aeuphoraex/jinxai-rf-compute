"""
collab_workspaces.py — Real-Time Collaborative Workspaces for JINXAI RF-AI COMPUTE SYSTEM
=========================================================================================
Stdlib-only Python 3.10+ + SQLite WAL + in-process SSE pub/sub broker:
  - Named workspaces with shareable invite codes (`JINX-XXXX`)
  - Live member presence heartbeats (`owner`, `editor`, `ai-agent`)
  - Shared message/note feed, pinned file list, and shared session goal
  - Real-time Server-Sent Events (SSE) fan-out to all connected browser tabs/clients
  - Free tier: up to 2 workspaces; Pro tier (`pro_collab_unlimited`): unlimited rooms
"""
from __future__ import annotations

import json
import queue
import secrets
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "jinxai_data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
COLLAB_DB = DATA_DIR / "collab_workspaces.db"


class CollabWorkspaceManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subs: Dict[str, List[queue.Queue]] = {}
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(str(COLLAB_DB), timeout=10)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        return c

    def _init_db(self) -> None:
        with self._conn() as c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS workspaces (
                    ws_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    invite_code TEXT UNIQUE NOT NULL,
                    owner TEXT NOT NULL DEFAULT 'Operator',
                    shared_goal TEXT NOT NULL DEFAULT '',
                    pinned_files_json TEXT NOT NULL DEFAULT '[]',
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS ws_members (
                    ws_id TEXT NOT NULL,
                    member_name TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'editor',
                    last_seen_ts REAL NOT NULL,
                    PRIMARY KEY (ws_id, member_name)
                );
                CREATE TABLE IF NOT EXISTS ws_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ws_id TEXT NOT NULL,
                    author TEXT NOT NULL,
                    kind TEXT NOT NULL DEFAULT 'chat',
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )
            # Ensure default main workspace exists
            row = c.execute("SELECT ws_id FROM workspaces WHERE ws_id = 'main'").fetchone()
            if not row:
                now = time.time()
                c.execute(
                    """
                    INSERT INTO workspaces (ws_id, name, description, invite_code, owner, shared_goal, pinned_files_json, created_at)
                    VALUES ('main', 'Main Studio Room', 'Default collaborative workspace for JINXAI RF-AI COMPUTE SYSTEM', 'JINX-MAIN', 'Operator', 'Build and ship JINXAI RF-AI COMPUTE SYSTEM', '["README.md", "jinxai_server.py"]', ?)
                    """,
                    (now,),
                )
                c.execute(
                    "INSERT OR REPLACE INTO ws_members (ws_id, member_name, role, last_seen_ts) VALUES ('main', 'Operator', 'owner', ?)",
                    (now,),
                )
                c.execute(
                    "INSERT OR REPLACE INTO ws_members (ws_id, member_name, role, last_seen_ts) VALUES ('main', 'JINXAI-OmniRF', 'ai-agent', ?)",
                    (now,),
                )
                c.execute(
                    "INSERT INTO ws_messages (ws_id, author, kind, content, created_at) VALUES ('main', 'JINXAI-OmniRF', 'system', 'Collaborative workspace initialized. Share invite code JINX-MAIN to collaborate in real time.', ?)",
                    (now,),
                )

    def _broadcast(self, ws_id: str, event: Dict[str, Any]) -> None:
        with self._lock:
            queues = list(self._subs.get(ws_id, []))
        for q in queues:
            try:
                q.put_nowait(event)
            except Exception:
                pass

    def subscribe(self, ws_id: str) -> Generator[str, None, None]:
        q: queue.Queue = queue.Queue(maxsize=64)
        with self._lock:
            self._subs.setdefault(ws_id, []).append(q)
        try:
            yield f"data: {json.dumps({'type': 'connected', 'ws_id': ws_id, 'ts': time.time()})}\n\n"
            while True:
                try:
                    ev = q.get(timeout=20.0)
                    yield f"data: {json.dumps(ev)}\n\n"
                except queue.Empty:
                    yield f"data: {json.dumps({'type': 'ping', 'ts': time.time()})}\n\n"
        finally:
            with self._lock:
                lst = self._subs.get(ws_id, [])
                if q in lst:
                    lst.remove(q)

    def list_workspaces(self) -> Dict[str, Any]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM workspaces ORDER BY created_at ASC").fetchall()
            out = []
            for r in rows:
                ws_id = r["ws_id"]
                m_cnt = c.execute("SELECT COUNT(*) FROM ws_members WHERE ws_id = ?", (ws_id,)).fetchone()[0]
                msg_cnt = c.execute("SELECT COUNT(*) FROM ws_messages WHERE ws_id = ?", (ws_id,)).fetchone()[0]
                out.append({
                    "ws_id": ws_id,
                    "name": r["name"],
                    "description": r["description"],
                    "invite_code": r["invite_code"],
                    "owner": r["owner"],
                    "shared_goal": r["shared_goal"],
                    "pinned_files": json.loads(r["pinned_files_json"] or "[]"),
                    "member_count": int(m_cnt),
                    "message_count": int(msg_cnt),
                    "created_at": r["created_at"],
                })
        return {"ok": True, "count": len(out), "workspaces": out}

    def create_workspace(
        self,
        name: str,
        description: str = "",
        owner: str = "Operator",
        shared_goal: str = "",
        is_pro: bool = False,
    ) -> Dict[str, Any]:
        name = (name or "").strip()
        if not name:
            return {"ok": False, "error": "Workspace name is required."}
        with self._conn() as c:
            total = c.execute("SELECT COUNT(*) FROM workspaces").fetchone()[0]
            if total >= 2 and not is_pro:
                return {
                    "ok": False,
                    "requires_pro": True,
                    "pro_feature_id": "pro_collab_unlimited",
                    "error": "Free tier includes up to 2 collaborative workspaces. Upgrade to Pro for unlimited team rooms & multi-agent co-pilots.",
                }
            ws_id = "ws_" + secrets.token_hex(4)
            invite = "JINX-" + secrets.token_hex(2).upper()
            now = time.time()
            c.execute(
                """
                INSERT INTO workspaces (ws_id, name, description, invite_code, owner, shared_goal, pinned_files_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, '[]', ?)
                """,
                (ws_id, name[:80], (description or "")[:240], invite, (owner or "Operator")[:40], (shared_goal or "")[:180], now),
            )
            c.execute(
                "INSERT OR REPLACE INTO ws_members (ws_id, member_name, role, last_seen_ts) VALUES (?, ?, 'owner', ?)",
                (ws_id, (owner or "Operator")[:40], now),
            )
            c.execute(
                "INSERT OR REPLACE INTO ws_members (ws_id, member_name, role, last_seen_ts) VALUES (?, 'JINXAI-OmniRF', 'ai-agent', ?)",
                (ws_id, now),
            )
            c.execute(
                "INSERT INTO ws_messages (ws_id, author, kind, content, created_at) VALUES (?, 'JINXAI-OmniRF', 'system', ?, ?)",
                (ws_id, f"Workspace '{name}' created. Invite code: {invite}", now),
            )
        return self.get_workspace(ws_id)

    def join_by_code(self, invite_code: str, member_name: str = "Guest") -> Dict[str, Any]:
        code = (invite_code or "").strip().upper()
        member = (member_name or "Guest").strip()[:40] or "Guest"
        with self._conn() as c:
            row = c.execute("SELECT ws_id, name FROM workspaces WHERE UPPER(invite_code) = ?", (code,)).fetchone()
            if not row:
                return {"ok": False, "error": f"Invite code '{code}' not found."}
            ws_id = row["ws_id"]
            now = time.time()
            c.execute(
                "INSERT OR REPLACE INTO ws_members (ws_id, member_name, role, last_seen_ts) VALUES (?, ?, 'editor', ?)",
                (ws_id, member, now),
            )
            c.execute(
                "INSERT INTO ws_messages (ws_id, author, kind, content, created_at) VALUES (?, ?, 'system', ?, ?)",
                (ws_id, member, f"{member} joined the workspace.", now),
            )
        self._broadcast(ws_id, {"type": "member_join", "ws_id": ws_id, "member": member, "ts": time.time()})
        return self.get_workspace(ws_id)

    def get_workspace(self, ws_id: str) -> Dict[str, Any]:
        with self._conn() as c:
            r = c.execute("SELECT * FROM workspaces WHERE ws_id = ?", (ws_id,)).fetchone()
            if not r:
                return {"ok": False, "error": f"Workspace '{ws_id}' not found."}
            members = [
                dict(m) for m in c.execute(
                    "SELECT member_name, role, last_seen_ts FROM ws_members WHERE ws_id = ? ORDER BY last_seen_ts DESC",
                    (ws_id,),
                ).fetchall()
            ]
            msgs = [
                dict(m) for m in c.execute(
                    "SELECT id, author, kind, content, created_at FROM ws_messages WHERE ws_id = ? ORDER BY id DESC LIMIT 40",
                    (ws_id,),
                ).fetchall()
            ]
            msgs.reverse()
            return {
                "ok": True,
                "workspace": {
                    "ws_id": r["ws_id"],
                    "name": r["name"],
                    "description": r["description"],
                    "invite_code": r["invite_code"],
                    "owner": r["owner"],
                    "shared_goal": r["shared_goal"],
                    "pinned_files": json.loads(r["pinned_files_json"] or "[]"),
                    "created_at": r["created_at"],
                    "members": members,
                    "messages": msgs,
                },
            }

    def post_message(
        self,
        ws_id: str,
        author: str,
        content: str,
        kind: str = "chat",
        pin_file: Optional[str] = None,
        shared_goal: Optional[str] = None,
    ) -> Dict[str, Any]:
        author = (author or "Operator").strip()[:40] or "Operator"
        content = (content or "").strip()
        if not content and not pin_file and not shared_goal:
            return {"ok": False, "error": "Message content, pin_file, or shared_goal is required."}
        now = time.time()
        with self._conn() as c:
            row = c.execute("SELECT pinned_files_json FROM workspaces WHERE ws_id = ?", (ws_id,)).fetchone()
            if not row:
                return {"ok": False, "error": f"Workspace '{ws_id}' not found."}
            c.execute(
                "INSERT OR REPLACE INTO ws_members (ws_id, member_name, role, last_seen_ts) VALUES (?, ?, COALESCE((SELECT role FROM ws_members WHERE ws_id=? AND member_name=?), 'editor'), ?)",
                (ws_id, author, ws_id, author, now),
            )
            if pin_file:
                pins = json.loads(row["pinned_files_json"] or "[]")
                if pin_file not in pins:
                    pins.append(pin_file)
                c.execute("UPDATE workspaces SET pinned_files_json = ? WHERE ws_id = ?", (json.dumps(pins[-20:]), ws_id))
                if not content:
                    content = f"Pinned file: {pin_file}"
                    kind = "file_pin"
            if shared_goal:
                c.execute("UPDATE workspaces SET shared_goal = ? WHERE ws_id = ?", (shared_goal[:180], ws_id))
                if not content:
                    content = f"Updated shared goal: {shared_goal[:180]}"
                    kind = "system"
            cur = c.execute(
                "INSERT INTO ws_messages (ws_id, author, kind, content, created_at) VALUES (?, ?, ?, ?, ?)",
                (ws_id, author, kind, content, now),
            )
            msg_id = cur.lastrowid

        ev = {"type": "message", "ws_id": ws_id, "id": msg_id, "author": author, "kind": kind, "content": content, "created_at": now}
        self._broadcast(ws_id, ev)
        return {"ok": True, "message": ev}


collab_workspaces = CollabWorkspaceManager()
