"""
memory_os.py — Unified Letta 3-Tier Memory OS + Graphiti Bitemporal Facts + ChunkHound cAST RAG.

Clones the highest-leverage memory & RAG invariants from agentlist.top into pure SQLite FTS5:
  1. Core Memory Blocks (Letta / Hermes MEMORY.md): pinned high-signal blocks always available.
  2. Recall & Archival Memory (SQLite FTS5 BM25): instant full-text semantic recall tagged with RF sweep.
  3. Bitemporal Knowledge Graph (Graphiti / Zep): (subject, predicate, object, valid_from, valid_to, recorded_at)
     so updated facts cleanly supersede stale facts instead of polluting context.
  4. cAST Local Code & Markdown RAG (ChunkHound): AST/heading-aware workspace chunker + FTS5 index.
  5. Head/Tail-Preserving Context Compressor (Hermes): compacts middle turns cleanly for 2K-4K n_ctx.
"""

from __future__ import annotations

import ast
import os
import re
import sqlite3
import threading
import time
from typing import Dict, List, Optional

from jinxai_core.guardrails import scrub_secrets
from jinxai_core.runtime_paths import app_root
from jinxai_core.session_log import DB_PATH

REPO_ROOT = app_root()


class MemoryOS:
    def __init__(self, db_path: str = DB_PATH) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._core_cache: Optional[Dict[str, str]] = None
        self._facts_cache: Optional[List[Dict]] = None
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.db_path, timeout=15.0)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL;")
        c.execute("PRAGMA synchronous=NORMAL;")
        c.execute("PRAGMA mmap_size=268435456;")
        c.execute("PRAGMA temp_store=MEMORY;")
        return c

    def _init_db(self) -> None:
        with self._lock, self._conn() as c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS core_memory (
                    block_key TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS archival_memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tag TEXT NOT NULL,
                    content TEXT NOT NULL,
                    rf_sweep INTEGER DEFAULT 0,
                    rf_dbm REAL DEFAULT 0.0,
                    created_at REAL NOT NULL
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS archival_fts USING fts5(
                    tag, content, content='archival_memory', content_rowid='id'
                );
                CREATE TRIGGER IF NOT EXISTS archival_ai AFTER INSERT ON archival_memory BEGIN
                    INSERT INTO archival_fts(rowid, tag, content) VALUES (new.id, new.tag, new.content);
                END;

                CREATE TABLE IF NOT EXISTS bitemporal_facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    subject TEXT NOT NULL,
                    predicate TEXT NOT NULL,
                    object TEXT NOT NULL,
                    confidence REAL NOT NULL DEFAULT 0.9,
                    valid_from REAL NOT NULL,
                    valid_to REAL,
                    recorded_at REAL NOT NULL,
                    rf_sweep INTEGER DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_facts_sp ON bitemporal_facts(subject, predicate, valid_to);

                CREATE TABLE IF NOT EXISTS rag_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_path TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    start_line INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    indexed_at REAL NOT NULL
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS rag_fts USING fts5(
                    file_path, symbol, content, content='rag_chunks', content_rowid='id'
                );
                CREATE TRIGGER IF NOT EXISTS rag_ai AFTER INSERT ON rag_chunks BEGIN
                    INSERT INTO rag_fts(rowid, file_path, symbol, content) VALUES (new.id, new.file_path, new.symbol, new.content);
                END;
                """
            )
            now = time.time()
            defaults = {
                "persona": "JINXAI RF-AI COMPUTE SYSTEM v2.0 Monolithic Agent OS — local-first multimodal + RF0 + GCloud/cGPU hybrid.",
                "hardware": "Intel i5-4460 (4C), GTX 1050 Ti 4GB Vulkan0 (9.87s warm SD), TP-Link RT5370 Wi-Fi 2 (Ethernet strictly untouched).",
                "project": "Monolithic do-all WebUI unifying all 13 agentlist.top categories + predictive Brier-scored AGI evolution.",
            }
            for k, v in defaults.items():
                c.execute(
                    "INSERT OR IGNORE INTO core_memory(block_key, content, updated_at) VALUES (?, ?, ?)",
                    (k, v, now),
                )

    # --- Tier 1: Core Memory (Write-Through In-Memory Cache for 0ms reads!) ---
    def get_core_blocks(self) -> Dict[str, str]:
        if self._core_cache is not None:
            return dict(self._core_cache)
        with self._lock, self._conn() as c:
            rows = c.execute("SELECT block_key, content FROM core_memory ORDER BY block_key ASC").fetchall()
            self._core_cache = {r["block_key"]: r["content"] for r in rows}
            return dict(self._core_cache)

    def set_core_block(self, key: str, content: str) -> Dict:
        k = re.sub(r"[^a-zA-Z0-9_\-]", "_", str(key).strip().lower())[:32] or "note"
        clean = scrub_secrets(str(content).strip())[:1200]
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT INTO core_memory(block_key, content, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(block_key) DO UPDATE SET content=excluded.content, updated_at=excluded.updated_at",
                (k, clean, time.time()),
            )
            self._core_cache = None
        return {"block_key": k, "content": clean}

    # --- Tier 2/3: Archival FTS5 Memory ---
    def add_archival(self, content: str, tag: str = "note", rf_state: Optional[Dict] = None) -> int:
        clean = scrub_secrets(str(content).strip())[:4000]
        rf_sweep = int((rf_state or {}).get("sweep_seq") or 0)
        rf_dbm = float((rf_state or {}).get("primary_rssi_dbm") or 0.0)
        with self._lock, self._conn() as c:
            cur = c.execute(
                "INSERT INTO archival_memory(tag, content, rf_sweep, rf_dbm, created_at) VALUES (?, ?, ?, ?, ?)",
                (str(tag)[:40], clean, rf_sweep, rf_dbm, time.time()),
            )
            return int(cur.lastrowid)

    def search_archival(self, query: str, limit: int = 8) -> List[Dict]:
        q = re.sub(r"[^a-zA-Z0-9_ ]+", " ", str(query or "")).strip()
        with self._lock, self._conn() as c:
            if not q:
                rows = c.execute(
                    "SELECT id, tag, content, rf_sweep, rf_dbm, created_at FROM archival_memory ORDER BY id DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
                return [dict(r) for r in rows]
            terms = " OR ".join(w for w in q.split() if len(w) > 1)[:180]
            if not terms:
                return []
            try:
                rows = c.execute(
                    """
                    SELECT a.id, a.tag, a.content, a.rf_sweep, a.rf_dbm, a.created_at
                    FROM archival_fts f
                    JOIN archival_memory a ON a.id = f.rowid
                    WHERE archival_fts MATCH ?
                    ORDER BY bm25(archival_fts) ASC
                    LIMIT ?
                    """,
                    (terms, int(limit)),
                ).fetchall()
                return [dict(r) for r in rows]
            except Exception:
                return []

    # --- Graphiti-Style Bitemporal Knowledge Graph ---
    def assert_fact(
        self,
        subject: str,
        predicate: str,
        obj: str,
        confidence: float = 0.9,
        rf_sweep: int = 0,
    ) -> Dict:
        s = scrub_secrets(subject.strip())[:120]
        p = scrub_secrets(predicate.strip())[:80]
        o = scrub_secrets(obj.strip())[:240]
        now = time.time()
        with self._lock, self._conn() as c:
            # Supersede any currently valid fact with the same (subject, predicate)
            c.execute(
                "UPDATE bitemporal_facts SET valid_to = ? WHERE subject = ? AND predicate = ? AND valid_to IS NULL",
                (now, s, p),
            )
            cur = c.execute(
                """
                INSERT INTO bitemporal_facts(subject, predicate, object, confidence, valid_from, valid_to, recorded_at, rf_sweep)
                VALUES (?, ?, ?, ?, ?, NULL, ?, ?)
                """,
                (s, p, o, float(confidence), now, now, int(rf_sweep or 0)),
            )
            self._facts_cache = None
            return {"id": int(cur.lastrowid), "subject": s, "predicate": p, "object": o, "valid_from": now}

    def list_facts(self, active_only: bool = True, limit: int = 25) -> List[Dict]:
        if active_only and self._facts_cache is not None and limit <= 25:
            return list(self._facts_cache[:limit])
        with self._lock, self._conn() as c:
            sql = "SELECT * FROM bitemporal_facts"
            if active_only:
                sql += " WHERE valid_to IS NULL"
            sql += " ORDER BY recorded_at DESC LIMIT ?"
            rows = [dict(r) for r in c.execute(sql, (int(limit),)).fetchall()]
            if active_only and limit >= 25:
                self._facts_cache = list(rows)
            return rows

    # --- ChunkHound-Style cAST Local Code & Markdown RAG ---
    def _chunk_file_cast(self, fpath: str, rel_path: str) -> List[tuple[str, str, int, str]]:
        try:
            with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                src = f.read()
        except Exception:
            return []
        lines = src.splitlines()
        chunks: List[tuple[str, str, int, str]] = []

        if fpath.endswith(".py"):
            try:
                tree = ast.parse(src)
                for node in tree.body:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        sl = max(1, getattr(node, "lineno", 1))
                        el = min(len(lines), getattr(node, "end_lineno", sl + 30))
                        snippet = "\n".join(lines[sl - 1 : min(el, sl + 55)])[:1800]
                        chunks.append((rel_path, f"{type(node).__name__}:{node.name}", sl, snippet))
            except Exception:
                pass
        elif fpath.endswith(".md"):
            cur_head = "top"
            cur_line = 1
            buf: List[str] = []
            for idx, ln in enumerate(lines, 1):
                if ln.startswith("#"):
                    if buf:
                        chunks.append((rel_path, cur_head, cur_line, "\n".join(buf)[:1800]))
                    cur_head = ln.lstrip("#").strip()[:60] or "section"
                    cur_line = idx
                    buf = [ln]
                else:
                    buf.append(ln)
            if buf:
                chunks.append((rel_path, cur_head, cur_line, "\n".join(buf)[:1800]))

        if not chunks:
            # Fixed-stride fallback for .js/.html/.cpp/.h
            step = 45
            for i in range(0, min(len(lines), 450), step):
                snippet = "\n".join(lines[i : i + step])[:1600]
                if snippet.strip():
                    chunks.append((rel_path, f"lines_{i+1}_{i+step}", i + 1, snippet))
        return chunks

    def index_workspace(self, root_dir: str = REPO_ROOT) -> Dict:
        root_dir = os.path.abspath(root_dir or REPO_ROOT)
        if not os.path.isdir(root_dir):
            return {"ok": False, "error": f"Directory not found: {root_dir}", "files_scanned": 0, "chunks_indexed": 0}
        exts = (".py", ".md", ".js", ".ts", ".html", ".css", ".json", ".txt", ".bat", ".ps1", ".yml", ".yaml", ".toml", ".csv", ".cpp", ".h", ".rs")
        skip_dirs = {".git", "__pycache__", "_stitch_import", "jinxai_data", "node_modules", "build", "dist", ".venv", "venv"}
        collected: List[tuple[str, str, int, str]] = []
        files_scanned = 0
        for dirpath, dirnames, filenames in os.walk(root_dir):
            dirnames[:] = [d for d in dirnames if d not in skip_dirs]
            for fn in filenames:
                if not fn.lower().endswith(exts):
                    continue
                full = os.path.join(dirpath, fn)
                rel = os.path.relpath(full, root_dir).replace("\\", "/")
                try:
                    if os.path.getsize(full) > 600_000:
                        continue
                except OSError:
                    continue
                files_scanned += 1
                collected.extend(self._chunk_file_cast(full, rel))

        now = time.time()
        with self._lock, self._conn() as c:
            c.execute("DELETE FROM rag_chunks;")
            try:
                c.execute("INSERT INTO rag_fts(rag_fts) VALUES ('delete-all');")
            except Exception:
                pass
            for rel, sym, sl, body in collected:
                c.execute(
                    "INSERT INTO rag_chunks(file_path, symbol, start_line, content, indexed_at) VALUES (?, ?, ?, ?, ?)",
                    (rel, sym, sl, scrub_secrets(body), now),
                )
            try:
                c.execute("INSERT INTO rag_fts(rag_fts) VALUES ('rebuild');")
            except Exception:
                pass
        return {"ok": True, "files_scanned": files_scanned, "chunks_indexed": len(collected), "root": root_dir}

    def rag_list_files(self, subpath: str = "", root_dir: str = REPO_ROOT, limit: int = 120) -> Dict:
        base = os.path.abspath(root_dir or REPO_ROOT)
        target = os.path.abspath(subpath) if (subpath and os.path.isabs(subpath)) else os.path.abspath(os.path.join(base, subpath or ""))
        if not os.path.isdir(target):
            return {"ok": False, "error": f"Directory not found: {target}", "entries": []}
        entries = []
        try:
            for name in sorted(os.listdir(target))[:limit]:
                full = os.path.join(target, name)
                is_dir = os.path.isdir(full)
                size = 0 if is_dir else (os.path.getsize(full) if os.path.exists(full) else 0)
                entries.append({"name": name, "path": full, "is_dir": is_dir, "size": size})
        except Exception as exc:
            return {"ok": False, "error": str(exc), "entries": []}
        return {"ok": True, "dir": target, "count": len(entries), "entries": entries}

    def rag_read_file(self, file_ref: str, root_dir: str = REPO_ROOT, max_chars: int = 8000) -> Dict:
        raw_ref = str(file_ref or "").strip().strip('"').strip("'")
        if not raw_ref:
            return {"ok": False, "error": "File path is required."}
        candidates = [raw_ref]
        if not os.path.isabs(raw_ref):
            candidates.append(os.path.join(os.path.abspath(root_dir or REPO_ROOT), raw_ref))
        resolved = None
        for cand in candidates:
            if os.path.isfile(cand):
                resolved = os.path.abspath(cand)
                break
        if not resolved:
            return {"ok": False, "error": f"File not found: {raw_ref}"}
        try:
            with open(resolved, "r", encoding="utf-8", errors="replace") as fh:
                content = fh.read(max_chars + 1)
            truncated = len(content) > max_chars
            return {
                "ok": True,
                "file_path": resolved,
                "size_bytes": os.path.getsize(resolved),
                "truncated": truncated,
                "content": scrub_secrets(content[:max_chars]),
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def rag_search(self, query: str, limit: int = 6) -> List[Dict]:
        raw_q = str(query or "").strip()
        if not raw_q:
            return []

        # 1. Direct file access if the query itself is a valid file path
        direct = self.rag_read_file(raw_q, max_chars=2400)
        if direct.get("ok"):
            return [{
                "file_path": direct["file_path"],
                "symbol": "direct_file",
                "start_line": 1,
                "content": direct["content"],
            }]

        # 2. Auto-index workspace if index is empty or stale (> 120s old)
        with self._lock, self._conn() as c:
            row_meta = c.execute("SELECT COUNT(*), COALESCE(MAX(indexed_at), 0) FROM rag_chunks").fetchone()
            cnt, last_idx = int(row_meta[0]), float(row_meta[1])
        if cnt == 0 or (time.time() - last_idx) > 120.0:
            self.index_workspace(REPO_ROOT)

        q = re.sub(r"[^a-zA-Z0-9_ ]+", " ", raw_q).strip()
        words = [w for w in q.split() if len(w) > 1]
        terms = " OR ".join(f'"{w}"' for w in words[:12])

        with self._lock, self._conn() as c:
            rows = []
            if terms:
                try:
                    rows = c.execute(
                        """
                        SELECT r.file_path, r.symbol, r.start_line, r.content
                        FROM rag_fts f
                        JOIN rag_chunks r ON r.id = f.rowid
                        WHERE rag_fts MATCH ?
                        ORDER BY bm25(rag_fts) ASC
                        LIMIT ?
                        """,
                        (terms, int(limit)),
                    ).fetchall()
                except Exception:
                    rows = []
            # 3. Guaranteed LIKE fallback on filename, symbol, or content
            if not rows:
                like_pat = f"%{raw_q}%"
                rows = c.execute(
                    """
                    SELECT file_path, symbol, start_line, content
                    FROM rag_chunks
                    WHERE file_path LIKE ? OR symbol LIKE ? OR content LIKE ?
                    LIMIT ?
                    """,
                    (like_pat, like_pat, like_pat, int(limit)),
                ).fetchall()
            if not rows and words:
                like_w = f"%{words[0]}%"
                rows = c.execute(
                    """
                    SELECT file_path, symbol, start_line, content
                    FROM rag_chunks
                    WHERE file_path LIKE ? OR symbol LIKE ? OR content LIKE ?
                    LIMIT ?
                    """,
                    (like_w, like_w, like_w, int(limit)),
                ).fetchall()
            return [dict(r) for r in rows]

    # --- Hermes Head/Tail-Preserving Context Compressor ---
    def compress_messages(self, messages: List[Dict], max_chars: int = 3600) -> tuple[List[Dict], bool]:
        total = sum(len(str(m.get("content", ""))) for m in messages)
        if total <= max_chars or len(messages) <= 4:
            return messages, False
        head = messages[:1]
        tail = messages[-3:]
        mid = messages[1:-3]
        summary_lines = []
        for m in mid[:8]:
            snippet = str(m.get("content", "")).replace("\n", " ")[:110]
            summary_lines.append(f"- {m.get('role')}: {snippet}")
        compacted = {
            "role": "system",
            "content": "[Compressed Earlier Turns]\n" + "\n".join(summary_lines),
        }
        return head + [compacted] + tail, True

    def build_static_core_block(self) -> str:
        """
        Static, cache-pinned Core Memory + Active Facts block (0ms in-memory read).
        Safe to place in the system prompt WITHOUT breaking LCP KV-cache prefix reuse!
        """
        core = self.get_core_blocks()
        facts = self.list_facts(active_only=True, limit=5)
        lines = ["[JINXAI Memory OS — Core]"]
        for k, v in list(core.items())[:4]:
            lines.append(f"- {k}: {v[:180]}")
        if facts:
            lines.append("[Active Bitemporal Facts]")
            for f in facts:
                lines.append(f"- {f['subject']} {f['predicate']} {f['object']}")
        return "\n".join(lines)

    def build_turn_recall_block(self, query: str) -> str:
        """Dynamic per-turn FTS5 recall placed inside the final user turn (preserves LCP KV cache)."""
        recalled = self.search_archival(query, limit=3) if query else []
        if not recalled:
            return ""
        return "[Recalled Memory]\n" + "\n".join(f"- ({r['tag']}) {r['content'][:160]}" for r in recalled)

    def build_memory_context_block(self, query: str = "") -> str:
        static_blk = self.build_static_core_block()
        recall_blk = self.build_turn_recall_block(query)
        return (static_blk + "\n" + recall_blk).strip() if recall_blk else static_blk


memory_os = MemoryOS()
