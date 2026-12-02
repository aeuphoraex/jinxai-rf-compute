"""
spark_currency.py — JINXAI Spark (SPK) Native Workflow Currency & Creator Royalty Ledger.

Powers native in-workflow monetization for ComfyUI Custom Nodes (`ComfyUI_JINXAI_RF_Spark`)
and JINXAI MeshGrid / Atelier Guild:
  - SQLite WAL append-only transaction ledger (`jinxai_data/spark_ledger.db`)
  - HMAC-SHA256 signed execution receipts (verifiable proof-of-payment for server-enforced nodes)
  - Automatic 80% Creator Royalty / 20% MeshGrid Compute Pool split on every workflow run
  - Earn Spark by contributing GPU compute on JINXAI MeshGrid or receiving top-ups
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import sqlite3
import threading
import time
import uuid
from typing import Dict, List, Optional

from jinxai_core.runtime_paths import data_dir

DB_PATH = os.path.join(data_dir(), "spark_ledger.db")
SIGNING_SECRET = os.environ.get("JINXAI_SPARK_SECRET", "jinxai-rf-spark-v1-local-ledger-key").encode("utf-8")


class SparkCurrencyLedger:
    def __init__(self, db_path: str = DB_PATH) -> None:
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()
        self._seed_wallets()

    def _conn(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path, timeout=15.0)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=NORMAL")
        return con

    def _init_db(self) -> None:
        with self._conn() as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS spark_wallets (
                    wallet_id TEXT PRIMARY KEY,
                    handle TEXT NOT NULL,
                    api_token TEXT UNIQUE NOT NULL,
                    balance_spk REAL NOT NULL DEFAULT 100.0,
                    total_earned REAL NOT NULL DEFAULT 0.0,
                    total_spent REAL NOT NULL DEFAULT 0.0,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS spark_tx (
                    tx_id TEXT PRIMARY KEY,
                    from_wallet TEXT NOT NULL,
                    to_creator TEXT NOT NULL,
                    workflow_id TEXT NOT NULL,
                    amount_spk REAL NOT NULL,
                    creator_royalty_spk REAL NOT NULL,
                    mesh_pool_spk REAL NOT NULL,
                    receipt_sig TEXT NOT NULL,
                    note TEXT DEFAULT '',
                    ts REAL NOT NULL
                );
                """
            )

    def _seed_wallets(self) -> None:
        now = time.time()
        defaults = [
            ("wallet_mesh_pool", "@jinxai_meshgrid_pool", "spk_pool_system", 0.0),
            ("wallet_jinxai_creator", "@jinxai_atelier", "spk_creator_atelier", 250.0),
            ("wallet_demo_user", "@demo_comfy_user", "spk_demo_user_free100", 100.0),
        ]
        with self._conn() as con:
            for wid, handle, tok, bal in defaults:
                con.execute(
                    """
                    INSERT OR IGNORE INTO spark_wallets
                    (wallet_id, handle, api_token, balance_spk, total_earned, total_spent, created_at)
                    VALUES (?,?,?,?,0.0,0.0,?)
                    """,
                    (wid, handle, tok, bal, now),
                )

    def _sign_receipt(self, tx_id: str, from_wallet: str, to_creator: str, workflow_id: str, amount_spk: float, ts: float) -> str:
        msg = f"{tx_id}|{from_wallet}|{to_creator}|{workflow_id}|{amount_spk:.4f}|{int(ts)}".encode("utf-8")
        return hmac.new(SIGNING_SECRET, msg, hashlib.sha256).hexdigest()

    def create_wallet(self, handle: str, starter_spk: float = 50.0) -> Dict:
        handle_clean = (handle.strip() or "@creator")[:48]
        if not handle_clean.startswith("@"):
            handle_clean = "@" + handle_clean
        wid = "wallet_" + uuid.uuid4().hex[:10]
        tok = "spk_" + uuid.uuid4().hex[:20]
        now = time.time()
        with self._lock, self._conn() as con:
            con.execute(
                "INSERT INTO spark_wallets (wallet_id, handle, api_token, balance_spk, total_earned, total_spent, created_at) VALUES (?,?,?,?,0,0,?)",
                (wid, handle_clean, tok, float(starter_spk), now),
            )
            row = con.execute("SELECT * FROM spark_wallets WHERE wallet_id=?", (wid,)).fetchone()
            return dict(row)

    def get_wallet_by_token(self, api_token: str) -> Optional[Dict]:
        with self._conn() as con:
            row = con.execute("SELECT * FROM spark_wallets WHERE api_token=?", (api_token.strip(),)).fetchone()
            return dict(row) if row else None

    def list_wallets(self) -> List[Dict]:
        with self._conn() as con:
            rows = con.execute(
                "SELECT wallet_id, handle, balance_spk, total_earned, total_spent, created_at FROM spark_wallets ORDER BY balance_spk DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def spend_for_workflow(
        self,
        api_token: str,
        workflow_id: str,
        amount_spk: float = 2.0,
        creator_wallet: str = "wallet_jinxai_creator",
        royalty_ratio: float = 0.80,
        note: str = "",
    ) -> Dict:
        amount_spk = round(max(0.0, float(amount_spk)), 4)
        royalty_ratio = max(0.0, min(1.0, float(royalty_ratio)))
        with self._lock, self._conn() as con:
            payer = con.execute("SELECT * FROM spark_wallets WHERE api_token=?", (api_token.strip(),)).fetchone()
            if not payer:
                return {"ok": False, "error": "Invalid Spark API token. Create a wallet at /api/spark/wallets."}
            if float(payer["balance_spk"]) < amount_spk:
                return {
                    "ok": False,
                    "error": f"Insufficient Spark balance ({payer['balance_spk']:.2f} SPK < {amount_spk:.2f} SPK required). Earn Spark on MeshGrid or top up.",
                    "balance_spk": float(payer["balance_spk"]),
                }
            # Ensure creator wallet exists
            c_row = con.execute("SELECT wallet_id FROM spark_wallets WHERE wallet_id=?", (creator_wallet,)).fetchone()
            target_creator = creator_wallet if c_row else "wallet_jinxai_creator"

            creator_share = round(amount_spk * royalty_ratio, 4)
            pool_share = round(amount_spk - creator_share, 4)
            tx_id = "spk_tx_" + uuid.uuid4().hex[:12]
            now = time.time()
            sig = self._sign_receipt(tx_id, payer["wallet_id"], target_creator, workflow_id, amount_spk, now)

            con.execute(
                "UPDATE spark_wallets SET balance_spk = balance_spk - ?, total_spent = total_spent + ? WHERE wallet_id=?",
                (amount_spk, amount_spk, payer["wallet_id"]),
            )
            con.execute(
                "UPDATE spark_wallets SET balance_spk = balance_spk + ?, total_earned = total_earned + ? WHERE wallet_id=?",
                (creator_share, creator_share, target_creator),
            )
            con.execute(
                "UPDATE spark_wallets SET balance_spk = balance_spk + ?, total_earned = total_earned + ? WHERE wallet_id='wallet_mesh_pool'",
                (pool_share, pool_share),
            )
            con.execute(
                """
                INSERT INTO spark_tx
                (tx_id, from_wallet, to_creator, workflow_id, amount_spk, creator_royalty_spk, mesh_pool_spk, receipt_sig, note, ts)
                VALUES (?,?,?,?,?,?,?,?,?,?)
                """,
                (tx_id, payer["wallet_id"], target_creator, workflow_id[:120], amount_spk, creator_share, pool_share, sig, note[:200], now),
            )
            new_bal = float(con.execute("SELECT balance_spk FROM spark_wallets WHERE wallet_id=?", (payer["wallet_id"],)).fetchone()["balance_spk"])
            return {
                "ok": True,
                "tx_id": tx_id,
                "workflow_id": workflow_id,
                "amount_spk": amount_spk,
                "creator_royalty_spk": creator_share,
                "mesh_pool_spk": pool_share,
                "remaining_balance_spk": round(new_bal, 4),
                "receipt_sig": sig,
            }

    def list_transactions(self, limit: int = 30) -> List[Dict]:
        with self._conn() as con:
            rows = con.execute("SELECT * FROM spark_tx ORDER BY ts DESC LIMIT ?", (max(1, min(100, int(limit))),)).fetchall()
            return [dict(r) for r in rows]


spark_ledger = SparkCurrencyLedger()
