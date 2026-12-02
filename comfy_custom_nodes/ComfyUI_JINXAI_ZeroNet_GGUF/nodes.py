"""
nodes.py — Strictly Air-Gapped, ZERO-NETWORKING ComfyUI Nodes for GGUF-Powered White-Label Currency.

Imports ONLY pure local stdlib modules: hashlib, hmac, json, os, sqlite3, struct, subprocess, time, uuid.
ZERO networking modules anywhere in this package.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import sqlite3
import struct
import subprocess
import time
import uuid

LEDGER_DIR = os.path.join(os.path.expanduser("~"), ".jinxai_zeronet_ledger")


def _inspect_gguf_v3(path: str) -> dict:
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"Local GGUF not found: {path}")
    size_b = os.path.getsize(path)
    if size_b < 24:
        raise ValueError("File is smaller than 24-byte GGUF v3 header")
    with open(path, "rb") as f:
        hdr = f.read(24)
        sample = hdr + f.read(4096)
    magic, version, tensors, kv = struct.unpack("<4sIQQ", hdr)
    if magic != b"GGUF":
        raise ValueError(f"Invalid GGUF header magic: {magic!r}")
    return {
        "filename": os.path.basename(path),
        "version": int(version),
        "tensors": int(tensors),
        "kv": int(kv),
        "size_mb": round(size_b / (1024 * 1024), 2),
        "fp": hashlib.sha256(sample).hexdigest()[:24],
    }


def _sign_voucher(payload: dict, key: str) -> str:
    body = {k: v for k, v in payload.items() if k != "sig"}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hmac.new(key.encode("utf-8"), raw, hashlib.sha256).hexdigest()


def _open_ledger(brand_slug: str) -> sqlite3.Connection:
    os.makedirs(LEDGER_DIR, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in brand_slug.lower())[:40] or "default"
    con = sqlite3.connect(os.path.join(LEDGER_DIR, f"{safe}.sqlite3"), timeout=15.0)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS vouchers (voucher_id TEXT PRIMARY KEY, buyer TEXT, credits REAL, ts REAL);
        CREATE TABLE IF NOT EXISTS wallets (handle TEXT PRIMARY KEY, ticker TEXT, balance REAL, earned REAL, spent REAL);
        CREATE TABLE IF NOT EXISTS chain (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            tx_id TEXT UNIQUE, prev_hash TEXT, tx_hash TEXT,
            payer TEXT, creator TEXT, gguf_fp TEXT, credits REAL, royalty REAL, ts REAL
        );
        """
    )
    return con


class JINXAI_ZeroNet_VoucherMinter:
    """Air-gapped white-label voucher minter (ZERO networking)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "brand_name": ("STRING", {"default": "JINXAI Studio"}),
                "ticker": ("STRING", {"default": "SPK"}),
                "buyer_handle": ("STRING", {"default": "@offline_buyer"}),
                "credits": ("FLOAT", {"default": 50.0, "min": 1.0, "max": 100000.0, "step": 1.0}),
                "signing_key": ("STRING", {"default": "jinxai-zeronet-master-key"}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("signed_voucher_json",)
    FUNCTION = "mint"
    CATEGORY = "JINXAI ZeroNet (Air-Gapped)"

    def mint(self, brand_name, ticker, buyer_handle, credits, signing_key):
        v = {
            "voucher_id": "znv_" + uuid.uuid4().hex[:12],
            "brand_name": brand_name.strip()[:80],
            "ticker": ticker.strip().upper()[:8] or "SPK",
            "buyer_handle": buyer_handle.strip()[:48],
            "credits": round(float(credits), 4),
            "issued_at": int(time.time()),
        }
        v["sig"] = _sign_voucher(v, signing_key)
        return (json.dumps(v, indent=2),)


class JINXAI_ZeroNet_GGUF_Currency:
    """100% Air-Gapped GGUF-Powered White-Label Currency & Local Inference Node (ZERO networking)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": "luminous emerald glass observatory above storm clouds"}),
                "gguf_path": ("STRING", {"default": r"E:\PROJECTS\jinxai-rf-compute\jinxai_data\proprietary_models\JINXAI-RF-AI-Compute-System-OmniRF-0.5B-FP32.gguf"}),
                "style_mode": (["artistic", "photorealistic", "cinematic"],),
                "brand_slug": ("STRING", {"default": "jinxai-spark"}),
                "ticker": ("STRING", {"default": "SPK"}),
                "payer_handle": ("STRING", {"default": "@offline_buyer"}),
                "creator_handle": ("STRING", {"default": "@jinxai_atelier"}),
                "cost_credits": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 500.0, "step": 0.5}),
                "signing_key": ("STRING", {"default": "jinxai-zeronet-master-key"}),
                "voucher_json": ("STRING", {"multiline": True, "default": ""}),
                "optional_llama_bin": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "FLOAT")
    RETURN_NAMES = ("positive_prompt", "negative_prompt", "chain_tx_hash", "remaining_credits")
    FUNCTION = "execute_airgapped"
    CATEGORY = "JINXAI ZeroNet (Air-Gapped)"

    def execute_airgapped(
        self,
        prompt,
        gguf_path,
        style_mode,
        brand_slug,
        ticker,
        payer_handle,
        creator_handle,
        cost_credits,
        signing_key,
        voucher_json,
        optional_llama_bin,
    ):
        info = _inspect_gguf_v3(gguf_path.strip())
        con = _open_ledger(brand_slug.strip())
        try:
            vtxt = (voucher_json or "").strip()
            if vtxt:
                v = json.loads(vtxt)
                if not hmac.compare_digest(str(v.get("sig", "")), _sign_voucher(v, signing_key)):
                    raise RuntimeError("Invalid offline voucher signature.")
                vid = str(v["voucher_id"])
                if not con.execute("SELECT 1 FROM vouchers WHERE voucher_id=?", (vid,)).fetchone():
                    con.execute("INSERT INTO vouchers VALUES (?,?,?,?)", (vid, str(v["buyer_handle"]), float(v["credits"]), time.time()))
                    con.execute(
                        "INSERT INTO wallets VALUES (?,?,?,0,0) ON CONFLICT(handle) DO UPDATE SET balance = balance + excluded.balance",
                        (str(v["buyer_handle"]), str(v["ticker"]), float(v["credits"])),
                    )
                    con.commit()

            row = con.execute("SELECT balance FROM wallets WHERE handle=?", (payer_handle.strip(),)).fetchone()
            bal = float(row["balance"]) if row else 0.0
            cost = round(max(0.0, float(cost_credits)), 4)
            if bal < cost:
                raise RuntimeError(f"Insufficient {ticker} balance ({bal:.2f} < {cost:.2f}). Paste a signed offline voucher.")

            prev = con.execute("SELECT tx_hash FROM chain ORDER BY seq DESC LIMIT 1").fetchone()
            prev_h = str(prev["tx_hash"]) if prev else ("0" * 64)
            tx_id = "znx_" + uuid.uuid4().hex[:12]
            now = time.time()
            royalty = round(cost * 0.80, 4)
            tx_hash = hashlib.sha256(f"{prev_h}|{tx_id}|{payer_handle}|{creator_handle}|{info['fp']}|{cost:.4f}|{int(now)}".encode()).hexdigest()

            con.execute("UPDATE wallets SET balance = balance - ?, spent = spent + ? WHERE handle=?", (cost, cost, payer_handle.strip()))
            con.execute(
                "INSERT INTO wallets VALUES (?,?,?,?,0) ON CONFLICT(handle) DO UPDATE SET balance = balance + excluded.balance, earned = earned + excluded.earned",
                (creator_handle.strip(), ticker.strip().upper(), royalty, royalty),
            )
            con.execute("INSERT INTO chain (tx_id, prev_hash, tx_hash, payer, creator, gguf_fp, credits, royalty, ts) VALUES (?,?,?,?,?,?,?,?,?)",
                        (tx_id, prev_h, tx_hash, payer_handle.strip(), creator_handle.strip(), info["fp"], cost, royalty, now))
            con.commit()
            rem = float(con.execute("SELECT balance FROM wallets WHERE handle=?", (payer_handle.strip(),)).fetchone()["balance"])
        finally:
            con.close()

        suffix = {
            "artistic": "masterpiece, best quality, museum-grade digital fine art, volumetric lighting, intricate brushwork",
            "photorealistic": "raw candid photograph, shot on 85mm f/1.8 lens, natural skin texture, sharp focus, subtle film grain",
            "cinematic": "cinematic film still, anamorphic lens, dramatic chiaroscuro lighting, atmospheric depth",
        }.get(style_mode, "masterpiece, best quality, sharp focus")
        neg = "blurry, lowres, bad anatomy, bad hands, deformed, watermark, text, jpeg artifacts, worst quality"
        pos = f"{prompt.strip()}, {suffix}"

        if optional_llama_bin and os.path.isfile(optional_llama_bin.strip()):
            try:
                p = subprocess.run(
                    [optional_llama_bin.strip(), "-m", gguf_path.strip(), "-p", f"Enhance into 1 vivid {style_mode} sentence: {prompt}\nOutput:", "-n", "48", "--no-display-prompt"],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=20,
                )
                if p.returncode == 0 and len((p.stdout or "").strip()) > 10:
                    pos = f"{p.stdout.strip()}, {suffix}"
            except Exception:
                pass
        return (pos, neg, tx_hash, round(rem, 4))


class JINXAI_ZeroNet_GGUF_Seed:
    """Air-gapped KSampler seed derived strictly from local GGUF fingerprint + OS CSPRNG (ZERO networking)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "gguf_path": ("STRING", {"default": r"E:\PROJECTS\jinxai-rf-compute\jinxai_data\proprietary_models\JINXAI-RF-AI-Compute-System-OmniRF-0.5B-FP32.gguf"}),
                "deterministic": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("INT", "STRING")
    RETURN_NAMES = ("seed", "gguf_fingerprint")
    FUNCTION = "derive_seed"
    CATEGORY = "JINXAI ZeroNet (Air-Gapped)"

    def derive_seed(self, gguf_path, deterministic):
        info = _inspect_gguf_v3(gguf_path.strip())
        base = int(info["fp"][:8], 16)
        if deterministic:
            return (base & 0x7FFFFFFF, info["fp"])
        rnd = int.from_bytes(os.urandom(4), "little")
        return (((base ^ rnd) & 0x7FFFFFFF) or 42, info["fp"])
