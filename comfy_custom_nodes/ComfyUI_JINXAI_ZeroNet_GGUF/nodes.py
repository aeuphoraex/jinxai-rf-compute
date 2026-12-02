"""
nodes.py — Cryptographically Hardened, Strictly Air-Gapped (ZERO-NETWORKING) ComfyUI Nodes.

Uses:
  - Multi-offset GGUF v3 Tensor Scan + Merkle `tensor_scan_id`
  - Temporarily Writable Atomic Vault (`TempWritableVault`, READ-ONLY `0o444` at rest)
  - Full Cryptographic Balance Replay + PBKDF2-HMAC-SHA256 (200k rounds) + Hash-Chain Verification
  - ZERO networking imports anywhere.
"""

from __future__ import annotations

import json
import os
import subprocess

from .crypto_vault import (
    TempWritableVault,
    mint_secure_voucher,
    scan_gguf_tensor_id,
)


class JINXAI_ZeroNet_VoucherMinter:
    """Air-gapped PBKDF2-HMAC-SHA256 white-label voucher minter (optionally bound to a GGUF tensor_scan_id)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "brand_slug": ("STRING", {"default": "jinxai-spark"}),
                "brand_name": ("STRING", {"default": "JINXAI Studio"}),
                "ticker": ("STRING", {"default": "SPK"}),
                "buyer_handle": ("STRING", {"default": "@offline_buyer"}),
                "credits": ("FLOAT", {"default": 50.0, "min": 1.0, "max": 100000.0, "step": 1.0}),
                "master_secret": ("STRING", {"default": "jinxai-zeronet-master-key"}),
                "bind_gguf_path": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("signed_voucher_json", "bound_tensor_scan_id")
    FUNCTION = "mint"
    CATEGORY = "JINXAI ZeroNet (Air-Gapped)"

    def mint(self, brand_slug, brand_name, ticker, buyer_handle, credits, master_secret, bind_gguf_path):
        bound_id = ""
        if bind_gguf_path and os.path.isfile(bind_gguf_path.strip()):
            bound_id = scan_gguf_tensor_id(bind_gguf_path.strip())["tensor_scan_id"]
        v = mint_secure_voucher(
            brand_slug=brand_slug,
            brand_name=brand_name,
            ticker=ticker,
            buyer_handle=buyer_handle,
            credits=credits,
            master_secret=master_secret,
            bound_tensor_scan_id=bound_id,
        )
        return (json.dumps(v, indent=2), bound_id)


class JINXAI_ZeroNet_GGUF_Currency:
    """
    Cryptographically Hardened Air-Gapped GGUF Currency Node:
      1. Multi-offset GGUF v3 Tensor Scan + Merkle ID verification
      2. Full cryptographic balance replay + vault HMAC check BEFORE execution
      3. Temporarily-writable atomic vault update (READ-ONLY at rest)
      4. Direct local GGUF prompt/conditioning execution (ZERO networking)
    """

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
                "master_secret": ("STRING", {"default": "jinxai-zeronet-master-key"}),
                "voucher_json": ("STRING", {"multiline": True, "default": ""}),
                "optional_llama_bin": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "FLOAT")
    RETURN_NAMES = ("positive_prompt", "negative_prompt", "tensor_scan_id", "tx_hash", "remaining_credits")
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
        master_secret,
        voucher_json,
        optional_llama_bin,
    ):
        info = scan_gguf_tensor_id(gguf_path.strip())
        vault = TempWritableVault(brand_slug=brand_slug.strip(), master_secret=master_secret)
        v_obj = json.loads(voucher_json.strip()) if (voucher_json or "").strip() else None

        tx = vault.redeem_and_spend(
            gguf_info=info,
            payer_handle=payer_handle.strip(),
            creator_handle=creator_handle.strip(),
            ticker=ticker.strip().upper(),
            cost_credits=float(cost_credits),
            voucher=v_obj,
        )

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
        return (pos, neg, info["tensor_scan_id"], tx["tx_hash"], float(tx["remaining_balance"]))


class JINXAI_ZeroNet_GGUF_Seed:
    """Air-gapped KSampler seed derived strictly from multi-offset GGUF Merkle tensor_scan_id + OS CSPRNG."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "gguf_path": ("STRING", {"default": r"E:\PROJECTS\jinxai-rf-compute\jinxai_data\proprietary_models\JINXAI-RF-AI-Compute-System-OmniRF-0.5B-FP32.gguf"}),
                "deterministic": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("INT", "STRING")
    RETURN_NAMES = ("seed", "tensor_scan_id")
    FUNCTION = "derive_seed"
    CATEGORY = "JINXAI ZeroNet (Air-Gapped)"

    def derive_seed(self, gguf_path, deterministic):
        info = scan_gguf_tensor_id(gguf_path.strip())
        base = int(info["tensor_scan_id"][:8], 16)
        if deterministic:
            return (base & 0x7FFFFFFF, info["tensor_scan_id"])
        rnd = int.from_bytes(os.urandom(4), "little")
        return (((base ^ rnd) & 0x7FFFFFFF) or 42, info["tensor_scan_id"])


class JINXAI_ZeroNet_AuditLedger:
    """Replays the entire air-gapped vault, validates every HMAC/hash-chain/balance, and outputs an audit report."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "brand_slug": ("STRING", {"default": "jinxai-spark"}),
                "master_secret": ("STRING", {"default": "jinxai-zeronet-master-key"}),
            }
        }

    RETURN_TYPES = ("STRING", "BOOLEAN")
    RETURN_NAMES = ("audit_report_json", "integrity_ok")
    FUNCTION = "audit"
    CATEGORY = "JINXAI ZeroNet (Air-Gapped)"

    def audit(self, brand_slug, master_secret):
        vault = TempWritableVault(brand_slug=brand_slug.strip(), master_secret=master_secret)
        st, bals = vault.load_and_validate()
        report = {
            "integrity": "PASS",
            "brand_slug": st["brand_slug"],
            "vouchers_verified": len(st.get("vouchers", [])),
            "transactions_verified": len(st.get("transactions", [])),
            "validated_balances": bals,
            "vault_readonly_at_rest": (not os.access(vault.vault_path, os.W_OK)) if os.path.exists(vault.vault_path) else True,
        }
        return (json.dumps(report, indent=2), True)


class JINXAI_ZeroNet_EarnReward:
    """
    Air-gapped Earn-As-You-Use ComfyUI Node:
    Rewards users varying amounts of currency for using generators, training LoRAs/models,
    building apps/games, or publishing workflows — cryptographically sealed into the read-only vault.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "activity": ([
                    "image_gen", "prompt_expand", "audio_gen", "agentic_job",
                    "video_gen", "app_or_game_build", "workflow_publish",
                    "meshgrid_worker", "lora_train", "model_train",
                ],),
                "user_handle": ("STRING", {"default": "@offline_buyer"}),
                "gguf_path": ("STRING", {"default": r"E:\PROJECTS\jinxai-rf-compute\jinxai_data\proprietary_models\JINXAI-RF-AI-Compute-System-OmniRF-0.5B-FP32.gguf"}),
                "brand_slug": ("STRING", {"default": "jinxai-spark"}),
                "ticker": ("STRING", {"default": "SPK"}),
                "master_secret": ("STRING", {"default": "jinxai-zeronet-master-key"}),
                "multiplier": ("FLOAT", {"default": 1.0, "min": 0.25, "max": 5.0, "step": 0.25}),
            }
        }

    RETURN_TYPES = ("FLOAT", "FLOAT", "STRING")
    RETURN_NAMES = ("earned_credits", "new_balance", "tx_hash")
    FUNCTION = "claim_earn"
    CATEGORY = "JINXAI ZeroNet (Air-Gapped)"

    def claim_earn(self, activity, user_handle, gguf_path, brand_slug, ticker, master_secret, multiplier):
        info = scan_gguf_tensor_id(gguf_path.strip())
        vault = TempWritableVault(brand_slug=brand_slug.strip(), master_secret=master_secret)
        res = vault.record_earn_reward(
            user_handle=user_handle.strip(),
            ticker=ticker.strip().upper(),
            activity=activity,
            tensor_scan_id=info["tensor_scan_id"],
            gguf_filename=info["filename"],
            multiplier=float(multiplier),
        )
        return (float(res["earned_credits"]), float(res["new_balance"]), str(res["tx_hash"]))
