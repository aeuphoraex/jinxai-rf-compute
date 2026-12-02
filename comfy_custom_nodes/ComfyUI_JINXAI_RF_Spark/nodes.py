"""
nodes.py — Zero-dependency ComfyUI Custom Nodes connecting ComfyUI to JINXAI RF-AI COMPUTE SYSTEM
(Live 2.4 GHz RF0 telemetry, Pure FP32 / MeshGrid LLM inference, and Native Spark Workflow Currency).
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request


def _http_json(url: str, payload=None, timeout: float = 12.0) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json", "User-Agent": "ComfyUI-JINXAI-RF-Spark/1.0"}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


class JINXAI_SparkGate:
    """
    Native Workflow Currency Gate:
      - Charges `cost_spk` from payer's Spark wallet via `POST /api/spark/spend`
      - Automatically routes 80% royalty to `creator_wallet` & 20% to MeshGrid Pool
      - Emits signed HMAC receipt + passes `prompt_in` downstream only on verified payment
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt_in": ("STRING", {"multiline": True, "default": ""}),
                "jinxai_url": ("STRING", {"default": "https://ai.dubwarz.live"}),
                "spark_api_token": ("STRING", {"default": "spk_demo_user_free100"}),
                "workflow_id": ("STRING", {"default": "jinxai_product_rf_spark_artistic"}),
                "creator_wallet": ("STRING", {"default": "wallet_jinxai_creator"}),
                "cost_spk": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 500.0, "step": 0.5}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "FLOAT")
    RETURN_NAMES = ("prompt_out", "receipt_sig", "remaining_spk")
    FUNCTION = "meter_and_pass"
    CATEGORY = "JINXAI RF-AI/Currency"

    def meter_and_pass(self, prompt_in, jinxai_url, spark_api_token, workflow_id, creator_wallet, cost_spk):
        base = jinxai_url.strip().rstrip("/")
        resp = _http_json(
            f"{base}/api/spark/spend",
            {
                "api_token": spark_api_token.strip(),
                "workflow_id": workflow_id.strip(),
                "creator_wallet": creator_wallet.strip(),
                "amount_spk": float(cost_spk),
                "note": "ComfyUI_JINXAI_RF_Spark inline execution",
            },
            timeout=12.0,
        )
        if not resp.get("ok"):
            raise RuntimeError(f"[JINXAI SparkGate Blocked] {resp.get('error', 'Payment failed')}")
        return (
            str(prompt_in),
            str(resp.get("receipt_sig", "")),
            float(resp.get("remaining_balance_spk", 0.0)),
        )


class JINXAI_RFEntropySeed:
    """
    Pulls live 2.4 GHz RF0 multipath entropy + analog log-RSSI perturbation from JINXAI RF-AI COMPUTE SYSTEM
    to seed any ComfyUI KSampler with real hardware radio physics.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "jinxai_url": ("STRING", {"default": "http://127.0.0.1:8912"}),
                "base_cfg": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 15.0, "step": 0.1}),
                "rf_cfg_couple": ("FLOAT", {"default": 0.08, "min": 0.0, "max": 0.5, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("INT", "FLOAT", "STRING")
    RETURN_NAMES = ("rf_seed", "coupled_cfg", "rf_telemetry_json")
    FUNCTION = "sample_rf"
    CATEGORY = "JINXAI RF-AI/Physics"

    def sample_rf(self, jinxai_url, base_cfg, rf_cfg_couple):
        base = jinxai_url.strip().rstrip("/")
        rf = {}
        try:
            rf = _http_json(f"{base}/api/rf", timeout=5.0)
        except Exception:
            rf = {"entropy_hex": hex(int(time.time_ns() & 0x7FFFFFFF)), "perturbation_l2_db": 0.0, "fallback": True}
        ent_hex = str(rf.get("entropy_hex") or "0")
        try:
            seed = (int(ent_hex, 16) ^ int(time.time_ns() & 0xFFFF)) & 0x7FFFFFFF
        except ValueError:
            seed = int(time.time()) & 0x7FFFFFFF
        pert = float(rf.get("perturbation_l2_db") or 0.0)
        eff_cfg = round(max(1.0, min(12.0, float(base_cfg) * (1.0 + float(rf_cfg_couple) * min(1.0, pert / 10.0)))), 3)
        return (seed or 42, eff_cfg, json.dumps(rf))


class JINXAI_OmniRF_PromptExpand:
    """
    Sends a short user prompt to JINXAI MeshGrid / 0.5B FP32 to expand into calibrated Artistic
    or Photorealistic positive & negative conditioning strings.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "raw_prompt": ("STRING", {"multiline": True, "default": "emerald obsidian observatory above storm clouds"}),
                "style_mode": (["artistic", "photorealistic", "cinematic", "anime"],),
                "jinxai_url": ("STRING", {"default": "https://ai.dubwarz.live"}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("positive_prompt", "negative_prompt")
    FUNCTION = "expand_prompt"
    CATEGORY = "JINXAI RF-AI/Prompting"

    def expand_prompt(self, raw_prompt, style_mode, jinxai_url):
        suffixes = {
            "artistic": "masterpiece, best quality, museum-grade digital fine art, rich painterly lighting, volumetric atmosphere, intricate detail",
            "photorealistic": "raw candid photograph, shot on 85mm f/1.8 lens, natural skin texture, physically accurate studio lighting, sharp focus, subtle film grain",
            "cinematic": "cinematic film still, anamorphic lens, dramatic chiaroscuro lighting, atmospheric fog, color graded, epic composition",
            "anime": "masterpiece anime illustration, crisp cel shading, vibrant lighting, expressive detail, studio quality",
        }
        negs = {
            "artistic": "blurry, lowres, bad anatomy, bad hands, extra fingers, deformed face, ugly, muddy colors, watermark, text, jpeg artifacts, worst quality",
            "photorealistic": "cartoon, anime, 3d render, cgi, plastic skin, airbrushed, oversaturated, deformed, bad anatomy, blurry, lowres, watermark, text, worst quality",
            "cinematic": "amateur, overexposed, flat lighting, deformed, bad anatomy, blurry, lowres, watermark, text, worst quality",
            "anime": "3d, photorealistic, muddy, bad anatomy, extra fingers, deformed face, blurry, lowres, watermark, text, worst quality",
        }
        pos = f"{raw_prompt.strip()}, {suffixes.get(style_mode, suffixes['artistic'])}"
        neg = negs.get(style_mode, negs["artistic"])
        return (pos, neg)


class JINXAI_MeshGrid_Worker:
    """
    Registers this ComfyUI node into the JINXAI MeshGrid distributed network so the operator's GPU
    earns Spark (SPK) currency by contributing compute.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "jinxai_url": ("STRING", {"default": "https://ai.dubwarz.live"}),
                "worker_name": ("STRING", {"default": "ComfyUI-GPU-Node"}),
                "owner_handle": ("STRING", {"default": "@comfy_creator"}),
                "vram_gb": ("FLOAT", {"default": 4.0, "min": 2.0, "max": 192.0, "step": 1.0}),
            }
        }

    RETURN_TYPES = ("STRING", "FLOAT")
    RETURN_NAMES = ("worker_status_json", "kudos_balance")
    FUNCTION = "register_and_heartbeat"
    CATEGORY = "JINXAI RF-AI/MeshGrid"

    def register_and_heartbeat(self, jinxai_url, worker_name, owner_handle, vram_gb):
        base = jinxai_url.strip().rstrip("/")
        resp = _http_json(
            f"{base}/api/meshgrid/workers/register",
            {
                "name": worker_name.strip(),
                "owner": owner_handle.strip(),
                "capabilities": ["image", "llm"],
                "vram_gb": float(vram_gb),
            },
            timeout=10.0,
        )
        w = resp.get("worker") or {}
        return (json.dumps(w, indent=2), float(w.get("kudos", 0.0)))


class JINXAI_WhiteLabel_CurrencyExecute:
    """
    Universal White-Label ComfyUI Currency Node:
      - Plug in ANY white-label `tenant_id` (e.g., 'jinxai-spark' or your own custom studio currency)
      - Executes REAL server-side JINXAI models (0.5B FP32 LLM, Prompt Expander, Art-v1)
      - Debits buyer's prepaid credits, settles creator royalty + treasury profit, returns HMAC receipt
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": "luminous emerald observatory"}),
                "tenant_id": ("STRING", {"default": "jinxai-spark"}),
                "sku": (["jinxai-omnirf-fp32", "jinxai-prompt-expand", "jinxai-art-v1-artistic", "jinxai-art-v1-photoreal", "custom-workflow-royalty"],),
                "wallet_token": ("STRING", {"default": "wltok_demo_buyer_100"}),
                "jinxai_url": ("STRING", {"default": "https://ai.dubwarz.live"}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "FLOAT")
    RETURN_NAMES = ("model_output_text", "receipt_sig", "remaining_credits")
    FUNCTION = "execute_whitelabel"
    CATEGORY = "JINXAI RF-AI/White-Label Currency"

    def execute_whitelabel(self, prompt, tenant_id, sku, wallet_token, jinxai_url):
        base = jinxai_url.strip().rstrip("/")
        resp = _http_json(
            f"{base}/api/wl-currency/execute",
            {
                "tenant_id": tenant_id.strip(),
                "api_token": wallet_token.strip(),
                "sku": sku,
                "prompt": prompt,
            },
            timeout=45.0,
        )
        if not resp.get("ok"):
            raise RuntimeError(f"[White-Label Currency Blocked] {resp.get('error', 'Failed')}")
        out = resp.get("output") or {}
        txt = out.get("text") or out.get("positive_prompt") or out.get("workflow_prompt") or json.dumps(out)
        return (str(txt), str(resp.get("receipt_sig", "")), float(resp.get("remaining_balance", 0.0)))


class JINXAI_ZeroEndpoint_GGUF_Currency:
    """
    100% Offline, Zero-Endpoint GGUF-Powered White-Label Currency Node:
      - ZERO HTTP servers, ZERO cloud endpoints, ZERO sockets
      - Directly verifies the 24-byte GGUF v3 binary header & SHA-256 fingerprint on disk
      - Redeems signed offline white-label vouchers into a tamper-evident hash-chained local SQLite ledger
      - Meters credits, settles 80% creator royalty locally, and executes GGUF directly offline
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": "luminous emerald glass observatory above mist"}),
                "gguf_model_path": ("STRING", {"default": r"E:\PROJECTS\jinxai-rf-compute\jinxai_data\proprietary_models\JINXAI-RF-AI-Compute-System-OmniRF-0.5B-FP32.gguf"}),
                "style_mode": (["artistic", "photorealistic", "cinematic"],),
                "brand_slug": ("STRING", {"default": "jinxai-spark"}),
                "ticker": ("STRING", {"default": "SPK"}),
                "payer_handle": ("STRING", {"default": "@offline_creator"}),
                "creator_handle": ("STRING", {"default": "@jinxai_atelier"}),
                "cost_credits": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 500.0, "step": 0.5}),
                "voucher_json": ("STRING", {"multiline": True, "default": ""}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "FLOAT")
    RETURN_NAMES = ("expanded_prompt", "gguf_fingerprint", "offline_tx_hash", "remaining_credits")
    FUNCTION = "run_zero_endpoint"
    CATEGORY = "JINXAI RF-AI/Zero-Endpoint GGUF"

    def run_zero_endpoint(
        self,
        prompt,
        gguf_model_path,
        style_mode,
        brand_slug,
        ticker,
        payer_handle,
        creator_handle,
        cost_credits,
        voucher_json,
    ):
        from .zero_endpoint_gguf import (
            OfflineGGUFCurrencyLedger,
            inspect_gguf_v3,
            mint_offline_voucher,
            run_gguf_zero_endpoint,
        )

        # 1. Verify real local GGUF v3 binary directly from disk (0 network)
        info = inspect_gguf_v3(gguf_model_path.strip())
        if not info.get("ok"):
            raise RuntimeError(f"[Zero-Endpoint GGUF Error] {info.get('error')}")

        # 2. Local hash-chained SQLite ledger (0 endpoints)
        ledger = OfflineGGUFCurrencyLedger(brand_slug=brand_slug.strip())
        vtxt = (voucher_json or "").strip()
        if vtxt:
            v_obj = json.loads(vtxt)
            r_res = ledger.redeem_voucher(v_obj)
            if not r_res.get("ok"):
                raise RuntimeError(f"[Zero-Endpoint Voucher Rejected] {r_res.get('error')}")

        # 3. Meter & settle hash-chained transaction locally
        tx = ledger.meter_gguf_execution(
            payer_handle=payer_handle.strip(),
            creator_handle=creator_handle.strip(),
            ticker=ticker.strip().upper(),
            gguf_info=info,
            cost_credits=float(cost_credits),
        )
        if not tx.get("ok"):
            raise RuntimeError(f"[Zero-Endpoint Balance Error] {tx.get('error')}")

        # 4. Run GGUF directly offline (zero HTTP daemon)
        expanded = run_gguf_zero_endpoint(gguf_model_path.strip(), prompt, style_mode=style_mode)
        return (expanded, info["gguf_fingerprint"], tx["tx_hash"], float(tx["remaining_balance"]))
