"""
ComfyUI_JINXAI_ZeroNet_GGUF — Cryptographically Hardened, 100% Air-Gapped (ZERO-NETWORKING) Pack.

GUARANTEE: Zero network imports (AST-verified).
Includes:
  1. JINXAI_ZeroNet_GGUF_Currency : Multi-offset GGUF Tensor Scan + Temp-Writable Read-Only Vault + Balance Validation
  2. JINXAI_ZeroNet_VoucherMinter : PBKDF2-HMAC-SHA256 Signed Offline White-Label Voucher Minter
  3. JINXAI_ZeroNet_GGUF_Seed     : Merkle Tensor-Scan-ID Hardware Seed Generator
  4. JINXAI_ZeroNet_AuditLedger   : Full Replay Cryptographic Balance & Hash-Chain Auditor
"""

from .nodes import (
    JINXAI_ZeroNet_AuditLedger,
    JINXAI_ZeroNet_EarnReward,
    JINXAI_ZeroNet_GGUF_Currency,
    JINXAI_ZeroNet_GGUF_Seed,
    JINXAI_ZeroNet_VoucherMinter,
)

NODE_CLASS_MAPPINGS = {
    "JINXAI_ZeroNet_GGUF_Currency": JINXAI_ZeroNet_GGUF_Currency,
    "JINXAI_ZeroNet_VoucherMinter": JINXAI_ZeroNet_VoucherMinter,
    "JINXAI_ZeroNet_GGUF_Seed": JINXAI_ZeroNet_GGUF_Seed,
    "JINXAI_ZeroNet_AuditLedger": JINXAI_ZeroNet_AuditLedger,
    "JINXAI_ZeroNet_EarnReward": JINXAI_ZeroNet_EarnReward,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "JINXAI_ZeroNet_GGUF_Currency": "🔒 JINXAI ZeroNet GGUF Currency (Hardened Air-Gapped)",
    "JINXAI_ZeroNet_VoucherMinter": "🪙 JINXAI ZeroNet Voucher Minter (PBKDF2-HMAC)",
    "JINXAI_ZeroNet_GGUF_Seed": "🎲 JINXAI ZeroNet GGUF Tensor-ID Seed",
    "JINXAI_ZeroNet_AuditLedger": "🛡️ JINXAI ZeroNet Balance & Vault Auditor",
    "JINXAI_ZeroNet_EarnReward": "💰 JINXAI ZeroNet Earn Reward (Gen / Train / Publish)",
}

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
