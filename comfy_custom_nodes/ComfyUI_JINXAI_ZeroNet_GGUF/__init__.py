"""
ComfyUI_JINXAI_ZeroNet_GGUF — 100% Air-Gapped, ZERO-NETWORKING GGUF White-Label Currency Pack.

GUARANTEE: Zero network imports (no urllib, http, socket, requests, httpx, aiohttp, ssl).
Operates strictly on local .gguf files, cryptographic HMAC-SHA256 vouchers, and local hash-chained SQLite.
"""

from .nodes import (
    JINXAI_ZeroNet_GGUF_Currency,
    JINXAI_ZeroNet_GGUF_Seed,
    JINXAI_ZeroNet_VoucherMinter,
)

NODE_CLASS_MAPPINGS = {
    "JINXAI_ZeroNet_GGUF_Currency": JINXAI_ZeroNet_GGUF_Currency,
    "JINXAI_ZeroNet_VoucherMinter": JINXAI_ZeroNet_VoucherMinter,
    "JINXAI_ZeroNet_GGUF_Seed": JINXAI_ZeroNet_GGUF_Seed,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "JINXAI_ZeroNet_GGUF_Currency": "🔒 JINXAI ZeroNet GGUF Currency (Air-Gapped)",
    "JINXAI_ZeroNet_VoucherMinter": "🪙 JINXAI ZeroNet Voucher Minter (Air-Gapped)",
    "JINXAI_ZeroNet_GGUF_Seed": "🎲 JINXAI ZeroNet GGUF Seed (Air-Gapped)",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
