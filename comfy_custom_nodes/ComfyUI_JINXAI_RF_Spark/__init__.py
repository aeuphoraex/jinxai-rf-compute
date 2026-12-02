"""
ComfyUI_JINXAI_RF_Spark — Official ComfyUI Custom Node Pack for JINXAI RF-AI COMPUTE SYSTEM.

Nodes included:
  1. JINXAI_SparkGate         : Native Workflow Currency (Spark / SPK) metering + 80% Creator Royalty split
  2. JINXAI_RFEntropySeed     : Live 2.4 GHz RF0 multipath entropy seed + analog log-RSSI CFG coupling
  3. JINXAI_OmniRF_PromptExpand: Remote/Local JINXAI 0.5B FP32 & MeshGrid Artistic/Photorealistic prompt expander
  4. JINXAI_MeshGrid_Worker   : Register ComfyUI GPU into JINXAI MeshGrid to earn Spark currency
"""

from .nodes import (
    JINXAI_MeshGrid_Worker,
    JINXAI_OmniRF_PromptExpand,
    JINXAI_RFEntropySeed,
    JINXAI_SparkGate,
    JINXAI_WhiteLabel_CurrencyExecute,
    JINXAI_ZeroEndpoint_GGUF_Currency,
)

NODE_CLASS_MAPPINGS = {
    "JINXAI_SparkGate": JINXAI_SparkGate,
    "JINXAI_RFEntropySeed": JINXAI_RFEntropySeed,
    "JINXAI_OmniRF_PromptExpand": JINXAI_OmniRF_PromptExpand,
    "JINXAI_MeshGrid_Worker": JINXAI_MeshGrid_Worker,
    "JINXAI_WhiteLabel_CurrencyExecute": JINXAI_WhiteLabel_CurrencyExecute,
    "JINXAI_ZeroEndpoint_GGUF_Currency": JINXAI_ZeroEndpoint_GGUF_Currency,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "JINXAI_SparkGate": "⚡ JINXAI Spark Gate (Workflow Currency & Royalty)",
    "JINXAI_RFEntropySeed": "📡 JINXAI RF0 Entropy Seed & CFG",
    "JINXAI_OmniRF_PromptExpand": "🧠 JINXAI OmniRF Prompt Expander (FP32 / MeshGrid)",
    "JINXAI_MeshGrid_Worker": "🌐 JINXAI MeshGrid Worker (Earn Spark)",
    "JINXAI_WhiteLabel_CurrencyExecute": "🏦 JINXAI White-Label Currency (Real-Model Node)",
    "JINXAI_ZeroEndpoint_GGUF_Currency": "🔌 JINXAI Zero-Endpoint GGUF Currency (100% Offline)",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
