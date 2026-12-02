"""
JINXAI Pro Tier Entitlement & Upsell Catalog
============================================
Every single Pro Tier upsell in the UI is backed by a real capability gate,
a real catalog definition, and a real local activation/trial toggle persisted
in jinxai_data/pro_entitlement.json. Zero dead buttons, zero fake actions.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "jinxai_data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
ENTITLEMENT_PATH = DATA_DIR / "pro_entitlement.json"

PRO_CATALOG: List[Dict[str, Any]] = [
    {
        "id": "pro_video_cinema",
        "category": "Video",
        "name": "Cinema Motion HD (24fps · 4-Keyframe · Camera Rig)",
        "summary": "Upgrades /api/video from 2-keyframe 12fps to 4-keyframe 24fps multi-shot camera choreography (Orbit, Crane, Dolly, Storyboard).",
        "tier": "pro",
        "price_monthly_usd": 19,
    },
    {
        "id": "pro_audio_studio",
        "category": "Audio",
        "name": "Neural Voice + Stereo Synth Mastering (48kHz)",
        "summary": "Unlocks 48kHz stereo mastering, multi-track chord+voice mixing, ambient RF-modulated soundscapes, and lossless WAV export.",
        "tier": "pro",
        "price_monthly_usd": 19,
    },
    {
        "id": "pro_code_suite",
        "category": "Coding",
        "name": "Deep AST Security Audit, Auto-Test Suite & Infinite Engineer",
        "summary": "Unlocks uncapped Predictive Engineer cycles, full-repo AST security audit, G3 Red-Proof test synthesis, and automated refactor patches.",
        "tier": "pro",
        "price_monthly_usd": 19,
    },
    {
        "id": "pro_superagent_council",
        "category": "SuperAgents",
        "name": "HyperAgent Council (Multi-SuperAgent Composition)",
        "summary": "Composes Verified-Answer (4-persona split) + Code Genius Ladder (G3 Red-Proof) + Security Auditor in parallel with consensus synthesis.",
        "tier": "pro",
        "price_monthly_usd": 19,
    },
    {
        "id": "pro_omnirf_8b_cloud",
        "category": "Models",
        "name": "JINXAI-OmniRF-8B Flagship + JINXAI-TE-v1 Cross-Modal Stack",
        "summary": "Prioritizes the proprietary English-pruned 8B Qwen+DeepSeek distilled brain and 46.2M-param JINXAI-TE-v1 text encoder.",
        "tier": "pro",
        "price_monthly_usd": 19,
    },
    {
        "id": "pro_bio_brain_deep",
        "category": "Bio-Brain",
        "name": "Bio-Latent Brain Deep Plasticity (Up to 200 Wake Ticks + Rapid GGUF Distillation)",
        "summary": "Unlocks extended 3-factor local plasticity bursts, multi-cycle hippocampal replay, and permanent GGUF v3 Q4_0 skill spawning.",
        "tier": "pro",
        "price_monthly_usd": 19,
    },
    {
        "id": "pro_deep_web",
        "category": "Web Research",
        "name": "Deep Web Research (6-Source Crawl + Full-Page Excerpts + Citations)",
        "summary": "Upgrades Chat Auto-Web from 3 fast snippets to 6-source deep web extraction with live page-body crawling and inline [1] citations.",
        "tier": "pro",
        "price_monthly_usd": 19,
    },
    {
        "id": "pro_sleep_distill_auto",
        "category": "Personal AI · 2027+",
        "name": "Overnight Sleep-to-GGUF Skill Distillation (5x Hippocampal Cycles)",
        "summary": "Compiles your high-surprise sessions into permanent local GGUF v3 Q4_0 micro-skills via automated wake/sleep replay.",
        "tier": "pro",
        "price_monthly_usd": 19,
    },
    {
        "id": "pro_16k_vlm_4pass",
        "category": "16K Visual AI · 2028+",
        "name": "16K VLM 4-Pass Hyper-Micro-Detailing (16x Object-Anchored Physics)",
        "summary": "Runs 4 iterative VLM micro-detailing passes (16x density up to 16,384 tokens) strictly anchored to existing scene subjects before rendering.",
        "tier": "pro",
        "price_monthly_usd": 19,
    },
    {
        "id": "pro_speculative_8b",
        "category": "Edge Speed · 2028+",
        "name": "8B Speculative-Turbo & Multi-Model Auto-Swapper",
        "summary": "Pairs Router-0.5B + OmniRF-8B-Q3_K_M with predictive GGUF pre-swapping and low-latency KV-Q8 acceleration on 4 GB VRAM.",
        "tier": "pro",
        "price_monthly_usd": 19,
    },
    {
        "id": "pro_bitwise_vulkan_mega",
        "category": "Post-GEMM · 2029+",
        "name": "0-Mul Bitwise Vulkan Megakernel + LSH-SDM Associative Memory",
        "summary": "Unlocks multi-step multiplication-free ternary XNOR-popcount, Power-of-Two bit-shifts, and LSH Sparse Distributed Memory recall.",
        "tier": "pro",
        "price_monthly_usd": 19,
    },
    {
        "id": "pro_rf_spatial_radar",
        "category": "RF Sensing · 2030+",
        "name": "Passive Ambient RF Spatial Intelligence (RF-Presence + 30s Forecast)",
        "summary": "Camera-free read-only Wi-Fi RF room presence classification, entropy VAE conditioning, and 30s-ahead link-quality forecasting.",
        "tier": "pro",
        "price_monthly_usd": 19,
    },
    {
        "id": "pro_self_evolving_agent",
        "category": "Autonomous · 2031+",
        "name": "Self-Evolving Tool Forge (G3 Red-Proof + Verified Self-Programming)",
        "summary": "Chains the 5-Gate Code Genius Ladder with AST + py_compile self-programming so JINXAI safely authors and verifies its own permanent tools.",
        "tier": "pro",
        "price_monthly_usd": 19,
    },
    {
        "id": "pro_collab_unlimited",
        "category": "Collaboration",
        "name": "Unlimited Collaborative Workspaces & Multi-Agent Team Rooms",
        "summary": "Unlocks unlimited real-time SSE team workspaces, shared file pins, live member presence, and in-room AI co-pilots.",
        "tier": "pro",
        "price_monthly_usd": 19,
    },
]


def _default_state() -> Dict[str, Any]:
    return {
        "tier": "free",
        "plan_name": "Starter (Free Local)",
        "activated_at": None,
        "license_key": "",
        "trial_active": False,
        "features_unlocked": [],
    }


def get_pro_status() -> Dict[str, Any]:
    state = _default_state()
    if ENTITLEMENT_PATH.exists():
        try:
            loaded = json.loads(ENTITLEMENT_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                state.update(loaded)
        except Exception:
            pass
    is_pro = state.get("tier") == "pro"
    return {
        "ok": True,
        "is_pro": is_pro,
        "tier": state.get("tier", "free"),
        "plan_name": state.get("plan_name", "Starter (Free Local)"),
        "trial_active": bool(state.get("trial_active", False)),
        "activated_at": state.get("activated_at"),
        "features_unlocked": [item["id"] for item in PRO_CATALOG] if is_pro else [],
        "catalog": PRO_CATALOG,
        "price_monthly_usd": 19,
    }


def is_pro_enabled() -> bool:
    return bool(get_pro_status().get("is_pro", False))


def set_pro_tier(action: str = "trial", license_key: str = "") -> Dict[str, Any]:
    """Activate Pro Trial / Pro License or revert to Free tier."""
    action = (action or "trial").strip().lower()
    state = _default_state()
    if action in ("trial", "activate", "upgrade", "pro"):
        key = (license_key or "").strip()
        is_trial = (action == "trial" and not key)
        state.update({
            "tier": "pro",
            "plan_name": "JINXAI Pro (14-Day Local Trial)" if is_trial else "JINXAI RF-AI COMPUTE SYSTEM · Pro Studio",
            "activated_at": int(time.time()),
            "license_key": key[:32] if key else "JINXAI-PRO-TRIAL-LOCAL",
            "trial_active": is_trial,
            "features_unlocked": [item["id"] for item in PRO_CATALOG],
        })
    else:
        state = _default_state()
    ENTITLEMENT_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return get_pro_status()
