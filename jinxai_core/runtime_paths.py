"""
runtime_paths.py — Portable Path & Bundled Binary Resolver for JINXAI RF-AI COMPUTE SYSTEM.

Supports both:
  1. Direct source checkout execution (`python jinxai_server.py`)
  2. Frozen PyInstaller distribution (`JINXAI-RF-Compute.exe` with bundled `static/`, `bin/`, `vendor/`)

Resolution priority for every native binary / asset:
  1. Explicit environment variable override (e.g., JINXAI_RF_PIPELINE_EXE)
  2. Packaged binary alongside the executable (`<app_root>/bin/...`)
  3. Frozen PyInstaller bundle directory (`sys._MEIPASS/bin/...`)
  4. Developer workstation fallback paths (e.g., `D:\\llama.cpp\\...`)
"""

from __future__ import annotations

import os
import sys
from typing import Iterable, Optional


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def app_root() -> str:
    """Writable root directory: EXE directory when frozen, repo root when running from source."""
    env_root = os.environ.get("JINXAI_APP_ROOT", "").strip()
    if env_root:
        return os.path.abspath(env_root)
    if is_frozen():
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def bundle_root() -> str:
    """Read-only bundled asset directory (`sys._MEIPASS` when frozen, repo root from source)."""
    if is_frozen():
        return os.path.abspath(getattr(sys, "_MEIPASS", app_root()))
    return app_root()


def data_dir() -> str:
    """Writable runtime data directory (SQLite WAL, LoRA libraries, CVecs, custom models)."""
    env_dir = os.environ.get("JINXAI_DATA_DIR", "").strip()
    d = os.path.abspath(env_dir) if env_dir else os.path.join(app_root(), "jinxai_data")
    os.makedirs(d, exist_ok=True)
    return d


def static_dir() -> str:
    """WebUI static assets directory (`static/index.html`, `static/lora_studio_addon.html`)."""
    for base in (app_root(), bundle_root()):
        cand = os.path.join(base, "static")
        if os.path.isdir(cand):
            return cand
    return os.path.join(bundle_root(), "static")


def resolve_path(
    env_var: Optional[str],
    bundled_rel_paths: Iterable[str],
    dev_fallbacks: Iterable[str] = (),
) -> str:
    """Resolve an executable, script, or folder across env -> app_root -> _MEIPASS -> dev fallbacks."""
    if env_var:
        val = os.environ.get(env_var, "").strip()
        if val:
            return val

    for rel in bundled_rel_paths:
        for base in (app_root(), bundle_root()):
            cand = os.path.join(base, rel)
            if os.path.exists(cand):
                return cand

    for fb in dev_fallbacks:
        if fb and os.path.exists(fb):
            return fb

    # Return the primary developer fallback if provided, else primary bundled path
    fb_list = list(dev_fallbacks)
    if fb_list:
        return fb_list[0]
    rel_list = list(bundled_rel_paths)
    return os.path.join(app_root(), rel_list[0]) if rel_list else app_root()


def resolve_model_path(
    env_var: Optional[str],
    local_rel_candidates: Iterable[str],
    dev_fallback: str,
) -> str:
    """Resolve a model file, checking portable `<app_root>/models/...` before dev fallback."""
    return resolve_path(env_var, local_rel_candidates, [dev_fallback])
