"""
sd_rf_pipeline.py — Stable Diffusion × TP-Link RT5370 RF Physics Pipeline for JINXAI RF-AI COMPUTE SYSTEM.

Couples live RT5370 2.4 GHz RF measurements from ggml-rf into native stable-diffusion.cpp
(persistent warm Vulkan sd-server.exe with automatic sd-cli.exe fallback, GTX 1050 Ti accelerated):
  1. True Physical RF Noise Seeding: seeds diffusion latent z_T from live hardware-whitened
     RT5370 multipath + AP TSF timing jitter (entropy_hex).
  2. Analog Log-RSSI & Perturbation CFG Coupling: modulates CFG scale smoothly using live
     3D room perturbation ||Delta_H||_2 and analog log-RSSI gain (strictly clamped to 1.0 on
     distilled Turbo 1-step checkpoints so unconditional CFG never doubles UNet runtime).
  3. RF Wave-Field Init-Image Mode (img2img): synthesizes a real 2D electromagnetic wave
     superposition canvas I(x, y) = |sum_m a_m * exp(i (k_m · r + phi_m))|^2 directly from
     the live RT5370 emitters (frequencies, wavelengths, H_band) and feeds it into Stable Diffusion
     as the physical starting wave-field to denoise!
"""

from __future__ import annotations

import atexit
import base64
import json
import math
import os
import re
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from typing import Dict, List, Optional

import numpy as np

try:
    from PIL import Image
except ImportError:
    Image = None

from jinxai_core.runtime_paths import data_dir, resolve_model_path, resolve_path

SD_CLI_EXE = resolve_path(
    "JINXAI_SD_CLI_EXE",
    [os.path.join("bin", "sd-cli.exe"), "sd-cli.exe"],
    [r"D:\llama.cpp\stable-diffusion.cpp\build-vk-ninja\bin\sd-cli.exe"],
)
SD_SERVER_EXE = resolve_path(
    "JINXAI_SD_SERVER_EXE",
    [os.path.join("bin", "sd-server.exe"), "sd-server.exe"],
    [r"D:\llama.cpp\stable-diffusion.cpp\build-vk-ninja\bin\sd-server.exe"],
)
SD_SERVER_HOST = os.environ.get("JINXAI_SD_SERVER_HOST", "127.0.0.1")
SD_SERVER_PORT = int(os.environ.get("JINXAI_SD_SERVER_PORT", "8913"))
SD_USE_WARM_SERVER = os.environ.get("JINXAI_SD_USE_WARM_SERVER", "1").strip() not in ("0", "false", "False")

SD_OUTPUT_DIR = os.path.join(tempfile.gettempdir(), "jinxai_rf_compute_sd")
os.makedirs(SD_OUTPUT_DIR, exist_ok=True)

_DEFAULT_COMFY_LORA_DIR = r"F:\COMFYUI\models\loras"
_LOCAL_LORA_FALLBACK = os.path.join(data_dir(), "loras")
SD_LORA_DIR = os.environ.get(
    "JINXAI_SD_LORA_DIR",
    _DEFAULT_COMFY_LORA_DIR if os.path.isdir(_DEFAULT_COMFY_LORA_DIR) else _LOCAL_LORA_FALLBACK,
)
os.makedirs(SD_LORA_DIR, exist_ok=True)

_LORA_TAG_RE = re.compile(r"<lora:([^:>]+):([-+]?\d*\.?\d+)(?::(high))?>", re.IGNORECASE)

_SD_EXEC_LOCK = threading.Lock()

_PROPRIETARY_ART_GGUF = resolve_model_path(
    "JINXAI_ART_GGUF",
    [
        os.path.join("jinxai_data", "proprietary_models", "JINXAI-RF-AI-Compute-System-Art-v1-Q8_0.gguf"),
        os.path.join("jinxai_data", "proprietary_models", "JINXAI-Art-v1-Q8_0.gguf"),
        os.path.join("models", "checkpoints", "JINXAI-RF-AI-Compute-System-Art-v1-Q8_0.gguf"),
        os.path.join("models", "JINXAI-RF-AI-Compute-System-Art-v1-Q8_0.gguf"),
    ],
    os.path.join(data_dir(), "proprietary_models", "JINXAI-RF-AI-Compute-System-Art-v1-Q8_0.gguf"),
)

SD_PROFILES = [
    {
        "id": "jinxai-art-v1",
        "name": "JINXAI RF-AI Compute System · Art v1 [Proprietary GGUF · Artistic/Realistic · Vulkan]",
        "model": _PROPRIETARY_ART_GGUF,
        "default_steps": 4,
        "default_cfg": 1.8,
        "sampling_method": "euler_a",
        "proprietary": True,
    },
    {
        "id": "sd15-lcm-4step",
        "name": "SD 1.5 LCM Baked (Fast 6-Step Artistic/Photo, Vulkan)",
        "model": resolve_model_path(
            "JINXAI_SD_MODEL_LCM",
            [
                os.path.join("models", "checkpoints", "sd15-fp16-lcm_baked.safetensors"),
                os.path.join("models", "sd15-fp16-lcm_baked.safetensors"),
            ],
            r"F:\COMFYUI\models\checkpoints\sd15-fp16-lcm_baked.safetensors",
        ),
        "default_steps": 6,
        "default_cfg": 2.0,
        "sampling_method": "lcm",
    },
    {
        "id": "sd15-base",
        "name": "SD 1.5 Pruned FP16 (High-Detail Realism 20-Step, Vulkan)",
        "model": resolve_model_path(
            "JINXAI_SD_MODEL_BASE",
            [
                os.path.join("models", "checkpoints", "v1-5-pruned-emaonly-fp16.safetensors"),
                os.path.join("models", "v1-5-pruned-emaonly-fp16.safetensors"),
            ],
            r"F:\COMFYUI\models\checkpoints\v1-5-pruned-emaonly-fp16.safetensors",
        ),
        "default_steps": 20,
        "default_cfg": 7.5,
        "sampling_method": "euler_a",
    },
    {
        "id": "sd15-turbo-1step",
        "name": "SD 1.5 Turbo (Rapid 2-Step Draft, Vulkan)",
        "model": resolve_model_path(
            "JINXAI_SD_MODEL_TURBO",
            [
                os.path.join("models", "checkpoints", "sd15-fp16-turbosd-1step_baked.safetensors"),
                os.path.join("models", "sd15-fp16-turbosd-1step_baked.safetensors"),
            ],
            r"F:\COMFYUI\models\checkpoints\sd15-fp16-turbosd-1step_baked.safetensors",
        ),
        "default_steps": 2,
        "default_cfg": 1.3,
        "sampling_method": "euler_a",
    },
]

# Default Artistic & Photorealistic prompt/negative-prompt style engineering
IMAGE_STYLE_MODES: Dict[str, Dict[str, str]] = {
    "artistic": {
        "label": "Artistic Masterpiece",
        "positive_suffix": "masterpiece, best quality, museum-grade digital fine art, rich painterly lighting, volumetric atmosphere, intricate detail, balanced composition, harmonious color palette",
        "negative_default": "blurry, lowres, bad anatomy, bad hands, extra fingers, deformed face, disfigured, ugly, muddy colors, flat lighting, watermark, text, signature, logo, cropped, out of frame, jpeg artifacts, worst quality",
    },
    "photorealistic": {
        "label": "Photorealistic Cinema",
        "positive_suffix": "raw candid photograph, shot on 85mm f/1.8 lens, natural skin texture, physically accurate studio lighting, sharp focus, realistic depth of field, subtle film grain, ultra detailed, 8k uhd",
        "negative_default": "cartoon, anime, 3d render, cgi, illustration, painting, plastic skin, airbrushed, oversaturated, deformed, bad anatomy, bad hands, extra limbs, mutated fingers, blurry, lowres, watermark, text, signature, jpeg artifacts, worst quality",
    },
    "cinematic": {
        "label": "Cinematic Concept",
        "positive_suffix": "cinematic film still, anamorphic lens, dramatic chiaroscuro lighting, atmospheric fog, color graded, intricate environment detail, epic composition, sharp focus",
        "negative_default": "amateur, overexposed, flat lighting, deformed, bad anatomy, blurry, lowres, watermark, text, logo, jpeg artifacts, worst quality",
    },
    "anime": {
        "label": "Anime / Stylized",
        "positive_suffix": "masterpiece anime illustration, crisp cel shading, vibrant lighting, expressive eyes, clean lineart, high detail background, studio quality",
        "negative_default": "3d, photorealistic, muddy, bad anatomy, extra fingers, deformed face, blurry, lowres, watermark, text, signature, worst quality",
    },
    "raw": {
        "label": "Raw Prompt (No Suffix)",
        "positive_suffix": "",
        "negative_default": "blurry, distorted, lowres, bad anatomy, deformed, watermark, text, jpeg artifacts, worst quality",
    },
}


def enhance_image_prompts(
    prompt: str,
    negative_prompt: Optional[str] = None,
    style_mode: str = "artistic",
) -> tuple[str, str, str]:
    """
    Applies calibrated Artistic / Photorealistic prompt & negative-prompt engineering
    unless the user explicitly selects 'raw' or already included detailed style directives.
    """
    mode = str(style_mode or "artistic").strip().lower()
    if mode not in IMAGE_STYLE_MODES:
        # Auto-detect photorealistic intent from prompt keywords when unspecified
        low = prompt.lower()
        if any(k in low for k in ("photo", "realistic", "portrait", "dslr", "camera", "cinematic", "real life", "85mm")):
            mode = "photorealistic"
        elif any(k in low for k in ("anime", "manga", "cel shaded", "ghibli")):
            mode = "anime"
        else:
            mode = "artistic"
    spec = IMAGE_STYLE_MODES[mode]
    pos = prompt.strip()
    if spec["positive_suffix"] and mode != "raw":
        # Avoid duplicating if user already wrote masterpiece / 8k uhd / raw photo
        if not any(tok in pos.lower() for tok in ("masterpiece", "raw candid photograph", "85mm f/1.8", "museum-grade")):
            pos = f"{pos}, {spec['positive_suffix']}"
    neg_in = (negative_prompt or "").strip()
    if not neg_in or neg_in == "blurry, distorted, lowres, watermark":
        neg = spec["negative_default"]
    else:
        neg = neg_in
    return pos, neg, mode


SD_PRESETS = [
    {
        "id": "jinxai-art-flagship",
        "label": "JINXAI Art v1 · Artistic Masterpiece (4-Step · Balanced)",
        "profile_id": "jinxai-art-v1",
        "style_mode": "artistic",
        "width": 512,
        "height": 512,
        "steps": 4,
        "cfg_scale": 1.8,
        "rf_cfg_couple": 0.08,
        "use_rf_seed": True,
        "use_rf_wave_init": False,
        "rf_wave_strength": 0.80,
    },
    {
        "id": "jinxai-photorealistic",
        "label": "Photorealistic Studio (6-Step · Natural Realism)",
        "profile_id": "jinxai-art-v1",
        "style_mode": "photorealistic",
        "width": 512,
        "height": 512,
        "steps": 6,
        "cfg_scale": 2.2,
        "rf_cfg_couple": 0.05,
        "use_rf_seed": True,
        "use_rf_wave_init": False,
        "rf_wave_strength": 0.80,
    },
    {
        "id": "high-detail",
        "label": "High-Detail Realism (20-Step SD 1.5 · CFG 7.5)",
        "profile_id": "sd15-base",
        "style_mode": "photorealistic",
        "width": 512,
        "height": 512,
        "steps": 20,
        "cfg_scale": 7.5,
        "rf_cfg_couple": 0.10,
        "use_rf_seed": True,
        "use_rf_wave_init": False,
        "rf_wave_strength": 0.80,
    },
    {
        "id": "cinematic-wide",
        "label": "Cinematic Widescreen (768×512 · Artistic)",
        "profile_id": "jinxai-art-v1",
        "style_mode": "cinematic",
        "width": 768,
        "height": 512,
        "steps": 5,
        "cfg_scale": 2.0,
        "rf_cfg_couple": 0.05,
        "use_rf_seed": True,
        "use_rf_wave_init": False,
        "rf_wave_strength": 0.80,
    },
    {
        "id": "portrait-realistic",
        "label": "Realistic Portrait (512×768 · Photorealistic)",
        "profile_id": "jinxai-art-v1",
        "style_mode": "photorealistic",
        "width": 512,
        "height": 768,
        "steps": 6,
        "cfg_scale": 2.1,
        "rf_cfg_couple": 0.05,
        "use_rf_seed": True,
        "use_rf_wave_init": False,
        "rf_wave_strength": 0.80,
    },
    {
        "id": "lcm-balanced",
        "label": "LCM Balanced (6-Step 512 · Artistic)",
        "profile_id": "sd15-lcm-4step",
        "style_mode": "artistic",
        "width": 512,
        "height": 512,
        "steps": 6,
        "cfg_scale": 2.0,
        "rf_cfg_couple": 0.12,
        "use_rf_seed": True,
        "use_rf_wave_init": False,
        "rf_wave_strength": 0.80,
    },
    {
        "id": "rf-wave-art",
        "label": "RF Wave Art (2.4 GHz Physical img2img)",
        "profile_id": "jinxai-art-v1",
        "style_mode": "artistic",
        "width": 512,
        "height": 512,
        "steps": 4,
        "cfg_scale": 1.8,
        "rf_cfg_couple": 0.08,
        "use_rf_seed": True,
        "use_rf_wave_init": True,
        "rf_wave_strength": 0.78,
    },
    {
        "id": "turbo-fast",
        "label": "Turbo Rapid Draft (2-Step · Fastest)",
        "profile_id": "sd15-turbo-1step",
        "style_mode": "raw",
        "width": 512,
        "height": 512,
        "steps": 2,
        "cfg_scale": 1.3,
        "rf_cfg_couple": 0.0,
        "use_rf_seed": True,
        "use_rf_wave_init": False,
        "rf_wave_strength": 0.80,
    },
]


class WarmSDServerManager:
    """
    Keeps one native Vulkan sd-server.exe resident in VRAM for the active checkpoint so repeated
    generations skip the ~48-second cold HDD checkpoint load completely.
    Automatically restarts cleanly when switching checkpoints or VAE tiling mode.
    """

    def __init__(self, host: str = SD_SERVER_HOST, port: int = SD_SERVER_PORT) -> None:
        self.host = host
        self.port = port
        self.base_url = f"http://{host}:{port}"
        self._proc: Optional[subprocess.Popen] = None
        self._loaded_model: Optional[str] = None
        self._vae_tiling: bool = False

    def is_available(self) -> bool:
        return SD_USE_WARM_SERVER and os.path.exists(SD_SERVER_EXE)

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def status(self) -> Dict:
        return {
            "binary_present": os.path.exists(SD_SERVER_EXE),
            "enabled": SD_USE_WARM_SERVER,
            "running": self.is_running(),
            "loaded_model": os.path.basename(self._loaded_model) if self._loaded_model else None,
            "url": self.base_url,
        }

    def stop(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
                        self._proc.wait(timeout=3)
            except Exception:
                pass
            finally:
                self._proc = None
                self._loaded_model = None
                self._vae_tiling = False

    def _probe_ready(self, timeout: float = 1.5) -> bool:
        try:
            req = urllib.request.Request(f"{self.base_url}/", method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status == 200
        except Exception:
            return False

    def ensure_loaded(self, model_path: str, vae_tiling: bool = False, startup_timeout: float = 140.0) -> bool:
        if not self.is_available():
            return False

        if (
            self.is_running()
            and self._loaded_model == model_path
            and self._vae_tiling == vae_tiling
            and self._probe_ready(timeout=2.0)
        ):
            return True

        # Cleanly release VRAM from previous checkpoint before starting the new one
        self.stop()

        cmd = [
            SD_SERVER_EXE,
            "--listen-ip", self.host,
            "--listen-port", str(self.port),
            "-m", model_path,
            "--lora-model-dir", SD_LORA_DIR,
            "--lora-apply-mode", "at_runtime" if model_path.lower().endswith(".gguf") else "auto",
            "--backend", "diffusion=Vulkan0,te=Vulkan0,vae=Vulkan0",
            "--params-backend", "diffusion=Vulkan0,te=cpu,vae=Vulkan0",
            "--flash-attn", "off,diffusion=on",
            "--vae-tiling",
        ]

        creationflags = 0
        if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
            creationflags = subprocess.CREATE_NO_WINDOW

        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
        self._loaded_model = model_path
        self._vae_tiling = vae_tiling

        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                self.stop()
                return False
            if self._probe_ready(timeout=1.5):
                return True
            time.sleep(0.5)

        self.stop()
        return False

    def is_warm_for(self, model_path: str, vae_tiling: bool = False) -> bool:
        return (
            self.is_running()
            and self._loaded_model == model_path
            and self._vae_tiling == vae_tiling
        )

    def generate(
        self,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        steps: int,
        cfg_scale: float,
        seed: int,
        sampler_name: str,
        init_b64_raw: Optional[str] = None,
        denoising_strength: float = 0.80,
        lora_entries: Optional[List[Dict]] = None,
        batch_size: int = 1,
        timeout_s: float = 300.0,
    ) -> List[str]:
        is_img2img = bool(init_b64_raw)
        endpoint = "/sdapi/v1/img2img" if is_img2img else "/sdapi/v1/txt2img"
        bsz = max(1, min(4, int(batch_size)))
        payload: Dict = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "width": width,
            "height": height,
            "steps": steps,
            "cfg_scale": cfg_scale,
            "seed": seed,
            "sampler_name": sampler_name,
            "batch_size": bsz,
        }
        if lora_entries:
            payload["lora"] = lora_entries
        if is_img2img:
            payload["init_images"] = [init_b64_raw]
            payload["denoising_strength"] = denoising_strength

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{endpoint}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        parsed = json.loads(raw)
        images = parsed.get("images") or []
        if not images:
            raise RuntimeError(f"sd-server returned no images: {raw[:300]}")
        out: List[str] = []
        for b64_img in images:
            if not b64_img.startswith("data:image/"):
                b64_img = "data:image/png;base64," + b64_img
            out.append(b64_img)
        return out


_warm_sd = WarmSDServerManager()
atexit.register(_warm_sd.stop)


def sd_warm_server_status() -> Dict:
    st = _warm_sd.status()
    st["lora_dir"] = SD_LORA_DIR
    return st


def stop_warm_sd_server() -> None:
    """Cleanly stops warm sd-server.exe to release GTX 1050 Ti VRAM (e.g., before local LoRA training)."""
    with _SD_EXEC_LOCK:
        _warm_sd.stop()


def list_available_sd_loras() -> List[Dict]:
    """Scans SD_LORA_DIR for .safetensors LoRAs and classifies compatibility."""
    if not os.path.isdir(SD_LORA_DIR):
        return []
    out: List[Dict] = []
    for name in sorted(os.listdir(SD_LORA_DIR)):
        if not name.lower().endswith(".safetensors"):
            continue
        full = os.path.join(SD_LORA_DIR, name)
        if not os.path.isfile(full):
            continue
        size_mb = round(os.path.getsize(full) / (1024 * 1024), 1)
        # Skip huge full checkpoints accidentally placed in loras/ (> 1.5 GB)
        if size_mb > 1500.0:
            continue
        low = name.lower()
        if "sdxl" in low:
            compat = "sdxl"
        elif "flux" in low:
            compat = "flux"
        elif "wan" in low:
            compat = "wan"
        else:
            compat = "sd15"
        out.append({
            "name": name,
            "path": name,
            "full_path": full,
            "size_mb": size_mb,
            "compat": compat,
            "mtime": os.path.getmtime(full),
        })
    out.sort(key=lambda x: x["mtime"], reverse=True)
    return out


def resolve_lora_stack(
    prompt: str,
    loras: Optional[List[Dict]],
    rf_state: Dict,
    rf_lora_mix: bool = False,
) -> tuple[str, List[Dict]]:
    """
    Extracts any inline <lora:name:weight[:high]> tags from prompt (since sd-server.exe ignores
    inline tags by design), merges explicit UI LoRA entries, and optionally modulates multi-LoRA
    weights using live RT5370 orthogonal 3-band RF energies (Ch 1, Ch 6, Ch 11).
    """
    resolved: List[Dict] = []
    avail = {item["name"].lower(): item["name"] for item in list_available_sd_loras()}
    avail_stems = {os.path.splitext(item["name"])[0].lower(): item["name"] for item in list_available_sd_loras()}

    def _match_lora(raw_name: str) -> Optional[str]:
        key = os.path.basename(raw_name.strip()).lower()
        if key in avail:
            return avail[key]
        if key in avail_stems:
            return avail_stems[key]
        if (key + ".safetensors") in avail:
            return avail[key + ".safetensors"]
        return None

    def _sub(m: re.Match) -> str:
        matched = _match_lora(m.group(1))
        if matched:
            resolved.append({
                "path": matched,
                "multiplier": max(-2.0, min(2.0, float(m.group(2)))),
                "is_high_noise": bool(m.group(3)),
            })
        return ""

    clean_prompt = re.sub(r"\s+", " ", _LORA_TAG_RE.sub(_sub, prompt)).strip()

    for item in (loras or []):
        if not isinstance(item, dict):
            continue
        p = str(item.get("path") or "").strip()
        if not p:
            continue
        matched = _match_lora(p)
        if not matched:
            continue
        mult = max(-2.0, min(2.0, float(item.get("multiplier", 0.8))))
        if abs(mult) < 1e-4:
            continue
        resolved.append({
            "path": matched,
            "multiplier": round(mult, 3),
            "is_high_noise": bool(item.get("is_high_noise", False)),
        })

    # Optional RF 3-Band Live LoRA Weight Mixing (real linear algebra over RT5370 Ch1/Ch6/Ch11)
    if rf_lora_mix and len(resolved) >= 1:
        hb = rf_state.get("H_band") or [[0.8, 0.3, 0.4]]
        row0 = hb[0] if (isinstance(hb, list) and hb) else [0.8, 0.3, 0.4]
        bands = [float(row0[i]) if i < len(row0) else 0.3 for i in range(3)]
        b_max = max(bands) if bands else 1.0
        exps = [math.exp(1.6 * (b - b_max)) for b in bands]
        esum = sum(exps) + 1e-9
        weights = [e / esum for e in exps]
        n = len(resolved)
        for idx, entry in enumerate(resolved):
            band_w = weights[idx % 3]
            # Scale smoothly around user's base multiplier so 1 LoRA modulates ±25% and 2-3 LoRAs cross-fade!
            factor = (0.75 + 0.50 * band_w * 3.0 / max(1, min(3, n))) if n == 1 else (0.35 + 1.35 * band_w)
            entry["multiplier"] = round(max(0.05, min(1.35, entry["multiplier"] * factor)), 3)

    return clean_prompt, resolved


def available_sd_presets() -> List[Dict]:
    profs = available_sd_profiles()
    avail_ids = {p["id"] for p in profs}
    presets = [pr for pr in SD_PRESETS if pr["profile_id"] in avail_ids]
    seen_pids = {pr["profile_id"] for pr in presets}
    # Auto-expose instant presets for any freshly forged/proprietary visual GGUF or SafeTensors!
    for p in profs:
        if p["id"] not in seen_pids and (p["id"].startswith("custom:") or p["id"].startswith("prop:") or p.get("proprietary")):
            presets.append({
                "id": f"auto:{p['id']}",
                "label": f"{p['name'][:44]} (Auto-Loaded)",
                "profile_id": p["id"],
                "width": 512,
                "height": 512,
                "steps": int(p.get("default_steps", 8)),
                "cfg_scale": float(p.get("default_cfg", 5.5)),
                "rf_cfg_couple": 0.0,
                "use_rf_seed": True,
                "use_rf_wave_init": False,
                "rf_wave_strength": 0.80,
            })
            seen_pids.add(p["id"])
    return presets


def available_sd_profiles() -> List[Dict]:
    base = [p for p in SD_PROFILES if os.path.exists(p["model"])]
    seen_paths = {os.path.abspath(p["model"]).lower() for p in base}
    d_dir = data_dir()

    # 1. Dynamically discover any new proprietary visual GGUF / SafeTensors (>200 MB, non-LLM/TE)
    prop_dir = os.path.join(d_dir, "proprietary_models")
    if os.path.isdir(prop_dir):
        for fname in sorted(os.listdir(prop_dir), key=lambda f: os.path.getmtime(os.path.join(prop_dir, f)), reverse=True):
            low = fname.lower()
            if not (low.endswith(".safetensors") or low.endswith(".gguf")):
                continue
            if any(skip in low for skip in ("omnirf", "qwen", "llama", "-te-", "lora", "cvec")):
                continue
            full = os.path.join(prop_dir, fname)
            if not os.path.isfile(full) or os.path.getsize(full) < 200 * 1024 * 1024:
                continue
            if os.path.abspath(full).lower() in seen_paths:
                continue
            seen_paths.add(os.path.abspath(full).lower())
            is_turbo = ("art" in low) or ("turbo" in low)
            base.insert(0, {
                "id": f"prop:{fname}",
                "name": f"PROPRIETARY: {fname} ({'1-Step Turbo' if is_turbo else 'Custom Visual'})",
                "model": full,
                "default_steps": 1 if is_turbo else 8,
                "default_cfg": 1.0 if is_turbo else 5.5,
                "sampling_method": "euler_a",
                "proprietary": True,
            })

    # 2. Dynamically include any custom/forged .safetensors or .gguf checkpoints in jinxai_data/custom_models
    custom_dir = os.path.join(d_dir, "custom_models")
    if os.path.isdir(custom_dir):
        for fname in sorted(os.listdir(custom_dir), key=lambda f: os.path.getmtime(os.path.join(custom_dir, f)), reverse=True):
            low = fname.lower()
            if not (low.endswith(".safetensors") or low.endswith(".gguf")):
                continue
            full = os.path.join(custom_dir, fname)
            if not os.path.isfile(full) or os.path.getsize(full) < 10 * 1024 * 1024:
                continue
            if os.path.abspath(full).lower() in seen_paths:
                continue
            seen_paths.add(os.path.abspath(full).lower())
            tag = "GGUF · LoRA-Ready" if low.endswith(".gguf") else "Custom FP16"
            base.append({
                "id": f"custom:{fname}",
                "name": f"FORGED: {fname} ({tag})",
                "model": full,
                "default_steps": 4 if ("turbo" in low or "lcm" in low) else 10,
                "default_cfg": 1.0 if "turbo" in low else (1.8 if "lcm" in low else 7.0),
                "sampling_method": "lcm" if "lcm" in low else "euler_a",
            })
    return base


def sd_backend_ready() -> bool:
    return (os.path.exists(SD_SERVER_EXE) or os.path.exists(SD_CLI_EXE)) and len(available_sd_profiles()) > 0


def synthesize_rf_wave_field_png(rf_state: Dict, width: int, height: int, out_path: str) -> str:
    """
    Synthesizes a real 2D electromagnetic multipath interference pattern directly from
    live RT5370 emitter amplitudes, wavelengths (12.18-12.43 cm), and 3x3 H_band(t) eigenmodes.
    """
    emitters = rf_state.get("emitters") or []
    h_band = rf_state.get("H_band") or [[1.0, 0.2, 0.3], [0.8, 0.2, 0.2], [0.0, 0.0, 0.0]]

    # Normalized physical room coordinates (-0.5m .. +0.5m => ~8 wavelengths at 2.4 GHz)
    xs = np.linspace(-0.5, 0.5, width, dtype=np.float32)
    ys = np.linspace(-0.5, 0.5, height, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)

    field_re = np.zeros((height, width), dtype=np.float32)
    field_im = np.zeros((height, width), dtype=np.float32)

    if emitters:
        for idx, em in enumerate(emitters[:10]):
            rssi = float(em.get("rssi_dbm", -70.0))
            amp = 10.0 ** ((rssi + 80.0) / 20.0)
            lam_m = max(0.08, float(em.get("wavelength_cm", 12.3)) / 100.0)
            k = (2.0 * math.pi) / lam_m
            bssid = str(em.get("bssid", f"{idx}"))
            h_val = sum((i + 1) * ord(ch) for i, ch in enumerate(bssid))
            theta = (h_val % 360) * (math.pi / 180.0)
            tsf_phase = ((int(em.get("ap_tsf_us", idx * 137)) % 10000) / 10000.0) * 2.0 * math.pi

            phase = k * (X * math.cos(theta) + Y * math.sin(theta)) + tsf_phase
            field_re += amp * np.cos(phase)
            field_im += amp * np.sin(phase)
    else:
        field_re = np.cos(25.0 * X) + np.sin(25.0 * Y)

    intensity = np.sqrt(field_re ** 2 + field_im ** 2)
    imax = float(np.max(intensity))
    imin = float(np.min(intensity))
    norm = (intensity - imin) / (imax - imin + 1e-6)

    # Map the 3 orthogonal 2.4 GHz bands (Ch 1, Ch 6, Ch 11) cleanly into R, G, B spectral channels
    b0 = float(h_band[0][0]) if len(h_band) > 0 else 1.0
    b1 = float(h_band[0][1]) if len(h_band) > 0 else 0.3
    b2 = float(h_band[0][2]) if len(h_band) > 0 else 0.4
    bsum = b0 + b1 + b2 + 1e-6

    r = np.clip((0.35 + 0.65 * (b0 / bsum + 0.4)) * norm * 255.0, 0, 255).astype(np.uint8)
    g = np.clip((0.35 + 0.65 * (b1 / bsum + 0.3)) * (0.5 + 0.5 * np.sin(norm * math.pi)) * 255.0, 0, 255).astype(np.uint8)
    b = np.clip((0.35 + 0.65 * (b2 / bsum + 0.4)) * (1.0 - 0.5 * norm) * 255.0, 0, 255).astype(np.uint8)
    rgb = np.stack([r, g, b], axis=-1)

    if Image is not None:
        Image.fromarray(rgb, mode="RGB").save(out_path, format="PNG")
    else:
        import struct
        import zlib
        rows = [b"\x00" + rgb[y].tobytes() for y in range(height)]
        raw = b"".join(rows)
        def _chunk(tag: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
        png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b"")
        with open(out_path, "wb") as f:
            f.write(png)

    return out_path


def generate_rf_image(
    prompt: str,
    rf_state: Dict,
    profile_id: str = "sd15-turbo-1step",
    negative_prompt: str = "blurry, distorted, lowres, watermark",
    width: int = 512,
    height: int = 512,
    steps: Optional[int] = None,
    cfg_scale: Optional[float] = None,
    rf_cfg_couple: float = 0.0,
    use_rf_seed: bool = True,
    manual_seed: Optional[int] = None,
    use_rf_wave_init: bool = False,
    rf_wave_strength: float = 0.80,
    loras: Optional[List[Dict]] = None,
    rf_lora_mix: bool = False,
    auto_batch: bool = True,
    batch_count: Optional[int] = None,
    before_local_vram_hook=None,
    style_mode: str = "artistic",
) -> Dict:
    """
    Runs native stable-diffusion.cpp on Vulkan GTX 1050 Ti (persistent warm sd-server.exe
    with automatic sd-cli.exe fallback) coupled with live TP-Link RT5370 RF physics telemetry.
    """
    if not sd_backend_ready():
        raise FileNotFoundError(
            f"Neither sd-server.exe ({SD_SERVER_EXE}) nor sd-cli.exe ({SD_CLI_EXE}) was found, "
            "or no SD checkpoints exist in F:\\COMFYUI\\models\\checkpoints."
        )

    profiles = available_sd_profiles()
    profile = next((p for p in profiles if p["id"] == profile_id), None)
    if profile is None:
        profile = profiles[0]

    width = max(256, min(768, (int(width) // 64) * 64))
    height = max(256, min(768, (int(height) // 64) * 64))
    n_steps = max(1, min(30, int(steps if steps is not None else profile["default_steps"])))
    base_cfg = float(cfg_scale if cfg_scale is not None else profile["default_cfg"])
    clean_prompt, resolved_loras = resolve_lora_stack(prompt, loras, rf_state, rf_lora_mix=rf_lora_mix)
    if clean_prompt:
        prompt = clean_prompt
    prompt, negative_prompt, resolved_style_mode = enhance_image_prompts(prompt, negative_prompt, style_mode=style_mode)

    # 1. Physical RF Entropy Seed from RT5370 multipath + AP TSF jitter
    ent_hex = str(rf_state.get("entropy_hex") or "0")
    try:
        rf_seed_val = (int(ent_hex, 16) ^ int(time.time_ns() & 0xFFFF)) & 0x7FFFFFFF
    except ValueError:
        rf_seed_val = int(time.time()) & 0x7FFFFFFF
    if rf_seed_val == 0:
        rf_seed_val = 42

    final_seed = rf_seed_val if use_rf_seed else (int(manual_seed) if manual_seed is not None else 42)

    # 2. Live Analog Log-RSSI & Room Perturbation CFG Coupling
    # CRITICAL GUARD: For CFG-free distilled checkpoints (base_cfg <= 1.05, e.g. SD 1.5 Turbo),
    # keep eff_cfg strictly at 1.0 so unconditional CFG never activates and doubles UNet time!
    perturb_db = float(rf_state.get("perturbation_l2_db") or 0.0)
    log_gain = float(rf_state.get("analog_log_gain") or 1.0)
    if base_cfg <= 1.05:
        eff_cfg = 1.0
    else:
        cfg_mod = (
            1.0
            + float(rf_cfg_couple) * math.tanh(perturb_db / 10.0)
            + 0.05 * float(rf_cfg_couple) * (log_gain - 1.0)
        )
        eff_cfg = round(max(1.1, min(12.0, base_cfg * cfg_mod)), 3)

    # Step-aware dynamic timeout so 8-16 step non-distilled runs never fail at 180s
    per_step_budget = 28 if eff_cfg > 1.05 else 16
    dynamic_timeout = max(300, 120 + n_steps * per_step_budget)
    needs_vae_tiling = (width > 512 or height > 512)
    strength = max(0.35, min(0.95, float(rf_wave_strength)))

    run_id = uuid.uuid4().hex[:10]
    init_png = None
    init_b64 = None
    init_b64_raw = None

    # 3. Optional RF Wave-Field Init-Image (turns live 2.4 GHz room interference into img2img seed canvas)
    if use_rf_wave_init:
        init_png = os.path.join(SD_OUTPUT_DIR, f"jinxai_rf_wave_{run_id}.png")
        synthesize_rf_wave_field_png(rf_state, width, height, init_png)
        with open(init_png, "rb") as f:
            init_b64_raw = base64.b64encode(f.read()).decode("ascii")
        init_b64 = "data:image/png;base64," + init_b64_raw

    execution_mode = "sd-cli"
    cloud_error: Optional[str] = None
    img_b64: Optional[str] = None
    out_png = os.path.join(SD_OUTPUT_DIR, f"jinxai_rf_sd_{run_id}.png")

    # Optional GCloud / cGPU cloud acceleration router
    try:
        from jinxai_core.cloud_accel import cloud_accel
    except Exception:
        cloud_accel = None

    with _SD_EXEC_LOCK:
        t0 = time.perf_counter()
        was_warm = _warm_sd.is_warm_for(profile["model"], vae_tiling=needs_vae_tiling)
        # VRAM-safe auto-batch planner for 4 GB GTX 1050 Ti:
        #   - Cold boot: render 1 image first for minimal TTFI while warming VRAM.
        #   - Warm server + auto_batch: automatically emit 2 fast variants at 512px (4 at <=384px)
        #     amortizing CLIP + LoRA application + boosting Vulkan GPU occupancy!
        if batch_count is not None and int(batch_count) >= 1:
            target_variants = max(1, min(4, int(batch_count)))
            auto_batched = False
        elif auto_batch and was_warm:
            target_variants = 4 if max(width, height) <= 384 else 2
            auto_batched = True
        else:
            target_variants = 1
            auto_batched = False

        # With 4 GB VRAM arbitration (LLM parked during local SD), GTX 1050 Ti has ~3.5 GB clean VRAM:
        # batch_size=2 at 512px (and up to 4 at <=384px) fits cleanly with --flash-attn + --vae-tiling!
        safe_vram_chunk = 4 if max(width, height) <= 384 else 2
        variants_out: List[Dict] = []

        # Tier-1 First Mode: GCloud / cGPU primary when operator selects gcloud_cgpu_first
        if cloud_accel is not None and cloud_accel.mode == "gcloud_cgpu_first" and cloud_accel.has_cloud_sd():
            try:
                cloud_n = max(1, min(4, int(batch_count))) if batch_count else (2 if auto_batch else 1)
                for vi in range(cloud_n):
                    v_seed = (final_seed + vi * 7919) & 0x7FFFFFFF
                    c_img, execution_mode = cloud_accel.generate_cloud_sd_image(
                        prompt=prompt,
                        negative_prompt=negative_prompt,
                        width=width,
                        height=height,
                        steps=n_steps,
                        cfg_scale=eff_cfg,
                        seed=v_seed,
                        sampler_name=profile["sampling_method"],
                        init_b64_raw=init_b64_raw,
                        denoising_strength=strength,
                    )
                    variants_out.append({"index": vi, "seed": v_seed, "image_data_url": c_img})
                img_b64 = variants_out[0]["image_data_url"]
            except Exception as c_exc:
                cloud_error = str(c_exc)[:220]
                variants_out = []
                img_b64 = None

        # Primary local path: Warm persistent Vulkan sd-server.exe with VRAM arbitration + chunked batching!
        if img_b64 is None and _warm_sd.is_available():
            try:
                if before_local_vram_hook is not None:
                    before_local_vram_hook()
                if _warm_sd.ensure_loaded(profile["model"], vae_tiling=needs_vae_tiling):
                    rem = target_variants
                    chunk_idx = 0
                    while rem > 0:
                        chunk_bsz = min(rem, safe_vram_chunk)
                        chunk_seed = (final_seed + chunk_idx * 104729) & 0x7FFFFFFF
                        batch_imgs = _warm_sd.generate(
                            prompt=prompt,
                            negative_prompt=negative_prompt,
                            width=width,
                            height=height,
                            steps=n_steps,
                            cfg_scale=eff_cfg,
                            seed=chunk_seed,
                            sampler_name=profile["sampling_method"],
                            init_b64_raw=init_b64_raw,
                            denoising_strength=strength,
                            lora_entries=resolved_loras,
                            batch_size=chunk_bsz,
                            timeout_s=float(dynamic_timeout * max(1, chunk_bsz)),
                        )
                        for bi, b_url in enumerate(batch_imgs):
                            variants_out.append({
                                "index": len(variants_out),
                                "seed": (chunk_seed + bi) & 0x7FFFFFFF,
                                "image_data_url": b_url,
                            })
                        rem -= len(batch_imgs)
                        chunk_idx += 1
                    img_b64 = variants_out[0]["image_data_url"]
                    execution_mode = "warm-sd-server-batch" if len(variants_out) > 1 else "warm-sd-server"
            except Exception:
                # Gracefully stop any stuck server before falling back to sd-cli
                _warm_sd.stop()
                variants_out = []
                img_b64 = None

        # Local fallback path: direct Vulkan sd-cli.exe subprocess with step-aware dynamic timeout
        local_err: Optional[Exception] = None
        if img_b64 is None and os.path.exists(SD_CLI_EXE):
            if before_local_vram_hook is not None:
                try:
                    before_local_vram_hook()
                except Exception:
                    pass
            cli_prompt = prompt
            if resolved_loras:
                tags = " ".join(f"<lora:{os.path.splitext(l['path'])[0]}:{l['multiplier']}>" for l in resolved_loras)
                cli_prompt = f"{prompt} {tags}".strip()
            cmd = [
                SD_CLI_EXE,
                "-m", profile["model"],
                "--lora-model-dir", SD_LORA_DIR,
                "--backend", "diffusion=Vulkan0,te=Vulkan0,vae=Vulkan0",
                "--params-backend", "diffusion=Vulkan0,te=cpu,vae=Vulkan0",
                "--flash-attn", "off,diffusion=on",
                "--vae-tiling",
                "-p", cli_prompt,
                "-n", negative_prompt,
                "-W", str(width),
                "-H", str(height),
                "--steps", str(n_steps),
                "--cfg-scale", f"{eff_cfg:.3f}",
                "--sampling-method", profile["sampling_method"],
                "-s", str(final_seed),
                "-o", out_png,
            ]
            if init_png:
                cmd += ["-i", init_png, "--strength", f"{strength:.2f}"]

            try:
                proc = subprocess.run(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=dynamic_timeout,
                )
                if proc.returncode == 0 and os.path.exists(out_png):
                    with open(out_png, "rb") as f:
                        img_b64 = "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")
                    execution_mode = "sd-cli"
                else:
                    err = (proc.stderr or proc.stdout or "sd-cli failed")[-800:]
                    local_err = RuntimeError(f"sd-cli exited {proc.returncode}: {err}")
            except subprocess.TimeoutExpired as exc:
                local_err = TimeoutError(
                    f"Stable Diffusion timed out after {dynamic_timeout}s "
                    f"({profile['id']}, {n_steps} steps, CFG {eff_cfg}). "
                    "Tip: select 'Turbo 1-Step' or configure GCloud/cGPU fallback in Advanced Mode."
                )

        # Automatic GCloud / cGPU Fallback if local Vulkan failed or timed out!
        if img_b64 is None and cloud_accel is not None and cloud_accel.mode != "local_only" and cloud_accel.has_cloud_sd():
            try:
                img_b64, execution_mode = cloud_accel.generate_cloud_sd_image(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    width=width,
                    height=height,
                    steps=n_steps,
                    cfg_scale=eff_cfg,
                    seed=final_seed,
                    sampler_name=profile["sampling_method"],
                    init_b64_raw=init_b64_raw,
                    denoising_strength=strength,
                )
            except Exception as cloud_exc:
                raise RuntimeError(f"Local SD failed ({local_err}) AND GCloud/cGPU fallback failed ({cloud_exc})") from cloud_exc

        if img_b64 is None:
            raise local_err or FileNotFoundError(f"sd-cli.exe not found at {SD_CLI_EXE}")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Clean up temp files after reading into memory
    for tmp in (out_png, init_png):
        if tmp and os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass

    if not variants_out and img_b64:
        variants_out = [{"index": 0, "seed": final_seed, "image_data_url": img_b64}]

    return {
        "image_data_url": img_b64,
        "images": variants_out,
        "batch_count": len(variants_out),
        "auto_batched": auto_batched,
        "was_warm": was_warm,
        "ms_per_image": round(elapsed_ms / max(1, len(variants_out)), 1),
        "rf_wave_init_url": init_b64,
        "execution_mode": execution_mode,
        "cloud_error": cloud_error,
        "profile_id": profile["id"],
        "profile_name": profile["name"],
        "width": width,
        "height": height,
        "steps": n_steps,
        "base_cfg": base_cfg,
        "effective_cfg": eff_cfg,
        "seed": final_seed,
        "rf_entropy_hex": ent_hex,
        "used_rf_seed": use_rf_seed,
        "used_rf_wave_init": use_rf_wave_init,
        "elapsed_ms": round(elapsed_ms, 1),
        "rf_sweep_seq": rf_state.get("sweep_seq", 0),
        "rf_peak_dbm": rf_state.get("primary_rssi_dbm", 0.0),
        "rf_perturb_db": perturb_db,
        "applied_loras": resolved_loras,
        "rf_lora_mix": bool(rf_lora_mix),
        "style_mode": resolved_style_mode,
        "enhanced_prompt": prompt,
        "effective_negative_prompt": negative_prompt,
    }
