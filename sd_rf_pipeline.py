"""
sd_rf_pipeline.py — Stable Diffusion × TP-Link RT5370 RF Physics Pipeline for JINXAI RF COMPUTE.

Couples live RT5370 2.4 GHz RF measurements from ggml-rf into native stable-diffusion.cpp (sd-cli.exe,
Vulkan GTX 1050 Ti accelerated):
  1. True Physical RF Noise Seeding: seeds diffusion latent z_T from live hardware-whitened
     RT5370 multipath + AP TSF timing jitter (entropy_hex).
  2. Analog Log-RSSI & Perturbation CFG Coupling: modulates CFG scale smoothly using live
     3D room perturbation ||Delta_H||_2 and analog log-RSSI gain.
  3. RF Wave-Field Init-Image Mode (img2img): synthesizes a real 2D electromagnetic wave
     superposition canvas I(x, y) = |sum_m a_m * exp(i (k_m · r + phi_m))|^2 directly from
     the live RT5370 emitters (frequencies, wavelengths, H_band) and feeds it into Stable Diffusion
     as the physical starting wave-field to denoise!
"""

from __future__ import annotations

import base64
import math
import os
import subprocess
import tempfile
import time
import uuid
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from PIL import Image
except ImportError:
    Image = None

SD_CLI_EXE = os.environ.get(
    "JINXAI_SD_CLI_EXE",
    r"D:\llama.cpp\stable-diffusion.cpp\build-vk-ninja\bin\sd-cli.exe",
)

SD_OUTPUT_DIR = os.path.join(tempfile.gettempdir(), "jinxai_rf_compute_sd")
os.makedirs(SD_OUTPUT_DIR, exist_ok=True)

SD_PROFILES = [
    {
        "id": "sd15-turbo-1step",
        "name": "SD 1.5 Turbo (1-Step Ultra-Fast, Vulkan)",
        "model": os.environ.get(
            "JINXAI_SD_MODEL_TURBO",
            r"F:\COMFYUI\models\checkpoints\sd15-fp16-turbosd-1step_baked.safetensors",
        ),
        "default_steps": 1,
        "default_cfg": 1.0,
        "sampling_method": "euler_a",
    },
    {
        "id": "sd15-lcm-4step",
        "name": "SD 1.5 LCM Baked (Fast 4-Step, Vulkan)",
        "model": r"F:\COMFYUI\models\checkpoints\sd15-fp16-lcm_baked.safetensors",
        "default_steps": 4,
        "default_cfg": 1.8,
        "sampling_method": "lcm",
    },
    {
        "id": "sd15-base",
        "name": "SD 1.5 Pruned FP16 (Quality 16-Step, Vulkan)",
        "model": r"F:\COMFYUI\models\checkpoints\v1-5-pruned-emaonly-fp16.safetensors",
        "default_steps": 16,
        "default_cfg": 7.0,
        "sampling_method": "euler_a",
    },
]

SD_PRESETS = [
    {
        "id": "turbo-fast",
        "label": "Turbo 1-Step (512 · Fastest)",
        "profile_id": "sd15-turbo-1step",
        "width": 512,
        "height": 512,
        "steps": 1,
        "cfg_scale": 1.0,
        "rf_cfg_couple": 0.0,
        "use_rf_seed": True,
        "use_rf_wave_init": False,
        "rf_wave_strength": 0.80,
    },
    {
        "id": "rf-wave-art",
        "label": "RF Wave Art (2.4 GHz img2img)",
        "profile_id": "sd15-turbo-1step",
        "width": 512,
        "height": 512,
        "steps": 2,
        "cfg_scale": 1.0,
        "rf_cfg_couple": 0.0,
        "use_rf_seed": True,
        "use_rf_wave_init": True,
        "rf_wave_strength": 0.82,
    },
    {
        "id": "lcm-balanced",
        "label": "LCM Balanced (4-Step 512)",
        "profile_id": "sd15-lcm-4step",
        "width": 512,
        "height": 512,
        "steps": 4,
        "cfg_scale": 1.8,
        "rf_cfg_couple": 0.15,
        "use_rf_seed": True,
        "use_rf_wave_init": False,
        "rf_wave_strength": 0.80,
    },
    {
        "id": "quick-384",
        "label": "Ultra-Fast Preview (384 · 1-Step)",
        "profile_id": "sd15-turbo-1step",
        "width": 384,
        "height": 384,
        "steps": 1,
        "cfg_scale": 1.0,
        "rf_cfg_couple": 0.0,
        "use_rf_seed": True,
        "use_rf_wave_init": False,
        "rf_wave_strength": 0.80,
    },
    {
        "id": "high-detail",
        "label": "High Detail (16-Step 512)",
        "profile_id": "sd15-base",
        "width": 512,
        "height": 512,
        "steps": 16,
        "cfg_scale": 7.0,
        "rf_cfg_couple": 0.15,
        "use_rf_seed": True,
        "use_rf_wave_init": False,
        "rf_wave_strength": 0.80,
    },
]


def available_sd_presets() -> List[Dict]:
    avail_ids = {p["id"] for p in available_sd_profiles()}
    return [pr for pr in SD_PRESETS if pr["profile_id"] in avail_ids]


def available_sd_profiles() -> List[Dict]:
    return [p for p in SD_PROFILES if os.path.exists(p["model"])]


def sd_backend_ready() -> bool:
    return os.path.exists(SD_CLI_EXE) and len(available_sd_profiles()) > 0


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
            # Deterministic spatial angle derived from BSSID + channel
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
        # Zero-dependency fallback PNG writer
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
    rf_cfg_couple: float = 0.15,
    use_rf_seed: bool = True,
    manual_seed: Optional[int] = None,
    use_rf_wave_init: bool = False,
    rf_wave_strength: float = 0.80,
) -> Dict:
    """
    Runs native stable-diffusion.cpp (sd-cli.exe on Vulkan GTX 1050 Ti) coupled with
    live TP-Link RT5370 RF physics telemetry.
    """
    if not os.path.exists(SD_CLI_EXE):
        raise FileNotFoundError(f"sd-cli.exe not found at {SD_CLI_EXE}")

    profiles = available_sd_profiles()
    profile = next((p for p in profiles if p["id"] == profile_id), None)
    if profile is None:
        if not profiles:
            raise FileNotFoundError("No Stable Diffusion checkpoints found in F:\\COMFYUI\\models\\checkpoints")
        profile = profiles[0]

    width = max(256, min(768, (int(width) // 64) * 64))
    height = max(256, min(768, (int(height) // 64) * 64))
    n_steps = max(1, min(30, int(steps if steps is not None else profile["default_steps"])))
    base_cfg = float(cfg_scale if cfg_scale is not None else profile["default_cfg"])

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
    perturb_db = float(rf_state.get("perturbation_l2_db") or 0.0)
    log_gain = float(rf_state.get("analog_log_gain") or 1.0)
    cfg_mod = 1.0 + float(rf_cfg_couple) * math.tanh(perturb_db / 10.0) + 0.05 * float(rf_cfg_couple) * (log_gain - 1.0)
    eff_cfg = round(max(1.0, min(12.0, base_cfg * cfg_mod)), 3)

    run_id = uuid.uuid4().hex[:10]
    out_png = os.path.join(SD_OUTPUT_DIR, f"jinxai_rf_sd_{run_id}.png")
    init_png = None
    init_b64 = None

    cmd = [
        SD_CLI_EXE,
        "-m", profile["model"],
        "--backend", "diffusion=Vulkan0,te=Vulkan0,vae=Vulkan0",
        "--params-backend", "diffusion=Vulkan0,te=cpu,vae=Vulkan0",
        "-p", prompt,
        "-n", negative_prompt,
        "-W", str(width),
        "-H", str(height),
        "--steps", str(n_steps),
        "--cfg-scale", f"{eff_cfg:.3f}",
        "--sampling-method", profile["sampling_method"],
        "-s", str(final_seed),
        "-o", out_png,
    ]
    if width > 512 or height > 512:
        cmd.append("--vae-tiling")

    # 3. Optional RF Wave-Field Init-Image (turns live 2.4 GHz room interference into img2img seed canvas)
    if use_rf_wave_init:
        init_png = os.path.join(SD_OUTPUT_DIR, f"jinxai_rf_wave_{run_id}.png")
        synthesize_rf_wave_field_png(rf_state, width, height, init_png)
        strength = max(0.35, min(0.95, float(rf_wave_strength)))
        cmd += ["-i", init_png, "--strength", f"{strength:.2f}"]
        with open(init_png, "rb") as f:
            init_b64 = "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if proc.returncode != 0 or not os.path.exists(out_png):
        err = (proc.stderr or proc.stdout or "sd-cli failed")[-800:]
        raise RuntimeError(f"sd-cli exited {proc.returncode}: {err}")

    with open(out_png, "rb") as f:
        img_b64 = "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")

    # Clean up temp files after reading into memory
    for tmp in (out_png, init_png):
        if tmp and os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass

    return {
        "image_data_url": img_b64,
        "rf_wave_init_url": init_b64,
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
    }
