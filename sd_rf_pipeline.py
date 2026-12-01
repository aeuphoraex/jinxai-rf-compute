"""
sd_rf_pipeline.py — Stable Diffusion × TP-Link RT5370 RF Physics Pipeline for JINXAI RF COMPUTE.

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

SD_CLI_EXE = os.environ.get(
    "JINXAI_SD_CLI_EXE",
    r"D:\llama.cpp\stable-diffusion.cpp\build-vk-ninja\bin\sd-cli.exe",
)
SD_SERVER_EXE = os.environ.get(
    "JINXAI_SD_SERVER_EXE",
    r"D:\llama.cpp\stable-diffusion.cpp\build-vk-ninja\bin\sd-server.exe",
)
SD_SERVER_HOST = os.environ.get("JINXAI_SD_SERVER_HOST", "127.0.0.1")
SD_SERVER_PORT = int(os.environ.get("JINXAI_SD_SERVER_PORT", "8913"))
SD_USE_WARM_SERVER = os.environ.get("JINXAI_SD_USE_WARM_SERVER", "1").strip() not in ("0", "false", "False")

SD_OUTPUT_DIR = os.path.join(tempfile.gettempdir(), "jinxai_rf_compute_sd")
os.makedirs(SD_OUTPUT_DIR, exist_ok=True)

_SD_EXEC_LOCK = threading.Lock()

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
        "name": "SD 1.5 Pruned FP16 (Quality 12-Step, Vulkan)",
        "model": r"F:\COMFYUI\models\checkpoints\v1-5-pruned-emaonly-fp16.safetensors",
        "default_steps": 12,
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
        "label": "High Detail (12-Step 512)",
        "profile_id": "sd15-base",
        "width": 512,
        "height": 512,
        "steps": 12,
        "cfg_scale": 7.0,
        "rf_cfg_couple": 0.15,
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
            "--backend", "diffusion=Vulkan0,te=Vulkan0,vae=Vulkan0",
            "--params-backend", "diffusion=Vulkan0,te=cpu,vae=Vulkan0",
        ]
        if vae_tiling:
            cmd.append("--vae-tiling")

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
        timeout_s: float = 300.0,
    ) -> str:
        is_img2img = bool(init_b64_raw)
        endpoint = "/sdapi/v1/img2img" if is_img2img else "/sdapi/v1/txt2img"
        payload: Dict = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "width": width,
            "height": height,
            "steps": steps,
            "cfg_scale": cfg_scale,
            "seed": seed,
            "sampler_name": sampler_name,
            "batch_size": 1,
        }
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
        b64_img = images[0]
        if not b64_img.startswith("data:image/"):
            b64_img = "data:image/png;base64," + b64_img
        return b64_img


_warm_sd = WarmSDServerManager()
atexit.register(_warm_sd.stop)


def sd_warm_server_status() -> Dict:
    return _warm_sd.status()


def available_sd_presets() -> List[Dict]:
    avail_ids = {p["id"] for p in available_sd_profiles()}
    return [pr for pr in SD_PRESETS if pr["profile_id"] in avail_ids]


def available_sd_profiles() -> List[Dict]:
    return [p for p in SD_PROFILES if os.path.exists(p["model"])]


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

        # Tier-1 First Mode: GCloud / cGPU primary when operator selects gcloud_cgpu_first
        if cloud_accel is not None and cloud_accel.mode == "gcloud_cgpu_first" and cloud_accel.has_cloud_sd():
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
            except Exception as c_exc:
                cloud_error = str(c_exc)[:220]
                img_b64 = None

        # Primary local path: Warm persistent Vulkan sd-server.exe (0s checkpoint reload on repeat calls!)
        if img_b64 is None and _warm_sd.is_available():
            try:
                if _warm_sd.ensure_loaded(profile["model"], vae_tiling=needs_vae_tiling):
                    img_b64 = _warm_sd.generate(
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
                        timeout_s=float(dynamic_timeout),
                    )
                    execution_mode = "warm-sd-server"
            except Exception:
                # Gracefully stop any stuck server before falling back to sd-cli
                _warm_sd.stop()
                img_b64 = None

        # Local fallback path: direct Vulkan sd-cli.exe subprocess with step-aware dynamic timeout
        local_err: Optional[Exception] = None
        if img_b64 is None and os.path.exists(SD_CLI_EXE):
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
            if needs_vae_tiling:
                cmd.append("--vae-tiling")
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

    return {
        "image_data_url": img_b64,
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
    }
