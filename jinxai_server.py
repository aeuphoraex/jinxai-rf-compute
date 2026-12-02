"""
jinxai_server.py — JINXAI RF-AI COMPUTE SYSTEM Official Localhost WebUI Server.

Drives the native C++ llama.cpp + ggml-rf (TP-Link RT5370) + mtmd (Qwen2-VL / Qwen2.5-VL)
pipeline in hot --daemon mode with real-time Server-Sent Events (SSE) token streaming,
multimodal image input, Basic/Advanced WebUI modes, and live RF physics telemetry.

SAFETY: Strictly read-only wlanapi.dll sweeps on Wi-Fi 2 (RT5370); never touches Ethernet.
Binds strictly to 127.0.0.1:8912 by default.
"""

from __future__ import annotations

import atexit
import base64
import io
import json
import os
import re
import subprocess
import tempfile
import threading
import uuid
from typing import Dict, Generator, List, Optional

from flask import Flask, Response, jsonify, request, send_file, send_from_directory, stream_with_context

from sd_rf_pipeline import (
    available_sd_presets,
    available_sd_profiles,
    generate_rf_image,
    list_available_sd_loras,
    sd_backend_ready,
    sd_warm_server_status,
    stop_warm_sd_server,
)
from jinxai_core.cloud_accel import cloud_accel
from jinxai_core.cvec_studio import CVEC_PRESETS, cvec_studio, list_control_vectors, list_text_gguf_loras
from jinxai_core.gguf_swapper import gguf_swapper
from jinxai_core.guardrails import evaluate_action, list_guardrail_rules
from jinxai_core.lora_studio import lora_studio
from jinxai_core.memory_os import memory_os
from jinxai_core.predictive_engineer import predictive_engineer, scan_project_ast
from jinxai_core.surgical_forge import inspect_model_header, list_custom_models, surgical_forge
from jinxai_core.omni_engine import (
    MCP_TOOL_CATALOG,
    fetch_web_dom,
    handle_mcp_rpc,
    omni_store,
    run_codeact_sandbox,
    run_multi_agent_pipeline,
)
from jinxai_core.runtime_paths import app_root, data_dir, is_frozen, resolve_model_path, resolve_path, static_dir
from jinxai_core.session_log import session_log

try:
    from PIL import Image  # optional, used for WebP/RGBA -> clean RGB PNG conversion
except ImportError:
    Image = None

BASE_DIR = app_root()
STATIC_DIR = static_dir()
UPLOAD_DIR = os.path.join(tempfile.gettempdir(), "jinxai_rf_compute_uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

_VK_PIPELINE_EXE = r"D:\llama.cpp\build-rf-vk-ninja\bin\llama-rf-pipeline.exe"
_CPU_PIPELINE_EXE = r"D:\llama.cpp\build-rf-ninja\bin\llama-rf-pipeline.exe"
PIPELINE_EXE = resolve_path(
    "JINXAI_RF_PIPELINE_EXE",
    [
        os.path.join("jinxai_data", "proprietary_models", "llama-rf-pipeline.exe"),
        os.path.join("bin", "llama-rf-pipeline.exe"),
        "llama-rf-pipeline.exe",
    ],
    [_VK_PIPELINE_EXE, _CPU_PIPELINE_EXE],
)
VISION_MAX_SIDE = int(os.environ.get("JINXAI_VISION_MAX_SIDE", "336"))

_PROPRIETARY_OMNIRF_GGUF = resolve_model_path(
    "JINXAI_OMNIRF_MODEL",
    [
        os.path.join("jinxai_data", "proprietary_models", "JINXAI-RF-AI-Compute-System-OmniRF-2B-Q4_K_M.gguf"),
        os.path.join("jinxai_data", "proprietary_models", "JINXAI-OmniRF-2B-Q4_K_M.gguf"),
        os.path.join("models", "JINXAI-RF-AI-Compute-System-OmniRF-2B-Q4_K_M.gguf"),
        os.path.join("models", "JINXAI-OmniRF-2B-Q4_K_M.gguf"),
    ],
    os.path.join(data_dir(), "proprietary_models", "JINXAI-RF-AI-Compute-System-OmniRF-2B-Q4_K_M.gguf"),
)
_PROPRIETARY_OMNIRF_8B_GGUF = resolve_model_path(
    "JINXAI_OMNIRF_8B_MODEL",
    [
        os.path.join("jinxai_data", "proprietary_models", "JINXAI-RF-AI-Compute-System-OmniRF-8B-Q3_K_M.gguf"),
        os.path.join("jinxai_data", "proprietary_models", "JINXAI-RF-AI-Compute-System-OmniRF-8B-Q4_K_M.gguf"),
        os.path.join("jinxai_data", "proprietary_models", "JINXAI-OmniRF-8B-Q3_K_M.gguf"),
        os.path.join("jinxai_data", "proprietary_models", "JINXAI-OmniRF-8B-Q4_K_M.gguf"),
    ],
    os.path.join(data_dir(), "proprietary_models", "JINXAI-RF-AI-Compute-System-OmniRF-8B-Q3_K_M.gguf"),
)
_MMPROJ_2B = resolve_model_path(
    "JINXAI_RF_MMPROJ",
    [
        os.path.join("jinxai_data", "proprietary_models", "JINXAI-RF-AI-Compute-System-Vision-mmproj-Q8_0.gguf"),
        os.path.join("jinxai_data", "proprietary_models", "mmproj-Qwen2-VL-2B-Instruct-Q8_0.gguf"),
        os.path.join("models", "mmproj-Qwen2-VL-2B-Instruct-Q8_0.gguf"),
    ],
    os.path.join(data_dir(), "proprietary_models", "JINXAI-RF-AI-Compute-System-Vision-mmproj-Q8_0.gguf"),
)

MODEL_PROFILES = [
    {
        "id": "jinxai-omnirf-2b",
        "name": "JINXAI RF-AI Compute System · OmniRF 2B v1 [Proprietary GGUF · 52 tok/s · Vision + RF0]",
        "model": _PROPRIETARY_OMNIRF_GGUF,
        "mmproj": _MMPROJ_2B,
        "ngl": int(os.environ.get("JINXAI_NGL_2B", "29")),
        "proprietary": True,
    },
    {
        "id": "jinxai-omnirf-8b",
        "name": "JINXAI RF-AI Compute System · OmniRF 8B v1 [Proprietary English-Pruned · Qwen+DeepSeek · RF0]",
        "model": _PROPRIETARY_OMNIRF_8B_GGUF,
        "mmproj": "",
        "ngl": int(os.environ.get("JINXAI_NGL_8B", "10")),
        "proprietary": True,
    },
    {
        "id": "jinxai-coder-1.5b",
        "name": "JINXAI RF-AI Compute System · Coder 1.5B [AST · G3 Red-Proof · Diff]",
        "model": os.path.join(data_dir(), "proprietary_models", "JINXAI-RF-AI-Compute-System-Coder-1.5B-Q4_K_M.gguf"),
        "mmproj": "",
        "ngl": 29,
        "proprietary": True,
    },
    {
        "id": "jinxai-router-0.5b",
        "name": "JINXAI RF-AI Compute System · Router 0.5B [L0 Micro-Cortex · 120 tok/s]",
        "model": os.path.join(data_dir(), "proprietary_models", "JINXAI-RF-AI-Compute-System-Router-0.5B-Q4_K_M.gguf"),
        "mmproj": "",
        "ngl": 29,
        "proprietary": True,
    },
    {
        "id": "jinxai-omnirf-1.5b-v2",
        "name": "JINXAI RF-AI Compute System · OmniRF 1.5B v2 [12D Aware · Citations · EOM]",
        "model": os.path.join(data_dir(), "proprietary_models", "JINXAI-RF-AI-Compute-System-OmniRF-1.5B-v2-Q4_K_M.gguf"),
        "mmproj": "",
        "ngl": 29,
        "proprietary": True,
    },
    {
        "id": "jinxai-omnirf-fp32",
        "name": "JINXAI RF-AI Compute System · OmniRF 0.5B Pure FP32 [Zero-Quant IEEE-754 · 4GB VRAM]",
        "model": os.path.join(data_dir(), "proprietary_models", "JINXAI-RF-AI-Compute-System-OmniRF-0.5B-FP32.gguf"),
        "mmproj": "",
        "ngl": 29,
        "proprietary": True,
    },
    {
        "id": "qwen2-vl-2b",
        "name": "Qwen2-VL 2B Instruct (Base Fallback · Vulkan + Vision + RF)",
        "model": resolve_model_path(
            "JINXAI_RF_MODEL",
            [
                os.path.join("models", "Qwen2-VL-2B-Instruct-Q4_K_M.gguf"),
                os.path.join("models", "llm", "Qwen2-VL-2B-Instruct-Q4_K_M.gguf"),
            ],
            r"F:\models\Qwen2-VL-2B-Instruct-Q4_K_M.gguf",
        ),
        "mmproj": _MMPROJ_2B,
        "ngl": int(os.environ.get("JINXAI_NGL_2B", "29")),
    },
    {
        "id": "qwen25-vl-3b",
        "name": "Qwen2.5-VL 3B Instruct (Vulkan Hybrid + Vision + RF)",
        "model": resolve_model_path(
            "JINXAI_RF_MODEL_3B",
            [
                os.path.join("models", "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"),
                os.path.join("models", "llm", "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"),
            ],
            r"F:\Qwen2.5-VL-3B-Instruct-GGUF\Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
        ),
        "mmproj": resolve_model_path(
            "JINXAI_RF_MMPROJ_3B",
            [
                os.path.join("models", "mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf"),
                os.path.join("models", "llm", "mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf"),
            ],
            r"F:\Qwen2.5-VL-3B-Instruct-GGUF\mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf",
        ),
        "ngl": int(os.environ.get("JINXAI_NGL_3B", "24")),
    },
]

app = Flask(__name__, static_folder=STATIC_DIR)


def _escape_for_daemon(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace("\r", "\\r")
        .replace("\n", "\\n")
        .replace("\t", "\\t")
    )


def _save_data_url_image(data_url: str) -> str:
    """Decodes a base64 data URL (data:image/...;base64,...) to a clean local PNG/JPG file."""
    if "," in data_url:
        header, b64 = data_url.split(",", 1)
    else:
        header, b64 = "data:image/png;base64", data_url
    raw = base64.b64decode(b64)

    ext = ".png"
    if "jpeg" in header or "jpg" in header:
        ext = ".jpg"
    elif "webp" in header:
        ext = ".webp"

    fname = os.path.join(UPLOAD_DIR, f"img_{uuid.uuid4().hex}{ext}")
    if Image is not None:
        try:
            img = Image.open(io.BytesIO(raw))
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            # P-THR-03: Adaptive 336px Lanczos pre-resize cuts 512x512 Vision TTFT by 55-70%
            max_side = VISION_MAX_SIDE
            if max(img.size) > max_side:
                resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.BICUBIC)
                img.thumbnail((max_side, max_side), resample)
            out_path = os.path.join(UPLOAD_DIR, f"img_{uuid.uuid4().hex}.png")
            img.save(out_path, format="PNG")
            return out_path
        except Exception:
            pass

    with open(fname, "wb") as f:
        f.write(raw)
    return fname


class JinxAIRFDaemon:
    def __init__(self, profile: Dict, n_ctx: int = 4096, n_threads: int = 4):
        self.profile = dict(profile)
        self.n_ctx = n_ctx
        self.n_threads = n_threads
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._ready = False
        self._vision_ready = False
        self._last_rf: Dict = {}
        self._stderr_lines: List[str] = []

    def start(self, profile: Optional[Dict] = None) -> None:
        with self._lock:
            if profile is not None:
                self.profile = dict(profile)
            self._stop_locked()

            model_path = self.profile["model"]
            mmproj_path = self.profile.get("mmproj") or ""

            exe_path = os.environ.get(
                "JINXAI_RF_PIPELINE_EXE",
                _VK_PIPELINE_EXE if os.path.exists(_VK_PIPELINE_EXE) else _CPU_PIPELINE_EXE,
            )
            if not os.path.exists(exe_path):
                raise FileNotFoundError(f"Missing native binary: {exe_path}")
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Missing GGUF model: {model_path}")

            ngl = int(self.profile.get("ngl", 0)) if os.path.exists(_VK_PIPELINE_EXE) else 0
            cmd = [
                exe_path,
                "--daemon",
                "-m", model_path,
                "-c", str(self.n_ctx),
                "-t", str(self.n_threads),
                "-ngl", str(ngl),
                "--flash-attn",
                "--kv-q8",
            ]
            if mmproj_path and os.path.exists(mmproj_path):
                cmd += ["--mmproj", mmproj_path]

            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            threading.Thread(target=self._drain_stderr, args=(self._proc,), daemon=True).start()

            while True:
                assert self._proc.stdout is not None
                line = self._proc.stdout.readline()
                if not line:
                    tail = "\n".join(self._stderr_lines[-15:])
                    raise RuntimeError(f"llama-rf-pipeline exited during startup:\n{tail}")
                line = line.strip()
                if not line.startswith("{"):
                    continue
                ev = json.loads(line)
                if ev.get("type") == "ready":
                    self._ready = True
                    self._vision_ready = bool(ev.get("vision_ready", False))
                    break

            self._last_rf = self._cmd_state_locked()

    def _drain_stderr(self, proc: subprocess.Popen) -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            self._stderr_lines.append(line.rstrip())
            if len(self._stderr_lines) > 200:
                self._stderr_lines = self._stderr_lines[-200:]

    def _stop_locked(self) -> None:
        self._ready = False
        self._vision_ready = False
        if self._proc is not None:
            try:
                if self._proc.poll() is None and self._proc.stdin:
                    self._proc.stdin.write("QUIT\n")
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=3.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()

    def park_for_vram(self) -> None:
        """Temporarily parks llama-rf-pipeline.exe (~0.2s) to hand full 4 GB GTX 1050 Ti VRAM to local SD/LoRA."""
        with self._lock:
            if self._ready and self._proc and self._proc.poll() is None:
                try:
                    self._last_rf = self._cmd_state_locked()
                except Exception:
                    pass
                self._stop_locked()

    def ensure_started(self) -> None:
        """Automatically swaps out warm sd-server.exe VRAM/RAM and resumes llama-rf-pipeline.exe if parked."""
        model_tag = os.path.basename(str(self.profile.get("model") or self.profile.get("id") or "llm"))
        gguf_swapper.acquire("llm", model_tag)
        if self._ready and self._proc and self._proc.poll() is None:
            gguf_swapper.touch("llm", model_tag)
            return
        stop_warm_sd_server()
        self.start()
        gguf_swapper.touch("llm", model_tag)

    def _cmd_state_locked(self) -> Dict:
        assert self._proc and self._proc.stdin and self._proc.stdout
        self._proc.stdin.write("STATE\n")
        self._proc.stdin.flush()
        while True:
            line = self._proc.stdout.readline()
            if not line:
                raise RuntimeError("JINXAI RF daemon closed unexpectedly")
            line = line.strip()
            if not line.startswith("{"):
                continue
            ev = json.loads(line)
            if ev.get("type") == "state":
                self._vision_ready = bool(ev.get("vision_ready", self._vision_ready))
                self._last_rf = ev.get("rf", {})
                return self._last_rf

    def get_rf_state(self) -> Dict:
        if not self._lock.acquire(blocking=False):
            return dict(self._last_rf)
        try:
            if not self._ready or not self._proc or self._proc.poll() is not None:
                return dict(self._last_rf)
            return self._cmd_state_locked()
        finally:
            self._lock.release()

    def calibrate_baseline(self) -> Dict:
        self.ensure_started()
        with self._lock:
            assert self._proc and self._proc.stdin and self._proc.stdout
            self._proc.stdin.write("CALIBRATE\n")
            self._proc.stdin.flush()
            while True:
                line = self._proc.stdout.readline()
                if not line:
                    raise RuntimeError("JINXAI RF daemon closed unexpectedly")
                line = line.strip()
                if not line.startswith("{"):
                    continue
                ev = json.loads(line)
                if ev.get("type") == "calibrated":
                    self._last_rf = ev.get("rf", {})
                    return self._last_rf

    def set_text_loras(self, loras: List[Dict]) -> Dict:
        """Hot-swaps one or more .gguf text/VL LoRAs in llama-rf-pipeline.exe with zero daemon restart."""
        self.ensure_started()
        with self._lock:
            if not self._ready or not self._proc or self._proc.poll() is not None:
                raise RuntimeError("Daemon not running")
            assert self._proc.stdin and self._proc.stdout
            items = []
            for item in (loras or []):
                p = str(item.get("path", "")).strip()
                sc = float(item.get("scale", 1.0))
                if p and abs(sc) > 1e-5:
                    items.append(f"{p}|{sc:.4f}")
            cmd = ("LORA_CLEAR\n" if not items else f"LORA_SET\t{_escape_for_daemon(';'.join(items))}\n")
            self._proc.stdin.write(cmd)
            self._proc.stdin.flush()
            while True:
                line = self._proc.stdout.readline()
                if not line:
                    raise RuntimeError("Daemon terminated during LORA_SET")
                line = line.strip()
                if not line.startswith("{"):
                    continue
                ev = json.loads(line)
                if ev.get("type") == "error":
                    raise RuntimeError(ev.get("message", "LORA_SET failed"))
                if ev.get("type") == "lora_set":
                    return ev

    def set_control_vector(self, path: str, scale: float = 1.0, il_start: int = 8, il_end: int = 24) -> Dict:
        """Hot-swaps a .gguf RepE Control Vector directly onto transformer layers [il_start, il_end]."""
        self.ensure_started()
        with self._lock:
            if not self._ready or not self._proc or self._proc.poll() is not None:
                raise RuntimeError("Daemon not running")
            assert self._proc.stdin and self._proc.stdout
            if not path or abs(float(scale)) < 1e-5:
                cmd = "CVEC_CLEAR\n"
            else:
                cmd = f"CVEC_SET\t{float(scale):.4f}\t{int(il_start)}\t{int(il_end)}\t{_escape_for_daemon(path)}\n"
            self._proc.stdin.write(cmd)
            self._proc.stdin.flush()
            while True:
                line = self._proc.stdout.readline()
                if not line:
                    raise RuntimeError("Daemon terminated during CVEC_SET")
                line = line.strip()
                if not line.startswith("{"):
                    continue
                ev = json.loads(line)
                if ev.get("type") == "error":
                    raise RuntimeError(ev.get("message", "CVEC_SET failed"))
                if ev.get("type") == "cvec_set":
                    return ev

    @staticmethod
    def build_chatml_prompt(
        messages: List[Dict],
        rf_state: Dict,
        inject_rf_context: bool,
        system_prompt: str,
        n_attached_images: int,
    ) -> str:
        # P-THR-02: Keep system prefix 100% STATIC so LCP KV-cache reuse preserves
        # system + Memory OS + all prior conversation turns in VRAM across turns!
        # Live RT5370 telemetry is injected cleanly inside the final user turn instead.
        sys_text = system_prompt.strip() or (
            "You are JINXAI RF-AI COMPUTE SYSTEM, a helpful multimodal AI assistant running locally on llama.cpp "
            "with a live TP-Link RT5370 2.4 GHz RF physics backend (ggml-rf). "
            "Be clear, accurate, and concise."
        )
        rf_turn_tag = ""
        if inject_rf_context and rf_state:
            emitters = rf_state.get("emitters") or []
            top_ssid = emitters[0]["ssid"] if emitters else "none"
            sv = rf_state.get("singular_values") or [0, 0, 0]
            rf_turn_tag = (
                f"[RT5370 RF0 Sweep #{rf_state.get('sweep_seq', 0)}: "
                f"{rf_state.get('num_emitters', 0)} emitters, peak={top_ssid} {rf_state.get('primary_rssi_dbm', 0):.1f} dBm, "
                f"log_gain={rf_state.get('analog_log_gain', 1.0):.4f}, sigma1={sv[0]:.3f}, "
                f"H_spec={rf_state.get('spectral_entropy_bits', 0):.3f}b, dH={rf_state.get('perturbation_l2_db', 0):.2f}dB, "
                f"||H||={rf_state.get('H_band_frobenius', 0):.4f}]\n"
            )

        parts = [f"<|im_start|>system\n{sys_text}<|im_end|>\n"]
        trimmed = messages[-12:]
        last_user_idx = -1
        for idx, m in enumerate(trimmed):
            if m.get("role") == "user":
                last_user_idx = idx

        for idx, msg in enumerate(trimmed):
            role = msg.get("role", "user")
            if role not in ("user", "assistant"):
                continue
            content = str(msg.get("content", "")).strip()
            media_prefix = ""
            turn_rf = ""
            if idx == last_user_idx:
                if n_attached_images > 0:
                    media_prefix = "<__media__>\n" * n_attached_images
                turn_rf = rf_turn_tag
            if content or media_prefix:
                parts.append(f"<|im_start|>{role}\n{media_prefix}{turn_rf}{content}<|im_end|>\n")

        parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def stream_chat(
        self,
        messages: List[Dict],
        image_data_urls: List[str],
        n_predict: int = 224,
        temp: float = 0.7,
        rf_alpha: float = 0.015,
        rf_log_beta: float = 0.02,
        ent_couple: float = 0.15,
        pert_couple: float = 0.10,
        band_bias: float = 0.0,
        use_rf_rng: bool = True,
        inject_rf_context: bool = True,
        system_prompt: str = "",
    ) -> Generator[Dict, None, None]:
        saved_paths: List[str] = []
        try:
            for durl in image_data_urls[:4]:
                if durl:
                    saved_paths.append(_save_data_url_image(durl))

            # Auto-recover cleanly if parked by swapper or model switch
            for _attempt in range(2):
                self.ensure_started()
                if self._ready and self._proc and self._proc.poll() is None:
                    break
                time.sleep(0.2)

            with self._lock:
                if not self._ready or not self._proc or self._proc.poll() is not None:
                    raise RuntimeError("JINXAI RF-AI COMPUTE SYSTEM daemon is not running.")
                gguf_swapper.touch("llm", os.path.basename(str(self.profile.get("model") or "llm")))
                rf_state = self._cmd_state_locked()
                prompt = self.build_chatml_prompt(
                    messages, rf_state, inject_rf_context, system_prompt, len(saved_paths)
                )
                img_field = ";".join(saved_paths)
                cmd = (
                    f"CHAT\t{int(n_predict)}\t{float(temp):.4f}\t{float(rf_alpha):.5f}\t"
                    f"{float(rf_log_beta):.5f}\t{float(ent_couple):.4f}\t{float(pert_couple):.4f}\t"
                    f"{float(band_bias):.4f}\t{1 if use_rf_rng else 0}\t"
                    f"{_escape_for_daemon(img_field)}\t{_escape_for_daemon(prompt)}\n"
                )
                assert self._proc.stdin and self._proc.stdout
                self._proc.stdin.write(cmd)
                self._proc.stdin.flush()

                while True:
                    line = self._proc.stdout.readline()
                    if not line:
                        yield {"type": "error", "message": "Daemon stream terminated unexpectedly"}
                        break
                    line = line.strip()
                    if not line.startswith("{"):
                        continue
                    ev = json.loads(line)
                    if ev.get("type") == "done" and "rf" in ev:
                        self._last_rf = ev["rf"]
                    yield ev
                    if ev.get("type") in ("done", "error"):
                        break
        finally:
            for p in saved_paths:
                try:
                    os.remove(p)
                except OSError:
                    pass


_DEFAULT_MODEL_PROFILE = next((p for p in MODEL_PROFILES if os.path.exists(p["model"])), MODEL_PROFILES[0])
daemon = JinxAIRFDaemon(profile=_DEFAULT_MODEL_PROFILE, n_ctx=4096, n_threads=4)
gguf_swapper.register_hooks(
    park_llm=daemon.park_for_vram,
    park_visual=stop_warm_sd_server,
    is_llm_loaded=lambda: bool(daemon._ready and daemon._proc and daemon._proc.poll() is None),
    is_visual_loaded=lambda: bool(sd_warm_server_status().get("running", False)),
)


@app.route("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/lora-studio")
def lora_studio_addon_page():
    return send_from_directory(STATIC_DIR, "lora_studio_addon.html")


def discover_llm_profiles() -> List[Dict]:
    """Dynamically discovers all built-in + newly landed proprietary LLM GGUFs with zero restart."""
    profs: List[Dict] = []
    seen_paths = set()
    for p in MODEL_PROFILES:
        if os.path.isfile(p["model"]):
            profs.append(p)
            seen_paths.add(os.path.abspath(p["model"]).lower())
    prop_dir = os.path.join(data_dir(), "proprietary_models")
    if os.path.isdir(prop_dir):
        for fname in sorted(os.listdir(prop_dir), key=lambda f: os.path.getmtime(os.path.join(prop_dir, f)), reverse=True):
            low = fname.lower()
            if not low.endswith(".gguf"):
                continue
            if any(skip in low for skip in ("-art-", "sd15", "mmproj", "cvec")):
                continue
            fp = os.path.join(prop_dir, fname)
            if not os.path.isfile(fp) or os.path.getsize(fp) < 200 * 1024 * 1024:
                continue
            ap = os.path.abspath(fp).lower()
            if ap in seen_paths:
                continue
            seen_paths.add(ap)
            is_8b = "8b" in low or "7b" in low
            profs.append({
                "id": f"prop:{fname}",
                "name": f"PROPRIETARY: {fname} [Auto-Discovered GGUF · RF0]",
                "model": fp,
                "mmproj": _MMPROJ_2B if ("2b" in low and os.path.isfile(_MMPROJ_2B)) else "",
                "ngl": int(os.environ.get("JINXAI_NGL_8B", "22")) if is_8b else int(os.environ.get("JINXAI_NGL_2B", "29")),
                "proprietary": True,
            })
    return profs


@app.route("/api/info")
def api_info():
    avail = discover_llm_profiles()
    return jsonify({
        "brand": "JINXAI RF-AI COMPUTE SYSTEM",
        "version": "2.4.2",
        "active_profile": daemon.profile,
        "vision_ready": daemon._vision_ready,
        "sd_ready": sd_backend_ready(),
        "sd_warm": sd_warm_server_status(),
        "sd_profiles": available_sd_profiles(),
        "sd_presets": available_sd_presets(),
        "sd_loras": list_available_sd_loras(),
        "lora_libraries": lora_studio.list_libraries(),
        "control_vectors": list_control_vectors(),
        "text_loras": list_text_gguf_loras(),
        "available_profiles": avail,
        "pipeline_exe": PIPELINE_EXE,
        "rf": daemon.get_rf_state(),
        "accel": cloud_accel.get_config(redact_secrets=True),
        "mcp_tools": MCP_TOOL_CATALOG,
        "guardrail_rules": list_guardrail_rules(),
        "ethernet_untouched": True,
    })


@app.route("/api/imagine", methods=["POST"])
def api_imagine():
    data = request.get_json(force=True, silent=True) or {}
    prompt = str(data.get("prompt", "")).strip()
    if not prompt:
        return jsonify({"error": "prompt is required"}), 400
    try:
        # Resolve preset defaults first, then allow explicit overrides.
        # If the user manually selected a different checkpoint than the preset's checkpoint,
        # let the checkpoint's own default CFG/steps apply instead of leaking Turbo cfg=1.0!
        preset_id = str(data.get("preset_id", "")).strip()
        preset = next((p for p in available_sd_presets() if p["id"] == preset_id), None) or (
            available_sd_presets()[0] if available_sd_presets() else {}
        )
        req_profile_id = str(data.get("profile_id") or preset.get("profile_id", "jinxai-art-v1"))
        same_profile = (req_profile_id == preset.get("profile_id"))
        style_mode = str(data.get("style_mode") or preset.get("style_mode") or "auto").strip()
        steps_val = (
            int(data["steps"])
            if data.get("steps") is not None
            else (preset.get("steps") if same_profile else None)
        )
        cfg_val = (
            float(data["cfg_scale"])
            if data.get("cfg_scale") is not None
            else (preset.get("cfg_scale") if same_profile else None)
        )
        rf_state = daemon.get_rf_state()
        res = generate_rf_image(
            prompt=prompt,
            rf_state=rf_state,
            profile_id=req_profile_id,
            negative_prompt=str(data.get("negative_prompt", "")),
            width=int(data.get("width") or preset.get("width", 512)),
            height=int(data.get("height") or preset.get("height", 512)),
            steps=steps_val,
            cfg_scale=cfg_val,
            rf_cfg_couple=float(data.get("rf_cfg_couple", preset.get("rf_cfg_couple", 0.08))),
            use_rf_seed=bool(data.get("use_rf_seed", preset.get("use_rf_seed", True))),
            manual_seed=int(data["manual_seed"]) if data.get("manual_seed") is not None else None,
            use_rf_wave_init=bool(data.get("use_rf_wave_init", preset.get("use_rf_wave_init", False))),
            rf_wave_strength=float(data.get("rf_wave_strength", preset.get("rf_wave_strength", 0.80))),
            loras=data.get("loras") if isinstance(data.get("loras"), list) else None,
            rf_lora_mix=bool(data.get("rf_lora_mix", False)),
            auto_batch=bool(data.get("auto_batch", True)),
            batch_count=int(data["batch_count"]) if data.get("batch_count") not in (None, "", 0, "auto") else None,
            before_local_vram_hook=lambda: gguf_swapper.acquire("visual", req_profile_id),
            style_mode=style_mode,
        )
        res["preset_id"] = preset.get("id", "custom") if same_profile else "custom"
        sid = str(data.get("session_id") or "main")
        session_log.append_event(
            sid,
            "sd_imagine",
            "assistant",
            f"Generated {res['width']}x{res['height']} ({res['steps']}s, {res.get('execution_mode')}) for: {prompt}",
            meta={"seed": res["seed"], "profile": res["profile_id"], "elapsed_ms": res["elapsed_ms"]},
            rf_sweep=int(res.get("rf_sweep_seq") or 0),
        )
        session_log.record_span(
            "sd.imagine",
            "image-gen",
            str(res.get("execution_mode") or "vulkan0"),
            float(res["elapsed_ms"]),
            rf_sweep=int(res.get("rf_sweep_seq") or 0),
            session_id=sid,
        )
        try:
            from jinxai_core.whitelabel_currency import whitelabel_currency
            res["earned_reward"] = whitelabel_currency.earn_for_activity(
                "image_gen",
                tenant_id=str(data.get("tenant_id") or "jinxai-spark"),
                api_token=str(data.get("wallet_token") or "wltok_demo_buyer_100"),
                proof_note=f"imagine:{res['profile_id']}:{res['seed']}",
            )
        except Exception:
            pass
        return jsonify(res)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/video", methods=["POST"])
def api_generate_video():
    """
    Generates a real smooth animated motion clip (looping animated WebP/GIF) by rendering
    coherent keyframes on the active warm Vulkan visual model (JINXAI-Art-v1 / SD 1.5 Turbo)
    with subtle cinematic camera pan/zoom + cosine cross-dissolve interpolation.
    """
    data = request.get_json(force=True, silent=True) or {}
    prompt = str(data.get("prompt", "")).strip()
    if not prompt:
        return jsonify({"error": "prompt is required"}), 400
    if Image is None:
        return jsonify({"error": "Pillow (PIL) is required for animated video assembly."}), 500

    from jinxai_core import pro_tier as _pro_tier
    _is_pro = _pro_tier.is_pro_enabled()
    quality = str(data.get("quality", "standard")).strip().lower()
    if quality == "pro" and not _is_pro:
        return jsonify({
            "ok": False,
            "requires_pro": True,
            "pro_feature_id": "pro_video_cinema",
            "error": "Cinema Motion HD (24fps · 512p · 6-keyframe) requires JINXAI Pro Tier.",
        }), 402

    keyframes = max(2, min(6 if _is_pro else 4, int(data.get("keyframes", 5 if quality == "pro" else 3))))
    interp_steps = max(3, min(10 if _is_pro else 6, int(data.get("interp_steps", 7 if quality == "pro" else 5))))
    max_dim = 512 if _is_pro else 384
    width = max(256, min(max_dim, (int(data.get("width", max_dim if quality == "pro" else 384)) // 64) * 64))
    height = max(256, min(max_dim, (int(data.get("height", max_dim if quality == "pro" else 384)) // 64) * 64))
    fps = max(6, min(24 if _is_pro else 12, int(data.get("fps", 24 if quality == "pro" else 10))))
    motion = str(data.get("style") or data.get("motion") or "zoom_pan").strip()

    t0 = time.time()
    try:
        import math as _math
        import numpy as _np

        rf_state = daemon.get_rf_state()
        profs = available_sd_profiles()
        prof_id = str(data.get("profile_id") or (profs[0]["id"] if profs else "jinxai-art-v1"))

        # Render coherent keyframes via warm Vulkan batch (uses 4 GB VRAM arbiter cleanly!)
        res = generate_rf_image(
            prompt=prompt,
            rf_state=rf_state,
            profile_id=prof_id,
            negative_prompt=str(data.get("negative_prompt", "blurry, distorted, lowres, watermark")),
            width=width,
            height=height,
            steps=1,
            cfg_scale=1.0,
            use_rf_seed=True,
            auto_batch=False,
            batch_count=keyframes,
            before_local_vram_hook=lambda: gguf_swapper.acquire("visual", prof_id),
        )

        # Decode returned keyframe data URLs into RGB arrays
        raw_urls = [v.get("image_data_url") for v in (res.get("images") or res.get("variants") or []) if v.get("image_data_url")]
        if not raw_urls and res.get("image_data_url"):
            raw_urls = [res["image_data_url"]]
        if not raw_urls:
            return jsonify({"error": "No keyframes generated for video."}), 500

        kf_imgs = []
        for u in raw_urls:
            b64 = u.split(",", 1)[1] if "," in u else u
            im = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
            kf_imgs.append(_np.asarray(im, dtype=_np.float32))

        if len(kf_imgs) == 1:
            kf_imgs.append(kf_imgs[0])

        # Smooth cosine cross-dissolve + gentle cinematic camera zoom/pan across keyframes (seamless loop!)
        frames_pil = []
        total_pairs = len(kf_imgs)
        total_out = total_pairs * interp_steps
        for idx in range(total_pairs):
            a = kf_imgs[idx]
            b = kf_imgs[(idx + 1) % total_pairs]
            for s in range(interp_steps):
                t_local = s / float(interp_steps)
                w_b = 0.5 * (1.0 - _math.cos(_math.pi * t_local))
                blended = _np.clip((1.0 - w_b) * a + w_b * b, 0, 255).astype(_np.uint8)
                fr = Image.fromarray(blended, mode="RGB")

                # Subtle smooth Ken-Burns zoom + gentle horizontal drift
                g_pos = (idx * interp_steps + s) / float(max(1, total_out))
                zoom = 1.0 + 0.06 * _math.sin(_math.pi * g_pos)
                if motion != "static" and zoom > 1.001:
                    cw = int(round(width / zoom))
                    ch = int(round(height / zoom))
                    max_dx = max(0, width - cw)
                    max_dy = max(0, height - ch)
                    left = int(round(max_dx * 0.5 * (1.0 + _math.sin(2.0 * _math.pi * g_pos))))
                    top = int(round(max_dy * 0.5))
                    fr = fr.crop((left, top, left + cw, top + ch)).resize((width, height), Image.Resampling.BICUBIC)
                frames_pil.append(fr)

        buf = io.BytesIO()
        dur_ms = int(round(1000.0 / fps))
        try:
            frames_pil[0].save(
                buf,
                format="WEBP",
                save_all=True,
                append_images=frames_pil[1:],
                duration=dur_ms,
                loop=0,
                quality=84,
                method=4,
            )
            mime = "image/webp"
            fmt = "webp"
        except Exception:
            buf = io.BytesIO()
            frames_pil[0].save(
                buf,
                format="GIF",
                save_all=True,
                append_images=frames_pil[1:],
                duration=dur_ms,
                loop=0,
                optimize=True,
            )
            mime = "image/gif"
            fmt = "gif"

        vid_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        elapsed_ms = round((time.time() - t0) * 1000.0, 1)
        session_log.append_event(
            str(data.get("session_id") or "main"),
            "sd_video",
            "assistant",
            f"Generated {len(frames_pil)}-frame {width}x{height} animated {fmt.upper()} motion clip for: {prompt}",
            meta={"keyframes": len(kf_imgs), "frames": len(frames_pil), "fps": fps, "elapsed_ms": elapsed_ms},
            rf_sweep=int(res.get("rf_sweep_seq") or 0),
        )
        return jsonify({
            "ok": True,
            "video_data_url": f"data:{mime};base64,{vid_b64}",
            "format": fmt,
            "keyframes": len(kf_imgs),
            "frames": len(frames_pil),
            "fps": fps,
            "width": width,
            "height": height,
            "profile_id": res.get("profile_id", prof_id),
            "execution_mode": f"vulkan-motion-{fmt}",
            "elapsed_ms": elapsed_ms,
            "prompt": prompt,
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/rf")
def api_rf():
    return jsonify({
        "vision_ready": daemon._vision_ready,
        "rf": daemon.get_rf_state(),
    })


@app.route("/api/calibrate", methods=["POST"])
def api_calibrate():
    try:
        return jsonify({"ok": True, "rf": daemon.calibrate_baseline()})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/profile", methods=["POST"])
def api_switch_profile():
    data = request.get_json(force=True, silent=True) or {}
    pid = str(data.get("id") or data.get("profile_id") or "").strip()
    eager = bool(data.get("eager", False))
    match = next((p for p in discover_llm_profiles() if p["id"] == pid), None) or next(
        (p for p in MODEL_PROFILES if p["id"] == pid), None
    )
    if not match or not os.path.exists(match["model"]):
        return jsonify({"error": f"Model profile '{pid}' not available on disk"}), 400
    try:
        # Park previous GGUF cleanly & switch active profile instantly (<50ms, never times out)
        # The selected GGUF swaps in automatically on the next chat (or in background if eager=True).
        changed = (daemon.profile.get("id") != match["id"])
        if changed:
            daemon.park_for_vram()
            try:
                stop_warm_sd_server()
            except Exception:
                pass
            daemon.profile = dict(match)
            daemon._vision_ready = bool(match.get("mmproj") and os.path.exists(str(match.get("mmproj"))))
            gguf_swapper.active_slot = "none"
            gguf_swapper.active_model = os.path.basename(match["model"])
            gguf_swapper.last_event = f"selected {match['id']} (swap-on-demand ready)"
            if eager:
                threading.Thread(target=daemon.ensure_started, daemon=True).start()
        return jsonify({
            "ok": True,
            "active_profile": daemon.profile,
            "vision_ready": daemon._vision_ready,
            "swap_mode": "instant_on_demand",
            "rf": daemon.get_rf_state(),
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


def _sync_llm_complete(system_prompt: str, user_prompt: str, max_tokens: int = 160, temp: float = 0.4) -> tuple[str, str]:
    """
    Synchronous LLM helper used by Multi-Agent Swarm, LATS Reflexion, and Cyclic DAG nodes.
    Automatically honors GCloud/cGPU primary or automatic fallback!
    """
    msgs = [{"role": "user", "content": user_prompt}]
    rf_state = daemon.get_rf_state()
    mode = cloud_accel.mode

    def _run_local() -> tuple[str, str]:
        chunks = []
        for ev in daemon.stream_chat(
            messages=msgs,
            image_data_urls=[],
            n_predict=max_tokens,
            temp=temp,
            rf_alpha=0.015,
            rf_log_beta=0.02,
            use_rf_rng=True,
            inject_rf_context=True,
            system_prompt=system_prompt,
        ):
            if ev.get("type") == "token":
                chunks.append(ev.get("text", ""))
            elif ev.get("type") == "error":
                raise RuntimeError(ev.get("message", "local daemon error"))
        return "".join(chunks).strip(), "local-rf0"

    def _run_cloud() -> tuple[str, str]:
        chunks = []
        tier = "gcloud-cgpu"
        for ev in cloud_accel.stream_cloud_chat(
            messages=msgs,
            image_data_urls=[],
            rf_state=rf_state,
            n_predict=max_tokens,
            temp=temp,
            inject_rf_context=True,
            system_prompt=system_prompt,
        ):
            if ev.get("type") == "token":
                chunks.append(ev.get("text", ""))
            elif ev.get("type") == "done":
                tier = str(ev.get("accel_tier") or "gcloud-cgpu")
        return "".join(chunks).strip(), tier

    if mode == "gcloud_cgpu_first" and cloud_accel.has_cloud_llm():
        try:
            return _run_cloud()
        except Exception:
            return _run_local()

    try:
        return _run_local()
    except Exception:
        if mode != "local_only":
            return _run_cloud()
        raise


@app.route("/api/chat", methods=["POST"])
def api_chat():
    import re
    import time as _t

    data = request.get_json(force=True, silent=True) or {}
    raw_messages = data.get("messages") or []
    images = data.get("images") or []
    if not raw_messages and not images:
        return jsonify({"error": "messages or images required"}), 400

    session_id = str(data.get("session_id") or "main")
    inject_memory = bool(data.get("inject_memory", True))
    last_user_txt = ""
    for m in reversed(raw_messages):
        if m.get("role") == "user":
            last_user_txt = str(m.get("content") or "")
            break

    # Deterministic Guardrail Check
    verdict = evaluate_action("chat_prompt", last_user_txt)
    if verdict.decision == "BLOCK":
        session_log.record_span("chat.blocked", "guardrails", "local-guardrail", 0.1, status="blocked", meta=verdict.to_dict(), session_id=session_id)
        return jsonify({"error": f"[Guardrail BLOCKED: {verdict.rule_id}] {verdict.reason}"}), 403

    # Head/Tail-Preserving Context Compression + Prompt-Cache-Pinned Memory Split
    messages, was_compressed = memory_os.compress_messages(raw_messages, max_chars=4800)
    sys_prompt = str(data.get("system_prompt", "")).strip()

    # Live Auto-Web RAG + Direct URL Reader + Inline Citation Grounding
    from jinxai_core import pro_tier as _pro_tier, web_rag as _web_rag
    web_mode = str(data.get("web_mode") or "auto").strip().lower()
    if web_mode == "deep" and not _pro_tier.is_pro_enabled():
        return jsonify({
            "ok": False,
            "requires_pro": True,
            "pro_feature_id": "pro_deep_web",
            "error": "Deep Web Research (6 sources + full-page crawl + multi-source synthesis) requires JINXAI Pro Tier.",
        }), 402

    web_res: Optional[Dict] = None
    if not images and _web_rag.should_search_web(last_user_txt, web_mode):
        found_urls = _web_rag.URL_RE.findall(last_user_txt)
        q_rewritten = _web_rag.rewrite_search_query(last_user_txt, raw_messages)
        web_res = _web_rag.web_search(q_rewritten, deep=(web_mode == "deep"), urls=found_urls)
        rag_block = _web_rag.build_rag_system_block(web_res, max_chars=2800 if web_mode == "deep" else 2000)
        if rag_block:
            sys_prompt = (sys_prompt + "\n\n" + rag_block).strip() if sys_prompt else rag_block

    if inject_memory:
        static_mem = memory_os.build_static_core_block()
        sys_prompt = (sys_prompt + "\n\n" + static_mem).strip() if sys_prompt else static_mem
        turn_recall = memory_os.build_turn_recall_block(last_user_txt)
        if turn_recall and messages:
            messages = [dict(m) for m in messages]
            for m in reversed(messages):
                if m.get("role") == "user":
                    m["content"] = f"{turn_recall}\n\n{m.get('content', '')}"
                    break

    # 12-Dimension Omni-Awareness (Code, Env, Client, Sentiment, Goal, Intent, File, Model, Data, History, Safety, Resource)
    from jinxai_core import omni_awareness as _omni_aw
    rf_snapshot = daemon.get_rf_state()
    awareness_snap = _omni_aw.build_omni_awareness(
        prompt=last_user_txt,
        session_id=session_id,
        history=raw_messages,
        rf_state=rf_snapshot,
        active_profile=daemon.profile,
        headers=dict(request.headers),
        is_pro=_pro_tier.is_pro_enabled(),
    )
    _aw_block = awareness_snap.get("prompt_block", "")
    if _aw_block:
        sys_prompt = (_aw_block + "\n\n" + sys_prompt).strip() if sys_prompt else _aw_block

    # Double End-of-Output Markdown Validation Contract (--- / ---)
    _eom_rule = "End every complete response with a double markdown end-of-output divider on its own two lines:\n---\n---"
    sys_prompt = (sys_prompt + "\n\n" + _eom_rule).strip() if sys_prompt else _eom_rule

    session_log.append_event(
        session_id,
        "chat_user",
        "user",
        last_user_txt,
        meta={"n_images": len(images), "compressed": was_compressed},
        rf_sweep=int(rf_snapshot.get("sweep_seq") or 0),
    )

    def _stream_local():
        for ev in daemon.stream_chat(
            messages=messages,
            image_data_urls=images,
            n_predict=int(data.get("n_predict", 224)),
            temp=float(data.get("temp", 0.7)),
            rf_alpha=float(data.get("rf_alpha", 0.015)),
            rf_log_beta=float(data.get("rf_log_beta", 0.02)),
            ent_couple=float(data.get("ent_couple", 0.15)),
            pert_couple=float(data.get("pert_couple", 0.10)),
            band_bias=float(data.get("band_bias", 0.0)),
            use_rf_rng=bool(data.get("use_rf_rng", True)),
            inject_rf_context=bool(data.get("inject_rf_context", True)),
            system_prompt=sys_prompt,
        ):
            if ev.get("type") == "done":
                ev["accel_tier"] = "local-rf0"
                ev["compressed"] = was_compressed
            yield ev

    def _stream_cloud():
        for ev in cloud_accel.stream_cloud_chat(
            messages=messages,
            image_data_urls=images,
            rf_state=rf_snapshot,
            n_predict=int(data.get("n_predict", 224)),
            temp=float(data.get("temp", 0.7)),
            inject_rf_context=bool(data.get("inject_rf_context", True)),
            system_prompt=sys_prompt,
        ):
            if ev.get("type") == "done":
                ev["compressed"] = was_compressed
            yield ev

    def generate():
        t0 = _t.perf_counter()
        full_reply: List[str] = []
        done_meta: Dict = {}
        mode = cloud_accel.mode
        primary = _stream_cloud if (mode == "gcloud_cgpu_first" and cloud_accel.has_cloud_llm()) else _stream_local
        fallback = _stream_local if primary is _stream_cloud else (_stream_cloud if mode != "local_only" else None)

        used_fallback = False
        fallback_reason = ""
        try:
            if awareness_snap:
                _aw_pub = {k: v for k, v in awareness_snap.items() if k != "prompt_block"}
                yield f"data: {json.dumps({'type': 'awareness', 'snapshot': _aw_pub})}\n\n"
            if web_res and web_res.get("sources"):
                yield f"data: {json.dumps({'type': 'sources', 'query': web_res.get('query', ''), 'sources': web_res.get('sources', []), 'cached': bool(web_res.get('cached')), 'elapsed_ms': web_res.get('elapsed_ms', 0)})}\n\n"
            got_any_token = False
            for ev in primary():
                if ev.get("type") == "error" and not got_any_token and fallback is not None:
                    used_fallback = True
                    fallback_reason = str(ev.get("message") or "primary returned error")[:160]
                    break
                if ev.get("type") == "token":
                    got_any_token = True
                    full_reply.append(ev.get("text", ""))
                elif ev.get("type") == "done":
                    _acc = "".join(full_reply)
                    _has_double_eom = bool(re.search(r"(?:^|\n)---\s*\n---\s*$", _acc))
                    if not _has_double_eom and _acc.strip():
                        _seal = "\n\n---\n---"
                        full_reply.append(_seal)
                        yield f"data: {json.dumps({'type': 'token', 'text': _seal})}\n\n"
                    ev["eom_validated"] = _has_double_eom
                    ev["eom_marker"] = "---\n---"
                    ev["eom_status"] = "VALIDATED" if _has_double_eom else "AUTO_SEALED"
                    done_meta = ev
                yield f"data: {json.dumps(ev)}\n\n"
        except Exception as primary_exc:
            if fallback is not None and not full_reply:
                used_fallback = True
                fallback_reason = str(primary_exc)[:160]
            else:
                yield f"data: {json.dumps({'type': 'error', 'message': str(primary_exc)})}\n\n"
                return

        if used_fallback and fallback is not None:
            try:
                for ev in fallback():
                    if ev.get("type") == "token":
                        full_reply.append(ev.get("text", ""))
                    elif ev.get("type") == "done":
                        _acc = "".join(full_reply)
                        _has_double_eom = bool(re.search(r"(?:^|\n)---\s*\n---\s*$", _acc))
                        if not _has_double_eom and _acc.strip():
                            _seal = "\n\n---\n---"
                            full_reply.append(_seal)
                            yield f"data: {json.dumps({'type': 'token', 'text': _seal})}\n\n"
                        ev["eom_validated"] = _has_double_eom
                        ev["eom_marker"] = "---\n---"
                        ev["eom_status"] = "VALIDATED" if _has_double_eom else "AUTO_SEALED"
                        ev["fallback_triggered"] = True
                        ev["fallback_reason"] = fallback_reason
                        done_meta = ev
                    yield f"data: {json.dumps(ev)}\n\n"
            except Exception as fb_exc:
                yield f"data: {json.dumps({'type': 'error', 'message': f'Primary & fallback both failed: {fb_exc}'})}\n\n"
                return

        reply_text = "".join(full_reply).strip()
        elapsed_ms = (_t.perf_counter() - t0) * 1000.0
        tier = str(done_meta.get("accel_tier") or "local-rf0")
        sweep = int((done_meta.get("rf") or rf_snapshot).get("sweep_seq") or 0)
        if reply_text:
            session_log.append_event(session_id, "chat_assistant", "assistant", reply_text, meta={"tier": tier, "tok_s": done_meta.get("tok_s", 0)}, rf_sweep=sweep)
        session_log.record_span(
            "chat.complete",
            "agent-framework",
            tier,
            elapsed_ms,
            tokens=int(done_meta.get("n_gen") or 0),
            rf_sweep=sweep,
            session_id=session_id,
        )

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# Monolithic Agent OS API Routes (All 13 agentlist.top Categories + GCloud/cGPU)
# ---------------------------------------------------------------------------
@app.route("/api/accel/config", methods=["GET", "POST"])
def api_accel_config():
    if request.method == "POST":
        patch = request.get_json(force=True, silent=True) or {}
        return jsonify({"ok": True, "config": cloud_accel.update_config(patch)})
    return jsonify({"config": cloud_accel.get_config(redact_secrets=True)})


@app.route("/api/accel/probe")
def api_accel_probe():
    return jsonify(cloud_accel.probe_all(local_llm_ok=bool(daemon._ready), local_sd_ok=sd_backend_ready()))


@app.route("/api/accel/sd-suitability")
def api_accel_sd_suitability():
    return jsonify(cloud_accel.check_sd_gpu_suitability())


@app.route("/api/accel/gcloud-login", methods=["POST"])
def api_accel_gcloud_login():
    return jsonify(cloud_accel.launch_gcloud_login_window())


@app.route("/api/memory", methods=["GET"])
def api_memory_get():
    q = str(request.args.get("q", "")).strip()
    return jsonify({
        "core": memory_os.get_core_blocks(),
        "facts": memory_os.list_facts(active_only=True, limit=25),
        "archival": memory_os.search_archival(q, limit=12),
    })


@app.route("/api/memory/core", methods=["POST"])
def api_memory_core():
    d = request.get_json(force=True, silent=True) or {}
    return jsonify({"ok": True, "block": memory_os.set_core_block(d.get("key", "note"), d.get("content", ""))})


@app.route("/api/memory/archival", methods=["POST"])
def api_memory_archival():
    d = request.get_json(force=True, silent=True) or {}
    rid = memory_os.add_archival(d.get("content", ""), tag=d.get("tag", "note"), rf_state=daemon.get_rf_state())
    return jsonify({"ok": True, "id": rid})


@app.route("/api/memory/fact", methods=["POST"])
def api_memory_fact():
    d = request.get_json(force=True, silent=True) or {}
    rf = daemon.get_rf_state()
    fact = memory_os.assert_fact(
        d.get("subject", "JINXAI"),
        d.get("predicate", "has"),
        d.get("object", ""),
        confidence=float(d.get("confidence", 0.9)),
        rf_sweep=int(rf.get("sweep_seq") or 0),
    )
    return jsonify({"ok": True, "fact": fact})


@app.route("/api/rag/index", methods=["POST"])
def api_rag_index():
    d = request.get_json(force=True, silent=True) or {}
    root_dir = str(d.get("root_dir") or BASE_DIR).strip()
    res = memory_os.index_workspace(root_dir=root_dir)
    return jsonify(res), (200 if res.get("ok", True) else 400)


@app.route("/api/rag/search", methods=["POST"])
def api_rag_search():
    d = request.get_json(force=True, silent=True) or {}
    q = str(d.get("query", "")).strip()
    hits = memory_os.rag_search(q, limit=int(d.get("limit", 6)))
    return jsonify({"ok": True, "query": q, "hits": hits})


@app.route("/api/rag/files", methods=["GET", "POST"])
def api_rag_files():
    d = request.get_json(force=True, silent=True) or {} if request.method == "POST" else {}
    subpath = str(d.get("path") or request.args.get("path") or "").strip()
    return jsonify(memory_os.rag_list_files(subpath=subpath, root_dir=BASE_DIR))


@app.route("/api/rag/read", methods=["POST"])
def api_rag_read():
    d = request.get_json(force=True, silent=True) or {}
    file_ref = str(d.get("path") or d.get("file") or "").strip()
    res = memory_os.rag_read_file(file_ref, root_dir=BASE_DIR, max_chars=int(d.get("max_chars", 8000)))
    return jsonify(res), (200 if res.get("ok") else 404)


@app.route("/api/sandbox/codeact", methods=["POST"])
def api_sandbox_codeact():
    d = request.get_json(force=True, silent=True) or {}
    return jsonify(run_codeact_sandbox(str(d.get("code", "")), rf_state=daemon.get_rf_state()))


@app.route("/api/skills", methods=["GET"])
def api_skills_list():
    return jsonify({"skills": omni_store.list_skills()})


@app.route("/api/skills/save", methods=["POST"])
def api_skills_save():
    d = request.get_json(force=True, silent=True) or {}
    return jsonify(omni_store.save_skill(d.get("name", ""), d.get("description", ""), d.get("code", "")))


@app.route("/api/skills/run", methods=["POST"])
def api_skills_run():
    d = request.get_json(force=True, silent=True) or {}
    return jsonify(omni_store.run_skill(str(d.get("name", "")), rf_state=daemon.get_rf_state()))


@app.route("/api/browser/dom", methods=["POST"])
def api_browser_dom():
    d = request.get_json(force=True, silent=True) or {}
    return jsonify(fetch_web_dom(str(d.get("url", ""))))


@app.route("/api/agent/run", methods=["POST"])
def api_agent_run():
    d = request.get_json(force=True, silent=True) or {}
    goal = str(d.get("goal", "")).strip()
    mode = str(d.get("mode", "swarm")).strip().lower()
    if not goal:
        return jsonify({"error": "goal is required"}), 400
    try:
        cloud_fn = None
        if cloud_accel.mode != "local_only" and cloud_accel.has_cloud_llm():
            def _cloud_only(sys_p: str, usr_p: str, max_t: int, temp: float) -> tuple[str, str]:
                chunks, tier = [], "gcloud-cgpu"
                for ev in cloud_accel.stream_cloud_chat(
                    messages=[{"role": "user", "content": usr_p}],
                    image_data_urls=[],
                    rf_state=daemon.get_rf_state(),
                    n_predict=max_t,
                    temp=temp,
                    inject_rf_context=True,
                    system_prompt=sys_p,
                ):
                    if ev.get("type") == "token":
                        chunks.append(ev.get("text", ""))
                    elif ev.get("type") == "done":
                        tier = str(ev.get("accel_tier") or "gcloud-cgpu")
                return "".join(chunks).strip(), tier
            cloud_fn = _cloud_only

        res = run_multi_agent_pipeline(
            goal=goal,
            mode=mode,
            llm_complete_fn=_sync_llm_complete,
            rf_state=daemon.get_rf_state(),
            session_id=str(d.get("session_id") or "main"),
            cloud_complete_fn=cloud_fn,
        )
        try:
            from jinxai_core.whitelabel_currency import whitelabel_currency
            res["earned_reward"] = whitelabel_currency.earn_for_activity(
                "image_gen",
                tenant_id=str(data.get("tenant_id") or "jinxai-spark"),
                api_token=str(data.get("wallet_token") or "wltok_demo_buyer_100"),
                proof_note=f"imagine:{res['profile_id']}:{res['seed']}",
            )
        except Exception:
            pass
        return jsonify(res)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500



@app.route("/api/mcp", methods=["POST"])
def api_mcp_gateway():
    payload = request.get_json(force=True, silent=True) or {}
    return jsonify(handle_mcp_rpc(payload, get_rf_fn=daemon.get_rf_state))


@app.route("/api/guardrails", methods=["GET"])
def api_guardrails_list():
    return jsonify({"rules": list_guardrail_rules()})


@app.route("/api/guardrails/test", methods=["POST"])
def api_guardrails_test():
    d = request.get_json(force=True, silent=True) or {}
    return jsonify(evaluate_action("manual_probe", str(d.get("payload", ""))).to_dict())


@app.route("/api/traces", methods=["GET"])
def api_traces():
    return jsonify({"traces": session_log.list_traces(limit=35)})


@app.route("/api/sessions", methods=["GET"])
def api_sessions():
    return jsonify({"sessions": session_log.list_sessions()})


@app.route("/api/sessions/<sid>", methods=["GET"])
def api_session_events(sid: str):
    return jsonify({"session_id": sid, "events": session_log.get_events(sid, limit=60)})


@app.route("/api/sessions/fork", methods=["POST"])
def api_session_fork():
    d = request.get_json(force=True, silent=True) or {}
    return jsonify({"ok": True, **session_log.fork_session(str(d.get("session_id") or "main"), d.get("title"))})


@app.route("/api/predictions", methods=["GET", "POST"])
def api_predictions():
    if request.method == "POST":
        d = request.get_json(force=True, silent=True) or {}
        return jsonify({
            "ok": True,
            **omni_store.add_prediction(
                str(d.get("claim", "")),
                str(d.get("horizon", "v2.0")),
                str(d.get("test_cmd", "verify")),
                float(d.get("prob", 0.7)),
            ),
        })
    return jsonify(omni_store.list_predictions())


@app.route("/api/predictions/score", methods=["POST"])
def api_predictions_score():
    d = request.get_json(force=True, silent=True) or {}
    return jsonify(omni_store.score_prediction(str(d.get("pred_id", "")), int(d.get("outcome", 1))))


# ---------------------------------------------------------------------------
# Drop-In OpenAI-Compatible /v1/* API + Official A2A Agent Card (/.well-known/agent.json)
# Allows Cursor, Cline, Continue, Open WebUI, Python openai SDK, and A2A swarms to
# consume JINXAI's 55+ tok/s Vulkan0+RF0 engine and 9.87s warm Vulkan SD natively!
# ---------------------------------------------------------------------------
@app.route("/.well-known/agent.json", methods=["GET"])
def a2a_agent_card():
    return jsonify({
        "name": "JINXAI RF-AI COMPUTE SYSTEM",
        "version": "2.1.1",
        "description": "Local-first Vulkan0 + TP-Link RT5370 RF0 Vision-Language, Warm Vulkan Stable Diffusion, and Monolithic Agent OS with GCloud/cGPU automatic fallback.",
        "url": request.host_url.rstrip("/"),
        "capabilities": {
            "streaming": True,
            "multimodal_vision": daemon._vision_ready,
            "image_generation": sd_backend_ready(),
            "rf_physics_backend": True,
            "cloud_gpu_fallback": True,
        },
        "endpoints": {
            "openai_models": "/v1/models",
            "openai_chat": "/v1/chat/completions",
            "openai_images": "/v1/images/generations",
            "mcp_jsonrpc": "/api/mcp",
            "agent_swarm": "/api/agent/run",
            "rf_telemetry": "/api/rf",
        },
        "skills": [t["name"] for t in MCP_TOOL_CATALOG],
    })


@app.route("/v1/models", methods=["GET"])
def openai_list_models():
    import time as _t
    now = int(_t.time())
    models = [
        {"id": daemon.profile["id"], "object": "model", "created": now, "owned_by": "jinxai-rf-compute"},
        {"id": "jinxai-rf-auto", "object": "model", "created": now, "owned_by": "jinxai-rf-compute"},
    ]
    for p in available_sd_profiles():
        models.append({"id": p["id"], "object": "model", "created": now, "owned_by": "jinxai-vulkan-sd"})
    return jsonify({"object": "list", "data": models})


@app.route("/v1/chat/completions", methods=["POST"])
def openai_chat_completions():
    import time as _t
    d = request.get_json(force=True, silent=True) or {}
    oai_msgs = d.get("messages") or []
    if not oai_msgs:
        return jsonify({"error": {"message": "messages is required", "type": "invalid_request_error"}}), 400

    # Parse OpenAI messages (supports both plain text and multimodal content arrays with image_url)
    sys_parts: List[str] = []
    flat_msgs: List[Dict] = []
    img_urls: List[str] = []
    for m in oai_msgs:
        role = str(m.get("role") or "user")
        content = m.get("content", "")
        if isinstance(content, list):
            txts = []
            for part in content:
                if isinstance(part, dict):
                    if part.get("type") == "text":
                        txts.append(str(part.get("text") or ""))
                    elif part.get("type") == "image_url":
                        u = (part.get("image_url") or {}).get("url") or ""
                        if u:
                            img_urls.append(u)
            text_val = "\n".join(txts).strip()
        else:
            text_val = str(content)
        if role == "system":
            if text_val:
                sys_parts.append(text_val)
        else:
            flat_msgs.append({"role": role, "content": text_val})

    n_predict = int(d.get("max_tokens") or d.get("max_completion_tokens") or 256)
    temp = float(d.get("temperature", 0.7))
    stream = bool(d.get("stream", False))
    model_id = str(d.get("model") or daemon.profile["id"])
    cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(_t.time())
    sys_prompt = "\n".join(sys_parts).strip()

    def _run_gen():
        if cloud_accel.mode == "gcloud_cgpu_first" and cloud_accel.has_cloud_llm():
            try:
                yield from cloud_accel.stream_cloud_chat(
                    messages=flat_msgs,
                    image_data_urls=img_urls,
                    rf_state=daemon.get_rf_state(),
                    n_predict=n_predict,
                    temp=temp,
                    inject_rf_context=True,
                    system_prompt=sys_prompt,
                )
                return
            except Exception:
                pass
        yield from daemon.stream_chat(
            messages=flat_msgs,
            image_data_urls=img_urls,
            n_predict=n_predict,
            temp=temp,
            inject_rf_context=True,
            system_prompt=sys_prompt,
        )

    if stream:
        def sse_gen():
            for ev in _run_gen():
                if ev.get("type") == "token":
                    chunk = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {"content": ev["text"]}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                elif ev.get("type") == "done":
                    final_chunk = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    yield f"data: {json.dumps(final_chunk)}\n\n"
                    yield "data: [DONE]\n\n"
        return Response(stream_with_context(sse_gen()), mimetype="text/event-stream", headers={"Cache-Control": "no-cache"})

    toks: List[str] = []
    done_ev: Dict = {}
    for ev in _run_gen():
        if ev.get("type") == "token":
            toks.append(ev.get("text", ""))
        elif ev.get("type") == "done":
            done_ev = ev
        elif ev.get("type") == "error":
            return jsonify({"error": {"message": ev.get("message"), "type": "server_error"}}), 500

    return jsonify({
        "id": cid,
        "object": "chat.completion",
        "created": created,
        "model": model_id,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "".join(toks)},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": int(done_ev.get("n_prompt") or 0),
            "completion_tokens": int(done_ev.get("n_gen") or 0),
            "total_tokens": int(done_ev.get("n_prompt") or 0) + int(done_ev.get("n_gen") or 0),
        },
        "jinxai_telemetry": {
            "tok_s": done_ev.get("tok_s"),
            "kv_reused": done_ev.get("kv_reused", 0),
            "hooks_fired": done_ev.get("hooks_fired", 0),
        },
    })


@app.route("/v1/images/generations", methods=["POST"])
def openai_images_generations():
    import time as _t
    d = request.get_json(force=True, silent=True) or {}
    prompt = str(d.get("prompt", "")).strip()
    if not prompt:
        return jsonify({"error": {"message": "prompt is required", "type": "invalid_request_error"}}), 400
    size_str = str(d.get("size", "512x512"))
    try:
        w_s, h_s = size_str.lower().split("x", 1)
        w, h = int(w_s), int(h_s)
    except Exception:
        w, h = 512, 512
    try:
        n_imgs = max(1, min(4, int(d.get("n", 1))))
        res = generate_rf_image(
            prompt=prompt,
            rf_state=daemon.get_rf_state(),
            profile_id=str(d.get("model") or "sd15-turbo-1step"),
            width=w,
            height=h,
            steps=int(d["steps"]) if d.get("steps") is not None else 1,
            auto_batch=(n_imgs == 1 and bool(d.get("auto_batch", False))),
            batch_count=n_imgs if n_imgs > 1 else None,
            before_local_vram_hook=lambda: gguf_swapper.acquire("visual", prof_id),
        )
        data_items = [
            {"b64_json": v["image_data_url"].split(",", 1)[-1], "revised_prompt": prompt}
            for v in (res.get("images") or [{"image_data_url": res["image_data_url"]}])
        ]
        return jsonify({
            "created": int(_t.time()),
            "data": data_items,
            "jinxai_telemetry": {
                "execution_mode": res.get("execution_mode"),
                "elapsed_ms": res.get("elapsed_ms"),
                "ms_per_image": res.get("ms_per_image"),
                "batch_count": res.get("batch_count", len(data_items)),
                "rf_seed": res.get("seed"),
            },
        })
    except Exception as exc:
        return jsonify({"error": {"message": str(exc), "type": "server_error"}}), 500


# =====================================================================
# EMBEDDED LORA IMAGE LIBRARIES + AUTO-CAPTIONER + LORA TRAINER API
# =====================================================================
@app.route("/api/sd/loras", methods=["GET"])
def api_sd_loras():
    return jsonify({
        "loras": list_available_sd_loras(),
        "lora_dir": sd_warm_server_status().get("lora_dir", ""),
    })


@app.route("/api/lora/doctor", methods=["GET"])
def api_lora_doctor():
    return jsonify(lora_studio.trainer_doctor())


@app.route("/api/lora/libraries", methods=["GET", "POST"])
def api_lora_libraries():
    if request.method == "GET":
        return jsonify({"libraries": lora_studio.list_libraries()})
    d = request.get_json(force=True, silent=True) or {}
    name = str(d.get("name", "")).strip()
    if not name:
        return jsonify({"error": "Library name is required"}), 400
    lib = lora_studio.create_library(
        name=name,
        trigger_word=str(d.get("trigger_word", "")),
        base_model=str(d.get("base_model", "sd15")),
        rank=int(d.get("rank", 8)),
        steps=int(d.get("steps", 150)),
        lr=float(d.get("lr", 1e-4)),
        resolution=int(d.get("resolution", 384)),
        description=str(d.get("description", "")),
    )
    return jsonify({"ok": True, "library": lib})


@app.route("/api/lora/libraries/<lib_id>", methods=["GET", "PATCH"])
def api_lora_library_detail(lib_id: str):
    if request.method == "GET":
        lib = lora_studio.get_library(lib_id)
        if not lib:
            return jsonify({"error": "Library not found"}), 404
        return jsonify({"library": lib})
    d = request.get_json(force=True, silent=True) or {}
    lib = lora_studio.update_library(lib_id, d)
    if not lib:
        return jsonify({"error": "Library not found"}), 404
    return jsonify({"ok": True, "library": lib})


@app.route("/api/lora/libraries/<lib_id>/upload", methods=["POST"])
def api_lora_library_upload(lib_id: str):
    added: List[Dict] = []
    errors: List[str] = []
    rf_seq = int((daemon.get_rf_state() or {}).get("sweep_seq", 0))

    if request.files:
        for fobj in request.files.getlist("files"):
            try:
                raw = fobj.read()
                if not raw:
                    continue
                res = lora_studio.add_image_bytes(
                    lib_id,
                    raw,
                    filename=fobj.filename or "upload.png",
                    caption=str(request.form.get("caption", "")),
                    source="upload",
                    rf_sweep=rf_seq,
                )
                added.append(res)
            except Exception as exc:
                errors.append(f"{fobj.filename}: {exc}")
    else:
        d = request.get_json(force=True, silent=True) or {}
        items = d.get("images")
        if not isinstance(items, list):
            if d.get("data_url"):
                items = [d]
            else:
                return jsonify({"error": "Provide multipart files or JSON {data_url} / {images: [...]}"}), 400
        for item in items[:60]:
            try:
                durl = str(item.get("data_url", ""))
                if not durl:
                    continue
                res = lora_studio.add_image_data_url(
                    lib_id,
                    durl,
                    filename=str(item.get("filename", "image.png")),
                    caption=str(item.get("caption", "")),
                    source=str(item.get("source", "upload")),
                    rf_sweep=int(item.get("rf_sweep", rf_seq)),
                )
                added.append(res)
            except Exception as exc:
                errors.append(str(exc))

    return jsonify({"ok": True, "added": added, "count": len(added), "errors": errors})


@app.route("/api/lora/libraries/<lib_id>/import-folder", methods=["POST"])
def api_lora_library_import_folder(lib_id: str):
    d = request.get_json(force=True, silent=True) or {}
    folder = str(d.get("folder_path", "")).strip()
    if not folder:
        return jsonify({"error": "folder_path is required"}), 400
    try:
        res = lora_studio.import_local_folder(lib_id, folder, max_images=int(d.get("max_images", 120)))
        return jsonify({"ok": True, **res})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/lora/images/<image_id>/raw", methods=["GET"])
def api_lora_image_raw(image_id: str):
    path = lora_studio.get_image_file_path(image_id)
    if not path:
        return jsonify({"error": "Image not found"}), 404
    return send_file(path, mimetype="image/png")


@app.route("/api/lora/images/<image_id>", methods=["PATCH"])
def api_lora_image_caption(image_id: str):
    d = request.get_json(force=True, silent=True) or {}
    updated = lora_studio.update_image_caption(image_id, str(d.get("caption", "")))
    if not updated:
        return jsonify({"error": "Image not found"}), 404
    return jsonify({"ok": True, "image": updated})


@app.route("/api/lora/images/<image_id>/unlink", methods=["POST"])
def api_lora_image_unlink(image_id: str):
    ok = lora_studio.unlink_image_from_library(image_id)
    return jsonify({"ok": ok})


@app.route("/api/lora/libraries/<lib_id>/auto-caption", methods=["POST"])
def api_lora_auto_caption(lib_id: str):
    d = request.get_json(force=True, silent=True) or {}
    overwrite = bool(d.get("overwrite", False))
    daemon.ensure_started()
    if not daemon._vision_ready:
        return jsonify({"error": "Local Qwen2-VL vision encoder (mmproj) is not loaded."}), 400

    def _caption_with_qwen(data_url: str, trigger_word: str) -> str:
        sys_p = (
            "You are a Stable Diffusion LoRA dataset captioner. Output ONE concise comma-separated line "
            "(20-40 words) describing subject, composition, camera angle, lighting, color palette, and texture. "
            "No preamble, no quotes."
        )
        msgs = [{"role": "user", "content": f"Caption this training image for trigger '{trigger_word}'."}]
        out_chunks: List[str] = []
        for ev in daemon.stream_chat(
            messages=msgs,
            image_data_urls=[data_url],
            n_predict=72,
            temp=0.35,
            rf_alpha=0.0,
            rf_log_beta=0.0,
            ent_couple=0.0,
            pert_couple=0.0,
            band_bias=0.0,
            use_rf_rng=False,
            inject_rf_context=False,
            system_prompt=sys_p,
        ):
            if ev.get("type") == "token":
                out_chunks.append(ev.get("text", ""))
            elif ev.get("type") == "error":
                raise RuntimeError(ev.get("message", "Qwen2-VL captioning failed"))
        return "".join(out_chunks).strip()

    try:
        state = lora_studio.start_auto_caption(lib_id, _caption_with_qwen, overwrite=overwrite)
        return jsonify({"ok": True, "caption_job": state})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/lora/libraries/<lib_id>/train", methods=["POST"])
def api_lora_train(lib_id: str):
    d = request.get_json(force=True, silent=True) or {}
    backend = str(d.get("backend", "local_sd15_peft")).strip()
    overrides = {
        k: d[k]
        for k in (
            "rank", "steps", "lr", "resolution", "device", "base_checkpoint",
            "min_snr_gamma", "logit_normal", "loraplus_ratio", "blora", "curriculum", "force_replace",
        )
        if k in d and d[k] is not None
    }
    def _release_all_gpu_vram() -> None:
        stop_warm_sd_server()
        daemon.park_for_vram()

    try:
        job = lora_studio.start_training_job(
            library_id=lib_id,
            backend=backend,
            overrides=overrides,
            before_local_gpu_hook=_release_all_gpu_vram if backend == "local_sd15_peft" else None,
        )
        session_log.append_event(
            "main",
            "lora_train",
            "assistant",
            f"Started LoRA job {job.get('job_id')} on library '{lib_id}' ({backend})",
            meta={"job_id": job.get("job_id"), "backend": backend},
        )
        return jsonify({"ok": True, "job": job})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/lora/libraries/<lib_id>/download-pack", methods=["GET"])
def api_lora_download_pack(lib_id: str):
    try:
        pack = lora_studio.export_training_pack(lib_id)
        return send_file(pack["zip_path"], as_attachment=True, download_name=pack["zip_name"])
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/lora/jobs", methods=["GET"])
def api_lora_jobs():
    return jsonify({"jobs": lora_studio.list_jobs(limit=20)})


@app.route("/api/lora/jobs/<job_id>/cancel", methods=["POST"])
def api_lora_job_cancel(job_id: str):
    return jsonify({"ok": lora_studio.cancel_job(job_id)})


@app.route("/api/lora/jobs/cancel-all", methods=["POST"])
def api_lora_jobs_cancel_all():
    return jsonify({"ok": True, "cancelled": lora_studio.cancel_all_jobs()})


# =====================================================================
# JS-GGUF SURGICAL MODEL FORGE API (100% CUSTOM MODELS ONLY)
# =====================================================================
@app.route("/api/surgical/status", methods=["GET"])
def api_surgical_status():
    return jsonify(surgical_forge.status())


@app.route("/api/surgical/models", methods=["GET"])
def api_surgical_models():
    return jsonify({"models": list_custom_models()})


@app.route("/api/surgical/inspect", methods=["POST"])
def api_surgical_inspect():
    d = request.get_json(force=True, silent=True) or {}
    path = str(d.get("path", "")).strip()
    if not path:
        return jsonify({"error": "path is required"}), 400
    return jsonify(inspect_model_header(path))


@app.route("/api/surgical/splice", methods=["POST"])
def api_surgical_splice():
    d = request.get_json(force=True, silent=True) or {}
    try:
        job = surgical_forge.start_surgical_splice(
            model_a_path=str(d.get("model_a_path", "")),
            model_b_path=str(d.get("model_b_path", "")),
            output_name=str(d.get("output_name", "")),
            mode=str(d.get("mode", "block_splice")),
            alpha=float(d.get("alpha", 0.5)),
            also_export_gguf=bool(d.get("also_export_gguf", True)),
            gguf_type=str(d.get("gguf_type", "q8_0")),
        )
        return jsonify({"ok": True, "job": job})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/surgical/bake-lora", methods=["POST"])
def api_surgical_bake_lora():
    d = request.get_json(force=True, silent=True) or {}
    try:
        job = surgical_forge.start_bake_lora(
            base_model_path=str(d.get("base_model_path", "")),
            lora_path=str(d.get("lora_path", "")),
            output_name=str(d.get("output_name", "")),
            strength=float(d.get("strength", 0.85)),
            also_export_gguf=bool(d.get("also_export_gguf", True)),
            gguf_type=str(d.get("gguf_type", "q8_0")),
        )
        return jsonify({"ok": True, "job": job})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/surgical/export-gguf", methods=["POST"])
def api_surgical_export_gguf():
    d = request.get_json(force=True, silent=True) or {}
    try:
        job = surgical_forge.start_export_gguf(
            src_path=str(d.get("src_path", "")),
            output_name=str(d.get("output_name", "")),
            gguf_type=str(d.get("gguf_type", "q8_0")),
        )
        return jsonify({"ok": True, "job": job})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/surgical/jobs", methods=["GET"])
def api_surgical_jobs():
    return jsonify({"jobs": surgical_forge.list_jobs()})


# =====================================================================
# ZERO-CLOUD REPE CONTROL VECTOR TRAINER + HOT-SWAP TEXT LORA + VISION CURATOR (v2.3.0)
# =====================================================================
@app.route("/api/cvec/status", methods=["GET"])
def api_cvec_status():
    return jsonify(cvec_studio.status())


@app.route("/api/cvec/preset/<preset_key>", methods=["GET"])
def api_cvec_preset(preset_key: str):
    pr = CVEC_PRESETS.get(preset_key)
    if not pr:
        return jsonify({"error": f"Unknown preset: {preset_key}"}), 404
    return jsonify(pr)


@app.route("/api/cvec/train", methods=["POST"])
def api_cvec_train():
    d = request.get_json(force=True, silent=True) or {}
    name = str(d.get("name", "custom_steering")).strip()
    preset_key = str(d.get("preset", "")).strip()
    if preset_key and preset_key in CVEC_PRESETS:
        pos = CVEC_PRESETS[preset_key]["positive"]
        neg = CVEC_PRESETS[preset_key]["negative"]
    else:
        pos_raw = d.get("positive") or []
        neg_raw = d.get("negative") or []
        pos = pos_raw.splitlines() if isinstance(pos_raw, str) else list(pos_raw)
        neg = neg_raw.splitlines() if isinstance(neg_raw, str) else list(neg_raw)
    try:
        job = cvec_studio.start_train_cvec(
            name=name,
            model_path=str(d.get("model_path") or daemon.profile["model"]),
            positive_lines=pos,
            negative_lines=neg,
            method=str(d.get("method", "pca")),
            n_gpu_layers=int(d.get("n_gpu_layers", 29)),
            pca_iter=int(d.get("pca_iter", 1000)),
        )
        return jsonify({"ok": True, "job": job})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/cvec/jobs", methods=["GET"])
def api_cvec_jobs():
    return jsonify({"jobs": cvec_studio.list_jobs()})


@app.route("/api/llm/cvec", methods=["POST"])
def api_llm_apply_cvec():
    d = request.get_json(force=True, silent=True) or {}
    try:
        res = daemon.set_control_vector(
            path=str(d.get("path", "")).strip(),
            scale=float(d.get("scale", 1.0)),
            il_start=int(d.get("il_start", 8)),
            il_end=int(d.get("il_end", 24)),
        )
        return jsonify({"ok": True, **res})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/llm/loras", methods=["POST"])
def api_llm_apply_loras():
    d = request.get_json(force=True, silent=True) or {}
    loras = d.get("loras") if isinstance(d.get("loras"), list) else []
    try:
        res = daemon.set_text_loras(loras)
        return jsonify({"ok": True, **res})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/engineer/status", methods=["GET"])
def api_engineer_status():
    return jsonify(predictive_engineer.status())


@app.route("/api/engineer/start", methods=["POST"])
def api_engineer_start():
    d = request.get_json(force=True, silent=True) or {}
    title = str(d.get("title") or "JINXAI Software Title").strip()
    project_dir = str(d.get("project_dir") or BASE_DIR).strip()
    goal = str(d.get("goal") or "Complete, harden, and innovate on this software title.").strip()
    max_cycles = int(d.get("max_cycles", 0))  # 0 = infinite continuous until stopped
    cycle_delay_s = float(d.get("cycle_delay_s", 5.0))

    def _llm_call(prompt_txt: str) -> str:
        daemon.ensure_started()
        toks = []
        for ev in daemon.stream_chat(
            [{"role": "user", "content": prompt_txt}],
            n_predict=220,
            temp=0.25,
            rf_alpha=0.01,
        ):
            if ev.get("type") == "token":
                toks.append(ev.get("text", ""))
        return "".join(toks).strip()

    try:
        st = predictive_engineer.start_run(
            title=title,
            project_dir=project_dir,
            goal=goal,
            llm_fn=_llm_call,
            max_cycles=max_cycles,
            cycle_delay_s=cycle_delay_s,
        )
        return jsonify({"ok": True, **st})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/engineer/stop", methods=["POST"])
def api_engineer_stop():
    return jsonify({"ok": True, **predictive_engineer.stop_run()})


@app.route("/api/pro/status", methods=["GET"])
def api_pro_status():
    from jinxai_core import pro_tier
    return jsonify(pro_tier.get_pro_status())


@app.route("/api/pro/activate", methods=["POST"])
def api_pro_activate():
    from jinxai_core import pro_tier
    d = request.get_json(force=True, silent=True) or {}
    action = str(d.get("action") or "trial")
    license_key = str(d.get("license_key") or "")
    return jsonify(pro_tier.set_pro_tier(action=action, license_key=license_key))


@app.route("/api/audio", methods=["POST"])
def api_generate_audio():
    from jinxai_core import audio_studio, pro_tier
    d = request.get_json(force=True, silent=True) or {}
    prompt = str(d.get("prompt") or "").strip()
    mode = str(d.get("mode") or "speech").strip().lower()
    duration_s = float(d.get("duration_s", 4.0))
    quality = str(d.get("quality") or "standard").strip().lower()
    is_pro = pro_tier.is_pro_enabled()
    if quality == "pro" and not is_pro:
        return jsonify({
            "ok": False,
            "requires_pro": True,
            "pro_feature_id": "pro_audio_studio",
            "error": "48kHz Stereo Mastering & 12s Synth requires JINXAI Pro Tier.",
        }), 402
    res = audio_studio.generate_audio(
        prompt=prompt,
        mode=mode,
        duration_s=duration_s,
        is_pro=(is_pro and quality == "pro") or is_pro,
    )
    return jsonify(res), (200 if res.get("ok") else 400)


@app.route("/api/superagents", methods=["GET"])
def api_superagents_list():
    from jinxai_core import pro_tier, superagent_hub
    return jsonify(superagent_hub.list_superagents(is_pro=pro_tier.is_pro_enabled()))


@app.route("/api/superagents/run", methods=["POST"])
def api_superagents_run():
    from jinxai_core import pro_tier, superagent_hub
    d = request.get_json(force=True, silent=True) or {}
    agent_id = str(d.get("agent_id") or "verified-answer").strip()
    task = str(d.get("task") or d.get("prompt") or "").strip()
    if not task:
        return jsonify({"ok": False, "error": "task is required"}), 400

    def _llm(sys_p: str, user_p: str) -> str:
        daemon.ensure_started()
        toks = []
        for ev in daemon.stream_chat(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
            n_predict=260,
            temp=0.25,
            rf_alpha=0.01,
        ):
            if ev.get("type") == "token":
                toks.append(ev.get("text", ""))
        return "".join(toks).strip()

    res = superagent_hub.run_superagent(
        agent_id=agent_id,
        task=task,
        llm_call=_llm,
        is_pro=pro_tier.is_pro_enabled(),
    )
    if res.get("requires_pro"):
        try:
            from jinxai_core.whitelabel_currency import whitelabel_currency
            res["earned_reward"] = whitelabel_currency.earn_for_activity(
                "image_gen",
                tenant_id=str(data.get("tenant_id") or "jinxai-spark"),
                api_token=str(data.get("wallet_token") or "wltok_demo_buyer_100"),
                proof_note=f"imagine:{res['profile_id']}:{res['seed']}",
            )
        except Exception:
            pass
        return jsonify(res), 402
    return jsonify(res), (200 if res.get("ok") else 400)


@app.route("/api/bio-brain/status", methods=["GET"])
def api_bio_brain_status():
    from jinxai_core.bio_latent_brain import get_bio_brain
    return jsonify(get_bio_brain().status())


@app.route("/api/bio-brain/wake", methods=["POST"])
def api_bio_brain_wake():
    from jinxai_core import pro_tier
    from jinxai_core.bio_latent_brain import get_bio_brain
    d = request.get_json(force=True, silent=True) or {}
    steps = int(d.get("steps", 15))
    use_rf = bool(d.get("use_rf", True))
    is_pro = pro_tier.is_pro_enabled()
    if steps > 30 and not is_pro:
        return jsonify({
            "ok": False,
            "requires_pro": True,
            "pro_feature_id": "pro_bio_brain_deep",
            "error": "Deep Plasticity (>30 Wake ticks / batch) requires JINXAI Pro Tier.",
        }), 402
    rf_state = daemon.get_rf_state() if use_rf else None
    return jsonify(get_bio_brain().run_wake(steps=steps, rf_state=rf_state))


@app.route("/api/bio-brain/sleep", methods=["POST"])
def api_bio_brain_sleep():
    from jinxai_core.bio_latent_brain import get_bio_brain
    d = request.get_json(force=True, silent=True) or {}
    replay_steps = int(d.get("replay_steps", 35))
    return jsonify(get_bio_brain().run_sleep(replay_steps=replay_steps))


@app.route("/api/bio-brain/think", methods=["POST"])
def api_bio_brain_think():
    from jinxai_core.bio_latent_brain import get_bio_brain
    d = request.get_json(force=True, silent=True) or {}
    prompt = str(d.get("prompt") or "").strip()
    ticks = int(d.get("ticks", 5))
    use_rf = bool(d.get("use_rf", True))
    rf_state = daemon.get_rf_state() if use_rf else None
    return jsonify(get_bio_brain().think(prompt=prompt, rf_state=rf_state, ticks=ticks))


@app.route("/api/web/search", methods=["POST"])
def api_web_search():
    from jinxai_core import pro_tier, web_rag
    d = request.get_json(force=True, silent=True) or {}
    query = str(d.get("query") or d.get("prompt") or "").strip()
    deep = bool(d.get("deep", False))
    if deep and not pro_tier.is_pro_enabled():
        return jsonify({
            "ok": False,
            "requires_pro": True,
            "pro_feature_id": "pro_deep_web",
            "error": "Deep Web Research requires JINXAI Pro Tier.",
        }), 402
    urls = web_rag.URL_RE.findall(query)
    clean_q = web_rag.rewrite_search_query(query)
    return jsonify(web_rag.web_search(clean_q, deep=deep, urls=urls))


@app.route("/api/bitwise/status", methods=["GET"])
def api_bitwise_status():
    from jinxai_core.bitwise_gguf_engine import get_bitwise_engine
    return jsonify(get_bitwise_engine().status())


@app.route("/api/bitwise/run", methods=["POST"])
def api_bitwise_run():
    from jinxai_core.bitwise_gguf_engine import get_bitwise_engine
    d = request.get_json(force=True, silent=True) or {}
    prompt = str(d.get("prompt") or "bitwise associative reflection").strip()
    store_in_sdm = bool(d.get("store_in_sdm", True))
    decay = int(d.get("state_decay_shift", 2))
    return jsonify(get_bitwise_engine().step(prompt=prompt, store_in_sdm=store_in_sdm, state_decay_shift=decay))


@app.route("/api/bitwise/shader", methods=["GET"])
def api_bitwise_shader():
    from jinxai_core.bitwise_gguf_engine import SHADER_PATH
    if not SHADER_PATH.exists():
        return jsonify({"ok": False, "error": "Shader not found"}), 404
    return Response(SHADER_PATH.read_text(encoding="utf-8"), mimetype="text/plain")


@app.route("/api/bitwise/wgsl", methods=["GET"])
def api_bitwise_wgsl():
    from jinxai_core.bitwise_plugins import WGSL_PATH
    if not WGSL_PATH.exists():
        return jsonify({"ok": False, "error": "WGSL shader not found"}), 404
    return Response(WGSL_PATH.read_text(encoding="utf-8"), mimetype="text/plain")


@app.route("/api/bitwise/plugins", methods=["GET"])
def api_bitwise_plugins_list():
    from jinxai_core.bitwise_plugins import bitwise_plugins
    return jsonify(bitwise_plugins.list_plugins())


@app.route("/api/bitwise/plugins/toggle", methods=["POST"])
def api_bitwise_plugins_toggle():
    from jinxai_core.bitwise_plugins import bitwise_plugins
    d = request.get_json(force=True, silent=True) or {}
    res = bitwise_plugins.toggle_plugin(str(d.get("plugin_id") or ""), bool(d.get("enabled", True)))
    return jsonify(res), (200 if res.get("ok") else 400)


@app.route("/api/bitwise/plugins/run", methods=["POST"])
def api_bitwise_plugins_run():
    from jinxai_core.bitwise_plugins import bitwise_plugins
    d = request.get_json(force=True, silent=True) or {}
    res = bitwise_plugins.run_plugin(str(d.get("plugin_id") or "lsh_hopfield_sdm"), str(d.get("prompt") or ""))
    return jsonify(res), (200 if res.get("ok") else 400)


@app.route("/api/awareness/status", methods=["GET"])
def api_awareness_status():
    from jinxai_core import omni_awareness, pro_tier
    sid = str(request.args.get("session_id") or "main")
    snap = omni_awareness.build_omni_awareness(
        prompt="status inspection",
        session_id=sid,
        rf_state=daemon.get_rf_state(),
        active_profile=daemon.profile,
        headers=dict(request.headers),
        is_pro=pro_tier.is_pro_enabled(),
    )
    snap.pop("prompt_block", None)
    return jsonify(snap)


@app.route("/api/awareness/goal", methods=["POST"])
def api_awareness_goal():
    from jinxai_core import omni_awareness
    d = request.get_json(force=True, silent=True) or {}
    sid = str(d.get("session_id") or "main")
    goal = str(d.get("goal") or "").strip()
    if not goal:
        return jsonify({"ok": False, "error": "goal is required"}), 400
    res = omni_awareness.get_or_update_goal(sid, goal, "conversation", "focused", explicit_goal=goal)
    return jsonify({"ok": True, "session_id": sid, **res})


@app.route("/api/awareness/self-program", methods=["POST"])
def api_awareness_self_program():
    from jinxai_core import omni_awareness
    d = request.get_json(force=True, silent=True) or {}
    res = omni_awareness.self_program_skill(
        name=str(d.get("name") or ""),
        description=str(d.get("description") or ""),
        code=str(d.get("code") or ""),
    )
    return jsonify(res), (200 if res.get("ok") else 400)


@app.route("/api/swap/status", methods=["GET"])
def api_swap_status():
    return jsonify(gguf_swapper.status())


@app.route("/api/swap/park", methods=["POST"])
def api_swap_park():
    return jsonify(gguf_swapper.park_all(reason="manual_api"))


@app.route("/api/swap/config", methods=["POST"])
def api_swap_config():
    d = request.get_json(force=True, silent=True) or {}
    return jsonify(gguf_swapper.configure(
        idle_timeout_s=d.get("idle_timeout_s"),
        high_ram_pct=d.get("high_ram_pct"),
    ))


@app.route("/api/te/status", methods=["GET"])
def api_te_status():
    from jinxai_core import vlm_micro_detailer
    prop_dir = os.path.join(data_dir(), "proprietary_models")
    te_file = os.path.join(prop_dir, "JINXAI-RF-AI-Compute-System-TE-v1.safetensors")
    return jsonify({
        "ok": True,
        "encoder": "JINXAI RF-AI COMPUTE SYSTEM · TE-v2-16K Hierarchical Perceiver",
        "max_tokens": vlm_micro_detailer.MAX_TE_TOKENS,
        "chunk_size": vlm_micro_detailer.CHUNK_SIZE,
        "chunk_stride": vlm_micro_detailer.CHUNK_STRIDE,
        "weights_present": os.path.exists(te_file),
        "weights_mb": round(os.path.getsize(te_file) / (1024 * 1024), 2) if os.path.exists(te_file) else 0.0,
        "vlm_micro_detailing": True,
    })


@app.route("/api/te/detail", methods=["POST"])
def api_te_detail():
    from jinxai_core import vlm_micro_detailer
    d = request.get_json(force=True, silent=True) or {}
    prompt = str(d.get("prompt") or "").strip()
    passes = int(d.get("passes", 3))
    use_vlm = bool(d.get("use_vlm", True))
    img_url = d.get("image_data_url") or None

    def _vlm_call(vlm_prompt: str, img: Optional[str]) -> str:
        daemon.ensure_started()
        toks = []
        for ev in daemon.stream_chat(
            [{"role": "user", "content": vlm_prompt}],
            image_data_urls=[img] if img else [],
            n_predict=140,
            temp=0.45,
            rf_alpha=0.01,
        ):
            if ev.get("type") == "token":
                toks.append(ev.get("text", ""))
        return "".join(toks).strip()

    res = vlm_micro_detailer.run_iterative_16k_micro_detailing(
        prompt=prompt,
        passes=passes,
        image_data_url=img_url,
        vlm_fn=_vlm_call if use_vlm else None,
    )
    return jsonify(res), (200 if res.get("ok") else 400)


@app.route("/api/workspaces", methods=["GET", "POST"])
def api_workspaces():
    from jinxai_core import pro_tier
    from jinxai_core.collab_workspaces import collab_workspaces
    if request.method == "GET":
        return jsonify(collab_workspaces.list_workspaces())
    d = request.get_json(force=True, silent=True) or {}
    res = collab_workspaces.create_workspace(
        name=str(d.get("name") or ""),
        description=str(d.get("description") or ""),
        owner=str(d.get("owner") or "Operator"),
        shared_goal=str(d.get("shared_goal") or ""),
        is_pro=pro_tier.is_pro_enabled(),
    )
    if res.get("requires_pro"):
        try:
            from jinxai_core.whitelabel_currency import whitelabel_currency
            res["earned_reward"] = whitelabel_currency.earn_for_activity(
                "image_gen",
                tenant_id=str(data.get("tenant_id") or "jinxai-spark"),
                api_token=str(data.get("wallet_token") or "wltok_demo_buyer_100"),
                proof_note=f"imagine:{res['profile_id']}:{res['seed']}",
            )
        except Exception:
            pass
        return jsonify(res), 402
    return jsonify(res), (200 if res.get("ok") else 400)


@app.route("/api/workspaces/join", methods=["POST"])
def api_workspaces_join():
    from jinxai_core.collab_workspaces import collab_workspaces
    d = request.get_json(force=True, silent=True) or {}
    res = collab_workspaces.join_by_code(
        invite_code=str(d.get("invite_code") or ""),
        member_name=str(d.get("member_name") or "Guest"),
    )
    return jsonify(res), (200 if res.get("ok") else 404)


@app.route("/api/workspaces/<ws_id>", methods=["GET"])
def api_workspace_detail(ws_id: str):
    from jinxai_core.collab_workspaces import collab_workspaces
    res = collab_workspaces.get_workspace(ws_id)
    return jsonify(res), (200 if res.get("ok") else 404)


@app.route("/api/workspaces/<ws_id>/post", methods=["POST"])
def api_workspace_post(ws_id: str):
    from jinxai_core.collab_workspaces import collab_workspaces
    d = request.get_json(force=True, silent=True) or {}
    res = collab_workspaces.post_message(
        ws_id=ws_id,
        author=str(d.get("author") or "Operator"),
        content=str(d.get("content") or ""),
        kind=str(d.get("kind") or "chat"),
        pin_file=d.get("pin_file"),
        shared_goal=d.get("shared_goal"),
    )
    return jsonify(res), (200 if res.get("ok") else 400)


@app.route("/api/workspaces/<ws_id>/ask-ai", methods=["POST"])
def api_workspace_ask_ai(ws_id: str):
    from jinxai_core.collab_workspaces import collab_workspaces
    d = request.get_json(force=True, silent=True) or {}
    prompt = str(d.get("prompt") or "").strip()
    author = str(d.get("author") or "Operator").strip()
    if not prompt:
        return jsonify({"ok": False, "error": "prompt is required"}), 400
    ws = collab_workspaces.get_workspace(ws_id)
    if not ws.get("ok"):
        return jsonify(ws), 404
    collab_workspaces.post_message(ws_id, author, prompt, kind="chat")
    w = ws["workspace"]
    recent = "\n".join(f"{m['author']}: {m['content']}" for m in w["messages"][-6:])
    sys_p = f"You are JINXAI RF-AI COMPUTE SYSTEM collaborating in workspace '{w['name']}'. Goal: {w['shared_goal']}. Pinned files: {w['pinned_files']}. Be concise and actionable."
    try:
        daemon.ensure_started()
        toks = []
        for ev in daemon.stream_chat(
            [{"role": "user", "content": f"Recent room context:\n{recent}\n\nRequest from {author}: {prompt}"}],
            n_predict=180,
            temp=0.4,
            rf_alpha=0.01,
            system_prompt=sys_p,
        ):
            if ev.get("type") == "token":
                toks.append(ev.get("text", ""))
        reply = "".join(toks).strip() or "(no reply)"
        posted = collab_workspaces.post_message(ws_id, "JINXAI-OmniRF", reply, kind="ai_reply")
        return jsonify({"ok": True, "reply": reply, "message": posted.get("message")})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.route("/api/workspaces/<ws_id>/stream", methods=["GET"])
def api_workspace_stream(ws_id: str):
    from jinxai_core.collab_workspaces import collab_workspaces
    return Response(stream_with_context(collab_workspaces.subscribe(ws_id)), mimetype="text/event-stream")


@app.route("/install.ps1", methods=["GET"])
def serve_install_ps1():
    ps1_path = os.path.join(STATIC_DIR, "install.ps1")
    if not os.path.exists(ps1_path):
        return Response("# install.ps1 not found\n", status=404, mimetype="text/plain")
    with open(ps1_path, "r", encoding="utf-8") as fh:
        return Response(fh.read(), mimetype="text/plain; charset=utf-8")


@app.route("/webos", methods=["GET"])
def serve_webos():
    return send_from_directory(STATIC_DIR, "webos.html")


@app.route("/api/proprietary/status", methods=["GET"])
def api_proprietary_status():
    """
    Reports Rule-G5 verified status of JINXAI's private closed-weight GGUF & Text Encoder vault,
    plus a live vault fingerprint, newest artifacts, and active training/forge job progress
    so the UI can auto-initialize new GGUF/SafeTensors models with zero reload!
    """
    import hashlib as _hl

    prop_dir = os.path.join(data_dir(), "proprietary_models")
    models = []
    for label, role, fname in [
        ("JINXAI RF-AI Compute System · OmniRF-2B-v1", "Fast Multimodal Brain (LLM + Vision + Tools + RF0)", "JINXAI-RF-AI-Compute-System-OmniRF-2B-Q4_K_M.gguf"),
        ("JINXAI RF-AI Compute System · OmniRF-8B-v1 (Compact)", "Flagship English-Pruned 8B Brain (Qwen+DeepSeek Distilled · Q3_K_M)", "JINXAI-RF-AI-Compute-System-OmniRF-8B-Q3_K_M.gguf"),
        ("JINXAI RF-AI Compute System · Vision mmproj", "Paired Vision Projector GGUF (Q8_0)", "JINXAI-RF-AI-Compute-System-Vision-mmproj-Q8_0.gguf"),
        ("JINXAI RF-AI Compute System · Art-v1", "Paired Visual Diffusion GGUF (1-Step Turbo Vulkan)", "JINXAI-RF-AI-Compute-System-Art-v1-Q8_0.gguf"),
        ("JINXAI RF-AI Compute System · TE-v1", "Cross-Modal Perceiver + SwiGLU + RF-Prefix Text Encoder", "JINXAI-RF-AI-Compute-System-TE-v1.safetensors"),
    ]:
        fp = os.path.join(prop_dir, fname)
        info = inspect_model_header(fp) if os.path.isfile(fp) else {"ok": False, "g5_valid": False}
        is_gguf = fname.endswith(".gguf")
        models.append({
            "name": label,
            "role": role,
            "filename": fname,
            "exists": os.path.isfile(fp),
            "size_mb": info.get("size_mb", 0.0),
            "tensor_count": info.get("tensor_count", 0),
            "gguf_version": info.get("version", 0) if is_gguf else None,
            "g5_valid": bool(info.get("g5_valid", False)) if is_gguf else bool(info.get("ok", False)),
            "mtime": round(os.path.getmtime(fp), 1) if os.path.isfile(fp) else 0,
            "closed_weights": True,
        })

    # Compute fast live fingerprint across proprietary_models, custom_models, SD_LORA_DIR, control_vectors
    fp_items = []
    latest_lora = None
    latest_visual = None
    latest_llm = None

    for l_item in list_available_sd_loras():
        lp = l_item.get("full_path") or l_item.get("path", "")
        if lp and os.path.isfile(lp):
            st = os.stat(lp)
            fp_items.append(f"lora:{l_item['name']}:{st.st_size}:{int(st.st_mtime)}")
            if latest_lora is None or st.st_mtime > latest_lora["mtime"]:
                latest_lora = {"name": l_item["name"], "mtime": st.st_mtime, "size_mb": round(st.st_size / 1048576, 2)}

    for sd_p in available_sd_profiles():
        sp = sd_p.get("model", "")
        if sp and os.path.isfile(sp):
            st = os.stat(sp)
            fp_items.append(f"sd:{sd_p['id']}:{st.st_size}:{int(st.st_mtime)}")
            if sd_p.get("proprietary") or sd_p["id"].startswith("custom:"):
                if latest_visual is None or st.st_mtime > latest_visual["mtime"]:
                    latest_visual = {"id": sd_p["id"], "name": sd_p["name"], "mtime": st.st_mtime}

    for llm_p in discover_llm_profiles():
        mp = llm_p.get("model", "")
        if mp and os.path.isfile(mp):
            st = os.stat(mp)
            fp_items.append(f"llm:{llm_p['id']}:{st.st_size}:{int(st.st_mtime)}")
            if llm_p.get("proprietary"):
                if latest_llm is None or st.st_mtime > latest_llm["mtime"]:
                    latest_llm = {"id": llm_p["id"], "name": llm_p["name"], "mtime": st.st_mtime}

    for m in models:
        if m["exists"]:
            fp_items.append(f"vault:{m['filename']}:{m['size_mb']}:{int(m['mtime'])}")

    vault_fp = _hl.sha1("|".join(sorted(fp_items)).encode("utf-8")).hexdigest()[:16]

    # Active training / forge / cvec jobs for live header progress across ALL UI modes
    active_jobs = []
    for j in lora_studio.list_jobs(limit=5):
        if j.get("status") in ("running", "starting"):
            active_jobs.append({
                "kind": "lora_train",
                "job_id": j.get("job_id"),
                "backend": j.get("backend"),
                "progress": float(j.get("progress") or 0.0),
                "step": int(j.get("current_step") or 0),
                "total": int(j.get("total_steps") or 0),
                "loss": j.get("loss"),
                "status": j.get("status"),
            })
    for fj in surgical_forge.list_jobs()[:5]:
        if fj.get("status") in ("running", "starting"):
            active_jobs.append({
                "kind": "surgical_forge",
                "job_id": fj.get("job_id"),
                "backend": fj.get("op"),
                "progress": float(fj.get("progress") or 0.0),
                "status": fj.get("status"),
            })
    for cj in cvec_studio.list_jobs()[:5]:
        if cj.get("status") in ("running", "starting"):
            active_jobs.append({
                "kind": "cvec_train",
                "job_id": cj.get("job_id"),
                "backend": "cvec",
                "progress": float(cj.get("progress") or 0.0),
                "status": cj.get("status"),
            })

    te_report_path = os.path.join(prop_dir, "JINXAI-TE-v1-report.json")
    te_report = {}
    if os.path.isfile(te_report_path):
        try:
            with open(te_report_path, "r", encoding="utf-8") as f:
                te_report = json.load(f)
        except Exception:
            pass

    return jsonify({
        "vault_dir": prop_dir,
        "vault_fingerprint": vault_fp,
        "modal_policy": "TRAINING_ONLY",
        "active_llm_id": daemon.profile.get("id"),
        "active_llm_proprietary": bool(daemon.profile.get("proprietary", False)),
        "models": models,
        "latest_lora": latest_lora,
        "latest_visual": latest_visual,
        "latest_llm": latest_llm,
        "active_jobs": active_jobs,
        "text_encoder_report": te_report,
    })


@app.route("/api/lora/curate-variants", methods=["POST"])
def api_curate_variants():
    """Closed-Loop Taste Engine: scores a batch of generated variants via Qwen2-VL and saves the winner."""
    d = request.get_json(force=True, silent=True) or {}
    prompt = str(d.get("prompt", "")).strip()
    variants = d.get("variants") or []
    library_id = str(d.get("library_id", "xeno_rf_style")).strip()
    auto_save = bool(d.get("auto_save", True))
    if not variants:
        return jsonify({"error": "variants array is required"}), 400
    daemon.ensure_started()
    if not daemon._vision_ready:
        return jsonify({"error": "Local Qwen2-VL vision encoder (mmproj) is not loaded."}), 400

    import re as _re
    scored = []
    for idx, v in enumerate(variants[:4]):
        durl = str(v.get("image_data_url", ""))
        seed = v.get("seed", idx)
        if not durl:
            continue
        # Downscale to 256px for ultra-fast local Qwen2-VL aesthetic critique
        thumb_url = durl
        if Image is not None and "," in durl:
            try:
                raw = base64.b64decode(durl.split(",", 1)[1])
                im = Image.open(io.BytesIO(raw)).convert("RGB")
                im.thumbnail((256, 256), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, format="PNG")
                thumb_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
            except Exception:
                pass

        sys_p = (
            "You are a strict visual art critic. Rate the image from 1 to 10 on prompt alignment, "
            "clarity, and aesthetics. Reply in ONE line starting with 'SCORE: <1-10> | ' followed by a 15-word caption."
        )
        msgs = [{"role": "user", "content": f"Target prompt: {prompt}\nScore and caption this variant."}]
        chunks: List[str] = []
        for ev in daemon.stream_chat(
            messages=msgs,
            image_data_urls=[thumb_url],
            n_predict=56,
            temp=0.25,
            rf_alpha=0.0,
            rf_log_beta=0.0,
            ent_couple=0.0,
            pert_couple=0.0,
            band_bias=0.0,
            use_rf_rng=False,
            inject_rf_context=False,
            system_prompt=sys_p,
        ):
            if ev.get("type") == "token":
                chunks.append(ev.get("text", ""))
        critique = "".join(chunks).strip().replace("\n", " ")
        m = _re.search(r"(\d+(?:\.\d+)?)\s*(?:/\s*10)?", critique)
        score = max(1.0, min(10.0, float(m.group(1)))) if m else 5.0
        caption_clean = _re.sub(r"^SCORE:\s*[\d\.]+(?:/10)?\s*\|?\s*", "", critique, flags=_re.IGNORECASE).strip()
        scored.append({"index": idx, "seed": seed, "score": score, "critique": critique, "caption": caption_clean or prompt})

    if not scored:
        return jsonify({"error": "No valid variant images provided"}), 400

    winner = max(scored, key=lambda x: x["score"])
    saved = None
    if auto_save:
        win_v = variants[winner["index"]]
        saved = lora_studio.add_image_data_url(
            library_id=library_id,
            data_url=str(win_v.get("image_data_url", "")),
            filename=f"jinxai_curated_s{winner['score']:.1f}_{winner['seed']}.png",
            caption=f"{prompt}, {winner['caption']}"[:360],
            source="vision_curator",
        )
    return jsonify({"ok": True, "scores": scored, "winner": winner, "saved_to_library": saved})


# =============================================================================
# Extreme-Harness Autonomous Agentic Swarm (/api/agentic/*)
# =============================================================================
def _swarm_local_llm_adapter(system_prompt: str, user_prompt: str, max_tokens: int = 600) -> str:
    """Runs one local JINXAI GGUF/FP32 completion for autonomous swarm steps."""
    chunks: List[str] = []
    for ev in daemon.stream_chat(
        messages=[{"role": "user", "content": user_prompt}],
        n_predict=max(64, min(1400, int(max_tokens))),
        temp=0.45,
        rf_alpha=0.0,
        rf_log_beta=0.0,
        ent_couple=0.0,
        pert_couple=0.0,
        band_bias=0.0,
        use_rf_rng=False,
        inject_rf_context=False,
        system_prompt=system_prompt,
    ):
        if ev.get("type") == "token":
            chunks.append(ev.get("text", ""))
    return "".join(chunks).strip()


@app.route("/api/agentic/state", methods=["GET"])
def api_agentic_state():
    from jinxai_core.agentic_swarm import agentic_swarm
    return jsonify({"ok": True, **agentic_swarm.get_mode_state()})


@app.route("/api/agentic/mode", methods=["POST"])
def api_agentic_mode():
    from jinxai_core.agentic_swarm import agentic_swarm
    data = request.get_json(force=True, silent=True) or {}
    return jsonify({"ok": True, **agentic_swarm.set_agentic_mode(bool(data.get("enabled", True)))})


@app.route("/api/agentic/jobs", methods=["GET", "POST"])
def api_agentic_jobs():
    from jinxai_core.agentic_swarm import agentic_swarm
    if request.method == "GET":
        return jsonify({"ok": True, "jobs": agentic_swarm.list_jobs(limit=int(request.args.get("limit", 20)))})
    data = request.get_json(force=True, silent=True) or {}
    goal = str(data.get("goal") or "").strip()
    if not goal:
        return jsonify({"ok": False, "error": "goal is required"}), 400
    job = agentic_swarm.start_job(
        goal=goal,
        mode=str(data.get("mode") or "full_autonomous"),
        auto_progress=bool(data.get("auto_progress", True)),
        max_tasks=int(data.get("max_tasks", 16)),
        allow_dynamic_spawn=bool(data.get("allow_dynamic_spawn", True)),
        local_llm_fn=_swarm_local_llm_adapter,
        get_rf_fn=daemon.get_rf_state,
    )
    return jsonify({"ok": True, "job": job})


@app.route("/api/agentic/jobs/<job_id>", methods=["GET"])
def api_agentic_job_detail(job_id: str):
    from jinxai_core.agentic_swarm import agentic_swarm
    job = agentic_swarm.get_job(job_id)
    if not job:
        return jsonify({"ok": False, "error": "job not found"}), 404
    return jsonify({"ok": True, "job": job})


@app.route("/api/agentic/jobs/<job_id>/stream", methods=["GET"])
def api_agentic_job_stream(job_id: str):
    from jinxai_core.agentic_swarm import agentic_swarm
    return Response(
        stream_with_context(agentic_swarm.subscribe(job_id)),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/agentic/jobs/<job_id>/stop", methods=["POST"])
def api_agentic_job_stop(job_id: str):
    from jinxai_core.agentic_swarm import agentic_swarm
    return jsonify({"ok": True, "job": agentic_swarm.stop_job(job_id)})


@app.route("/api/agentic/jobs/<job_id>/tasks", methods=["POST"])
def api_agentic_job_inject_task(job_id: str):
    from jinxai_core.agentic_swarm import agentic_swarm
    data = request.get_json(force=True, silent=True) or {}
    title = str(data.get("title") or "").strip()
    if not title:
        return jsonify({"ok": False, "error": "title is required"}), 400
    task = agentic_swarm.inject_task(
        job_id=job_id,
        title=title,
        role=str(data.get("role") or "executor"),
        tool_hint=str(data.get("tool") or "none"),
    )
    return jsonify({"ok": True, "task": task})


@app.route("/api/agentic/monitors", methods=["GET", "POST"])
def api_agentic_monitors():
    from jinxai_core.agentic_swarm import agentic_swarm
    if request.method == "GET":
        return jsonify({"ok": True, "monitors": agentic_swarm.list_monitors()})
    data = request.get_json(force=True, silent=True) or {}
    name = str(data.get("name") or "").strip() or "RF0 Anomaly Watch"
    mon = agentic_swarm.create_monitor(
        name=name,
        source=str(data.get("source") or "rf0"),
        condition=str(data.get("condition") or "perturbation_l2_db > 2.5"),
    )
    return jsonify({"ok": True, "monitor": mon})


@app.route("/api/agentic/monitors/check", methods=["POST"])
def api_agentic_monitors_check():
    from jinxai_core.agentic_swarm import agentic_swarm
    res = agentic_swarm.evaluate_monitors(rf_state=daemon.get_rf_state())
    return jsonify({"ok": True, "results": res})


# =============================================================================
# Unified Competitive Platform Hub: ML Ops (HF) · WebSim · Perchance · SeaArt
# =============================================================================
@app.route("/api/hub/models", methods=["GET"])
def api_hub_models():
    from jinxai_core.platform_hub import platform_hub
    models = platform_hub.list_ml_hub_models()
    return jsonify({"ok": True, "count": len(models), "models": models})


@app.route("/api/artifacts", methods=["GET", "POST"])
def api_artifacts():
    from jinxai_core.platform_hub import platform_hub
    if request.method == "GET":
        return jsonify({"ok": True, "artifacts": platform_hub.list_artifacts()})
    data = request.get_json(force=True, silent=True) or {}
    try:
        art = platform_hub.save_artifact(
            title=str(data.get("title") or "Untitled Artifact"),
            html_code=str(data.get("html_code") or ""),
            description=str(data.get("description") or ""),
            author=str(data.get("author") or "JINXAI Creator"),
            model_used=str(data.get("model_used") or "JINXAI-OmniRF-0.5B-FP32"),
            slug=str(data.get("slug") or "").strip() or None,
            forked_from=str(data.get("forked_from") or ""),
        )
        return jsonify({"ok": True, "artifact": art})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.route("/api/artifacts/generate", methods=["POST"])
def api_artifacts_generate():
    from jinxai_core.platform_hub import platform_hub
    data = request.get_json(force=True, silent=True) or {}
    prompt = str(data.get("prompt") or "").strip()
    if not prompt:
        return jsonify({"ok": False, "error": "prompt is required"}), 400
    art = platform_hub.generate_websim_artifact(
        prompt=prompt,
        author=str(data.get("author") or "JINXAI Creator"),
        local_llm_fn=_swarm_local_llm_adapter,
    )
    return jsonify({"ok": True, "artifact": art})


@app.route("/api/games/presets", methods=["GET"])
def api_games_presets():
    from jinxai_core.platform_hub import GAME_GENRE_PRESETS
    return jsonify({"ok": True, "presets": GAME_GENRE_PRESETS})


@app.route("/api/games/generate", methods=["POST"])
def api_games_generate():
    from jinxai_core.platform_hub import platform_hub
    data = request.get_json(force=True, silent=True) or {}
    prompt = str(data.get("prompt") or "").strip()
    genre = str(data.get("genre") or "arcade_shooter").strip()
    art = platform_hub.generate_game_artifact(
        prompt=prompt,
        genre=genre,
        author=str(data.get("author") or "JINXAI Game Creator"),
        local_llm_fn=_swarm_local_llm_adapter,
    )
    return jsonify({"ok": True, "game": art})


@app.route("/api/artifacts/<slug>", methods=["GET"])
def api_artifact_detail(slug: str):
    from jinxai_core.platform_hub import platform_hub
    art = platform_hub.get_artifact(slug)
    if not art:
        return jsonify({"ok": False, "error": "artifact not found"}), 404
    return jsonify({"ok": True, "artifact": art})


@app.route("/artifacts/<slug>", methods=["GET"])
def serve_hosted_artifact(slug: str):
    from jinxai_core.platform_hub import platform_hub
    art = platform_hub.get_artifact(slug, increment_view=True)
    if not art:
        return Response("<h1>404 — JINXAI Artifact Not Found</h1>", status=404, mimetype="text/html")
    return Response(art["html_code"], status=200, mimetype="text/html")


@app.route("/api/perchance/templates", methods=["GET"])
def api_perchance_templates():
    from jinxai_core.platform_hub import PERCHANCE_TEMPLATES
    return jsonify({"ok": True, "templates": PERCHANCE_TEMPLATES})


@app.route("/api/perchance/generate", methods=["POST"])
def api_perchance_generate():
    from jinxai_core.platform_hub import PERCHANCE_TEMPLATES, evaluate_perchance_grammar
    data = request.get_json(force=True, silent=True) or {}
    tpl_id = str(data.get("template_id") or "").strip()
    grammar = str(data.get("grammar") or "").strip()
    if not grammar and tpl_id in PERCHANCE_TEMPLATES:
        grammar = PERCHANCE_TEMPLATES[tpl_id]["grammar"]
    if not grammar:
        grammar = PERCHANCE_TEMPLATES["artistic_prompt"]["grammar"]
    count = max(1, min(12, int(data.get("count", 4))))
    outputs = [evaluate_perchance_grammar(grammar) for _ in range(count)]
    return jsonify({"ok": True, "template_id": tpl_id or "custom", "count": len(outputs), "outputs": outputs})


@app.route("/api/community/posts", methods=["GET"])
def api_community_posts():
    from jinxai_core.platform_hub import platform_hub
    style = str(request.args.get("style") or "")
    return jsonify({"ok": True, "posts": platform_hub.list_community_posts(style_tag=style)})


@app.route("/api/community/publish", methods=["POST"])
def api_community_publish():
    from jinxai_core.platform_hub import platform_hub
    data = request.get_json(force=True, silent=True) or {}
    prompt = str(data.get("prompt") or "").strip()
    if not prompt:
        return jsonify({"ok": False, "error": "prompt is required"}), 400
    post = platform_hub.publish_community_post(
        creator=str(data.get("creator") or "@jinxai_creator"),
        title=str(data.get("title") or prompt[:60]),
        prompt=prompt,
        exclusive_model=str(data.get("exclusive_model") or "JINXAI-RF-AI-Compute-System-Art-v1-Q8_0.gguf"),
        style_tag=str(data.get("style_tag") or "Artistic"),
        kind=str(data.get("kind") or "image_recipe"),
        negative_prompt=str(data.get("negative_prompt") or ""),
        preset_id=str(data.get("preset_id") or "jinxai-art-flagship"),
        media_url=str(data.get("media_url") or ""),
        artifact_slug=str(data.get("artifact_slug") or ""),
    )
    return jsonify({"ok": True, "post": post})


@app.route("/api/community/posts/<post_id>/like", methods=["POST"])
def api_community_like(post_id: str):
    from jinxai_core.platform_hub import platform_hub
    post = platform_hub.like_post(post_id)
    if not post:
        return jsonify({"ok": False, "error": "post not found"}), 404
    return jsonify({"ok": True, "post": post})


@app.route("/api/community/posts/<post_id>/remix", methods=["POST"])
def api_community_remix(post_id: str):
    from jinxai_core.platform_hub import platform_hub
    post = platform_hub.remix_post(post_id)
    if not post:
        return jsonify({"ok": False, "error": "post not found"}), 404
    return jsonify({"ok": True, "post": post})


# =============================================================================
# JINXAI MeshGrid — Distributed Image Gen & Distributed LLM Compute Swarm
# =============================================================================
def _meshgrid_local_image_adapter(prompt: str, params: Dict) -> Dict:
    return generate_rf_image(
        prompt=prompt,
        rf_state=daemon.get_rf_state(),
        profile_id=str(params.get("profile_id") or "jinxai-art-v1"),
        style_mode=str(params.get("style_mode") or "artistic"),
        width=int(params.get("width") or 512),
        height=int(params.get("height") or 512),
        steps=int(params.get("steps") or 4),
        cfg_scale=float(params.get("cfg_scale") or 1.8),
        auto_batch=False,
        batch_count=1,
        before_local_vram_hook=lambda: gguf_swapper.acquire("visual", str(params.get("profile_id") or "jinxai-art-v1")),
    )


@app.route("/api/meshgrid/stats", methods=["GET"])
def api_meshgrid_stats():
    from jinxai_core.distributed_horde import meshgrid
    return jsonify({"ok": True, **meshgrid.get_stats()})


@app.route("/api/meshgrid/workers", methods=["GET"])
def api_meshgrid_workers():
    from jinxai_core.distributed_horde import meshgrid
    return jsonify({"ok": True, "workers": meshgrid.list_workers()})


@app.route("/api/meshgrid/workers/register", methods=["POST"])
def api_meshgrid_register_worker():
    from jinxai_core.distributed_horde import meshgrid
    data = request.get_json(force=True, silent=True) or {}
    w = meshgrid.register_worker(
        name=str(data.get("name") or "JINXAI-Peer-Worker"),
        owner=str(data.get("owner") or "@peer_node"),
        capabilities=data.get("capabilities") if isinstance(data.get("capabilities"), list) else ["llm", "image"],
        models=data.get("models") if isinstance(data.get("models"), list) else None,
        vram_gb=float(data.get("vram_gb", 8.0)),
        rf_verified=bool(data.get("rf_verified", False)),
        worker_id=str(data.get("worker_id") or "").strip() or None,
    )
    return jsonify({"ok": True, "worker": w})


@app.route("/api/meshgrid/workers/<worker_id>/heartbeat", methods=["POST"])
def api_meshgrid_heartbeat(worker_id: str):
    from jinxai_core.distributed_horde import meshgrid
    w = meshgrid.heartbeat(worker_id)
    if not w:
        return jsonify({"ok": False, "error": "worker not found"}), 404
    return jsonify({"ok": True, "worker": w})


@app.route("/api/meshgrid/jobs", methods=["GET"])
def api_meshgrid_jobs():
    from jinxai_core.distributed_horde import meshgrid
    return jsonify({"ok": True, "jobs": meshgrid.list_jobs(limit=int(request.args.get("limit", 25)))})


@app.route("/api/meshgrid/jobs/submit", methods=["POST"])
def api_meshgrid_submit_job():
    from jinxai_core.distributed_horde import meshgrid
    data = request.get_json(force=True, silent=True) or {}
    prompt = str(data.get("prompt") or "").strip()
    if not prompt:
        return jsonify({"ok": False, "error": "prompt is required"}), 400
    job = meshgrid.submit_job(
        kind=str(data.get("kind") or "llm"),
        prompt=prompt,
        requester=str(data.get("requester") or "@jinxai_user"),
        params=data.get("params") if isinstance(data.get("params"), dict) else {},
        local_llm_fn=_swarm_local_llm_adapter,
        local_image_fn=_meshgrid_local_image_adapter,
    )
    return jsonify({"ok": True, "job": job})


@app.route("/api/meshgrid/jobs/claim", methods=["POST"])
def api_meshgrid_claim_job():
    from jinxai_core.distributed_horde import meshgrid
    data = request.get_json(force=True, silent=True) or {}
    wid = str(data.get("worker_id") or "").strip()
    if not wid:
        return jsonify({"ok": False, "error": "worker_id is required"}), 400
    job = meshgrid.claim_next_job(wid, kind=str(data.get("kind") or ""))
    return jsonify({"ok": True, "job": job})


@app.route("/api/meshgrid/jobs/<job_id>", methods=["GET"])
def api_meshgrid_job_detail(job_id: str):
    from jinxai_core.distributed_horde import meshgrid
    job = meshgrid.get_job(job_id)
    if not job:
        return jsonify({"ok": False, "error": "job not found"}), 404
    return jsonify({"ok": True, "job": job})


@app.route("/api/meshgrid/jobs/<job_id>/complete", methods=["POST"])
def api_meshgrid_complete_job(job_id: str):
    from jinxai_core.distributed_horde import meshgrid
    data = request.get_json(force=True, silent=True) or {}
    wid = str(data.get("worker_id") or "external-worker").strip()
    res = data.get("result") if isinstance(data.get("result"), dict) else {}
    job = meshgrid.complete_job(job_id, wid, res)
    if not job:
        return jsonify({"ok": False, "error": "job not found"}), 404
    return jsonify({"ok": True, "job": job})


# =============================================================================
# ComfyUI Workflow Profit Studio (/api/comfy-profit/*) + Multi-Cloud CORS
# =============================================================================
@app.after_request
def _add_multicloud_cors(resp):
    resp.headers.setdefault("Access-Control-Allow-Origin", "*")
    resp.headers.setdefault("Access-Control-Allow-Headers", "Content-Type, Authorization")
    resp.headers.setdefault("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
    return resp


@app.route("/api/comfy-profit/catalog", methods=["GET"])
def api_comfy_profit_catalog():
    from jinxai_core.comfy_profit_studio import comfy_profit_studio
    return jsonify({"ok": True, **comfy_profit_studio.get_catalog()})


@app.route("/api/comfy-profit/download/<wf_id>", methods=["GET"])
def api_comfy_profit_download(wf_id: str):
    from jinxai_core.comfy_profit_studio import comfy_profit_studio
    found = comfy_profit_studio.get_workflow_json(wf_id)
    if not found:
        return jsonify({"ok": False, "error": "workflow not found"}), 404
    fname, wf = found
    return Response(
        json.dumps(wf, indent=2),
        mimetype="application/json",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@app.route("/api/comfy-profit/bundle.zip", methods=["GET"])
def api_comfy_profit_bundle():
    from jinxai_core.comfy_profit_studio import comfy_profit_studio
    raw_zip = comfy_profit_studio.build_sellable_bundle_zip()
    return Response(
        raw_zip,
        mimetype="application/zip",
        headers={"Content-Disposition": 'attachment; filename="JINXAI-4GB-ComfyUI-Workflow-Pack-v4.6.0.zip"'},
    )


@app.route("/api/comfy-profit/economics", methods=["POST"])
def api_comfy_profit_economics():
    from jinxai_core.comfy_profit_studio import comfy_profit_studio
    data = request.get_json(force=True, silent=True) or {}
    res = comfy_profit_studio.compute_unit_economics(
        pack_price=float(data.get("pack_price", 15.0)),
        monthly_sales=int(data.get("monthly_sales", 25)),
        service_jobs=int(data.get("service_jobs", 4)),
    )
    return jsonify({"ok": True, **res})


@app.route("/api/comfy-profit/ledger", methods=["POST"])
def api_comfy_profit_ledger():
    from jinxai_core.comfy_profit_studio import comfy_profit_studio
    data = request.get_json(force=True, silent=True) or {}
    evidence = str(data.get("evidence") or "").strip()
    if not evidence:
        return jsonify({"ok": False, "error": "evidence (receipt/invoice/URL) is required per JINXAI Company OS"}), 400
    row = comfy_profit_studio.record_ledger_entry(
        direction=str(data.get("direction") or "in"),
        amount_usd=float(data.get("amount_usd") or 0.0),
        offer_id=str(data.get("offer_id") or "offer_workflow_pack_15"),
        evidence=evidence,
    )
    return jsonify({"ok": True, "entry": row, "summary": comfy_profit_studio.get_ledger_summary()})


# =============================================================================
# JINXAI Spark (SPK) — Native ComfyUI Workflow Currency & Creator Royalty Ledger
# =============================================================================
@app.route("/api/spark/wallets", methods=["GET", "POST"])
def api_spark_wallets():
    from jinxai_core.spark_currency import spark_ledger
    if request.method == "GET":
        return jsonify({"ok": True, "wallets": spark_ledger.list_wallets()})
    data = request.get_json(force=True, silent=True) or {}
    w = spark_ledger.create_wallet(
        handle=str(data.get("handle") or "@comfy_creator"),
        starter_spk=float(data.get("starter_spk", 50.0)),
    )
    return jsonify({"ok": True, "wallet": w})


@app.route("/api/spark/spend", methods=["POST"])
def api_spark_spend():
    from jinxai_core.spark_currency import spark_ledger
    data = request.get_json(force=True, silent=True) or {}
    res = spark_ledger.spend_for_workflow(
        api_token=str(data.get("api_token") or ""),
        workflow_id=str(data.get("workflow_id") or "custom_workflow"),
        amount_spk=float(data.get("amount_spk", 2.0)),
        creator_wallet=str(data.get("creator_wallet") or "wallet_jinxai_creator"),
        royalty_ratio=float(data.get("royalty_ratio", 0.80)),
        note=str(data.get("note") or ""),
    )
    return jsonify(res), (200 if res.get("ok") else 402)


@app.route("/api/spark/ledger", methods=["GET"])
def api_spark_ledger():
    from jinxai_core.spark_currency import spark_ledger
    return jsonify({
        "ok": True,
        "wallets": spark_ledger.list_wallets(),
        "transactions": spark_ledger.list_transactions(limit=int(request.args.get("limit", 30))),
    })


# =============================================================================
# Expandable White-Label Digital Currency for ComfyUI (/api/wl-currency/*)
# =============================================================================
@app.route("/api/wl-currency/tenants", methods=["GET", "POST"])
def api_wl_currency_tenants():
    from jinxai_core.whitelabel_currency import whitelabel_currency
    if request.method == "GET":
        return jsonify({"ok": True, "tenants": whitelabel_currency.list_tenants()})
    data = request.get_json(force=True, silent=True) or {}
    brand = str(data.get("brand_name") or "").strip()
    if not brand:
        return jsonify({"ok": False, "error": "brand_name is required"}), 400
    t = whitelabel_currency.create_tenant(
        brand_name=brand,
        currency_name=str(data.get("currency_name") or f"{brand} Credits"),
        ticker=str(data.get("ticker") or "CRD"),
        usd_per_credit=float(data.get("usd_per_credit", 0.02)),
        creator_royalty_pct=float(data.get("creator_royalty_pct", 0.80)),
        custom_pricing=data.get("pricing") if isinstance(data.get("pricing"), list) else None,
    )
    return jsonify({"ok": True, "tenant": t})


@app.route("/api/wl-currency/topup", methods=["POST"])
def api_wl_currency_topup():
    from jinxai_core.whitelabel_currency import whitelabel_currency
    data = request.get_json(force=True, silent=True) or {}
    res = whitelabel_currency.mint_topup(
        tenant_id=str(data.get("tenant_id") or "jinxai-spark"),
        api_token=str(data.get("api_token") or ""),
        credits=float(data.get("credits", 100.0)),
        payment_evidence=str(data.get("payment_evidence") or ""),
    )
    return jsonify(res), (200 if res.get("ok") else 400)


@app.route("/api/wl-currency/execute", methods=["POST"])
def api_wl_currency_execute():
    from jinxai_core.whitelabel_currency import whitelabel_currency
    data = request.get_json(force=True, silent=True) or {}
    res = whitelabel_currency.execute_model_with_currency(
        tenant_id=str(data.get("tenant_id") or "jinxai-spark"),
        api_token=str(data.get("api_token") or ""),
        sku=str(data.get("sku") or "jinxai-prompt-expand"),
        prompt=str(data.get("prompt") or ""),
        creator_wallet=str(data.get("creator_wallet") or ""),
        local_llm_fn=_swarm_local_llm_adapter,
        local_image_fn=_meshgrid_local_image_adapter,
    )
    return jsonify(res), (200 if res.get("ok") else 402)


@app.route("/api/wl-currency/rewards", methods=["GET"])
def api_wl_currency_rewards():
    from jinxai_core.whitelabel_currency import EARN_ACTIVITY_REWARDS
    return jsonify({"ok": True, "rewards": EARN_ACTIVITY_REWARDS})


@app.route("/api/wl-currency/earn", methods=["POST"])
def api_wl_currency_earn():
    from jinxai_core.whitelabel_currency import whitelabel_currency
    data = request.get_json(force=True, silent=True) or {}
    res = whitelabel_currency.earn_for_activity(
        activity=str(data.get("activity") or "image_gen"),
        tenant_id=str(data.get("tenant_id") or "jinxai-spark"),
        api_token=str(data.get("api_token") or "wltok_demo_buyer_100"),
        proof_note=str(data.get("proof_note") or "user_activity"),
        multiplier=float(data.get("multiplier", 1.0)),
    )
    return jsonify(res), (200 if res.get("ok") else 400)


@app.route("/api/wl-currency/tenants/<tenant_id>/sdk", methods=["GET"])
def api_wl_currency_sdk(tenant_id: str):
    from jinxai_core.whitelabel_currency import whitelabel_currency
    sdk = whitelabel_currency.generate_tenant_sdk(tenant_id)
    if not sdk:
        return jsonify({"ok": False, "error": "tenant not found"}), 404
    return jsonify({"ok": True, **sdk})


@app.route("/healthz", methods=["GET"])
def api_healthz():
    return jsonify({
        "ok": True,
        "service": "JINXAI RF-AI COMPUTE SYSTEM",
        "version": "4.6.0",
        "host_os": os.name,
        "cloud_ready": True,
    })


def main():
    import argparse
    import webbrowser

    parser = argparse.ArgumentParser(description="JINXAI RF-AI COMPUTE SYSTEM v4.6.0 WebUI Server")
    parser.add_argument("--host", default=os.environ.get("JINXAI_RF_HOST", os.environ.get("HOST", "127.0.0.1")))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", os.environ.get("JINXAI_RF_PORT", "8912"))))
    parser.add_argument("--no-daemon", action="store_true", help="Skip eager local LLM daemon startup at boot")
    parser.add_argument("--open-browser", action="store_true", help="Open the WebUI in default browser on startup")
    args, _unknown = parser.parse_known_args()

    port = int(args.port)
    host = str(args.host)
    mode_tag = "FROZEN-EXE" if is_frozen() else "SOURCE"
    print("=========================================================================")
    print(f"  JINXAI RF-AI COMPUTE SYSTEM v2.4.0 MONOLITH [{mode_tag}] — JINXAI-OmniRF + JINXAI-Art + LoRA Studio")
    print(f"  WebUI   : http://{host}:{port}")
    print(f"  Studio  : http://{host}:{port}/lora-studio")
    print(f"  Engine  : {PIPELINE_EXE}")
    print(f"  Model   : {daemon.profile['model']}")
    print(f"  Vision  : {daemon.profile.get('mmproj', 'disabled')}")
    print(f"  SD      : {'ONLINE (Warm Vulkan sd-server — ' + str(len(available_sd_profiles())) + ' checkpoints, ' + str(len(available_sd_presets())) + ' presets)' if sd_backend_ready() else 'STANDBY (place SD .safetensors in models/checkpoints/ or configure Cloud Accel)'}")
    print(f"  Accel   : mode={cloud_accel.mode} | gcloud_cli={'FOUND' if cloud_accel.get_config()['gcloud_cli_found'] else 'not found'}")
    print("  Safety  : Read-only wlanapi.dll (RT5370 default + universal PC Wi-Fi); Ethernet untouched.")
    print("=========================================================================")

    if args.no_daemon:
        print("Skipping eager LLM daemon boot (--no-daemon). WebUI & APIs starting...")
    elif os.path.isfile(PIPELINE_EXE) and os.path.isfile(daemon.profile["model"]):
        print("Booting hot llama.cpp + ggml-rf + mtmd VL daemon...")
        try:
            daemon.start()
            rf = daemon.get_rf_state()
            print(
                f"READY! Vision={'ON' if daemon._vision_ready else 'OFF'} | "
                f"RF0 Sweep #{rf.get('sweep_seq', 0)} | {rf.get('num_emitters', 0)} emitters | "
                f"peak {rf.get('primary_rssi_dbm', 0):.1f} dBm"
            )
        except Exception as exc:
            print(f"[WARN] Local LLM daemon deferred ({exc}). WebUI will start; use Cloud Accel or place models in models/.")
    else:
        print(
            "[INFO] Local LLM model not found at default path — starting WebUI in portable mode.\n"
            f"       Drop Qwen2-VL GGUF into {os.path.join(BASE_DIR, 'models')} or set JINXAI_RF_MODEL, "
            "or enable GCloud/Cloud Acceleration in the WebUI."
        )

    if args.open_browser:
        threading.Timer(1.2, lambda: webbrowser.open(f"http://{host}:{port}")).start()

    atexit.register(daemon.stop)
    app.run(host=host, port=port, debug=False, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
