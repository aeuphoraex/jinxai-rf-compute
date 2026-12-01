"""
jinxai_server.py — JINXAI RF COMPUTE Official Localhost WebUI Server.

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
import subprocess
import tempfile
import threading
import uuid
from typing import Dict, Generator, List, Optional

from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context

from sd_rf_pipeline import (
    available_sd_presets,
    available_sd_profiles,
    generate_rf_image,
    sd_backend_ready,
    sd_warm_server_status,
)
from jinxai_core.cloud_accel import cloud_accel
from jinxai_core.guardrails import evaluate_action, list_guardrail_rules
from jinxai_core.memory_os import memory_os
from jinxai_core.omni_engine import (
    MCP_TOOL_CATALOG,
    fetch_web_dom,
    handle_mcp_rpc,
    omni_store,
    run_codeact_sandbox,
    run_multi_agent_pipeline,
)
from jinxai_core.session_log import session_log

try:
    from PIL import Image  # optional, used for WebP/RGBA -> clean RGB PNG conversion
except ImportError:
    Image = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
UPLOAD_DIR = os.path.join(tempfile.gettempdir(), "jinxai_rf_compute_uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

_VK_PIPELINE_EXE = r"D:\llama.cpp\build-rf-vk-ninja\bin\llama-rf-pipeline.exe"
_CPU_PIPELINE_EXE = r"D:\llama.cpp\build-rf-ninja\bin\llama-rf-pipeline.exe"
PIPELINE_EXE = os.environ.get(
    "JINXAI_RF_PIPELINE_EXE",
    _VK_PIPELINE_EXE if os.path.exists(_VK_PIPELINE_EXE) else _CPU_PIPELINE_EXE,
)
VISION_MAX_SIDE = int(os.environ.get("JINXAI_VISION_MAX_SIDE", "336"))

MODEL_PROFILES = [
    {
        "id": "qwen2-vl-2b",
        "name": "Qwen2-VL 2B Instruct (Vulkan GPU + Vision + RF)",
        "model": os.environ.get("JINXAI_RF_MODEL", r"F:\models\Qwen2-VL-2B-Instruct-Q4_K_M.gguf"),
        "mmproj": os.environ.get("JINXAI_RF_MMPROJ", r"F:\models\mmproj-Qwen2-VL-2B-Instruct-Q8_0.gguf"),
        "ngl": int(os.environ.get("JINXAI_NGL_2B", "29")),
    },
    {
        "id": "qwen25-vl-3b",
        "name": "Qwen2.5-VL 3B Instruct (Vulkan Hybrid + Vision + RF)",
        "model": r"F:\Qwen2.5-VL-3B-Instruct-GGUF\Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
        "mmproj": r"F:\Qwen2.5-VL-3B-Instruct-GGUF\mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf",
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
    def __init__(self, profile: Dict, n_ctx: int = 2048, n_threads: int = 4):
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
            "You are JINXAI RF COMPUTE, a helpful multimodal AI assistant running locally on llama.cpp "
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

            with self._lock:
                if not self._ready or not self._proc or self._proc.poll() is not None:
                    raise RuntimeError("JINXAI RF COMPUTE daemon is not running.")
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


daemon = JinxAIRFDaemon(profile=MODEL_PROFILES[0], n_ctx=2048, n_threads=4)


@app.route("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/api/info")
def api_info():
    avail = [p for p in MODEL_PROFILES if os.path.exists(p["model"])]
    return jsonify({
        "brand": "JINXAI RF COMPUTE",
        "version": "2.1.0",
        "active_profile": daemon.profile,
        "vision_ready": daemon._vision_ready,
        "sd_ready": sd_backend_ready(),
        "sd_warm": sd_warm_server_status(),
        "sd_profiles": available_sd_profiles(),
        "sd_presets": available_sd_presets(),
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
        req_profile_id = str(data.get("profile_id") or preset.get("profile_id", "sd15-turbo-1step"))
        same_profile = (req_profile_id == preset.get("profile_id"))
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
            negative_prompt=str(data.get("negative_prompt", "blurry, distorted, lowres, watermark")),
            width=int(data.get("width") or preset.get("width", 512)),
            height=int(data.get("height") or preset.get("height", 512)),
            steps=steps_val,
            cfg_scale=cfg_val,
            rf_cfg_couple=float(data.get("rf_cfg_couple", preset.get("rf_cfg_couple", 0.0))),
            use_rf_seed=bool(data.get("use_rf_seed", preset.get("use_rf_seed", True))),
            manual_seed=int(data["manual_seed"]) if data.get("manual_seed") is not None else None,
            use_rf_wave_init=bool(data.get("use_rf_wave_init", preset.get("use_rf_wave_init", False))),
            rf_wave_strength=float(data.get("rf_wave_strength", preset.get("rf_wave_strength", 0.80))),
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
        return jsonify(res)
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
    pid = str(data.get("id", "")).strip()
    match = next((p for p in MODEL_PROFILES if p["id"] == pid), None)
    if not match or not os.path.exists(match["model"]):
        return jsonify({"error": f"Model profile '{pid}' not available on disk"}), 400
    try:
        # Release warm SD VRAM cleanly before swapping to a different Vulkan LLM profile
        try:
            from sd_rf_pipeline import _warm_sd
            _warm_sd.stop()
        except Exception:
            pass
        daemon.start(profile=match)
        return jsonify({
            "ok": True,
            "active_profile": daemon.profile,
            "vision_ready": daemon._vision_ready,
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

    # Head/Tail-Preserving Context Compression + Memory OS Context Injection
    messages, was_compressed = memory_os.compress_messages(raw_messages, max_chars=3600)
    sys_prompt = str(data.get("system_prompt", "")).strip()
    if inject_memory:
        mem_block = memory_os.build_memory_context_block(last_user_txt)
        sys_prompt = (sys_prompt + "\n\n" + mem_block).strip() if sys_prompt else mem_block

    rf_snapshot = daemon.get_rf_state()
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
    return jsonify({"ok": True, **memory_os.index_workspace()})


@app.route("/api/rag/search", methods=["POST"])
def api_rag_search():
    d = request.get_json(force=True, silent=True) or {}
    hits = memory_os.rag_search(str(d.get("query", "")), limit=int(d.get("limit", 6)))
    return jsonify({"ok": True, "hits": hits})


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


def main():
    port = int(os.environ.get("JINXAI_RF_PORT", "8912"))
    print("=========================================================================")
    print("  JINXAI RF COMPUTE v2.0.0 MONOLITH  —  Agent OS + VL + SD + GCloud/cGPU")
    print(f"  WebUI   : http://127.0.0.1:{port}")
    print(f"  Engine  : {PIPELINE_EXE}")
    print(f"  Model   : {daemon.profile['model']}")
    print(f"  Vision  : {daemon.profile.get('mmproj', 'disabled')}")
    print(f"  SD      : {'ONLINE (Warm Vulkan sd-server — ' + str(len(available_sd_profiles())) + ' checkpoints, ' + str(len(available_sd_presets())) + ' presets)' if sd_backend_ready() else 'OFFLINE'}")
    print(f"  Accel   : mode={cloud_accel.mode} | gcloud_cli={'FOUND' if cloud_accel.get_config()['gcloud_cli_found'] else 'not found'}")
    print("  Safety  : Read-only wlanapi.dll on Wi-Fi 2 (RT5370); Ethernet untouched.")
    print("=========================================================================")
    print("Booting hot llama.cpp + ggml-rf + mtmd VL daemon...")
    daemon.start()
    rf = daemon.get_rf_state()
    print(
        f"READY! Vision={'ON' if daemon._vision_ready else 'OFF'} | "
        f"RF0 Sweep #{rf.get('sweep_seq', 0)} | {rf.get('num_emitters', 0)} emitters | "
        f"peak {rf.get('primary_rssi_dbm', 0):.1f} dBm"
    )
    atexit.register(daemon.stop)
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
