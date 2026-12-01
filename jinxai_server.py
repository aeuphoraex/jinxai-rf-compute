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

try:
    from PIL import Image  # optional, used for WebP/RGBA -> clean RGB PNG conversion
except ImportError:
    Image = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
UPLOAD_DIR = os.path.join(tempfile.gettempdir(), "jinxai_rf_compute_uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

PIPELINE_EXE = os.environ.get(
    "JINXAI_RF_PIPELINE_EXE",
    r"D:\llama.cpp\build-rf-ninja\bin\llama-rf-pipeline.exe",
)

MODEL_PROFILES = [
    {
        "id": "qwen2-vl-2b",
        "name": "Qwen2-VL 2B Instruct (Vision + RF, Fast)",
        "model": os.environ.get("JINXAI_RF_MODEL", r"F:\models\Qwen2-VL-2B-Instruct-Q4_K_M.gguf"),
        "mmproj": os.environ.get("JINXAI_RF_MMPROJ", r"F:\models\mmproj-Qwen2-VL-2B-Instruct-Q8_0.gguf"),
    },
    {
        "id": "qwen25-vl-3b",
        "name": "Qwen2.5-VL 3B Instruct (Vision + RF, Higher Detail)",
        "model": r"F:\Qwen2.5-VL-3B-Instruct-GGUF\Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
        "mmproj": r"F:\Qwen2.5-VL-3B-Instruct-GGUF\mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf",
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
            # Cap oversized images so CPU ViT encoding stays fast (<4s)
            max_side = 672
            if max(img.size) > max_side:
                img.thumbnail((max_side, max_side))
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

            if not os.path.exists(PIPELINE_EXE):
                raise FileNotFoundError(f"Missing native binary: {PIPELINE_EXE}")
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Missing GGUF model: {model_path}")

            cmd = [
                PIPELINE_EXE,
                "--daemon",
                "-m", model_path,
                "-c", str(self.n_ctx),
                "-t", str(self.n_threads),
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
        sys_text = system_prompt.strip() or (
            "You are JINXAI RF COMPUTE, a helpful multimodal AI assistant running locally on llama.cpp "
            "with a live TP-Link RT5370 2.4 GHz RF physics backend (ggml-rf). "
            "Be clear, accurate, and concise."
        )
        if inject_rf_context and rf_state:
            emitters = rf_state.get("emitters") or []
            top_ssid = emitters[0]["ssid"] if emitters else "none"
            sv = rf_state.get("singular_values") or [0, 0, 0]
            sys_text += (
                f"\n\n[JINXAI RF COMPUTE — LIVE RT5370 TELEMETRY (Sweep #{rf_state.get('sweep_seq', 0)})]\n"
                f"- Active 2.4 GHz transmitters: {rf_state.get('num_emitters', 0)} across Ch 1/6/11 (lambda 12.18-12.43 cm)\n"
                f"- Strongest emitter: {top_ssid} at {rf_state.get('primary_rssi_dbm', 0):.1f} dBm "
                f"(baseline {rf_state.get('primary_baseline_dbm', 0):.1f} dBm, analog log-gain {rf_state.get('analog_log_gain', 1.0):.4f})\n"
                f"- 3D Room Scattering SVD: sigma1={sv[0]:.3f}, spectral_entropy={rf_state.get('spectral_entropy_bits', 0):.3f} bits, "
                f"perturbation={rf_state.get('perturbation_l2_db', 0):.2f} dB\n"
                f"- 3-Band H_band Frobenius norm: {rf_state.get('H_band_frobenius', 0):.5f}"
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
            if idx == last_user_idx and n_attached_images > 0:
                media_prefix = "<__media__>\n" * n_attached_images
            if content or media_prefix:
                parts.append(f"<|im_start|>{role}\n{media_prefix}{content}<|im_end|>\n")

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
        "version": "1.2.1",
        "active_profile": daemon.profile,
        "vision_ready": daemon._vision_ready,
        "sd_ready": sd_backend_ready(),
        "sd_warm": sd_warm_server_status(),
        "sd_profiles": available_sd_profiles(),
        "sd_presets": available_sd_presets(),
        "available_profiles": avail,
        "pipeline_exe": PIPELINE_EXE,
        "rf": daemon.get_rf_state(),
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
        daemon.start(profile=match)
        return jsonify({
            "ok": True,
            "active_profile": daemon.profile,
            "vision_ready": daemon._vision_ready,
            "rf": daemon.get_rf_state(),
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.get_json(force=True, silent=True) or {}
    messages = data.get("messages") or []
    images = data.get("images") or []
    if not messages and not images:
        return jsonify({"error": "messages or images required"}), 400

    def generate():
        try:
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
                system_prompt=str(data.get("system_prompt", "")),
            ):
                yield f"data: {json.dumps(ev)}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def main():
    port = int(os.environ.get("JINXAI_RF_PORT", "8912"))
    print("=========================================================================")
    print("  JINXAI RF COMPUTE v1.1.0  —  LLM + Vision + Vulkan SD x RT5370 RF")
    print(f"  WebUI   : http://127.0.0.1:{port}")
    print(f"  Engine  : {PIPELINE_EXE}")
    print(f"  Model   : {daemon.profile['model']}")
    print(f"  Vision  : {daemon.profile.get('mmproj', 'disabled')}")
    print(f"  SD      : {'ONLINE (Vulkan — ' + str(len(available_sd_profiles())) + ' checkpoints, ' + str(len(available_sd_presets())) + ' presets)' if sd_backend_ready() else 'OFFLINE'}")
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
