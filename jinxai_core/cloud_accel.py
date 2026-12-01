"""
cloud_accel.py — Multi-Tier Compute Acceleration & Automatic GCloud / cGPU Fallback Router.

Supports:
  - Tier 0 (Local): Native llama-rf-pipeline (RF0 + CPU) & persistent Vulkan sd-server (GTX 1050 Ti)
  - Tier 1 (GCloud / cGPU): Google Cloud Run GPU (L4/A100), GKE/Compute Engine vLLM, Vertex AI
    OpenAI-compatible endpoints, RunPod/MimicPC/custom cGPU OpenAI + SDAPI endpoints, with optional
    automatic `gcloud auth print-identity-token` / `print-access-token` bearer auth!
  - Tier 2 (Local GGUF Offload): http://localhost:8765/generate (JINXAI GGUF Model Server fallback)

Acceleration Modes:
  - "auto_fallback"     : Try Local first -> automatically fall back to GCloud/cGPU -> Local :8765
  - "gcloud_cgpu_first" : Try GCloud/cGPU first for max tok/s -> automatically fall back to Local
  - "local_only"        : Strictly local hardware only (never sends prompts off-box)
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from typing import Dict, Generator, List, Optional, Tuple

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "jinxai_data")
os.makedirs(DATA_DIR, exist_ok=True)
CONFIG_PATH = os.path.join(DATA_DIR, "accel_config.json")

DEFAULT_CONFIG: Dict = {
    "accel_mode": os.environ.get("JINXAI_ACCEL_MODE", "auto_fallback"),
    "gcloud_llm_url": os.environ.get("JINXAI_GCLOUD_LLM_URL", os.environ.get("JINXAI_CGPU_URL", "")),
    "gcloud_llm_model": os.environ.get("JINXAI_GCLOUD_LLM_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct"),
    "gcloud_sd_url": os.environ.get("JINXAI_GCLOUD_SD_URL", ""),
    "cgpu_api_key": os.environ.get("JINXAI_CGPU_API_KEY", ""),
    "use_gcloud_auth": os.environ.get("JINXAI_USE_GCLOUD_AUTH", "1").strip() not in ("0", "false", "False"),
    "gcloud_token_type": os.environ.get("JINXAI_GCLOUD_TOKEN_TYPE", "identity"),  # "identity" (Cloud Run) or "access" (Vertex)
    "local_gguf_8765_url": os.environ.get("JINXAI_GGUF_8765_URL", "http://127.0.0.1:8765"),
    "cloud_timeout_s": 90,
}


def find_gcloud_exe() -> Optional[str]:
    for cand in ("gcloud.cmd", "gcloud", "gcloud.exe"):
        found = shutil.which(cand)
        if found:
            return found
    local_app = os.environ.get("LOCALAPPDATA", "")
    sdk_cmd = os.path.join(local_app, "Google", "Cloud SDK", "google-cloud-sdk", "bin", "gcloud.cmd")
    if os.path.exists(sdk_cmd):
        return sdk_cmd
    return None


class CloudAccelManager:
    def __init__(self) -> None:
        self._cfg: Dict = dict(DEFAULT_CONFIG)
        self._load()
        self._cached_token: Optional[str] = None
        self._cached_token_ts: float = 0.0
        self._gcloud_exe: Optional[str] = find_gcloud_exe()

    def _load(self) -> None:
        if os.path.exists(CONFIG_PATH):
            try:
                with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                if isinstance(saved, dict):
                    self._cfg.update(saved)
            except Exception:
                pass

    def _save(self) -> None:
        try:
            with open(CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump(self._cfg, f, indent=2)
        except Exception:
            pass

    def get_config(self, redact_secrets: bool = True) -> Dict:
        out = dict(self._cfg)
        if redact_secrets:
            key = str(out.get("cgpu_api_key") or "")
            out["cgpu_api_key_set"] = bool(key)
            out["cgpu_api_key"] = (key[:4] + "..." + key[-4:]) if len(key) > 10 else ("***" if key else "")
        out["gcloud_cli_found"] = bool(self._gcloud_exe)
        out["gcloud_cli_path"] = self._gcloud_exe or ""
        return out

    def update_config(self, patch: Dict) -> Dict:
        allowed = {
            "accel_mode",
            "gcloud_llm_url",
            "gcloud_llm_model",
            "gcloud_sd_url",
            "cgpu_api_key",
            "use_gcloud_auth",
            "gcloud_token_type",
            "local_gguf_8765_url",
            "cloud_timeout_s",
        }
        for k, v in patch.items():
            if k not in allowed:
                continue
            if k == "cgpu_api_key" and isinstance(v, str) and ("..." in v or v == "***"):
                continue  # ignore redacted echo from UI
            if k == "accel_mode" and v not in ("auto_fallback", "gcloud_cgpu_first", "local_only"):
                continue
            self._cfg[k] = v
        self._cached_token = None
        self._save()
        return self.get_config(redact_secrets=True)

    @property
    def mode(self) -> str:
        return str(self._cfg.get("accel_mode") or "auto_fallback")

    def has_cloud_llm(self) -> bool:
        return bool(str(self._cfg.get("gcloud_llm_url") or "").strip())

    def has_cloud_sd(self) -> bool:
        return bool(str(self._cfg.get("gcloud_sd_url") or "").strip())

    def _get_gcloud_bearer_token(self) -> Optional[str]:
        if not self._cfg.get("use_gcloud_auth") or not self._gcloud_exe:
            return None
        if self._cached_token and (time.monotonic() - self._cached_token_ts) < 1800:
            return self._cached_token
        subcmd = "print-access-token" if self._cfg.get("gcloud_token_type") == "access" else "print-identity-token"
        try:
            proc = subprocess.run(
                [self._gcloud_exe, "auth", subcmd],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=8,
            )
            tok = (proc.stdout or "").strip()
            if proc.returncode == 0 and len(tok) > 20:
                self._cached_token = tok
                self._cached_token_ts = time.monotonic()
                return tok
        except Exception:
            pass
        return None

    def _auth_headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json", "User-Agent": "JINXAI-RF-COMPUTE/2.0"}
        api_key = str(self._cfg.get("cgpu_api_key") or "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        else:
            gtok = self._get_gcloud_bearer_token()
            if gtok:
                headers["Authorization"] = f"Bearer {gtok}"
        return headers

    def probe_gcloud_cli(self) -> Dict:
        if not self._gcloud_exe:
            return {"installed": False, "project": "", "account": "", "auth_ready": False}
        info = {"installed": True, "path": self._gcloud_exe, "project": "", "account": "", "auth_ready": False}
        # Fast (<1ms) direct read of %APPDATA%\gcloud\active_config + configurations\config_<name>
        # Avoids slow ~8s Windows gcloud.cmd Python startup during UI probes!
        gcloud_cfg_dir = os.environ.get(
            "CLOUDSDK_CONFIG",
            os.path.join(os.environ.get("APPDATA", ""), "gcloud"),
        )
        try:
            active_name = "default"
            active_file = os.path.join(gcloud_cfg_dir, "active_config")
            if os.path.exists(active_file):
                with open(active_file, "r", encoding="utf-8", errors="replace") as f:
                    nm = f.read().strip()
                    if nm:
                        active_name = nm
            cfg_file = os.path.join(gcloud_cfg_dir, "configurations", f"config_{active_name}")
            if os.path.exists(cfg_file):
                with open(cfg_file, "r", encoding="utf-8", errors="replace") as f:
                    for raw_line in f:
                        line = raw_line.strip()
                        if line.startswith("project") and "=" in line:
                            info["project"] = line.split("=", 1)[1].strip()
                        elif line.startswith("account") and "=" in line:
                            info["account"] = line.split("=", 1)[1].strip()
        except Exception:
            pass
        info["auth_ready"] = bool(info["account"])
        return info

    def _probe_http(self, url: str, headers: Optional[Dict[str, str]] = None, timeout: float = 3.0) -> Dict:
        if not url:
            return {"configured": False, "online": False, "latency_ms": None, "detail": "Not configured"}
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(url, headers=headers or {}, method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as r:
                ms = round((time.perf_counter() - t0) * 1000.0, 1)
                return {"configured": True, "online": True, "status": r.status, "latency_ms": ms, "detail": f"HTTP {r.status}"}
        except urllib.error.HTTPError as e:
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            # 401/404/405 still proves endpoint is reachable
            return {"configured": True, "online": e.code < 500, "status": e.code, "latency_ms": ms, "detail": f"HTTP {e.code}"}
        except Exception as exc:
            return {"configured": True, "online": False, "latency_ms": None, "detail": str(exc)[:120]}

    def probe_all(self, local_llm_ok: bool, local_sd_ok: bool) -> Dict:
        llm_base = str(self._cfg.get("gcloud_llm_url") or "").strip().rstrip("/")
        sd_base = str(self._cfg.get("gcloud_sd_url") or "").strip().rstrip("/")
        gguf_base = str(self._cfg.get("local_gguf_8765_url") or "").strip().rstrip("/")
        hdrs = self._auth_headers() if (llm_base or sd_base) else {}
        return {
            "accel_mode": self.mode,
            "local_llama_rf": {"online": local_llm_ok, "tier": "Tier-0 Local RF0+CPU"},
            "local_vulkan_sd": {"online": local_sd_ok, "tier": "Tier-0 Local GTX 1050 Ti Vulkan0"},
            "gcloud_cli": self.probe_gcloud_cli(),
            "gcloud_llm": self._probe_http(f"{llm_base}/v1/models" if llm_base else "", hdrs),
            "gcloud_sd": self._probe_http(f"{sd_base}/" if sd_base else "", hdrs),
            "local_gguf_8765": self._probe_http(f"{gguf_base}/health" if gguf_base else "", timeout=1.5),
        }

    def stream_cloud_chat(
        self,
        messages: List[Dict],
        image_data_urls: List[str],
        rf_state: Dict,
        n_predict: int = 256,
        temp: float = 0.7,
        inject_rf_context: bool = True,
        system_prompt: str = "",
    ) -> Generator[Dict, None, None]:
        """
        Streams tokens from a GCloud / cGPU OpenAI-compatible endpoint (Cloud Run GPU, Vertex,
        RunPod vLLM, Ollama/vLLM remote) OR falls back to local http://127.0.0.1:8765/generate.
        Preserves live RT5370 RF grounding in the system prompt!
        """
        llm_base = str(self._cfg.get("gcloud_llm_url") or "").strip().rstrip("/")
        timeout_s = float(self._cfg.get("cloud_timeout_s") or 90)
        rf_sys = system_prompt.strip() or "You are JINXAI RF COMPUTE, a concise, accurate multimodal AI assistant."
        if inject_rf_context and rf_state:
            rf_sys += (
                f"\n[Live TP-Link RT5370 RF0 Telemetry] sweep=#{rf_state.get('sweep_seq', 0)}, "
                f"emitters={rf_state.get('num_emitters', 0)}, peak={rf_state.get('primary_rssi_dbm', 0):.1f} dBm, "
                f"perturb={rf_state.get('perturbation_l2_db', 0):.2f} dB, H_spec={rf_state.get('spectral_entropy_bits', 0):.3f} bits."
            )

        oai_msgs: List[Dict] = [{"role": "system", "content": rf_sys}]
        last_user_idx = -1
        for i, m in enumerate(messages):
            if m.get("role") == "user":
                last_user_idx = i
        for i, m in enumerate(messages):
            role = m.get("role", "user")
            text = str(m.get("content", ""))
            if i == last_user_idx and image_data_urls:
                content_parts: List[Dict] = [{"type": "text", "text": text}]
                for u in image_data_urls[:4]:
                    content_parts.append({"type": "image_url", "image_url": {"url": u}})
                oai_msgs.append({"role": role, "content": content_parts})
            else:
                oai_msgs.append({"role": role, "content": text})

        t0 = time.perf_counter()
        if llm_base:
            endpoint = llm_base if llm_base.endswith("/chat/completions") else f"{llm_base}/v1/chat/completions"
            payload = {
                "model": self._cfg.get("gcloud_llm_model") or "default",
                "messages": oai_msgs,
                "max_tokens": int(n_predict),
                "temperature": float(temp),
                "stream": True,
            }
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers=self._auth_headers(),
                method="POST",
            )
            n_gen = 0
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                        delta = (chunk.get("choices") or [{}])[0].get("delta", {})
                        tok = delta.get("content") or ""
                        if tok:
                            n_gen += 1
                            yield {"type": "token", "text": tok}
                    except Exception:
                        continue
            dt = max(1e-3, time.perf_counter() - t0)
            yield {
                "type": "done",
                "n_gen": n_gen,
                "tok_s": round(n_gen / dt, 2),
                "prompt_ms": 0,
                "n_images": len(image_data_urls),
                "hooks_fired": 0,
                "mean_rel_delta": 0.0,
                "accel_tier": "gcloud-cgpu",
                "rf": rf_state,
            }
            return

        # Tier 2 fallback: Local GGUF Server at http://127.0.0.1:8765/generate
        gguf_base = str(self._cfg.get("local_gguf_8765_url") or "").strip().rstrip("/")
        if gguf_base:
            flat_prompt = rf_sys + "\n\n" + "\n".join(f"{m.get('role')}: {m.get('content')}" for m in messages[-8:]) + "\nassistant:"
            req = urllib.request.Request(
                f"{gguf_base}/generate",
                data=json.dumps({"prompt": flat_prompt, "max_tokens": int(n_predict), "temperature": float(temp)}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                parsed = json.loads(resp.read().decode("utf-8", errors="replace"))
            reply = str(parsed.get("text") or parsed.get("response") or parsed.get("content") or "")
            if reply:
                yield {"type": "token", "text": reply}
            dt = max(1e-3, time.perf_counter() - t0)
            est_tok = max(1, len(reply.split()))
            yield {
                "type": "done",
                "n_gen": est_tok,
                "tok_s": round(est_tok / dt, 2),
                "prompt_ms": 0,
                "n_images": len(image_data_urls),
                "hooks_fired": 0,
                "mean_rel_delta": 0.0,
                "accel_tier": "local-gguf-8765",
                "rf": rf_state,
            }
            return

        raise RuntimeError(
            "No GCloud/cGPU LLM endpoint or local :8765 GGUF server is configured. "
            "Set your GCloud/cGPU URL in Advanced Mode -> NEURAL -> GCloud/cGPU Acceleration."
        )

    def generate_cloud_sd_image(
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
    ) -> Tuple[str, str]:
        """
        Generates an image via a remote GCloud / cGPU SD server (supports both A1111/sd-server
        /sdapi/v1/txt2img|img2img and OpenAI /v1/images/generations).
        Returns (image_data_url, tier_label).
        """
        sd_base = str(self._cfg.get("gcloud_sd_url") or "").strip().rstrip("/")
        if not sd_base:
            raise RuntimeError("No GCloud/cGPU Stable Diffusion URL configured.")
        timeout_s = float(self._cfg.get("cloud_timeout_s") or 120)
        headers = self._auth_headers()

        # 1. Try SDAPI (/sdapi/v1/txt2img or /sdapi/v1/img2img)
        if not sd_base.endswith("/images/generations"):
            ep = f"{sd_base}/sdapi/v1/img2img" if init_b64_raw else f"{sd_base}/sdapi/v1/txt2img"
            payload: Dict = {
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "width": width,
                "height": height,
                "steps": steps,
                "cfg_scale": cfg_scale,
                "seed": seed,
                "sampler_name": sampler_name,
            }
            if init_b64_raw:
                payload["init_images"] = [init_b64_raw]
                payload["denoising_strength"] = denoising_strength
            try:
                req = urllib.request.Request(ep, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=timeout_s) as r:
                    data = json.loads(r.read().decode("utf-8", errors="replace"))
                imgs = data.get("images") or []
                if imgs:
                    b64 = imgs[0]
                    if not b64.startswith("data:image/"):
                        b64 = "data:image/png;base64," + b64
                    return b64, "gcloud-cgpu-sdapi"
            except Exception:
                pass

        # 2. Try OpenAI-compatible /v1/images/generations
        oai_ep = sd_base if sd_base.endswith("/images/generations") else f"{sd_base}/v1/images/generations"
        oai_payload = {
            "prompt": prompt,
            "size": f"{width}x{height}",
            "n": 1,
            "response_format": "b64_json",
        }
        req = urllib.request.Request(oai_ep, data=json.dumps(oai_payload).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            data = json.loads(r.read().decode("utf-8", errors="replace"))
        item = (data.get("data") or [{}])[0]
        if item.get("b64_json"):
            return "data:image/png;base64," + item["b64_json"], "gcloud-cgpu-oai"
        if item.get("url"):
            with urllib.request.urlopen(item["url"], timeout=30) as img_r:
                b64 = base64.b64encode(img_r.read()).decode("ascii")
            return "data:image/png;base64," + b64, "gcloud-cgpu-oai"
        raise RuntimeError("GCloud/cGPU SD endpoint returned no image payload.")


cloud_accel = CloudAccelManager()
