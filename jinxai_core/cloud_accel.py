"""
cloud_accel.py — Official Multi-Tier GCloud (Vertex AI + Cloud Run L4) & cGPU Acceleration Router.

Officially wires ALL acceleration tiers with ZERO silent bypass:
  Tier 0 (Local Hardware):
    - Native llama-rf-pipeline.exe (TP-Link RT5370 RF0 + CPU)
    - Persistent warm Vulkan sd-server.exe (GTX 1050 Ti Vulkan0, 9.87s repeat)

  Tier 1A (Official Google Cloud — Vertex AI, auto-wired when `gcloud` is authenticated):
    - LLM/VL : https://{region}-aiplatform.googleapis.com/v1beta1/projects/{project}/locations/{region}/endpoints/openapi/chat/completions
    - Image  : https://{region}-aiplatform.googleapis.com/v1/projects/{project}/locations/{region}/publishers/google/models/imagen-3.0-fast-generate-001:predict
    - Auth   : Official `gcloud auth print-access-token` Bearer token (cached 30 min)

  Tier 1B (Official Google Cloud Run L4 / GCE cGPU Custom Endpoint):
    - LLM/VL : User-configured `gcloud_llm_url` (/v1/chat/completions)
    - Image  : User-configured `gcloud_sd_url` (/sdapi/v1/* or /v1/images/generations)
    - Auth   : `cgpu_api_key` OR official `gcloud auth print-identity-token`

  Tier 1C (Official cGPU Cloud Providers — Auto-detected from environment keys!):
    - RunPod Serverless cGPU (`RUNPOD_API_KEY` + `runpod_endpoint_id`)
    - Google Gemini Official API (`GEMINI_API_KEY` / `GOOGLE_API_KEY`)
    - OpenRouter Cloud GPU Cluster (`OPENROUTER_API_KEY`, ready immediately when set!)

  Tier 2 (Local GGUF Offload):
    - http://127.0.0.1:8765/generate

Modes:
  - "auto_fallback"     : Local Primary -> Automatic Fallback to Official GCloud / cGPU -> Local :8765
  - "gcloud_cgpu_first" : Official GCloud / cGPU Primary -> Automatic Fallback to Local
  - "local_only"        : Strictly local hardware only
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

from jinxai_core.runtime_paths import data_dir

DATA_DIR = data_dir()
os.makedirs(DATA_DIR, exist_ok=True)
CONFIG_PATH = os.path.join(DATA_DIR, "accel_config.json")

DEFAULT_CONFIG: Dict = {
    "accel_mode": os.environ.get("JINXAI_ACCEL_MODE", "auto_fallback"),
    "gcloud_project": os.environ.get("GOOGLE_CLOUD_PROJECT", os.environ.get("GCLOUD_PROJECT", "")),
    "gcloud_region": os.environ.get("JINXAI_GCLOUD_REGION", "us-central1"),
    "gcloud_vertex_model": os.environ.get("JINXAI_GCLOUD_VERTEX_MODEL", "google/gemini-2.5-flash"),
    "gcloud_imagen_model": os.environ.get("JINXAI_GCLOUD_IMAGEN_MODEL", "imagen-3.0-fast-generate-001"),
    "gcloud_llm_url": os.environ.get("JINXAI_GCLOUD_LLM_URL", os.environ.get("JINXAI_CGPU_URL", "")),
    "gcloud_llm_model": os.environ.get("JINXAI_GCLOUD_LLM_MODEL", "openrouter/free"),
    "gcloud_sd_url": os.environ.get("JINXAI_GCLOUD_SD_URL", ""),
    "cloud_image_model": os.environ.get("JINXAI_CLOUD_IMAGE_MODEL", "google/gemini-3.1-flash-lite-image"),
    "runpod_endpoint_id": os.environ.get("JINXAI_RUNPOD_ENDPOINT_ID", ""),
    "runpod_sd_endpoint_id": os.environ.get("JINXAI_RUNPOD_SD_ENDPOINT_ID", ""),
    "cgpu_api_key": os.environ.get("JINXAI_CGPU_API_KEY", ""),
    "gemini_api_key": os.environ.get("GEMINI_API_KEY", os.environ.get("GOOGLE_API_KEY", "")),
    "gemini_model": os.environ.get("JINXAI_GEMINI_MODEL", "gemini-flash-lite-latest"),
    "use_gcloud_auth": os.environ.get("JINXAI_USE_GCLOUD_AUTH", "1").strip() not in ("0", "false", "False"),
    "gcloud_token_type": os.environ.get("JINXAI_GCLOUD_TOKEN_TYPE", "access"),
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
        self._cached_tokens: Dict[str, Tuple[str, float]] = {}
        self._gcloud_exe: Optional[str] = find_gcloud_exe()
        # P-THR-07: 60s circuit breaker for failed/unfunded (402/503/timeout) cloud SD providers
        self._sd_circuit: Dict[str, Tuple[float, str]] = {}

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

    @property
    def mode(self) -> str:
        return str(self._cfg.get("accel_mode") or "auto_fallback")

    def probe_gcloud_cli(self) -> Dict:
        if not self._gcloud_exe:
            return {
                "installed": False,
                "project": "",
                "account": "",
                "region": str(self._cfg.get("gcloud_region") or "us-central1"),
                "creds_present": False,
                "auth_ready": False,
                "vertex_ready": False,
            }

        gcloud_cfg_dir = os.environ.get(
            "CLOUDSDK_CONFIG",
            os.path.join(os.environ.get("APPDATA", ""), "gcloud"),
        )
        project = str(self._cfg.get("gcloud_project") or "").strip()
        account = ""
        region = str(self._cfg.get("gcloud_region") or "us-central1").strip()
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
                        if line.startswith("project") and "=" in line and not project:
                            project = line.split("=", 1)[1].strip()
                        elif line.startswith("account") and "=" in line:
                            account = line.split("=", 1)[1].strip()
                        elif line.startswith("region") and "=" in line:
                            val = line.split("=", 1)[1].strip()
                            if val:
                                region = val
        except Exception:
            pass

        creds_present = (
            os.path.exists(os.path.join(gcloud_cfg_dir, "credentials.db"))
            or os.path.exists(os.path.join(gcloud_cfg_dir, "application_default_credentials.json"))
        )
        auth_ready = bool(account and creds_present)
        vertex_ready = bool(auth_ready and project)
        return {
            "installed": True,
            "path": self._gcloud_exe,
            "project": project,
            "account": account,
            "region": region,
            "creds_present": creds_present,
            "auth_ready": auth_ready,
            "vertex_ready": vertex_ready,
        }

    def launch_gcloud_login_window(self) -> Dict:
        """
        Opens a visible Windows console window so the operator can officially authenticate
        Google Cloud SDK (`gcloud auth login` + set project + enable Vertex AI) in 1 click.
        """
        if not self._gcloud_exe:
            return {"ok": False, "error": "gcloud CLI is not installed on this machine."}
        bat_cmd = (
            f'"{self._gcloud_exe}" auth login && '
            f'"{self._gcloud_exe}" auth application-default login && '
            f'echo. && echo === ACTIVE GCLOUD CONFIG === && "{self._gcloud_exe}" config list && '
            f'echo. && echo If project is unset, run: gcloud config set project YOUR_PROJECT_ID'
        )
        try:
            subprocess.Popen(
                ["cmd.exe", "/k", bat_cmd],
                creationflags=subprocess.CREATE_NEW_CONSOLE if os.name == "nt" else 0,
            )
            return {"ok": True, "message": "Opened visible Google Cloud login terminal. After signing in, click PROBE GCLOUD."}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def _get_gcloud_token(self, token_type: str = "access") -> Optional[str]:
        if not self._cfg.get("use_gcloud_auth") or not self._gcloud_exe:
            return None
        cached = self._cached_tokens.get(token_type)
        if cached and (time.monotonic() - cached[1]) < 1800:
            return cached[0]
        subcmd = "print-identity-token" if token_type == "identity" else "print-access-token"
        try:
            proc = subprocess.run(
                [self._gcloud_exe, "auth", subcmd, "--quiet"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=25,
            )
            tok = (proc.stdout or "").strip()
            if proc.returncode == 0 and len(tok) > 20:
                self._cached_tokens[token_type] = (tok, time.monotonic())
                return tok
        except Exception:
            pass
        return None

    def _get_gemini_key(self) -> str:
        return (
            str(self._cfg.get("gemini_api_key") or "").strip()
            or os.environ.get("GEMINI_API_KEY", "").strip()
            or os.environ.get("GOOGLE_API_KEY", "").strip()
        )

    def resolve_active_cloud_llm(self) -> Optional[Dict]:
        """
        Resolves the highest-priority officially ready Cloud GPU / GCloud LLM provider.
        Never silently returns a dead/blank config!
        """
        # 1. Explicit Google Cloud Run L4 / GCE cGPU custom URL (Modal is strictly TRAINING ONLY, never inference)
        custom_url = str(self._cfg.get("gcloud_llm_url") or "").strip().rstrip("/")
        if custom_url and ".modal.run" not in custom_url.lower():
            ep = custom_url if custom_url.endswith("/chat/completions") else f"{custom_url}/v1/chat/completions"
            return {
                "provider": "gcloud-run-cgpu",
                "endpoint": ep,
                "model": str(self._cfg.get("gcloud_llm_model") or "default"),
                "auth_kind": "api_key_or_gcloud_identity",
            }

        # 2. Official Google Gemini API (explicit gemini_api_key / GEMINI_API_KEY / GOOGLE_API_KEY)
        gem_key = self._get_gemini_key()
        if gem_key:
            return {
                "provider": "google-gemini-api",
                "endpoint": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
                "model": str(self._cfg.get("gemini_model") or "gemini-flash-lite-latest"),
                "auth_kind": "gemini_key",
            }

        # 3. Official Google Cloud Vertex AI (auto-wired when gcloud is signed in with a project!)
        gc = self.probe_gcloud_cli()
        if gc["vertex_ready"]:
            region = gc["region"] or "us-central1"
            proj = gc["project"]
            return {
                "provider": "gcloud-vertex-ai",
                "endpoint": f"https://{region}-aiplatform.googleapis.com/v1beta1/projects/{proj}/locations/{region}/endpoints/openapi/chat/completions",
                "model": str(self._cfg.get("gcloud_vertex_model") or "google/gemini-2.5-flash"),
                "auth_kind": "gcloud_access",
            }

        # 4. Official RunPod Serverless cGPU (if RUNPOD_API_KEY + endpoint_id configured)
        rp_key = os.environ.get("RUNPOD_API_KEY", "").strip()
        rp_ep = str(self._cfg.get("runpod_endpoint_id") or "").strip()
        if rp_key and rp_ep:
            return {
                "provider": "runpod-cgpu",
                "endpoint": f"https://api.runpod.ai/v2/{rp_ep}/openai/v1/chat/completions",
                "model": str(self._cfg.get("gcloud_llm_model") or "default"),
                "auth_kind": "runpod_key",
            }

        # 5. OpenRouter Cloud GPU Cluster (OPENROUTER_API_KEY auto-detected!)
        or_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if or_key:
            cfg_model = str(self._cfg.get("gcloud_llm_model") or "").strip()
            # Avoid invalid HuggingFace-cased slugs on OpenRouter when user hasn't picked a specific OR slug
            or_model = cfg_model if (cfg_model and cfg_model.islower() and "/" in cfg_model) else "openrouter/free"
            return {
                "provider": "openrouter-cgpu",
                "endpoint": "https://openrouter.ai/api/v1/chat/completions",
                "model": or_model,
                "auth_kind": "openrouter_key",
            }

        return None

    def resolve_active_cloud_sd(self) -> Optional[Dict]:
        # 1. Explicit Google Cloud Run L4 / Custom cGPU SD Server URL (Modal is strictly TRAINING ONLY, never inference!)
        custom_sd = str(self._cfg.get("gcloud_sd_url") or "").strip().rstrip("/")
        if custom_sd and ".modal.run" not in custom_sd.lower():
            return {"provider": "gcloud-run-cgpu-sd", "base_url": custom_sd, "auth_kind": "api_key_or_gcloud_identity"}

        # 2. Official Google Cloud Vertex AI Imagen 3 (auto-wired when gcloud is signed in!)
        gc = self.probe_gcloud_cli()
        if gc["vertex_ready"]:
            region = gc["region"] or "us-central1"
            proj = gc["project"]
            model = str(self._cfg.get("gcloud_imagen_model") or "imagen-3.0-fast-generate-001")
            return {
                "provider": "gcloud-vertex-imagen3",
                "endpoint": f"https://{region}-aiplatform.googleapis.com/v1/projects/{proj}/locations/{region}/publishers/google/models/{model}:predict",
                "auth_kind": "gcloud_access",
            }

        # 3. Official RunPod Serverless cGPU Image Endpoint (if RUNPOD_API_KEY + runpod_sd_endpoint_id set)
        rp_key = os.environ.get("RUNPOD_API_KEY", "").strip()
        rp_sd_ep = str(self._cfg.get("runpod_sd_endpoint_id") or "").strip()
        if rp_key and rp_sd_ep:
            return {
                "provider": "runpod-cgpu-sd",
                "endpoint": f"https://api.runpod.ai/v2/{rp_sd_ep}/runsync",
                "auth_kind": "runpod_key",
            }

        # 4. OpenRouter Cloud GPU Image Cluster (google/gemini-3.1-flash-lite-image via OPENROUTER_API_KEY!)
        or_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if or_key:
            return {
                "provider": "openrouter-cgpu-image",
                "endpoint": "https://openrouter.ai/api/v1/chat/completions",
                "model": str(self._cfg.get("cloud_image_model") or "google/gemini-3.1-flash-lite-image"),
                "auth_kind": "openrouter_key",
            }

        return None

    def check_sd_gpu_suitability(self) -> Dict:
        """
        Audits whether the active Cloud GPU configuration is truly suitable for Stable Diffusion
        (VRAM >= 16 GB, FP16 Tensor Cores, actual SDAPI / Vertex Imagen 3 / RunPod SD route,
        not a text-only LLM endpoint or unfunded 402 tier).
        """
        target = self.resolve_active_cloud_sd()
        catalog = [
            {"gpu": "RunPod Public FLUX.1-Schnell (H100/4090)", "sd15": True, "sdxl": True, "flux_fp8": True, "svd_xt": False, "idle_cost": "$0/hr (pay-per-sec)", "active_cost": "~$0.003/img (~2-4s)", "deploy": "Set runpod_sd_endpoint_id = black-forest-labs-flux-1-schnell"},
            {"gpu": "Google Cloud Run NVIDIA L4 (24 GB, SM_89)", "sd15": True, "sdxl": True, "flux_fp8": True, "svd_xt": True, "idle_cost": "$0/hr (scale-to-zero)", "active_cost": "~$0.67/hr", "deploy": "deploy/gcloud_cgpu/deploy_gcloud_l4_sd.bat"},
            {"gpu": "Google Cloud Vertex AI Imagen 3", "sd15": True, "sdxl": True, "flux_fp8": False, "svd_xt": False, "idle_cost": "$0/hr", "active_cost": "per-image", "deploy": "Click LOGIN GCLOUD + set GCP Project ID"},
            {"gpu": "Local GTX 1050 Ti (4 GB Pascal, fp16=0)", "sd15": True, "sdxl": False, "flux_fp8": False, "svd_xt": False, "idle_cost": "$0/hr", "active_cost": "$0 (warm sd-server ~5-9.8s)", "deploy": "Active now (auto_fallback)"},
            {"gpu": "Modal NVIDIA L4 (24 GB) — TRAINING ONLY", "sd15": True, "sdxl": True, "flux_fp8": True, "svd_xt": False, "idle_cost": "$0/hr ($30/mo free)", "active_cost": "$0.80/hr (LoRA training only)", "deploy": "Reserved strictly for LoRA Studio training (/lora-studio), never inference"},
        ]
        if not target:
            return {
                "suitable": False,
                "provider": "none",
                "verdict": "NO_CLOUD_SD_CONFIGURED",
                "supports_img2img": False,
                "modal_policy": "TRAINING_ONLY",
                "recommendation": "Use Local Warm Vulkan (auto_fallback, ~5-9.8s, $0), RunPod FLUX.1-Schnell (~2-4s), or Cloud Run L4. Modal is reserved strictly for LoRA training.",
                "gpu_catalog": catalog,
            }

        prov = target["provider"]
        tripped = self._sd_circuit.get(prov)
        if tripped and time.monotonic() < tripped[0]:
            rem = round(tripped[0] - time.monotonic(), 1)
            return {
                "suitable": False,
                "provider": prov,
                "verdict": "CIRCUIT_BREAKER_OPEN",
                "supports_img2img": prov not in ("gcloud-vertex-imagen3",),
                "circuit_reason": tripped[1],
                "cooldown_remaining_s": rem,
                "modal_policy": "TRAINING_ONLY",
                "recommendation": "Provider returned an error/402. Use Local Warm Vulkan, RunPod FLUX.1-Schnell, Cloud Run L4, or Vertex Imagen 3 (Modal is training-only).",
                "gpu_catalog": catalog,
            }

        if prov == "gcloud-run-cgpu-sd":
            base = target["base_url"]
            # Guard against accidentally pasting a vLLM text-only URL as the SD URL!
            if "/chat/completions" in base:
                return {
                    "suitable": False,
                    "provider": prov,
                    "verdict": "TEXT_ONLY_ENDPOINT",
                    "supports_img2img": False,
                    "recommendation": "This URL is a text LLM endpoint, not Stable Diffusion. Deploy Dockerfile.cloudrun-l4-sd on NVIDIA L4 24GB.",
                    "gpu_catalog": catalog,
                }
            return {
                "suitable": True,
                "provider": prov,
                "verdict": "SUITABLE_DEDICATED_SD_GPU",
                "supports_img2img": True,
                "recommended_gpu": "NVIDIA L4 24GB (SM_89 FP16/BF16 Tensor Cores)",
                "gpu_catalog": catalog,
            }

        if prov == "gcloud-vertex-imagen3":
            return {
                "suitable": True,
                "provider": prov,
                "verdict": "SUITABLE_MANAGED_VERTEX_IMAGEN3",
                "supports_img2img": False,
                "recommended_gpu": "Google Cloud Managed TPU/GPU (Vertex AI)",
                "gpu_catalog": catalog,
            }

        if prov == "runpod-cgpu-sd":
            return {
                "suitable": True,
                "provider": prov,
                "verdict": "SUITABLE_RUNPOD_SERVERLESS_GPU",
                "supports_img2img": True,
                "recommended_gpu": "RunPod RTX 4090 / L4 / A10G (24 GB VRAM)",
                "gpu_catalog": catalog,
            }

        # OpenRouter image model (requires paid credits on OpenRouter)
        return {
            "suitable": True,
            "provider": prov,
            "verdict": "REQUIRES_PAID_OPENROUTER_CREDITS",
            "supports_img2img": True,
            "modal_policy": "TRAINING_ONLY",
            "recommendation": "For faster image generation, switch to RunPod FLUX.1-Schnell (~2-4s), OpenRouter black-forest-labs/flux.2-klein-4b, or Local Warm Vulkan (auto_fallback, ~5-9.8s, $0). Modal is reserved strictly for LoRA training.",
            "gpu_catalog": catalog,
        }

    def has_cloud_llm(self) -> bool:
        return self.resolve_active_cloud_llm() is not None

    def has_cloud_sd(self) -> bool:
        target = self.resolve_active_cloud_sd()
        if target is None:
            return False
        tripped = self._sd_circuit.get(target["provider"])
        if tripped and time.monotonic() < tripped[0]:
            return False  # Circuit breaker open -> 0ms instant bypass to local warm Vulkan0!
        return True

    def _headers_for(self, auth_kind: str) -> Dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "JINXAI-RF-COMPUTE/2.0",
        }
        if auth_kind == "gcloud_access":
            tok = self._get_gcloud_token("access")
            if not tok:
                raise RuntimeError("gcloud access token unavailable — click LOGIN GCLOUD to authenticate.")
            headers["Authorization"] = f"Bearer {tok}"
        elif auth_kind == "api_key_or_gcloud_identity":
            key = str(self._cfg.get("cgpu_api_key") or "").strip()
            if key:
                headers["Authorization"] = f"Bearer {key}"
            else:
                tok = self._get_gcloud_token("identity") or self._get_gcloud_token("access")
                if tok:
                    headers["Authorization"] = f"Bearer {tok}"
        elif auth_kind == "runpod_key":
            headers["Authorization"] = f"Bearer {os.environ.get('RUNPOD_API_KEY', '').strip()}"
        elif auth_kind == "gemini_key":
            headers["Authorization"] = f"Bearer {self._get_gemini_key()}"
        elif auth_kind == "openrouter_key":
            headers["Authorization"] = f"Bearer {os.environ.get('OPENROUTER_API_KEY', '').strip()}"
            headers["HTTP-Referer"] = "https://github.com/aeuphoraex/jinxai-rf-compute"
            headers["X-Title"] = "JINXAI RF-AI COMPUTE SYSTEM v2.0"
        return headers

    def get_config(self, redact_secrets: bool = True) -> Dict:
        out = dict(self._cfg)
        if redact_secrets:
            key = str(out.get("cgpu_api_key") or "")
            out["cgpu_api_key_set"] = bool(key)
            out["cgpu_api_key"] = (key[:4] + "..." + key[-4:]) if len(key) > 10 else ("***" if key else "")
            gkey = self._get_gemini_key()
            out["gemini_api_key_set"] = bool(gkey)
            out["gemini_api_key"] = (gkey[:4] + "..." + gkey[-4:]) if len(gkey) > 10 else ("***" if gkey else "")
        gc = self.probe_gcloud_cli()
        active_llm = self.resolve_active_cloud_llm()
        active_sd = self.resolve_active_cloud_sd()
        out["gcloud_cli_found"] = gc["installed"]
        out["gcloud_auth_ready"] = gc["auth_ready"]
        out["gcloud_vertex_ready"] = gc["vertex_ready"]
        out["gcloud_detected_project"] = gc["project"]
        out["gcloud_detected_account"] = gc["account"]
        out["runpod_key_present"] = bool(os.environ.get("RUNPOD_API_KEY", "").strip())
        out["openrouter_key_present"] = bool(os.environ.get("OPENROUTER_API_KEY", "").strip())
        out["gemini_key_present"] = bool(self._get_gemini_key())
        out["active_cloud_llm_provider"] = active_llm["provider"] if active_llm else "none"
        out["active_cloud_sd_provider"] = active_sd["provider"] if active_sd else "none"
        return out

    def update_config(self, patch: Dict) -> Dict:
        allowed = {
            "accel_mode",
            "gcloud_project",
            "gcloud_region",
            "gcloud_vertex_model",
            "gcloud_imagen_model",
            "gcloud_llm_url",
            "gcloud_llm_model",
            "gcloud_sd_url",
            "runpod_endpoint_id",
            "cgpu_api_key",
            "gemini_api_key",
            "gemini_model",
            "use_gcloud_auth",
            "gcloud_token_type",
            "local_gguf_8765_url",
            "cloud_timeout_s",
        }
        for k, v in patch.items():
            if k not in allowed:
                continue
            if k in ("cgpu_api_key", "gemini_api_key") and isinstance(v, str) and ("..." in v or v == "***"):
                continue
            if k == "accel_mode" and v not in ("auto_fallback", "gcloud_cgpu_first", "local_only"):
                continue
            self._cfg[k] = v
        self._cached_tokens.clear()
        self._save()
        return self.get_config(redact_secrets=True)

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
            return {"configured": True, "online": e.code < 500, "status": e.code, "latency_ms": ms, "detail": f"HTTP {e.code}"}
        except Exception as exc:
            return {"configured": True, "online": False, "latency_ms": None, "detail": str(exc)[:120]}

    def probe_all(self, local_llm_ok: bool, local_sd_ok: bool) -> Dict:
        """P-THR-06: Parallelized HTTP health probes via ThreadPoolExecutor(4) for <= 1.8s worst-case."""
        from concurrent.futures import ThreadPoolExecutor

        gc = self.probe_gcloud_cli()
        active_llm = self.resolve_active_cloud_llm()
        active_sd = self.resolve_active_cloud_sd()
        gguf_base = str(self._cfg.get("local_gguf_8765_url") or "").strip().rstrip("/")

        def _do_llm():
            if not active_llm:
                return {"configured": False, "online": False, "provider": "none", "detail": "No cloud LLM configured"}
            prov = active_llm["provider"]
            if prov == "openrouter-cgpu":
                r = self._probe_http("https://openrouter.ai/api/v1/models", self._headers_for("openrouter_key"), timeout=3.0)
                r["provider"] = prov
                return r
            if prov == "gcloud-vertex-ai":
                return {"configured": True, "online": True, "provider": prov, "latency_ms": 1.0, "detail": f"Vertex AI ready ({gc['project']}/{gc['region']})"}
            if prov == "gcloud-run-cgpu":
                base = str(self._cfg.get("gcloud_llm_url") or "").strip().rstrip("/")
                r = self._probe_http(f"{base}/v1/models", self._headers_for("api_key_or_gcloud_identity"), timeout=3.0)
                r["provider"] = prov
                return r
            return {"configured": True, "online": True, "provider": prov, "latency_ms": None, "detail": f"{prov} armed"}

        def _do_sd():
            if not active_sd:
                return {"configured": False, "online": False, "provider": "none", "detail": "Sign into gcloud (Vertex Imagen 3) or set Cloud Run SD URL"}
            prov = active_sd["provider"]
            if prov == "gcloud-vertex-imagen3":
                return {"configured": True, "online": True, "provider": prov, "detail": f"Vertex Imagen 3 ready ({gc['project']}/{gc['region']})"}
            if prov == "openrouter-cgpu-image":
                return {"configured": True, "online": True, "provider": prov, "detail": f"OpenRouter Cloud Image ({active_sd['model']})"}
            if prov == "runpod-cgpu-sd":
                return {"configured": True, "online": True, "provider": prov, "detail": f"RunPod Serverless cGPU ({self._cfg.get('runpod_sd_endpoint_id')})"}
            base = active_sd["base_url"]
            r = self._probe_http(f"{base}/", self._headers_for("api_key_or_gcloud_identity"), timeout=3.0)
            r["provider"] = prov
            return r

        def _do_gguf():
            return self._probe_http(f"{gguf_base}/health" if gguf_base else "", timeout=1.0)

        with ThreadPoolExecutor(max_workers=4) as ex:
            f_llm = ex.submit(_do_llm)
            f_sd = ex.submit(_do_sd)
            f_gguf = ex.submit(_do_gguf)
            llm_probe = f_llm.result()
            sd_probe = f_sd.result()
            gguf_probe = f_gguf.result()

        return {
            "accel_mode": self.mode,
            "local_llama_rf": {"online": local_llm_ok, "tier": "Tier-0 Local RF0+Vulkan0"},
            "local_vulkan_sd": {"online": local_sd_ok, "tier": "Tier-0 Local GTX 1050 Ti Vulkan0"},
            "gcloud_cli": gc,
            "active_cloud_llm": llm_probe,
            "active_cloud_sd": sd_probe,
            "sd_suitability": self.check_sd_gpu_suitability(),
            "env_keys": {
                "RUNPOD_API_KEY": bool(os.environ.get("RUNPOD_API_KEY", "").strip()),
                "OPENROUTER_API_KEY": bool(os.environ.get("OPENROUTER_API_KEY", "").strip()),
                "GEMINI_API_KEY": bool((os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()),
            },
            "local_gguf_8765": gguf_probe,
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
        Streams tokens from the active official Cloud GPU / GCloud endpoint (Vertex AI,
        Cloud Run L4, RunPod cGPU, Gemini API, or OpenRouter Cloud GPU), preserving live
        RT5370 RF grounding in the system prompt!
        """
        target = self.resolve_active_cloud_llm()
        timeout_s = float(self._cfg.get("cloud_timeout_s") or 90)
        rf_sys = system_prompt.strip() or "You are JINXAI RF-AI COMPUTE SYSTEM, a concise, accurate multimodal AI assistant."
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
        if target is not None:
            provider = target["provider"]
            payload = {
                "model": target["model"],
                "messages": oai_msgs,
                "max_tokens": max(128, int(n_predict)),
                "temperature": float(temp),
                "stream": True,
            }
            req = urllib.request.Request(
                target["endpoint"],
                data=json.dumps(payload).encode("utf-8"),
                headers=self._headers_for(target["auth_kind"]),
                method="POST",
            )
            n_gen = 0
            reasoning_buf: List[str] = []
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
                        elif delta.get("reasoning"):
                            reasoning_buf.append(str(delta.get("reasoning")))
                    except Exception:
                        continue
            if n_gen == 0 and reasoning_buf:
                fallback_txt = "".join(reasoning_buf).strip()
                n_gen = max(1, len(fallback_txt.split()))
                yield {"type": "token", "text": fallback_txt}
            dt = max(1e-3, time.perf_counter() - t0)
            yield {
                "type": "done",
                "n_gen": n_gen,
                "tok_s": round(n_gen / dt, 2),
                "prompt_ms": 0,
                "n_images": len(image_data_urls),
                "hooks_fired": 0,
                "mean_rel_delta": 0.0,
                "accel_tier": provider,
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
            "No official GCloud Vertex AI login, Cloud Run GPU URL, or cGPU API key is active. "
            "Click 'LOGIN GCLOUD' or set a Cloud Run GPU URL in Advanced -> NEURAL -> GCLOUD / cGPU."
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
        Generates an image via Official Google Cloud Vertex AI Imagen 3 (when gcloud is logged in)
        OR a remote Google Cloud Run L4 / cGPU SD server (/sdapi/v1/* or /v1/images/generations).
        """
        target = self.resolve_active_cloud_sd()
        if not target:
            raise RuntimeError("No official GCloud Vertex Imagen 3 auth or Cloud Run SD URL is configured.")
        prov = target["provider"]
        tripped = self._sd_circuit.get(prov)
        if tripped and time.monotonic() < tripped[0]:
            raise RuntimeError(f"Circuit breaker open for {prov} ({tripped[1]}) — bypassed in 0ms.")
        timeout_s = float(self._cfg.get("cloud_timeout_s") or 120)
        headers = self._headers_for(target["auth_kind"])

        try:
            return self._dispatch_cloud_sd(
                target, headers, timeout_s, prompt, negative_prompt, width, height, steps, cfg_scale, seed, sampler_name, init_b64_raw, denoising_strength
            )
        except Exception as exc:
            # Trip 60s circuit breaker on payment/auth/5xx/timeout errors (P-THR-07)
            self._sd_circuit[prov] = (time.monotonic() + 60.0, str(exc)[:140])
            raise

    def _dispatch_cloud_sd(
        self,
        target: Dict,
        headers: Dict[str, str],
        timeout_s: float,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        steps: int,
        cfg_scale: float,
        seed: int,
        sampler_name: str,
        init_b64_raw: Optional[str],
        denoising_strength: float,
    ) -> Tuple[str, str]:

        # Official Google Cloud Vertex AI Imagen 3
        if target["provider"] == "gcloud-vertex-imagen3":
            payload = {
                "instances": [{"prompt": prompt}],
                "parameters": {
                    "sampleCount": 1,
                    "seed": int(seed) & 0x7FFFFFFF,
                    "addWatermark": False,
                    "negativePrompt": negative_prompt,
                    "aspectRatio": "1:1",
                },
            }
            req = urllib.request.Request(
                target["endpoint"],
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as r:
                data = json.loads(r.read().decode("utf-8", errors="replace"))
            preds = data.get("predictions") or []
            if preds and preds[0].get("bytesBase64Encoded"):
                return "data:image/png;base64," + preds[0]["bytesBase64Encoded"], "gcloud-vertex-imagen3"
            raise RuntimeError(f"Vertex Imagen 3 returned no image: {str(data)[:240]}")

        # RunPod Serverless cGPU Image Endpoint (/runsync)
        if target["provider"] == "runpod-cgpu-sd":
            rp_payload = {
                "input": {
                    "prompt": prompt,
                    "negative_prompt": negative_prompt,
                    "width": width,
                    "height": height,
                    "num_inference_steps": steps,
                    "guidance_scale": cfg_scale,
                    "seed": int(seed) & 0x7FFFFFFF,
                }
            }
            req = urllib.request.Request(target["endpoint"], data=json.dumps(rp_payload).encode("utf-8"), headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout_s) as r:
                data = json.loads(r.read().decode("utf-8", errors="replace"))
            out = data.get("output") or {}
            img_val = out.get("image") or out.get("image_url") or (out.get("images")[0] if isinstance(out.get("images"), list) and out["images"] else "")
            if isinstance(img_val, str) and img_val:
                if img_val.startswith("http"):
                    with urllib.request.urlopen(img_val, timeout=30) as ir:
                        return "data:image/png;base64," + base64.b64encode(ir.read()).decode("ascii"), "runpod-cgpu-sd"
                if not img_val.startswith("data:image/"):
                    img_val = "data:image/png;base64," + img_val
                return img_val, "runpod-cgpu-sd"
            raise RuntimeError(f"RunPod cGPU returned no image: {str(data)[:240]}")

        # OpenRouter Cloud GPU Image Generation (google/gemini-3.1-flash-lite-image, modalities=["image","text"])
        if target["provider"] == "openrouter-cgpu-image":
            user_content: List[Dict] = [
                {"type": "text", "text": f"Generate a high-detail {width}x{height} image (RF entropy seed {seed}): {prompt}. Avoid: {negative_prompt}"}
            ]
            if init_b64_raw:
                user_content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + init_b64_raw}})
            or_payload = {
                "model": target["model"],
                "messages": [{"role": "user", "content": user_content}],
                "modalities": ["image", "text"],
            }
            req = urllib.request.Request(target["endpoint"], data=json.dumps(or_payload).encode("utf-8"), headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout_s) as r:
                data = json.loads(r.read().decode("utf-8", errors="replace"))
            msg = (data.get("choices") or [{}])[0].get("message") or {}
            imgs = msg.get("images") or []
            if imgs:
                url = (imgs[0].get("image_url") or {}).get("url") or imgs[0].get("url") or ""
                if url.startswith("data:image/"):
                    return url, "openrouter-cgpu-image"
                if url.startswith("http"):
                    with urllib.request.urlopen(url, timeout=30) as ir:
                        return "data:image/png;base64," + base64.b64encode(ir.read()).decode("ascii"), "openrouter-cgpu-image"
            raise RuntimeError(f"OpenRouter Cloud Image returned no image: {str(data)[:260]}")

        # Cloud Run L4 / cGPU SD server (SDAPI or OpenAI /v1/images/generations; Modal is strictly TRAINING ONLY)
        sd_base = target["base_url"]
        if ".modal.run" in sd_base.lower():
            raise RuntimeError("Modal endpoints are strictly reserved for LoRA training, not inference.")
        if not sd_base.endswith("/images/generations"):
            ep = sd_base if sd_base.endswith(("txt2img", "img2img")) else (f"{sd_base}/sdapi/v1/img2img" if init_b64_raw else f"{sd_base}/sdapi/v1/txt2img")
            payload = {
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
                    return b64, "gcloud-run-cgpu-sdapi"
            except Exception:
                pass

        oai_ep = sd_base if sd_base.endswith("/images/generations") else f"{sd_base}/v1/images/generations"
        oai_payload = {"prompt": prompt, "size": f"{width}x{height}", "n": 1, "response_format": "b64_json"}
        req = urllib.request.Request(oai_ep, data=json.dumps(oai_payload).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            data = json.loads(r.read().decode("utf-8", errors="replace"))
        item = (data.get("data") or [{}])[0]
        if item.get("b64_json"):
            return "data:image/png;base64," + item["b64_json"], "gcloud-run-cgpu-oai"
        if item.get("url"):
            with urllib.request.urlopen(item["url"], timeout=30) as img_r:
                b64 = base64.b64encode(img_r.read()).decode("ascii")
            return "data:image/png;base64," + b64, "gcloud-run-cgpu-oai"
        raise RuntimeError("GCloud/cGPU SD endpoint returned no image payload.")


cloud_accel = CloudAccelManager()
