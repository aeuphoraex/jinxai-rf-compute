"""
surgical_forge.py — JS-GGUF Surgical Model Forge & Custom-Model-Only Pipeline for JINXAI RF-AI COMPUTE SYSTEM.

Connects D:\\JS-GGUF\\GGUF-SURGERY tools + stable-diffusion.cpp (-M convert) + safetensors FP32
surgical splicing to create NEW NOVEL CUSTOM MODELS (100% from local custom models only):
  1. Custom Model Inventory & Fast Header Inspector (safetensors JSON header & 24-byte GGUF v3 header).
  2. Surgical LoRA Bake (wraps D:\\JS-GGUF\\GGUF-SURGERY\\gguf-sd-lora-baker.js with --check coverage gate).
  3. Surgical FP32 Block-Splice / Weighted Merge (merges/splices two custom .safetensors checkpoints
     in exact FP32 accumulation -> FP16 master so it stays 100% trainable with PEFT .safetensors LoRAs!).
  4. Verified GGUF v3 Export (converts any custom/forged .safetensors -> quantized Q8_0 / Q4_K / Q5_K / F16
     .gguf via sd-cli.exe -M convert, validated by Rule G5 24-byte GGUF v3 integrity check, directly
     playable in sd-server.exe with runtime .safetensors LoRA stacking!).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import struct
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from jinxai_core.runtime_paths import resolve_path
from jinxai_core.session_log import DATA_DIR

JS_GGUF_SURGERY_DIR = resolve_path(
    "JINXAI_JS_GGUF_SURGERY_DIR",
    [os.path.join("vendor", "js-gguf"), "js-gguf"],
    [r"D:\JS-GGUF\GGUF-SURGERY"],
)
LORA_BAKER_JS = os.path.join(JS_GGUF_SURGERY_DIR, "gguf-sd-lora-baker.js")
GGUF_TRANSCODER_JS = os.path.join(JS_GGUF_SURGERY_DIR, "gguf-safetensors-cross-format-transcoder.js")
GGUF_REVERSE_JS = os.path.join(JS_GGUF_SURGERY_DIR, "gguf-safetensors-writer.js")
HYPER_GATE_JS = r"C:\Users\FUCKERZ\.agents\skills\js-gguf-hypertheory-gate\scripts\gate.js"

SD_CLI_EXE = resolve_path(
    "JINXAI_SD_CLI_EXE",
    [os.path.join("bin", "sd-cli.exe"), "sd-cli.exe"],
    [r"D:\llama.cpp\stable-diffusion.cpp\build-vk-ninja\bin\sd-cli.exe"],
)
COMFY_CKPT_DIR = r"F:\COMFYUI\models\checkpoints"
COMFY_UNET_DIR = r"F:\COMFYUI\models\unet"
CUSTOM_MODELS_DIR = os.path.join(DATA_DIR, "custom_models")
os.makedirs(CUSTOM_MODELS_DIR, exist_ok=True)


def _slug(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", (name or "custom_model").strip()).strip("_")
    return (s or "custom_model")[:48]


def inspect_model_header(path: str) -> Dict:
    """Fast (< 5 ms) header-only inspection of .safetensors or .gguf v3 binary integrity."""
    if not os.path.isfile(path):
        return {"ok": False, "error": f"File not found: {path}"}
    size_bytes = os.path.getsize(path)
    ext = os.path.splitext(path)[1].lower()

    if ext == ".gguf":
        if size_bytes < 24:
            return {"ok": False, "format": "gguf", "g5_valid": False, "error": "File < 24 bytes (invalid GGUF)"}
        with open(path, "rb") as f:
            hdr = f.read(24)
        magic, version, tensor_count, kv_count = struct.unpack("<IIQQ", hdr)
        magic_ok = (magic == 0x46554747)  # 'GGUF'
        ver_ok = version in (2, 3)
        return {
            "ok": magic_ok and ver_ok,
            "format": "gguf",
            "g5_valid": magic_ok and ver_ok and tensor_count > 0 and tensor_count < 1_000_000,
            "version": version,
            "tensor_count": int(tensor_count),
            "kv_count": int(kv_count),
            "size_mb": round(size_bytes / (1024 * 1024), 1),
        }

    if ext == ".safetensors":
        try:
            with open(path, "rb") as f:
                len_bytes = f.read(8)
                if len(len_bytes) < 8:
                    return {"ok": False, "format": "safetensors", "error": "Truncated safetensors header"}
                hlen = struct.unpack("<Q", len_bytes)[0]
                if hlen > 64 * 1024 * 1024:
                    return {"ok": False, "format": "safetensors", "error": f"Abnormal header length {hlen}"}
                meta_raw = f.read(hlen)
            header = json.loads(meta_raw.decode("utf-8", errors="replace"))
            meta = header.pop("__metadata__", {}) if isinstance(header.get("__metadata__"), dict) else {}
            keys = list(header.keys())
            has_unet = any("diffusion_model" in k or "down_blocks" in k for k in keys)
            has_vae = any("first_stage_model" in k for k in keys)
            has_clip = any("cond_stage_model" in k for k in keys)
            is_sdxl = any("conditioner.embedders" in k for k in keys)
            is_sd15_full = has_unet and has_vae and has_clip and not is_sdxl
            return {
                "ok": True,
                "format": "safetensors",
                "tensor_count": len(keys),
                "has_unet": has_unet,
                "has_vae": has_vae,
                "has_clip": has_clip,
                "arch": "sdxl" if is_sdxl else ("sd15_full" if is_sd15_full else ("unet_only" if has_unet else "other")),
                "trainable_sd15": is_sd15_full,
                "size_mb": round(size_bytes / (1024 * 1024), 1),
                "metadata_keys": list(meta.keys())[:10],
            }
        except Exception as exc:
            return {"ok": False, "format": "safetensors", "error": str(exc)}

    return {"ok": False, "format": ext, "error": f"Unsupported extension {ext}"}


def list_custom_models() -> List[Dict]:
    """Lists all local custom .safetensors and .gguf models across JINXAI & ComfyUI model folders."""
    scan_dirs = [
        ("forged", CUSTOM_MODELS_DIR),
        ("checkpoints", COMFY_CKPT_DIR),
        ("unet", COMFY_UNET_DIR),
    ]
    seen = set()
    out: List[Dict] = []
    for source_tag, directory in scan_dirs:
        if not os.path.isdir(directory):
            continue
        for fname in sorted(os.listdir(directory)):
            low = fname.lower()
            if not (low.endswith(".safetensors") or low.endswith(".gguf")):
                continue
            full = os.path.abspath(os.path.join(directory, fname))
            if full in seen or not os.path.isfile(full):
                continue
            seen.add(full)
            size_mb = round(os.path.getsize(full) / (1024 * 1024), 1)
            if size_mb < 10.0:
                continue
            ext = "gguf" if low.endswith(".gguf") else "safetensors"
            # Fast heuristics for arch without reading full tensor bodies
            is_sdxl = ("sdxl" in low) or ("pornworks" in low) or (size_mb > 5500 and ext == "safetensors")
            is_sd21 = "v2-1" in low or "sd21" in low
            is_svd = "svd" in low
            is_wan = "wan" in low
            is_zimg = "z_image" in low
            if is_wan:
                arch = "wan"
            elif is_zimg:
                arch = "z-image"
            elif is_svd:
                arch = "svd"
            elif is_sdxl:
                arch = "sdxl"
            elif is_sd21:
                arch = "sd21"
            else:
                arch = "sd15"
            out.append({
                "id": f"{source_tag}:{fname}",
                "name": fname,
                "path": full,
                "source": source_tag,
                "format": ext,
                "arch": arch,
                "size_mb": size_mb,
                "trainable_sd15": (ext == "safetensors" and arch == "sd15" and source_tag in ("forged", "checkpoints")),
                "runnable_in_sd_server": (arch == "sd15" and source_tag in ("forged", "checkpoints")),
                "mtime": os.path.getmtime(full),
            })
    out.sort(key=lambda x: (0 if x["source"] == "forged" else 1, -x["mtime"]))
    return out


class SurgicalForgeManager:
    """Runs offline JS-GGUF surgical jobs & GGUF conversions asynchronously with live status polling."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict] = {}

    def status(self) -> Dict:
        return {
            "node_found": bool(shutil.which("node")),
            "js_gguf_surgery_dir": JS_GGUF_SURGERY_DIR,
            "lora_baker_ready": os.path.isfile(LORA_BAKER_JS),
            "gguf_transcoder_ready": os.path.isfile(GGUF_TRANSCODER_JS),
            "gguf_reverse_ready": os.path.isfile(GGUF_REVERSE_JS),
            "sd_cli_convert_ready": os.path.isfile(SD_CLI_EXE),
            "hyper_gate_ready": os.path.isfile(HYPER_GATE_JS),
            "custom_models_dir": CUSTOM_MODELS_DIR,
        }

    def list_jobs(self) -> List[Dict]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.get("started_at", 0), reverse=True)[:15]

    def _set_job(self, job_id: str, **patch) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(patch)

    def _validate_path(self, raw_path: str) -> str:
        p = os.path.abspath(raw_path.strip())
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Model file not found: {p}")
        return p

    # ------------------------------------------------------------------
    # Op 1: Bake a .safetensors LoRA into a custom .safetensors checkpoint via JS-GGUF
    # ------------------------------------------------------------------
    def start_bake_lora(
        self,
        base_model_path: str,
        lora_path: str,
        output_name: str,
        strength: float = 0.85,
        also_export_gguf: bool = False,
        gguf_type: str = "q8_0",
    ) -> Dict:
        base_p = self._validate_path(base_model_path)
        lora_p = self._validate_path(lora_path)
        if not os.path.isfile(LORA_BAKER_JS):
            raise FileNotFoundError(f"JS-GGUF LoRA baker missing: {LORA_BAKER_JS}")

        out_stem = _slug(output_name or f"{Path(base_p).stem}_baked_{Path(lora_p).stem}")
        out_st = os.path.join(CUSTOM_MODELS_DIR, f"{out_stem}.safetensors")
        job_id = f"surg_{uuid.uuid4().hex[:8]}"
        job = {
            "job_id": job_id,
            "op": "bake_lora",
            "status": "running",
            "progress": 0.1,
            "output_safetensors": out_st,
            "output_gguf": "",
            "log": f"Running JS-GGUF gguf-sd-lora-baker.js (--check gate -> bake @ strength={strength})...",
            "error": "",
            "started_at": time.time(),
            "finished_at": None,
        }
        with self._lock:
            self._jobs[job_id] = job

        def _worker():
            lines: List[str] = []
            try:
                # 1. Coverage gate (--check)
                chk = subprocess.run(
                    ["node", LORA_BAKER_JS, base_p, lora_p, "-s", str(strength), "--check"],
                    capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
                )
                lines.append("=== JS-GGUF --check coverage gate ===")
                lines.append((chk.stdout or chk.stderr or "").strip()[-800:])
                if chk.returncode != 0:
                    raise RuntimeError(f"LoRA compatibility gate failed (rc={chk.returncode}): {lines[-1]}")

                self._set_job(job_id, progress=0.35, log="\n".join(lines))

                # 2. Real offline deterministic bake
                bake = subprocess.run(
                    ["node", LORA_BAKER_JS, base_p, lora_p, "--out", out_st, "-s", str(strength)],
                    capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600,
                )
                lines.append("=== JS-GGUF bake result ===")
                lines.append((bake.stdout or bake.stderr or "").strip()[-800:])
                if bake.returncode != 0 or not os.path.isfile(out_st):
                    raise RuntimeError(f"JS-GGUF bake failed (rc={bake.returncode})")

                out_gguf = ""
                if also_export_gguf:
                    self._set_job(job_id, progress=0.72, log="\n".join(lines) + f"\nConverting to GGUF ({gguf_type})...")
                    out_gguf, glog = self._run_gguf_convert_sync(out_st, out_stem, gguf_type)
                    lines.append(glog)

                self._set_job(
                    job_id,
                    status="completed",
                    progress=1.0,
                    output_safetensors=out_st,
                    output_gguf=out_gguf,
                    log="\n".join(lines),
                    finished_at=time.time(),
                )
            except Exception as exc:
                lines.append(f"ERROR: {exc}")
                self._set_job(job_id, status="failed", error=str(exc)[:400], log="\n".join(lines), finished_at=time.time())

        threading.Thread(target=_worker, name=f"jinxai-surg-{job_id}", daemon=True).start()
        return job

    # ------------------------------------------------------------------
    # Op 2: Surgical FP32 Block-Splice / Weighted Merge of Two Custom Models
    # ------------------------------------------------------------------
    def start_surgical_splice(
        self,
        model_a_path: str,
        model_b_path: str,
        output_name: str,
        mode: str = "block_splice",
        alpha: float = 0.5,
        also_export_gguf: bool = True,
        gguf_type: str = "q8_0",
    ) -> Dict:
        pa = self._validate_path(model_a_path)
        pb = self._validate_path(model_b_path)
        out_stem = _slug(output_name or f"novel_{Path(pa).stem[:14]}_x_{Path(pb).stem[:14]}")
        out_st = os.path.join(CUSTOM_MODELS_DIR, f"{out_stem}.safetensors")

        job_id = f"surg_{uuid.uuid4().hex[:8]}"
        job = {
            "job_id": job_id,
            "op": f"surgical_{mode}",
            "status": "running",
            "progress": 0.05,
            "output_safetensors": out_st,
            "output_gguf": "",
            "log": f"Starting exact FP32 {mode} (alpha={alpha}) across custom models A & B...",
            "error": "",
            "started_at": time.time(),
            "finished_at": None,
        }
        with self._lock:
            self._jobs[job_id] = job

        def _worker():
            lines: List[str] = []
            try:
                import numpy as np
                from safetensors import safe_open
                from safetensors.numpy import save_file

                lines.append(f"Model A: {os.path.basename(pa)}")
                lines.append(f"Model B: {os.path.basename(pb)}")
                lines.append(f"Mode: {mode} | Alpha: {alpha} (exact FP32 accumulation -> FP16 trainable master)")
                self._set_job(job_id, progress=0.12, log="\n".join(lines))

                merged: Dict[str, np.ndarray] = {}
                spliced_count = 0
                copied_a = 0

                with safe_open(pa, framework="numpy") as fa, safe_open(pb, framework="numpy") as fb:
                    keys_a = list(fa.keys())
                    keys_b = set(fb.keys())
                    total = max(1, len(keys_a))

                    for idx, k in enumerate(keys_a):
                        ta = fa.get_tensor(k)
                        ta_is_fp = np.issubdtype(ta.dtype, np.floating)
                        if k in keys_b:
                            tb = fb.get_tensor(k)
                            tb_is_fp = np.issubdtype(tb.dtype, np.floating)
                            if ta.shape == tb.shape and ta_is_fp and tb_is_fp:
                                # Determine per-key blend weight w_b (0.0 = pure A, 1.0 = pure B)
                                if mode == "block_splice":
                                    if "diffusion_model.input_blocks" in k:
                                        w_b = max(0.0, min(1.0, alpha * 0.35))   # keep A's spatial encoder structure
                                    elif "diffusion_model.middle_block" in k:
                                        w_b = max(0.0, min(1.0, alpha))          # blend bottleneck concepts
                                    elif "diffusion_model.output_blocks" in k:
                                        w_b = max(0.0, min(1.0, 0.35 + alpha * 0.65))  # emphasize B's rendering/style decoder
                                    elif "first_stage_model" in k or "cond_stage_model" in k:
                                        w_b = 0.0  # preserve A's clean VAE & CLIP text encoder
                                    else:
                                        w_b = alpha
                                else:
                                    # Weighted linear merge in exact FP32 (keeps VAE/CLIP stable unless UNet)
                                    w_b = alpha if "diffusion_model" in k else (alpha * 0.25)

                                val = (1.0 - w_b) * ta.astype(np.float32) + w_b * tb.astype(np.float32)
                                merged[k] = np.ascontiguousarray(val.astype(np.float16))
                                spliced_count += 1
                            else:
                                merged[k] = np.ascontiguousarray(ta.astype(np.float16) if ta_is_fp else ta)
                                copied_a += 1
                        else:
                            merged[k] = np.ascontiguousarray(ta.astype(np.float16) if ta_is_fp else ta)
                            copied_a += 1

                        if idx % 150 == 0:
                            self._set_job(job_id, progress=round(0.12 + 0.55 * (idx / total), 3))

                meta = {
                    "jinxai_surgical_mode": mode,
                    "jinxai_source_a": os.path.basename(pa),
                    "jinxai_source_b": os.path.basename(pb),
                    "jinxai_alpha": str(alpha),
                    "jinxai_trainable_master": "true",
                }
                lines.append(f"Saving trainable FP16 master ({spliced_count} merged/spliced tensors, {copied_a} preserved)...")
                self._set_job(job_id, progress=0.72, log="\n".join(lines))
                save_file(merged, out_st, metadata=meta)
                del merged
                st_mb = round(os.path.getsize(out_st) / (1024 * 1024), 1)
                lines.append(f"Saved trainable custom master: {os.path.basename(out_st)} ({st_mb} MB)")

                out_gguf = ""
                if also_export_gguf:
                    self._set_job(job_id, progress=0.80, log="\n".join(lines) + f"\nConverting to quantized GGUF ({gguf_type})...")
                    out_gguf, glog = self._run_gguf_convert_sync(out_st, out_stem, gguf_type)
                    lines.append(glog)

                self._set_job(
                    job_id,
                    status="completed",
                    progress=1.0,
                    output_safetensors=out_st,
                    output_gguf=out_gguf,
                    log="\n".join(lines),
                    finished_at=time.time(),
                )
            except Exception as exc:
                lines.append(f"ERROR: {exc}")
                self._set_job(job_id, status="failed", error=str(exc)[:400], log="\n".join(lines), finished_at=time.time())

        threading.Thread(target=_worker, name=f"jinxai-surg-{job_id}", daemon=True).start()
        return job

    # ------------------------------------------------------------------
    # Op 3: Convert Custom .safetensors -> Quantized GGUF v3 (Runnable w/ .safetensors LoRAs!)
    # ------------------------------------------------------------------
    def _run_gguf_convert_sync(self, src_st: str, out_stem: str, gguf_type: str = "q8_0") -> tuple[str, str]:
        safe_type = gguf_type if gguf_type in ("f16", "q8_0", "q5_0", "q5_K", "q4_0", "q4_K", "q3_K") else "q8_0"
        out_gguf = os.path.join(CUSTOM_MODELS_DIR, f"{out_stem}-{safe_type}.gguf")
        if not os.path.isfile(SD_CLI_EXE):
            raise FileNotFoundError(f"sd-cli.exe not found at {SD_CLI_EXE}")

        proc = subprocess.run(
            [SD_CLI_EXE, "-M", "convert", "-m", src_st, "--type", safe_type, "-o", out_gguf],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900,
        )
        if proc.returncode != 0 or not os.path.isfile(out_gguf):
            err = (proc.stderr or proc.stdout or "convert failed")[-600:]
            raise RuntimeError(f"sd-cli -M convert failed (rc={proc.returncode}): {err}")

        # Verify 24-byte GGUF v3 header (Rule G5)
        info = inspect_model_header(out_gguf)
        if not info.get("g5_valid"):
            raise RuntimeError(f"GGUF v3 Rule G5 header validation failed: {info}")
        msg = (
            f"Exported GGUF v{info['version']} ({safe_type}): {os.path.basename(out_gguf)} "
            f"({info['size_mb']} MB, {info['tensor_count']} tensors, G5=PASS, runtime .safetensors LoRA supported!)"
        )
        return out_gguf, msg

    def start_export_gguf(self, src_path: str, output_name: str = "", gguf_type: str = "q8_0") -> Dict:
        src = self._validate_path(src_path)
        stem = _slug(output_name or Path(src).stem)
        job_id = f"surg_{uuid.uuid4().hex[:8]}"
        job = {
            "job_id": job_id,
            "op": "export_gguf",
            "status": "running",
            "progress": 0.15,
            "output_safetensors": src,
            "output_gguf": "",
            "log": f"Converting {os.path.basename(src)} -> GGUF ({gguf_type}) via sd-cli.exe -M convert...",
            "error": "",
            "started_at": time.time(),
            "finished_at": None,
        }
        with self._lock:
            self._jobs[job_id] = job

        def _worker():
            try:
                out_gguf, msg = self._run_gguf_convert_sync(src, stem, gguf_type)
                self._set_job(job_id, status="completed", progress=1.0, output_gguf=out_gguf, log=msg, finished_at=time.time())
            except Exception as exc:
                self._set_job(job_id, status="failed", error=str(exc)[:400], log=f"ERROR: {exc}", finished_at=time.time())

        threading.Thread(target=_worker, name=f"jinxai-gguf-{job_id}", daemon=True).start()
        return job


surgical_forge = SurgicalForgeManager()
