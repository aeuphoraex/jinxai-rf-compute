"""
cvec_studio.py — Zero-Cloud Local RepE Control Vector Trainer (arXiv:2310.01405) & Text GGUF LoRA Manager.

Uses native llama-cvector-generator.exe (Vulkan0 GTX 1050 Ti) to extract real layer-wise steering
vectors (.gguf) in ~15-30 seconds at $0 cost from contrastive positive/negative prompt pairs,
then hot-swaps them live into llama-rf-pipeline.exe via CVEC_SET / LORA_SET with zero daemon restart!
"""

from __future__ import annotations

import os
import re
import subprocess
import threading
import time
import uuid
from typing import Dict, List, Optional

from jinxai_core.runtime_paths import resolve_path
from jinxai_core.session_log import DATA_DIR

CVEC_GEN_EXE = resolve_path(
    "JINXAI_CVEC_GEN_EXE",
    [os.path.join("bin", "llama-cvector-generator.exe"), "llama-cvector-generator.exe"],
    [r"D:\llama.cpp\build-rf-vk-ninja\bin\llama-cvector-generator.exe"],
)
CVEC_DIR = os.path.join(DATA_DIR, "control_vectors")
TEXT_LORA_DIR = os.path.join(DATA_DIR, "text_loras")
ALT_TEXT_LORA_DIR = r"F:\models\loras"
os.makedirs(CVEC_DIR, exist_ok=True)
os.makedirs(TEXT_LORA_DIR, exist_ok=True)

CVEC_PRESETS: Dict[str, Dict] = {
    "prompt_architect": {
        "name": "Prompt Architect (Visual SD Dialect)",
        "description": "Steers Qwen2-VL to emit vivid, structured camera/lighting/material descriptors ideal for Stable Diffusion & custom LoRAs.",
        "positive": [
            "Describe this scene using precise cinematography, lens focal length, volumetric lighting, surface micro-textures, and color palette.",
            "Write an ultra-specific visual art direction prompt with sharp focal hierarchy, rim lighting, and physical materials.",
            "Compose a high-craft studio photography directive detailing aperture, key light angle, specular reflections, and atmosphere.",
            "Focus strictly on concrete visual composition, silhouette contrast, shadows, and tactile surface finish.",
            "Translate the idea into vivid visual tokens: 85mm anamorphic lens, bioluminescent rim light, brushed obsidian, crisp depth of field.",
            "Give a tightly structured visual blueprint: foreground anchor, midground subject, background depth haze, color temperature.",
            "Describe dramatic lighting ratios, translucent glass refraction, fine metallic grain, and balanced rule-of-thirds framing.",
            "Express the concept purely through observable visual form, color harmony, shadow geometry, and photographic realism.",
        ],
        "negative": [
            "Write a vague, abstract, wordy paragraph full of filler words and generic clichés without describing anything visually.",
            "Ramble philosophically about feelings and generalities while avoiding any concrete colors, lighting, or camera details.",
            "Give a bland, repetitive corporate summary with zero visual imagery or sensory detail.",
            "Use overly long boilerplate disclaimers, hedging phrases, and unspecific adjectives like nice, good, and interesting.",
            "Talk about abstract concepts in plain bureaucratic prose without picturing shapes, textures, or light.",
            "Provide a generic textbook overview lacking atmosphere, composition, materials, or visual contrast.",
            "Write flat, uninspired filler text that repeats the prompt without adding visual craft.",
            "Respond with dull, meandering prose that avoids concrete imagery, framing, or palette details.",
        ],
    },
    "xeno_concise": {
        "name": "XENO Concise Precision",
        "description": "Eliminates fluff and steers responses toward dense, surgical, high-signal engineering output.",
        "positive": [
            "Answer with razor-sharp technical precision, exact numbers, zero filler, and direct actionable steps.",
            "Give the shortest complete engineering answer grounded in measurable facts and concrete equations.",
            "Respond like a principal systems architect: terse, structured, falsifiable, and immediately executable.",
            "Cut all preamble and state the root cause, quantitative bound, and exact fix in minimal words.",
            "Deliver dense, high-signal technical analysis with explicit trade-offs and zero fluff.",
            "Be brutally clear, concise, objective, and quantitatively grounded.",
        ],
        "negative": [
            "Write a very long, rambling, overly polite essay full of repetitive introductions and unnecessary throat-clearing.",
            "Use lots of vague caveats, marketing buzzwords, and meandering paragraphs before getting to the point.",
            "Pad the response with generic motivational fluff, filler transitions, and redundant summaries.",
            "Be wordy, indecisive, overly conversational, and unfocused instead of giving direct answers.",
            "Stretch a two-sentence answer into five verbose paragraphs full of obvious platitudes.",
            "Include long apologies, disclaimers, and repetitive phrasing throughout the response.",
        ],
    },
    "rf_physicist": {
        "name": "RF & Signal Physicist",
        "description": "Amplifies rigorous electromagnetic, linear-algebra, and signal-processing reasoning.",
        "positive": [
            "Analyze the problem rigorously using electromagnetic wave propagation, complex impedance, SNR, SVD eigenmodes, and measured bounds.",
            "Reason from first-principles physics, Fourier spectra, multipath channel matrices, and statistical noise floors.",
            "Explain the mechanism with exact physical units (dBm, GHz, ns, TFLOPs) and clearly separate physical reality from approximations.",
            "Apply quantitative signal processing, linear algebra, and roofline bottleneck math with strict scientific honesty.",
            "Ground every statement in verifiable physical laws, channel capacity bounds, and empirical measurements.",
            "Think like an experimental RF physicist: state hypotheses, equations, hardware limits, and falsifiable tests.",
        ],
        "negative": [
            "Use mystical sci-fi buzzwords, fake quantum magic, and hand-wavy pseudoscience with no equations or measurements.",
            "Invent exaggerated claims like infinite speedup, zero latency, or magical energy fields without physics.",
            "Ignore hardware limits, noise floors, and physical laws in favor of dramatic hype and buzzwords.",
            "Give vague poetic metaphors instead of quantitative units, math, or real experimental reasoning.",
            "Confuse decorative sci-fi terminology with actual engineering mechanisms.",
            "Make unverified grandiose claims without grounding them in real physics or benchmarks.",
        ],
    },
}


def _slug(s: str) -> str:
    v = re.sub(r"[^a-zA-Z0-9_-]+", "_", (s or "cvec").strip().lower()).strip("_")
    return (v or "cvec")[:44]


def list_control_vectors() -> List[Dict]:
    out: List[Dict] = []
    if os.path.isdir(CVEC_DIR):
        for fname in sorted(os.listdir(CVEC_DIR)):
            if not fname.lower().endswith(".gguf"):
                continue
            full = os.path.join(CVEC_DIR, fname)
            if not os.path.isfile(full):
                continue
            out.append({
                "name": fname,
                "path": full,
                "size_kb": round(os.path.getsize(full) / 1024.0, 1),
                "mtime": os.path.getmtime(full),
            })
    out.sort(key=lambda x: x["mtime"], reverse=True)
    return out


def list_text_gguf_loras() -> List[Dict]:
    out: List[Dict] = []
    seen = set()
    for d in (TEXT_LORA_DIR, ALT_TEXT_LORA_DIR):
        if not os.path.isdir(d):
            continue
        for fname in sorted(os.listdir(d)):
            if not fname.lower().endswith(".gguf"):
                continue
            full = os.path.abspath(os.path.join(d, fname))
            if full in seen or not os.path.isfile(full):
                continue
            seen.add(full)
            out.append({
                "name": fname,
                "path": full,
                "size_mb": round(os.path.getsize(full) / (1024 * 1024), 2),
                "mtime": os.path.getmtime(full),
            })
    out.sort(key=lambda x: x["mtime"], reverse=True)
    return out


class CVecStudioManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict] = {}

    def status(self) -> Dict:
        return {
            "cvec_generator_ready": os.path.isfile(CVEC_GEN_EXE),
            "cvec_generator_exe": CVEC_GEN_EXE,
            "cvec_dir": CVEC_DIR,
            "text_lora_dir": TEXT_LORA_DIR,
            "presets": {k: {"name": v["name"], "description": v["description"], "pairs": len(v["positive"])} for k, v in CVEC_PRESETS.items()},
            "control_vectors": list_control_vectors(),
            "text_loras": list_text_gguf_loras(),
        }

    def list_jobs(self) -> List[Dict]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda x: x.get("started_at", 0), reverse=True)[:12]

    def start_train_cvec(
        self,
        name: str,
        model_path: str,
        positive_lines: List[str],
        negative_lines: List[str],
        method: str = "pca",
        n_gpu_layers: int = 29,
        pca_iter: int = 1000,
    ) -> Dict:
        if not os.path.isfile(CVEC_GEN_EXE):
            raise FileNotFoundError(f"llama-cvector-generator.exe not found at {CVEC_GEN_EXE}")
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Base GGUF model not found: {model_path}")

        pos = [x.strip() for x in positive_lines if x.strip()]
        neg = [x.strip() for x in negative_lines if x.strip()]
        n_pairs = min(len(pos), len(neg))
        if n_pairs < 2:
            raise ValueError("Provide at least 2 positive and 2 negative contrastive lines.")
        pos = pos[:n_pairs]
        neg = neg[:n_pairs]

        slug = _slug(name)
        job_id = f"cvec_{uuid.uuid4().hex[:8]}"
        work_dir = os.path.join(CVEC_DIR, "_work", job_id)
        os.makedirs(work_dir, exist_ok=True)
        pos_f = os.path.join(work_dir, "positive.txt")
        neg_f = os.path.join(work_dir, "negative.txt")
        with open(pos_f, "w", encoding="utf-8") as f:
            f.write("\n".join(pos) + "\n")
        with open(neg_f, "w", encoding="utf-8") as f:
            f.write("\n".join(neg) + "\n")

        out_gguf = os.path.join(CVEC_DIR, f"{slug}_{method}.gguf")
        job = {
            "job_id": job_id,
            "name": name,
            "method": method,
            "pairs": n_pairs,
            "status": "running",
            "output_path": out_gguf,
            "log": f"Extracting {method.upper()} RepE Control Vector ({n_pairs} pairs) on Vulkan0...",
            "error": "",
            "started_at": time.time(),
            "finished_at": None,
        }
        with self._lock:
            self._jobs[job_id] = job

        def _worker():
            lines: List[str] = []
            try:
                cmd = [
                    CVEC_GEN_EXE,
                    "-m", model_path,
                    "-ngl", str(int(n_gpu_layers)),
                    "--positive-file", pos_f,
                    "--negative-file", neg_f,
                    "--method", "mean" if method == "mean" else "pca",
                    "--pca-iter", str(max(100, min(4000, int(pca_iter)))),
                    "--pca-batch", "100",
                    "-o", out_gguf,
                    "-t", "4",
                ]
                creationflags = subprocess.CREATE_NO_WINDOW if (os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW")) else 0
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=creationflags,
                )
                assert proc.stdout is not None
                for ln in proc.stdout:
                    s = ln.strip()
                    if s:
                        lines.append(s[:220])
                        with self._lock:
                            self._jobs[job_id]["log"] = "\n".join(lines[-20:])
                rc = proc.wait()
                ok = (rc == 0 and os.path.isfile(out_gguf) and os.path.getsize(out_gguf) > 1024)
                with self._lock:
                    self._jobs[job_id]["status"] = "completed" if ok else "failed"
                    self._jobs[job_id]["finished_at"] = time.time()
                    if ok:
                        kb = round(os.path.getsize(out_gguf) / 1024.0, 1)
                        self._jobs[job_id]["log"] = "\n".join(lines[-16:]) + f"\nREADY! Control Vector saved: {os.path.basename(out_gguf)} ({kb} KB)"
                    else:
                        self._jobs[job_id]["error"] = f"cvector-generator exited {rc}"
            except Exception as exc:
                with self._lock:
                    self._jobs[job_id]["status"] = "failed"
                    self._jobs[job_id]["error"] = str(exc)[:300]
                    self._jobs[job_id]["finished_at"] = time.time()

        threading.Thread(target=_worker, name=f"jinxai-cvec-{job_id}", daemon=True).start()
        return job


cvec_studio = CVecStudioManager()
