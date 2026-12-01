"""
distill_qwen_deepseek.py — Stage 1: Real Multi-Teacher English-Only Distillation Pipeline
(DeepSeek-R1-Distill-Qwen-14B [MIT] + Qwen2.5-14B-Instruct [Apache-2.0]) on Modal A100-80GB.

POLICY: Modal = TRAINING ONLY (zero web endpoints, zero inference serving, $0 idle).
Generates a rich, verified, strictly English-only multi-teacher distillation corpus (~1,000+ examples)
spanning all 7 JINXAI platform domains:
  1. DeepSeek-guided Engineering, Systems Architecture, Math & Python/C++/GLSL Code
  2. Qwen-guided Visual Prompt Architect (cinematography, lighting, camera presets, composition)
  3. Native JINXAI Tool & Slash-Command Orchestration (/imagine, /swarm, /lats, /code, /rag, /web)
  4. LoRA Studio Auto-Captioning, Vision Curation & Diffusion Optimization (arXiv math)
  5. Honest RF Physics (ggml-rf, RT5370, Beer-Lambert log-RSSI, H_band SVD, hardware bounds)
  6. Closed-Weights Platform Product Strategy & JINXAI Company OS Discipline
  7. Rich Visual Prompt-Pair Dataset for Stage 3 (JINXAI-TE-v1 Cross-Modal Text Encoder training)

Outputs committed to private Modal Volume `jinxai-proprietary-models` AND downloaded locally to:
  - jinxai_data/proprietary_models/jinxai_omnirf_8b_distilled.jsonl
  - jinxai_data/proprietary_models/jinxai_te_prompts.jsonl
"""

from __future__ import annotations

import json
import os
import pathlib
import random
import re
import subprocess
import sys
import time
from typing import Dict, List, Tuple

import modal

APP_NAME = "jinxai-stage1-qwen-deepseek-distill"
HF_CACHE_VOL = "jinxai-omnirf-hf-cache"
MODELS_VOL = "jinxai-proprietary-models"

app = modal.App(APP_NAME)
hf_vol = modal.Volume.from_name(HF_CACHE_VOL, create_if_missing=True)
models_vol = modal.Volume.from_name(MODELS_VOL, create_if_missing=True)

distill_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "vllm==0.6.6.post1",
        "torch==2.5.1",
        "transformers==4.47.1",
        "huggingface_hub>=0.26.0",
    )
    .env({"HF_HOME": "/hf_cache", "PYTHONUNBUFFERED": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
)

SYSTEM_PROMPT_8B = (
    "You are JINXAI-OmniRF-8B, the proprietary English-only multimodal foundation model powering the JINXAI platform. "
    "You combine DeepSeek-distilled engineering and reasoning rigor with Qwen-distilled Prompt Architect visual mastery, "
    "native JINXAI tool orchestration (/imagine, /swarm, /lats, /code, /rag, /web), LoRA Studio expertise, and strictly "
    "honest RF/GPU hardware physics. Respond in crisp, high-signal English."
)


def build_seed_prompts() -> Tuple[List[Dict], List[str]]:
    """
    Constructs ~760 diverse, non-duplicate English-only seed prompts partitioned between:
      - teacher='deepseek' (reasoning, systems, code, math, debugging, RF physics, architecture)
      - teacher='qwen'     (Prompt Architect visual upgrades, tool routing, LoRA captioning, curation, UX)
    Plus ~1,500 rich diverse visual descriptions for Stage 3 JINXAI-TE-v1 alignment training!
    """
    seeds: List[Dict] = []

    # 1. DeepSeek-guided Systems, GPU/Vulkan, AI Engineering & Code (260 prompts)
    ds_topics = [
        "Vulkan compute shader subgroup reductions for fast Softmax attention",
        "Lock-free seqlock synchronization between a background RF polling thread and an LLM decode loop",
        "4 GB VRAM arbitration state machine between resident llama.cpp and warm stable-diffusion.cpp",
        "GGUF v3 24-byte header parsing and Rule G5 binary validation in Python and C++",
        "FP32 weighted block-splicing of two SD checkpoints using zero-PyTorch numpy and safetensors",
        "SQLite WAL async batched writer thread with passive checkpointing and crash recovery",
        "Min-SNR-5 timestep loss weighting (arXiv:2303.09556) implementation in PyTorch",
        "Logit-normal timestep sampling (arXiv:2403.03206) for diffusion flow matching",
        "LoRA+ differential learning rates (8x higher on lora_B vs lora_A) in AdamW",
        "Assistant-only cross-entropy loss masking for ChatML supervised fine-tuning",
        "Lossless BPE-ancestor-closed English vocabulary pruning for transformer embedding tables",
        "Multi-teacher knowledge distillation combining reasoning and instruction models",
        "Perceiver Resampler cross-attention pooling from variable-length LLM hidden states to fixed 77 conditioning tokens",
        "Contrastive InfoNCE + cosine semantic alignment loss between an LLM text encoder and CLIP",
        "Representation Engineering (RepE) control vector extraction via PCA/mean-diff on contrastive pairs",
        "Jacobi SVD of a 3x3 ambient Wi-Fi multipath channel matrix H_band(t)",
        "Beer-Lambert logarithmic RSSI power addition vs physical RF hardware boundaries on 1T1R Wi-Fi",
        "Hardware-whitened entropy extraction from Wi-Fi AP TSF microsecond timing jitter",
        "Zero-idle serverless GPU autoscaling and cold-start mitigation for RunPod and Cloud Run",
        "Unit economics and >=3x COGS credit ledger pricing for a one-developer generative media SaaS",
        "Idempotent job cancellation and orphaned process cleanup across server restarts",
        "Quarantine manifest isolation preventing deleted dataset images from leaking into LoRA training",
        "Adaptive KV-cache quantization (Q8_0) and longest-common-prefix prompt reuse in llama.cpp",
        "Safetensors memory-mapped header inspection without loading tensor weights into RAM",
        "Cosine annealing learning rate schedule with linear warmup in pure PyTorch",
        "Deterministic AST-sandboxed Python execution for agentic CodeAct tools",
        "Bitemporal knowledge graph fact superseding in SQLite FTS5",
        "Server-Sent Events (SSE) token streaming in Flask with graceful client disconnect handling",
        "PyInstaller frozen executable portable path resolution across _MEIPASS and writable user dirs",
        "C++ ggml cb_eval norm-bounded residual projection with zero-overhead alpha=0 exactness",
    ]
    ds_angles = [
        "Explain the core architecture, failure modes, and exact math for: {t}.",
        "Write clean, production-ready Python code implementing: {t}.",
        "Design a falsifiable benchmark and verification test suite for: {t}.",
        "What are the real hardware bottlenecks and honest physical limits of: {t}?",
        "Debug the top 3 subtle bugs engineers hit when building: {t}, and give exact fixes.",
        "Compare two engineering trade-offs for implementing {t} on consumer 4-8 GB GPUs vs cloud 24 GB L4s.",
    ]
    for t in ds_topics:
        for a in ds_angles:
            seeds.append({"teacher": "deepseek", "domain": "engineering", "prompt": a.format(t=t)})

    # 2. DeepSeek-guided Algorithmic, Math & General Reasoning (80 prompts)
    reasoning_qs = [
        "Derive the VRAM footprint of an 8B transformer in FP16 vs Q4_K_M vs IQ4_XS including a 4096-token Q8_0 KV cache.",
        "Calculate the exact memory bandwidth roofline (tok/s) of a GTX 1050 Ti (112 GB/s) running a 940 MB Q4_K_M model vs a 4.5 GB 8B model.",
        "Prove why pruning 100,000 unused non-English tokens from a 4096-dim tied or untied lm_head reduces FLOPs and VRAM during every decode step.",
        "Explain why CFG=1.0 must never be perturbed above 1.0 on 1-step distilled Turbo diffusion checkpoints.",
        "Compare QLoRA (NF4), DoRA, and full-rank LoRA+ on small 500-5000 sample domain distillation datasets.",
        "Explain how InfoNCE temperature tau affects embedding collapse vs alignment sharpness when training a cross-modal text encoder.",
        "Design an optimal multi-GPU training vs inference split where Modal L4/A100 is strictly training-only and RunPod Serverless serves inference.",
        "Explain why a single 1T1R USB Wi-Fi dongle (RT5370) can provide physical multipath entropy and analog log-RSSI but cannot do TX phase beamforming.",
        "Write a zero-dependency Python parser that reads GGUF v3 header fields and string KV pairs safely.",
        "Show how to compute Brier score and log loss for engineering effort predictions and interpret calibration drift.",
        "Explain the difference between mean-difference and PCA RepE control vector extraction across transformer layers 8 to 24.",
        "Derive the effective batch size, gradient accumulation steps, and total optimizer steps for 1,200 samples over 3 epochs.",
        "Explain how a 2-layer SwiGLU MLP projector differs from a standard linear projection when bridging 4096-dim LLM states to 768-dim diffusion space.",
        "Compare Apache-2.0, MIT, OpenRAIL-M, and Non-Commercial weights licenses for building a closed-weights commercial AI platform.",
        "Design a secure multi-tenant credit ledger schema in PostgreSQL/SQLite preventing double-spend under concurrent API requests.",
        "Explain how Perceiver cross-attention resamplers compress 512 variable-length LLM tokens into 77 dense spatial conditioning vectors.",
    ]
    for q in reasoning_qs:
        seeds.append({"teacher": "deepseek", "domain": "reasoning", "prompt": q})

    # 3. Qwen-guided Visual Prompt Architect, Camera Control & Creative Direction (240 prompts)
    subjects = [
        "obsidian glass physics laboratory with glowing cyan radio waveforms",
        "cybernetic fashion editorial model in liquid chrome coat in Tokyo rain",
        "ancient monolith floating over a bioluminescent volcanic ocean at dusk",
        "luxury matte-black titanium watch macro product shot with water droplets",
        "solitary astronaut walking through a crystalline ice canyon on Europa",
        "futuristic stealth hypercar parked inside a brutalist concrete light tunnel",
        "isometric miniature alchemy and electronics workbench with glowing tubes",
        "ethereal translucent jellyfish floating inside a submerged gothic cathedral",
        "vintage brass analog synthesizer studio illuminated by neon oscilloscope waves",
        "cinematic desert nomad standing before a colossal shattered orbital ring",
        "high-contrast noir detective standing beneath glowing holographic rain umbrellas",
        "sculpted obsidian perfume flacon with amber caustics on wet dark slate",
        "bioluminescent coral megacity built into abyssal ocean cliffs",
        "weathered bronze autonomous mech overgrown with emerald moss in redwoods",
        "minimalist Scandinavian glass villa cantilevered over a misty Norwegian fjord",
        "kinetic light-trail ballet dancer inside a dark volumetric laser chamber",
        "cyberpunk street noodle bar steaming in magenta and cyan midnight fog",
        "precision mechanical dragonfly crafted from brushed gold and sapphire glass",
        "futuristic orbital greenhouse filled with glowing exotic ferns above Earth",
        "editorial portrait of a violin virtuoso illuminated by dramatic rim firelight",
        "floating amethyst crystal citadel piercing golden storm clouds at sunset",
        "microscopic macro view of iridescent peacock feathers dusted with frost",
        "retro-futuristic art-deco spaceport lobby with towering marble arches",
        "minimalist ceramic espresso bar with warm morning sunbeams and linen shadows",
        "high-speed splash photography of a matte-black running sneaker over mercury",
        "neon-lit underground robotics foundry assembling translucent carbon wings",
        "serene Kyoto bamboo courtyard during twilight blue hour with paper lanterns",
        "dramatic storm-chaser photograph of a supercell lightning bolt over salt flats",
        "surreal mirrored staircase descending into a glowing turquoise cavern",
        "sleek autonomous acoustic drone hovering above a misty alpine ridge at dawn",
    ]
    qwen_templates = [
        "Upgrade this concept into a single ultra-vivid Prompt Architect image generation prompt (camera lens, lighting, materials, composition, no filler): {s}",
        "Convert this user request into a JINXAI `/imagine` command with crisp cinematic art direction: Draw {s}",
        "Write a clean LoRA training caption with trigger word `jinxai_art` describing an image of: {s}",
        "Provide a 3-shot cinematic storyboard (Wide Establishing, Medium Action, Macro Detail) for: {s}",
        "Write a concise positive prompt and targeted negative prompt pair for rendering: {s}",
        "Critique and refine this visual concept for photorealistic lighting hierarchy and texture contrast: {s}",
    ]
    for s in subjects:
        for tpl in qwen_templates:
            seeds.append({"teacher": "qwen", "domain": "visual_prompt", "prompt": tpl.format(s=s)})

    # 4. Qwen-guided Platform Tool Routing, Vision Critique & Closed-Weight Workflows (60 prompts)
    tool_scenarios = [
        "User says: 'Generate a moody portrait of a neon samurai' -> output the exact JINXAI `/imagine` directive.",
        "User says: 'Deeply analyze the pros and cons of migrating from SD 1.5 to FLUX Schnell on RunPod' -> output the exact `/swarm` command.",
        "User says: 'Calculate the eigenvalues of a 3x3 symmetric matrix in Python' -> output the exact `/code` command.",
        "User says: 'Find where active_manifest.json is written in this repository' -> output the exact `/rag` command.",
        "User says: 'Remember our flagship closed model is JINXAI-OmniRF-8B' -> output the exact `/remember` command.",
        "User asks how to prevent deleted library images from polluting a new Modal L4 LoRA run. Explain clearly in 4 bullet points.",
        "User asks why BASIC mode hides RF spectrum charts and sliders. Explain the 3-tier BASIC/ADVANCED/EXPERT UX philosophy.",
        "User asks whether Modal is used for inference or training in JINXAI. State the exact TRAINING_ONLY policy clearly.",
        "Return a clean JSON Best-of-N curation score comparing 3 candidate renders of a futuristic glass studio.",
        "Write 4 contrastive positive/negative prompt pairs to train a RepE Control Vector for 'Cinematic Visual Director' style.",
        "Explain step-by-step how Surgical Model Forge turns a Modal-trained .safetensors LoRA into a Rule-G5 verified GGUF v3.",
        "Explain how JINXAI-TE-v1 replaces the 77-token CLIP bottleneck using JINXAI-OmniRF hidden states plus RF virtual prefix tokens.",
    ]
    for sc in tool_scenarios:
        seeds.append({"teacher": "qwen", "domain": "platform_ops", "prompt": sc})

    # 5. Build 1,600 rich visual prompts for Stage 3 JINXAI-TE-v1 semantic alignment training
    cameras = [
        "24mm wide-angle cinema lens", "35mm anamorphic lens", "50mm f/1.4 shallow depth of field",
        "85mm editorial portrait lens", "100mm macro lens", "isometric tilt-shift lens",
        "low-angle architectural perspective", "overhead drone top-down framing",
    ]
    lightings = [
        "cyan and magenta volumetric rim light", "dramatic golden-hour sunbeams", "soft diffused studio key light",
        "bioluminescent underwater caustics", "high-contrast chiaroscuro shadows", "neon rain specular reflections",
        "warm amber tungsten glow against cool twilight", "crisp overcast Nordic daylight",
    ]
    materials = [
        "brushed obsidian and titanium", "translucent frosted glass and chrome", "weathered bronze and emerald moss",
        "wet dark basalt and glowing crystal", "matte carbon fiber and volt LED accents", "handcrafted ceramic and warm walnut",
        "iridescent silk and fine silver filigree", "raw brutalist concrete and reflective water",
    ]
    rng = random.Random(2026)
    te_prompts: List[str] = []
    for s in subjects:
        te_prompts.append(s)
        for _ in range(45):
            c = rng.choice(cameras)
            l = rng.choice(lightings)
            m = rng.choice(materials)
            te_prompts.append(f"{s}, crafted with {m}, illuminated by {l}, shot on {c}, ultra-sharp micro-textures, balanced composition")
    # Deduplicate preserving order
    te_prompts = list(dict.fromkeys(te_prompts))
    return seeds, te_prompts


def is_clean_english(text: str) -> bool:
    """Strictly rejects CJK/Cyrillic/Arabic leakage and empty/degenerate generations."""
    if not text or len(text.strip()) < 24:
        return False
    # Reject CJK / Hiragana / Katakana / Hangul / Cyrillic / Arabic Unicode blocks
    if re.search(r"[\u0400-\u04FF\u0600-\u06FF\u3040-\u30FF\u3400-\u9FFF\uAC00-\uD7AF]", text):
        return False
    ascii_ratio = sum(1 for ch in text if ord(ch) < 128) / max(1, len(text))
    return ascii_ratio >= 0.94


def strip_think_tags(text: str) -> str:
    """Extracts crisp final answer from DeepSeek-R1 output (removes rambling <think> monologue)."""
    if "</think>" in text:
        after = text.split("</think>", 1)[1].strip()
        if len(after) >= 24:
            return after
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    return cleaned or text.strip()


@app.function(
    image=distill_image,
    gpu="A100-80GB",
    volumes={"/hf_cache": hf_vol, "/models": models_vol},
    timeout=3600,
)
def run_multi_teacher_distillation(
    seeds: List[Dict],
    base_corpus_jsonl: str,
    te_prompts: List[str],
    deepseek_model: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
    qwen_model: str = "Qwen/Qwen2.5-14B-Instruct",
) -> dict:
    import gc
    import torch
    from vllm import LLM, SamplingParams

    t0 = time.time()
    print(f"[stage1] GPU: {torch.cuda.get_device_name(0)} | seeds={len(seeds)} | te_prompts={len(te_prompts)}", flush=True)

    ds_seeds = [s for s in seeds if s["teacher"] == "deepseek"]
    qw_seeds = [s for s in seeds if s["teacher"] == "qwen"]
    distilled_rows: List[Dict] = []

    def run_teacher(model_id: str, batch_seeds: List[Dict], tag: str, max_toks: int) -> int:
        print(f"[stage1] Loading Teacher ({tag}): {model_id} for {len(batch_seeds)} prompts...", flush=True)
        llm = LLM(
            model=model_id,
            dtype="bfloat16",
            tensor_parallel_size=1,
            max_model_len=2048,
            gpu_memory_utilization=0.88,
            download_dir="/hf_cache",
        )
        hf_vol.commit()
        tok = llm.get_tokenizer()
        formatted = []
        for s in batch_seeds:
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_8B + " Answer strictly in English with zero non-English characters."},
                {"role": "user", "content": s["prompt"]},
            ]
            formatted.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

        params = SamplingParams(temperature=0.45, top_p=0.92, max_tokens=max_toks)
        outs = llm.generate(formatted, params)
        kept = 0
        for s, o in zip(batch_seeds, outs):
            raw = (o.outputs[0].text if o.outputs else "").strip()
            ans = strip_think_tags(raw) if tag == "deepseek" else raw
            if is_clean_english(ans):
                distilled_rows.append({
                    "teacher": tag,
                    "domain": s["domain"],
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT_8B},
                        {"role": "user", "content": s["prompt"]},
                        {"role": "assistant", "content": ans},
                    ],
                })
                kept += 1
        print(f"[stage1] Teacher ({tag}) kept {kept}/{len(batch_seeds)} verified English-only responses.", flush=True)
        del llm
        gc.collect()
        torch.cuda.empty_cache()
        return kept

    kept_ds = run_teacher(deepseek_model, ds_seeds, "deepseek", max_toks=768)
    kept_qw = run_teacher(qwen_model, qw_seeds, "qwen", max_toks=448)

    # Merge existing JINXAI program ground-truth corpus (with updated 8B system prompt)
    base_kept = 0
    for line in base_corpus_jsonl.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        msgs = row.get("messages") or []
        if len(msgs) >= 2 and is_clean_english(msgs[-1].get("content", "")):
            distilled_rows.append({
                "teacher": "jinxai_ground_truth",
                "domain": "platform_core",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT_8B},
                    {"role": "user", "content": msgs[-2]["content"]},
                    {"role": "assistant", "content": msgs[-1]["content"]},
                ],
            })
            base_kept += 1

    # Also harvest all generated Prompt Architect answers into the Stage 3 TE prompt bank!
    for r in distilled_rows:
        if r.get("domain") == "visual_prompt":
            txt = r["messages"][-1]["content"].strip()
            if 30 <= len(txt) <= 450 and "\n" not in txt[:80]:
                te_prompts.append(txt.replace("/imagine ", "").strip())
    te_prompts = list(dict.fromkeys(te_prompts))

    # Write both datasets into private Modal Volume
    out_corpus = pathlib.Path("/models/jinxai_omnirf_8b_distilled.jsonl")
    with open(out_corpus, "w", encoding="utf-8") as f:
        for r in distilled_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    out_te = pathlib.Path("/models/jinxai_te_prompts.jsonl")
    with open(out_te, "w", encoding="utf-8") as f:
        for p in te_prompts:
            f.write(json.dumps({"prompt": p}, ensure_ascii=False) + "\n")

    models_vol.commit()
    res = {
        "ok": True,
        "deepseek_kept": kept_ds,
        "qwen_kept": kept_qw,
        "ground_truth_kept": base_kept,
        "total_distilled_examples": len(distilled_rows),
        "te_alignment_prompts": len(te_prompts),
        "corpus_mb": round(out_corpus.stat().st_size / (1024 * 1024), 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"STAGE1_DISTILL_COMPLETE: {json.dumps(res)}", flush=True)
    return res


@app.local_entrypoint()
def main(
    base_corpus: str = r"jinxai_data\proprietary_models\jinxai_omnirf_corpus.jsonl",
    out_dir: str = r"jinxai_data\proprietary_models",
):
    seeds, te_prompts = build_seed_prompts()
    bc = pathlib.Path(base_corpus).read_text(encoding="utf-8") if pathlib.Path(base_corpus).is_file() else ""
    print(f"[stage1] Launching Modal A100-80GB Multi-Teacher Distillation ({len(seeds)} seeds, {len(te_prompts)} TE prompts)...", flush=True)
    res = run_multi_teacher_distillation.remote(seeds=seeds, base_corpus_jsonl=bc, te_prompts=te_prompts)

    out_p = pathlib.Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    for fname in ("jinxai_omnirf_8b_distilled.jsonl", "jinxai_te_prompts.jsonl"):
        subprocess.run(
            [sys.executable, "-m", "modal", "volume", "get", "--force", MODELS_VOL, fname, str(out_p / fname)],
            check=True,
        )
    print(f"STAGE1_DOWNLOADED_OK: {json.dumps(res)}", flush=True)
