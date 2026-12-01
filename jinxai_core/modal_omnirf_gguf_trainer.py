"""
modal_omnirf_gguf_trainer.py — Ephemeral Modal NVIDIA L4 (24 GB) Fine-Tuner & GGUF v3 Builder
for JINXAI-OmniRF-2B (Proprietary Closed-Weights Foundation Model).

POLICY: TRAINING ONLY (zero web endpoints, zero inference serving, $0 idle).
Pipeline executed end-to-end inside an ephemeral Modal NVIDIA L4 container:
  1. Loads Apache-2.0 Qwen/Qwen2-VL-2B-Instruct (cached on private Modal Volume).
  2. Freezes the vision encoder (`visual.*`) completely so existing `mmproj-Qwen2-VL-2B-Instruct-Q8_0.gguf`
     remains 100% bit-compatible on Day 1.
  3. Fine-tunes all 7 language transformer projections (q/k/v/o/gate/up/down) with PEFT LoRA (r=16, alpha=32)
     using assistant-only masked cross-entropy loss on the distilled JINXAI program corpus.
  4. Merges LoRA cleanly into full weights (`merge_and_unload()`).
  5. Converts merged weights to GGUF v3 FP16 via official llama.cpp `convert_hf_to_gguf.py` with
     proprietary JINXAI authorship metadata, then quantizes to `Q4_K_M` via `llama-quantize`.
  6. Verifies Rule G5 24-byte GGUF v3 header, commits to private Modal Volume `jinxai-proprietary-models`,
     and downloads the finished proprietary `.gguf` to `jinxai_data/proprietary_models/` locally.

Usage:
  python -m modal run jinxai_core/modal_omnirf_gguf_trainer.py ^
      --corpus-path jinxai_data/proprietary_models/jinxai_omnirf_corpus.jsonl ^
      --output-path jinxai_data/proprietary_models/JINXAI-OmniRF-2B-Q4_K_M.gguf
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import time

import modal

APP_NAME = "jinxai-omnirf-gguf-trainer-only"
CACHE_VOL_NAME = "jinxai-omnirf-hf-cache"
MODELS_VOL_NAME = "jinxai-proprietary-models"

app = modal.App(APP_NAME)
hf_cache_vol = modal.Volume.from_name(CACHE_VOL_NAME, create_if_missing=True)
models_vol = modal.Volume.from_name(MODELS_VOL_NAME, create_if_missing=True)

omnirf_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "cmake", "build-essential", "ninja-build")
    .run_commands(
        "git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /opt/llama.cpp",
        "cmake -S /opt/llama.cpp -B /opt/llama.cpp/build -G Ninja "
        "-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF "
        "-DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF",
        "cmake --build /opt/llama.cpp/build --target llama-quantize -j 4",
    )
    .pip_install(
        "torch==2.5.1",
        "transformers==4.47.1",
        "peft==0.13.2",
        "accelerate==1.1.1",
        "safetensors==0.4.5",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
        "numpy>=1.26.0,<2.0.0",
        "huggingface_hub>=0.26.0",
        "gguf>=0.13.0",
        "pillow>=10.0.0",
    )
    .env({"HF_HOME": "/hf_cache", "PYTHONUNBUFFERED": "1"})
)


@app.function(
    image=omnirf_image,
    gpu="L4",
    volumes={"/hf_cache": hf_cache_vol, "/models": models_vol},
    timeout=2400,
)
def train_and_build_omnirf_gguf(
    corpus_jsonl: str,
    model_name: str = "JINXAI-OmniRF-2B-v1",
    out_filename: str = "JINXAI-OmniRF-2B-Q4_K_M.gguf",
    quant_type: str = "Q4_K_M",
    base_model_id: str = "Qwen/Qwen2-VL-2B-Instruct",
    rank: int = 16,
    alpha: int = 32,
    epochs: int = 5,
    lr: float = 2e-4,
    max_seq_len: int = 768,
) -> dict:
    import math
    import random
    import shutil
    import struct
    import tempfile

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Qwen2VLForConditionalGeneration

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    print(f"[omnirf] GPU: {torch.cuda.get_device_name(0)} | TRAINING ONLY | target={out_filename}", flush=True)

    # 1. Parse training corpus
    examples = [json.loads(line) for line in corpus_jsonl.splitlines() if line.strip()]
    if len(examples) < 5:
        raise RuntimeError(f"Corpus too small ({len(examples)} examples)")
    print(f"[omnirf] Loaded {len(examples)} SFT examples for {model_name}", flush=True)

    # 2. Load base Apache-2.0 Qwen2-VL-2B-Instruct (cached on Modal Volume)
    print(f"[omnirf] Loading {base_model_id} (bf16)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = Qwen2VLForConditionalGeneration.from_pretrained(
        base_model_id,
        torch_dtype=torch.bfloat16,
        device_map=None,
    ).to(device)
    hf_cache_vol.commit()

    # Strictly freeze vision encoder so existing mmproj-Qwen2-VL-2B-Instruct-Q8_0.gguf stays 100% compatible!
    for n, p in model.named_parameters():
        p.requires_grad = False

    # 3. Tokenize ChatML samples with assistant-only loss masking
    encoded_samples = []
    for ex in examples:
        msgs = ex.get("messages") or []
        if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
            continue
        prompt_msgs = msgs[:-1]
        answer_text = str(msgs[-1]["content"]).strip()

        prompt_str = ""
        for m in prompt_msgs:
            prompt_str += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
        prompt_str += "<|im_start|>assistant\n"
        completion_str = f"{answer_text}<|im_end|>\n"

        p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        c_ids = tokenizer.encode(completion_str, add_special_tokens=False)
        input_ids = (p_ids + c_ids)[:max_seq_len]
        labels = ([-100] * len(p_ids) + c_ids)[:max_seq_len]
        if any(x != -100 for x in labels):
            encoded_samples.append((input_ids, labels))

    print(f"[omnirf] Tokenized {len(encoded_samples)} valid assistant-masked sequences", flush=True)

    # 4. Attach PEFT LoRA strictly to language projections
    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.train()

    # Double-check zero trainable params inside `visual` tower
    trainable_params = []
    for n, p in model.named_parameters():
        if p.requires_grad:
            if ".visual." in n or n.startswith("visual."):
                p.requires_grad = False
            else:
                trainable_params.append(p)
    trainable_n = sum(p.numel() for p in trainable_params)
    print(f"[omnirf] Trainable language LoRA params: {trainable_n:,} (vision tower frozen 100%)", flush=True)

    # 5. Train with AdamW + cosine decay + grad accumulation
    grad_accum = 4
    total_micro = len(encoded_samples) * epochs
    total_opt_steps = max(1, math.ceil(total_micro / grad_accum))
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    def lr_lambda(step_idx: int) -> float:
        warmup = max(2, int(total_opt_steps * 0.08))
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = (step_idx - warmup) / float(max(1, total_opt_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    t_train = time.time()
    opt.zero_grad(set_to_none=True)
    micro_idx = 0
    opt_step = 0
    ema_loss = None

    for ep in range(1, epochs + 1):
        random.Random(42 + ep).shuffle(encoded_samples)
        for input_ids, labels in encoded_samples:
            micro_idx += 1
            inp_t = torch.tensor([input_ids], dtype=torch.long, device=device)
            lbl_t = torch.tensor([labels], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=inp_t, labels=lbl_t)
                loss = out.loss / grad_accum
            loss.backward()
            raw_l = float(out.loss.item())
            ema_loss = raw_l if ema_loss is None else (0.9 * ema_loss + 0.1 * raw_l)

            if micro_idx % grad_accum == 0 or micro_idx == total_micro:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step == 1 or opt_step % 10 == 0 or opt_step == total_opt_steps:
                    print(
                        f"[omnirf] epoch {ep}/{epochs} | opt_step {opt_step}/{total_opt_steps} | "
                        f"loss={raw_l:.4f} (ema={ema_loss:.4f}) | lr={sched.get_last_lr()[0]:.6f}",
                        flush=True,
                    )

    print(f"[omnirf] Fine-tuning complete in {time.time() - t_train:.1f}s (final ema_loss={ema_loss:.4f}). Merging LoRA...", flush=True)

    # 6. Merge LoRA cleanly into full FP16 weights
    work_dir = pathlib.Path(tempfile.mkdtemp(prefix="jinxai_omnirf_build_"))
    merged_dir = work_dir / "merged_hf"
    merged_model = model.merge_and_unload()
    merged_model = merged_model.to(dtype=torch.float16, device="cpu")
    torch.cuda.empty_cache()

    merged_model.save_pretrained(str(merged_dir), safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(str(merged_dir))
    del merged_model, model

    # Write proprietary JINXAI GGUF metadata override JSON
    meta_path = work_dir / "jinxai_metadata.json"
    meta_path.write_text(
        json.dumps(
            {
                "name": model_name,
                "organization": "JINXAI",
                "description": (
                    "JINXAI-OmniRF-2B proprietary closed-weight multimodal foundation model "
                    "for JINXAI RF-AI Compute System, Prompt Architect, LoRA Studio, and multi-agent orchestration."
                ),
                "license": "proprietary",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 7. Convert merged HF model -> GGUF v3 FP16 -> Quantize to Q4_K_M
    f16_gguf = work_dir / f"{model_name}-f16.gguf"
    final_gguf = pathlib.Path("/models") / out_filename

    print("[omnirf] Converting merged weights to GGUF v3 (FP16) with JINXAI metadata...", flush=True)
    subprocess.run(
        [
            sys.executable,
            "/opt/llama.cpp/convert_hf_to_gguf.py",
            str(merged_dir),
            "--outfile", str(f16_gguf),
            "--outtype", "f16",
            "--model-name", model_name,
            "--metadata", str(meta_path),
        ],
        check=True,
    )

    quant_bin = "/opt/llama.cpp/build/bin/llama-quantize"
    if not os.path.isfile(quant_bin):
        quant_bin = "/opt/llama.cpp/build/llama-quantize"

    print(f"[omnirf] Quantizing GGUF v3 -> {quant_type} ({final_gguf})...", flush=True)
    subprocess.run([quant_bin, str(f16_gguf), str(final_gguf), quant_type], check=True)

    # 8. Rule G5 24-byte GGUF v3 integrity check
    size_bytes = final_gguf.stat().st_size
    with open(final_gguf, "rb") as f:
        hdr = f.read(24)
    magic, version, tensor_count, kv_count = struct.unpack("<IIQQ", hdr)
    g5_ok = (magic == 0x46554747) and (version in (2, 3)) and (0 < tensor_count < 1_000_000)
    if not g5_ok:
        raise RuntimeError(f"Rule G5 check FAILED: magic={hex(magic)} ver={version} tensors={tensor_count}")

    models_vol.commit()
    shutil.rmtree(work_dir, ignore_errors=True)

    res = {
        "ok": True,
        "model_name": model_name,
        "volume": MODELS_VOL_NAME,
        "remote_filename": out_filename,
        "quant_type": quant_type,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
        "gguf_version": int(version),
        "tensor_count": int(tensor_count),
        "kv_count": int(kv_count),
        "g5_valid": True,
        "final_ema_loss": round(float(ema_loss or 0.0), 4),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[omnirf] COMPLETE: {json.dumps(res)}", flush=True)
    return res


@app.local_entrypoint()
def main(
    corpus_path: str = r"jinxai_data\proprietary_models\jinxai_omnirf_corpus.jsonl",
    output_path: str = r"jinxai_data\proprietary_models\JINXAI-OmniRF-2B-Q4_K_M.gguf",
    model_name: str = "JINXAI-OmniRF-2B-v1",
    quant_type: str = "Q4_K_M",
    epochs: int = 5,
    rank: int = 16,
    lr: float = 2e-4,
):
    cp = pathlib.Path(corpus_path)
    if not cp.is_file():
        raise FileNotFoundError(f"Corpus not found: {cp}")
    corpus_txt = cp.read_text(encoding="utf-8")
    out_p = pathlib.Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    remote_name = out_p.name

    print(f"[omnirf] Launching Modal L4 GGUF Forge (TRAINING ONLY) for {model_name} ({quant_type})...", flush=True)
    res = train_and_build_omnirf_gguf.remote(
        corpus_jsonl=corpus_txt,
        model_name=model_name,
        out_filename=remote_name,
        quant_type=quant_type,
        rank=rank,
        alpha=rank * 2,
        epochs=epochs,
        lr=lr,
    )
    print(f"[omnirf] Remote GGUF verified (Rule G5=PASS, {res['size_mb']} MB, {res['tensor_count']} tensors). Downloading from private Modal Volume...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "modal", "volume", "get", "--force", MODELS_VOL_NAME, remote_name, str(out_p)],
        check=True,
    )
    print(f"OMNIRF_GGUF_READY: {out_p} ({out_p.stat().st_size / 1024 / 1024:.2f} MB) | loss={res['final_ema_loss']} | G5=PASS", flush=True)
