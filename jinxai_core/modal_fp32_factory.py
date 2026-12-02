"""
modal_fp32_factory.py — Modal A100-80GB Pure FP32 GGUF Factory (4 GB VRAM Fit)
==============================================================================
POLICY: STRICTLY TRAINING_ONLY ($0 idle).
Exact 4 GB VRAM math for unquantized IEEE-754 FP32 (4 bytes/param):
  - 3.5B FP32 = 14.0 GB (exceeds 4 GB VRAM + available RAM -> OOM)
  - 1.0B FP32 =  4.0 GB (leaves 0 MB for KV cache & display -> OOM)
  - 0.5B FP32 = ~1.93 GB (fits 100% inside 4 GB VRAM with >2 GB headroom for 4K KV!)

Trains Qwen/Qwen2.5-0.5B-Instruct (LoRA r=32, 3 epochs) on ALL 707 combined
JINXAI RF-AI COMPUTE SYSTEM v2 examples (Chat + 12D Awareness + [1] Citations +
---/--- EOM + Coder + Router), merges into pure torch.float32, exports via
`convert_hf_to_gguf.py --outtype f32` (ZERO quantization), verifies Rule G5,
and downloads to E:\\PROJECTS\\jinxai-rf-compute\\jinxai_data\\proprietary_models\\.
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import time
from pathlib import Path
from typing import Dict

import modal

APP_NAME = "jinxai-fp32-factory"
app = modal.App(APP_NAME)
vol_models = modal.Volume.from_name("jinxai-proprietary-models", create_if_missing=True)
vol_hf = modal.Volume.from_name("jinxai-hf-cache", create_if_missing=True)

LOCAL_PROP_DIR = Path(r"E:\PROJECTS\jinxai-rf-compute\jinxai_data\proprietary_models")
OUT_FILENAME = "JINXAI-RF-AI-Compute-System-OmniRF-0.5B-FP32.gguf"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch==2.5.1",
        "transformers>=4.51.3,<4.55.0",
        "peft>=0.14.0",
        "accelerate>=1.0.0",
        "safetensors>=0.4.5",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
        "gguf>=0.16.0",
        "numpy>=1.26.0,<2.0.0",
    )
    .env({"HF_HOME": "/hf_cache", "PYTHONUNBUFFERED": "1"})
    .add_local_file(str(LOCAL_PROP_DIR / "jinxai_v2_omnirf_chat.jsonl"), "/corpora/chat.jsonl")
    .add_local_file(str(LOCAL_PROP_DIR / "jinxai_v2_coder_suite.jsonl"), "/corpora/coder.jsonl")
    .add_local_file(str(LOCAL_PROP_DIR / "jinxai_v2_micro_cortex.jsonl"), "/corpora/micro.jsonl")
)


def _verify_g5(path: str) -> Dict:
    with open(path, "rb") as f:
        hdr = f.read(24)
    magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", hdr)
    return {
        "g5_valid": magic == b"GGUF" and ver == 3 and n_tensors > 0,
        "version": ver,
        "tensor_count": n_tensors,
        "kv_count": n_kv,
        "size_mb": round(os.path.getsize(path) / (1024 * 1024), 2),
    }


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=2400,
    volumes={"/models": vol_models, "/hf_cache": vol_hf},
)
def manufacture_fp32_model() -> Dict:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    base = "Qwen/Qwen2.5-0.5B-Instruct"
    print(f"[fp32] GPU: {torch.cuda.get_device_name(0)} | Pure FP32 GGUF Build | Base={base}")

    rows = []
    for cp in ("/corpora/chat.jsonl", "/corpora/coder.jsonl", "/corpora/micro.jsonl"):
        with open(cp, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
    print(f"[fp32] Loaded {len(rows)} combined JINXAI v2 examples")

    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float32, trust_remote_code=True).cuda()
    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=0.01)

    encoded = []
    for r in rows:
        txt = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
        ids = tok(txt, truncation=True, max_length=512, return_tensors="pt")["input_ids"]
        if ids.shape[1] >= 12:
            encoded.append(ids)

    model.train()
    ema_loss = 0.0
    steps = 0
    epochs = 3
    for ep in range(epochs):
        for ids in encoded:
            ids = ids.cuda()
            loss = model(input_ids=ids, labels=ids).loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            lv = float(loss.item())
            ema_loss = lv if steps == 0 else (0.9 * ema_loss + 0.1 * lv)
            steps += 1
        print(f"[fp32] ep {ep+1}/{epochs} | steps={steps} | ema_loss={ema_loss:.4f}")

    # Merge into pure IEEE-754 float32
    merged_dir = "/tmp/jinxai_omnirf_0_5b_fp32_hf"
    merged = model.merge_and_unload().to(dtype=torch.float32)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tok.save_pretrained(merged_dir)
    del model, merged
    torch.cuda.empty_cache()

    # Convert directly to PURE FP32 GGUF v3 (--outtype f32, ZERO quantization!)
    llama_dir = "/tmp/llama.cpp"
    if not os.path.exists(llama_dir):
        subprocess.run(["git", "clone", "--depth=1", "https://github.com/ggml-org/llama.cpp.git", llama_dir], check=True)
    out_gguf = f"/models/{OUT_FILENAME}"
    subprocess.run(
        ["python", f"{llama_dir}/convert_hf_to_gguf.py", merged_dir, "--outfile", out_gguf, "--outtype", "f32"],
        check=True,
    )

    g5 = _verify_g5(out_gguf)
    report = {
        "ok": True,
        "filename": OUT_FILENAME,
        "precision": "FP32 (unquantized IEEE-754)",
        "base": base,
        "examples": len(encoded),
        "steps": steps,
        "ema_loss": round(ema_loss, 4),
        "elapsed_s": round(time.time() - t0, 1),
        **g5,
    }
    with open("/models/jinxai_fp32_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    vol_models.commit()
    print("FP32_FACTORY_COMPLETE:", json.dumps(report))
    return report


@app.local_entrypoint()
def main():
    rep = manufacture_fp32_model.remote()
    LOCAL_PROP_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["modal", "volume", "get", "--force", "jinxai-proprietary-models", OUT_FILENAME, str(LOCAL_PROP_DIR / OUT_FILENAME)],
        check=True,
    )
    subprocess.run(
        ["modal", "volume", "get", "--force", "jinxai-proprietary-models", "jinxai_fp32_report.json", str(LOCAL_PROP_DIR / "jinxai_fp32_report.json")],
        check=True,
    )
    print("FP32_DOWNLOADED_OK:", json.dumps(rep))
