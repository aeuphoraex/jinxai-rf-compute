"""
modal_gguf_suite_factory.py — Modal A100-80GB GGUF v3 Q4_K_M Suite Factory
===========================================================================
POLICY: STRICTLY TRAINING_ONLY ($0 idle).
Manufactures 3 proprietary LoRA-merged GGUF v3 Q4_K_M models in one A100 run:
  1. JINXAI-RF-AI-Compute-System-Router-0.5B-Q4_K_M.gguf    (L0 Micro-Cortex)
  2. JINXAI-RF-AI-Compute-System-Coder-1.5B-Q4_K_M.gguf     (AST Coder + G3 + Diff)
  3. JINXAI-RF-AI-Compute-System-OmniRF-1.5B-v2-Q4_K_M.gguf (12D Aware + Citations + EOM)
Verifies Rule G5 (24-byte GGUF v3 header + tensor count) on every output and
downloads all 3 GGUFs into E:\\PROJECTS\\jinxai-rf-compute\\jinxai_data\\proprietary_models\\.
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import time
from pathlib import Path
from typing import Dict, List

import modal

APP_NAME = "jinxai-gguf-suite-factory"
app = modal.App(APP_NAME)
vol_models = modal.Volume.from_name("jinxai-proprietary-models", create_if_missing=True)
vol_hf = modal.Volume.from_name("jinxai-hf-cache", create_if_missing=True)

LOCAL_PROP_DIR = Path(r"E:\PROJECTS\jinxai-rf-compute\jinxai_data\proprietary_models")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "cmake", "build-essential", "ninja-build")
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
    .add_local_file(str(LOCAL_PROP_DIR / "jinxai_v2_micro_cortex.jsonl"), "/corpora/micro.jsonl")
    .add_local_file(str(LOCAL_PROP_DIR / "jinxai_v2_coder_suite.jsonl"), "/corpora/coder.jsonl")
    .add_local_file(str(LOCAL_PROP_DIR / "jinxai_v2_omnirf_chat.jsonl"), "/corpora/chat.jsonl")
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
    timeout=3600,
    volumes={"/models": vol_models, "/hf_cache": vol_hf},
)
def manufacture_gguf_suite() -> Dict:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_all = time.time()
    print("[factory] GPU:", torch.cuda.get_device_name(0), "| TRAINING ONLY")

    # Build llama-quantize once
    llama_dir = "/tmp/llama.cpp"
    if not os.path.exists(llama_dir):
        subprocess.run(["git", "clone", "--depth=1", "https://github.com/ggml-org/llama.cpp.git", llama_dir], check=True)
    subprocess.run(
        ["cmake", "-B", f"{llama_dir}/build", "-S", llama_dir, "-G", "Ninja", "-DLLAMA_CURL=OFF", "-DBUILD_SHARED_LIBS=OFF"],
        check=True,
    )
    subprocess.run(["cmake", "--build", f"{llama_dir}/build", "--target", "llama-quantize", "-j8"], check=True)
    quant_bin = f"{llama_dir}/build/bin/llama-quantize"
    conv_py = f"{llama_dir}/convert_hf_to_gguf.py"

    specs = [
        {
            "id": "router-0.5b",
            "base": "Qwen/Qwen2.5-0.5B-Instruct",
            "corpus": "/corpora/micro.jsonl",
            "out_gguf": "JINXAI-RF-AI-Compute-System-Router-0.5B-Q4_K_M.gguf",
            "epochs": 2,
            "lr": 3e-4,
            "rank": 16,
        },
        {
            "id": "coder-1.5b",
            "base": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
            "corpus": "/corpora/coder.jsonl",
            "out_gguf": "JINXAI-RF-AI-Compute-System-Coder-1.5B-Q4_K_M.gguf",
            "epochs": 2,
            "lr": 2.5e-4,
            "rank": 16,
        },
        {
            "id": "omnirf-1.5b-v2",
            "base": "Qwen/Qwen2.5-1.5B-Instruct",
            "corpus": "/corpora/chat.jsonl",
            "out_gguf": "JINXAI-RF-AI-Compute-System-OmniRF-1.5B-v2-Q4_K_M.gguf",
            "epochs": 2,
            "lr": 2.5e-4,
            "rank": 16,
        },
    ]

    results: List[Dict] = []
    for sp in specs:
        t0 = time.time()
        print(f"\n[factory] === Manufacturing {sp['out_gguf']} from {sp['base']} ===")
        rows = [json.loads(line) for line in open(sp["corpus"], encoding="utf-8") if line.strip()]
        tok = AutoTokenizer.from_pretrained(sp["base"], trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(sp["base"], torch_dtype=torch.bfloat16, trust_remote_code=True).cuda()
        lora_cfg = LoraConfig(
            r=sp["rank"],
            lora_alpha=sp["rank"] * 2,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=sp["lr"], weight_decay=0.01)

        # Tokenize corpus
        encoded = []
        for r in rows:
            txt = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
            ids = tok(txt, truncation=True, max_length=512, return_tensors="pt")["input_ids"]
            if ids.shape[1] >= 12:
                encoded.append(ids)

        model.train()
        ema_loss = 0.0
        steps = 0
        for ep in range(sp["epochs"]):
            for ids in encoded:
                ids = ids.cuda()
                out = model(input_ids=ids, labels=ids)
                loss = out.loss
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                lv = float(loss.item())
                ema_loss = lv if steps == 0 else (0.9 * ema_loss + 0.1 * lv)
                steps += 1
            print(f"[factory] {sp['id']} ep {ep+1}/{sp['epochs']} | steps={steps} | ema_loss={ema_loss:.4f}")

        # Merge & save HF
        merged_dir = f"/tmp/merged_{sp['id']}"
        merged = model.merge_and_unload()
        merged.save_pretrained(merged_dir, safe_serialization=True)
        tok.save_pretrained(merged_dir)
        del model, merged
        torch.cuda.empty_cache()

        # Convert HF -> FP16 GGUF -> Q4_K_M GGUF
        f16_path = f"/tmp/{sp['id']}_f16.gguf"
        q4_path = f"/models/{sp['out_gguf']}"
        subprocess.run(["python", conv_py, merged_dir, "--outfile", f16_path, "--outtype", "f16"], check=True)
        subprocess.run([quant_bin, f16_path, q4_path, "Q4_K_M"], check=True)
        os.remove(f16_path)

        g5 = _verify_g5(q4_path)
        rec = {
            "id": sp["id"],
            "filename": sp["out_gguf"],
            "base": sp["base"],
            "examples": len(encoded),
            "steps": steps,
            "ema_loss": round(ema_loss, 4),
            "elapsed_s": round(time.time() - t0, 1),
            **g5,
        }
        print("[factory] DONE:", json.dumps(rec))
        results.append(rec)
        vol_models.commit()

    report = {"ok": True, "models": results, "total_elapsed_s": round(time.time() - t_all, 1)}
    with open("/models/jinxai_gguf_suite_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    vol_models.commit()
    print("GGUF_SUITE_FACTORY_COMPLETE:", json.dumps(report))
    return report


@app.local_entrypoint()
def main():
    rep = manufacture_gguf_suite.remote()
    LOCAL_PROP_DIR.mkdir(parents=True, exist_ok=True)
    for m in rep.get("models", []):
        fn = m["filename"]
        dst = LOCAL_PROP_DIR / fn
        subprocess.run(["modal", "volume", "get", "--force", "jinxai-proprietary-models", fn, str(dst)], check=True)
    subprocess.run(
        ["modal", "volume", "get", "--force", "jinxai-proprietary-models", "jinxai_gguf_suite_report.json", str(LOCAL_PROP_DIR / "jinxai_gguf_suite_report.json")],
        check=True,
    )
    print("GGUF_SUITE_DOWNLOADED_OK:", json.dumps(rep))
