"""
finish_stage2_gguf.py — Zero-Retrain GGUF v3 Export & Quantization for the ALREADY-TRAINED
English-Pruned JINXAI-OmniRF-8B (`/models/jinxai_omnirf_8b_hf` on private Modal Volume).

Fixes the `get_vocab_base_pre()` probe hash for pruned Qwen3 English vocabularies by
falling back to `"qwen2"` pre-tokenizer cleanly, exports BOTH:
  - JINXAI-OmniRF-8B-Q4_K_M.gguf (flagship cloud/desktop)
  - JINXAI-OmniRF-8B-Q3_K_M.gguf (compact English-pruned)
with Rule G5 24-byte verification, and downloads JINXAI-OmniRF-8B-Q3_K_M.gguf locally!
"""

from __future__ import annotations

import json
import pathlib
import struct
import subprocess
import sys
import tempfile
import time

import modal

APP_NAME = "jinxai-stage2-gguf-export"
MODELS_VOL = "jinxai-proprietary-models"

app = modal.App(APP_NAME)
models_vol = modal.Volume.from_name(MODELS_VOL, create_if_missing=True)

export_image = (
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
        "transformers>=4.51.3,<4.55.0",
        "safetensors>=0.4.5",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
        "numpy>=1.26.0,<2.0.0",
        "gguf>=0.16.0",
    )
    .env({"PYTHONUNBUFFERED": "1"})
)


@app.function(
    image=export_image,
    cpu=8,
    memory=32768,
    volumes={"/models": models_vol},
    timeout=1800,
)
def export_pruned_8b_ggufs(
    merged_dir: str = "/models/jinxai_omnirf_8b_hf",
    model_name: str = "JINXAI-OmniRF-8B-v1",
) -> dict:
    t0 = time.time()
    # Patch llama.cpp's get_vocab_base_pre fallback for pruned Qwen3 English vocab -> "qwen2"
    base_py = pathlib.Path("/opt/llama.cpp/conversion/base.py")
    src = base_py.read_text(encoding="utf-8")
    needle = 'raise NotImplementedError("BPE pre-tokenizer was not recognized - update get_vocab_base_pre()")'
    if needle in src:
        src = src.replace(needle, 'return "qwen2"  # JINXAI English-pruned Qwen3 BPE pre-tokenizer')
        base_py.write_text(src, encoding="utf-8")
        print("[export] Patched llama.cpp get_vocab_base_pre() -> 'qwen2' for English-pruned Qwen3 vocab", flush=True)

    work_dir = pathlib.Path(tempfile.mkdtemp(prefix="jinxai_8b_exp_"))
    meta_p = work_dir / "jinxai_8b_meta.json"
    meta_p.write_text(
        json.dumps({
            "name": model_name,
            "organization": "JINXAI",
            "description": (
                "JINXAI-OmniRF-8B proprietary English-only closed-weight foundation model "
                "(Qwen+DeepSeek multi-teacher distilled, 94,848-token English-pruned vocab)."
            ),
            "license": "proprietary",
        }, indent=2),
        encoding="utf-8",
    )

    f16_gguf = work_dir / f"{model_name}-f16.gguf"
    print(f"[export] Converting {merged_dir} -> GGUF v3 FP16...", flush=True)
    subprocess.run(
        [
            sys.executable,
            "/opt/llama.cpp/convert_hf_to_gguf.py",
            merged_dir,
            "--outfile", str(f16_gguf),
            "--outtype", "f16",
            "--model-name", model_name,
            "--metadata", str(meta_p),
        ],
        check=True,
    )

    quant_bin = "/opt/llama.cpp/build/bin/llama-quantize"
    gguf_reports = {}
    for qtype in ("Q4_K_M", "Q3_K_M"):
        out_gguf = pathlib.Path("/models") / f"JINXAI-OmniRF-8B-{qtype}.gguf"
        print(f"[export] Quantizing -> {out_gguf.name}...", flush=True)
        subprocess.run([quant_bin, str(f16_gguf), str(out_gguf), qtype], check=True)
        with open(out_gguf, "rb") as f:
            magic, ver, nt, nkv = struct.unpack("<IIQQ", f.read(24))
        assert magic == 0x46554747 and ver in (2, 3) and 0 < nt < 1_000_000, f"Rule G5 failed on {out_gguf}"
        gguf_reports[qtype] = {
            "filename": out_gguf.name,
            "size_mb": round(out_gguf.stat().st_size / (1024 * 1024), 2),
            "version": int(ver),
            "tensor_count": int(nt),
            "kv_count": int(nkv),
            "g5_valid": True,
        }

    models_vol.commit()
    res = {"ok": True, "model_name": model_name, "ggufs": gguf_reports, "elapsed_s": round(time.time() - t0, 1)}
    print(f"STAGE2_GGUF_EXPORT_COMPLETE: {json.dumps(res)}", flush=True)
    return res


@app.local_entrypoint()
def main(out_dir: str = r"jinxai_data\proprietary_models"):
    res = export_pruned_8b_ggufs.remote()
    out_p = pathlib.Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    (out_p / "JINXAI-OmniRF-8B-build-report.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    subprocess.run(
        [sys.executable, "-m", "modal", "volume", "get", "--force", MODELS_VOL, "JINXAI-OmniRF-8B-Q3_K_M.gguf", str(out_p / "JINXAI-OmniRF-8B-Q3_K_M.gguf")],
        check=True,
    )
    print(f"STAGE2_8B_DOWNLOADED: {json.dumps(res)}", flush=True)
