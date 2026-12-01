"""
forge_jinxai_art_gguf.py — Forges JINXAI's Proprietary Paired Visual Model (`JINXAI-Art-v1-Q8_0.gguf`).

End-to-end pipeline:
  1. Collects ONLY active (non-quarantined) captioned images from the JINXAI LoRA library (`xeno_rf_style`).
  2. Trains a proprietary rank-16 JINXAI signature LoRA on ephemeral Modal NVIDIA L4 (TRAINING ONLY, $0 idle).
  3. Surgically bakes the proprietary LoRA into the Turbo 1-step FP16 base via JS-GGUF `gguf-sd-lora-baker.js`
     (with `--check` coverage gate), producing a trainable closed-weight FP16 master.
  4. Converts the FP16 master into a Rule-G5 verified quantized GGUF v3 (`Q8_0`) via `sd-cli.exe -M convert`,
     directly playable on Vulkan0 `sd-server.exe` with runtime `.safetensors` LoRA stacking!
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from jinxai_core.lora_studio import MODAL_WORKER_SCRIPT, discover_modal_python, lora_studio
from jinxai_core.runtime_paths import data_dir, resolve_model_path
from jinxai_core.surgical_forge import LORA_BAKER_JS, SD_CLI_EXE, inspect_model_header


def forge_jinxai_art(
    library_id: str = "xeno_rf_style",
    trigger_word: str = "jinxai_art",
    rank: int = 16,
    steps: int = 150,
    bake_strength: float = 0.85,
    quant_type: str = "q8_0",
) -> dict:
    t0 = time.time()
    prop_dir = Path(data_dir()) / "proprietary_models"
    prop_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sync active library images (strictly excluding quarantined/removed images!)
    _manifest_path, items = lora_studio._sync_library_active_files(library_id)
    if not items:
        raise RuntimeError(f"Library '{library_id}' has no active images to train JINXAI-Art.")
    ds_zip = prop_dir / "_jinxai_art_active_ds.zip"
    with zipfile.ZipFile(ds_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for it in items:
            p = it["path"]
            bn = os.path.basename(p)
            zf.write(p, bn)
            cap = (it.get("caption") or trigger_word).strip()
            zf.writestr(os.path.splitext(bn)[0] + ".txt", cap)
    print(f"[jinxai-art 1/4] Staged {len(items)} active images into {ds_zip.name}", flush=True)

    # 2. Train proprietary signature LoRA on Modal NVIDIA L4 (TRAINING ONLY)
    modal_py, modal_auth = discover_modal_python()
    if not modal_py or not modal_auth:
        raise RuntimeError("Modal SDK + ~/.modal.toml required for JINXAI-Art L4 training.")
    lora_out = prop_dir / "JINXAI-Art-v1-lora.safetensors"
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    print(f"[jinxai-art 2/4] Training proprietary rank-{rank} LoRA on Modal L4 ({steps} steps, 512px)...", flush=True)
    subprocess.run(
        [
            modal_py, "-m", "modal", "run", MODAL_WORKER_SCRIPT,
            "--dataset-zip", str(ds_zip),
            "--output-path", str(lora_out),
            "--trigger-word", trigger_word,
            "--rank", str(rank),
            "--alpha", str(rank),
            "--steps", str(steps),
            "--lr", "0.0001",
            "--resolution", "512",
        ],
        env=env,
        check=True,
    )
    if not lora_out.is_file():
        raise RuntimeError(f"Modal L4 LoRA output missing: {lora_out}")

    # 3. Surgical LoRA Bake into Turbo 1-step FP16 base via JS-GGUF gguf-sd-lora-baker.js
    base_ckpt = resolve_model_path(
        "JINXAI_SD_MODEL_TURBO",
        [os.path.join("models", "checkpoints", "sd15-fp16-turbosd-1step_baked.safetensors")],
        r"F:\COMFYUI\models\checkpoints\sd15-fp16-turbosd-1step_baked.safetensors",
    )
    if not os.path.isfile(base_ckpt):
        raise FileNotFoundError(f"Base Turbo FP16 checkpoint not found: {base_ckpt}")
    if not os.path.isfile(LORA_BAKER_JS):
        raise FileNotFoundError(f"JS-GGUF LoRA baker not found: {LORA_BAKER_JS}")

    fp16_master = prop_dir / "JINXAI-Art-v1-fp16.safetensors"
    print(f"[jinxai-art 3/4] Running JS-GGUF Surgical LoRA Bake (strength={bake_strength})...", flush=True)
    chk = subprocess.run(
        ["node", LORA_BAKER_JS, base_ckpt, str(lora_out), "-s", str(bake_strength), "--check"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    print(chk.stdout.strip(), flush=True)
    if chk.returncode != 0:
        raise RuntimeError(f"JS-GGUF coverage gate failed: {chk.stderr or chk.stdout}")

    subprocess.run(
        ["node", LORA_BAKER_JS, base_ckpt, str(lora_out), "--out", str(fp16_master), "-s", str(bake_strength)],
        check=True,
    )

    # 4. Quantize FP16 master -> Rule-G5 verified GGUF v3 via sd-cli.exe -M convert
    if not os.path.isfile(SD_CLI_EXE):
        raise FileNotFoundError(f"sd-cli.exe not found: {SD_CLI_EXE}")
    gguf_out = prop_dir / f"JINXAI-Art-v1-{quant_type.upper()}.gguf"
    print(f"[jinxai-art 4/4] Converting to quantized GGUF v3 ({quant_type}) via sd-cli.exe...", flush=True)
    subprocess.run(
        [SD_CLI_EXE, "-M", "convert", "-m", str(fp16_master), "--type", quant_type, "-o", str(gguf_out)],
        check=True,
    )
    info = inspect_model_header(str(gguf_out))
    if not info.get("g5_valid"):
        raise RuntimeError(f"Rule G5 failed on {gguf_out}: {info}")

    res = {
        "ok": True,
        "lora_path": str(lora_out),
        "fp16_master_path": str(fp16_master),
        "gguf_path": str(gguf_out),
        "size_mb": info["size_mb"],
        "tensor_count": info["tensor_count"],
        "gguf_version": info["version"],
        "g5_valid": True,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"JINXAI_ART_GGUF_READY: {json.dumps(res)}", flush=True)
    return res


if __name__ == "__main__":
    forge_jinxai_art()
