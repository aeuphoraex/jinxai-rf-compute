"""
build_release.py — Reproducible PyInstaller EXE + Full Source Code Distribution Builder
for JINXAI RF-AI COMPUTE SYSTEM v2.3.2 (Windows x64).

Produces under E:\\RELEASES\\jinxai-rf-compute\\ (or --out-dir):
  1. JINXAI-RF-AI-Compute-System-v2.3.2-win64/
       exe/       -> JINXAI-RF-Compute.exe + _internal/ (Python 3.11 + all runtime deps)
                     + bin/ (12 native Vulkan+RF C++ EXEs/DLLs)
                     + vendor/js-gguf/ (gguf-sd-lora-baker.js + gguf-core.js)
                     + static/ + jinxai_core/train_sd15_lora_worker.py
                     + LAUNCH_JINXAI_RF_COMPUTE.bat + models/README.txt
       source/    -> Clean full source code tree (Python, C++ ggml-rf & patches, WebUI, docs, packaging)
       DISTRIBUTION_README.md
       SHA256SUMS.txt
  2. JINXAI-RF-AI-Compute-System-v2.3.2-win64-full-dist.zip  (Source + PyInstalled EXE + all deps packed)
  3. JINXAI-RF-AI-Compute-System-v2.3.2-source-only.zip      (Clean source archive)
  4. SHA256SUMS.txt
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

VERSION = "2.4.0"
REPO_ROOT = Path(__file__).resolve().parent.parent
SPEC_PATH = REPO_ROOT / "packaging" / "jinxai_rf_compute.spec"

LLAMA_BIN_DIR = Path(os.environ.get("JINXAI_LLAMA_BIN_DIR", r"D:\llama.cpp\build-rf-vk-ninja\bin"))
SD_BIN_DIR = Path(os.environ.get("JINXAI_SD_BIN_DIR", r"D:\llama.cpp\stable-diffusion.cpp\build-vk-ninja\bin"))
JS_GGUF_DIR = Path(os.environ.get("JINXAI_JS_GGUF_SURGERY_DIR", r"D:\JS-GGUF\GGUF-SURGERY"))

LLAMA_REQUIRED_FILES = [
    "llama-rf-pipeline.exe",
    "llama-cvector-generator.exe",
    "ggml-rf.dll",
    "ggml-vulkan.dll",
    "ggml-cpu.dll",
    "ggml-base.dll",
    "ggml.dll",
    "llama.dll",
    "llama-common.dll",
    "mtmd.dll",
]
SD_REQUIRED_FILES = [
    "sd-server.exe",
    "sd-cli.exe",
]
JS_GGUF_FILES = [
    "gguf-sd-lora-baker.js",
    "gguf-core.js",
]

SOURCE_SKIP_DIRS = {
    ".git",
    "__pycache__",
    "jinxai_data",
    "_stitch_import",
    "build",
    "dist",
    "dist_release",
    ".venv",
    "venv",
}
SOURCE_SKIP_EXTS = {".pyc", ".pyo", ".log"}
SOURCE_SKIP_FILES = {"test_sd_out.png", "test_sd_fast.png"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_pyinstaller(work_dir: Path, dist_dir: Path) -> Path:
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--workpath",
        str(work_dir),
        "--distpath",
        str(dist_dir),
        str(SPEC_PATH),
    ]
    print(f"[1/5] Running PyInstaller: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
    exe_dir = dist_dir / "JINXAI-RF-Compute"
    if not (exe_dir / "JINXAI-RF-Compute.exe").is_file():
        raise RuntimeError(f"Expected EXE not found at {exe_dir / 'JINXAI-RF-Compute.exe'}")
    return exe_dir


def pack_native_and_runtime_assets(exe_dir: Path) -> None:
    print("[2/5] Packing native Vulkan/RF C++ binaries, JS-GGUF baker, and launchers...")
    bin_dir = exe_dir / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)

    missing = []
    for fname in LLAMA_REQUIRED_FILES:
        src = LLAMA_BIN_DIR / fname
        if src.is_file():
            shutil.copy2(src, bin_dir / fname)
        else:
            missing.append(str(src))
    for fname in SD_REQUIRED_FILES:
        src = SD_BIN_DIR / fname
        if src.is_file():
            shutil.copy2(src, bin_dir / fname)
        else:
            missing.append(str(src))
    if missing:
        raise FileNotFoundError(f"Missing required native binaries: {missing}")

    vendor_js = exe_dir / "vendor" / "js-gguf"
    vendor_js.mkdir(parents=True, exist_ok=True)
    for fname in JS_GGUF_FILES:
        src = JS_GGUF_DIR / fname
        if src.is_file():
            shutil.copy2(src, vendor_js / fname)

    # Mirror static/ and train_sd15_lora_worker.py right next to EXE for transparent inspection & overrides
    dst_static = exe_dir / "static"
    if dst_static.exists():
        shutil.rmtree(dst_static)
    shutil.copytree(REPO_ROOT / "static", dst_static)

    dst_worker_dir = exe_dir / "jinxai_core"
    dst_worker_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "jinxai_core" / "train_sd15_lora_worker.py", dst_worker_dir / "train_sd15_lora_worker.py")
    if (REPO_ROOT / "jinxai_core" / "modal_lora_trainer.py").is_file():
        shutil.copy2(REPO_ROOT / "jinxai_core" / "modal_lora_trainer.py", dst_worker_dir / "modal_lora_trainer.py")

    models_dir = exe_dir / "models"
    (models_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (models_dir / "README_MODELS.txt").write_text(
        "JINXAI RF-AI COMPUTE SYSTEM — Local Model Drop-In Folder\n"
        "==============================================\n\n"
        "Place optional local GGUF / SafeTensors model weights here (or set env vars):\n"
        "  - LLM (Vision-Language):  models\\Qwen2-VL-2B-Instruct-Q4_K_M.gguf\n"
        "                            models\\mmproj-Qwen2-VL-2B-Instruct-Q8_0.gguf\n"
        "  - Stable Diffusion 1.5:   models\\checkpoints\\sd15-fp16-turbosd-1step_baked.safetensors\n"
        "                            models\\checkpoints\\v1-5-pruned-emaonly-fp16.safetensors\n\n"
        "Environment overrides:\n"
        "  JINXAI_RF_MODEL, JINXAI_RF_MMPROJ, JINXAI_SD_MODEL_TURBO, JINXAI_SD_MODEL_BASE, JINXAI_SD_LORA_DIR\n\n"
        "If no local models are present, JINXAI RF-AI COMPUTE SYSTEM still launches cleanly and supports\n"
        "Cloud / GCloud / OpenAI-compatible acceleration from the WebUI.\n",
        encoding="utf-8",
    )

    (exe_dir / "LAUNCH_JINXAI_RF_COMPUTE.bat").write_text(
        "@echo off\r\n"
        "title JINXAI RF-AI COMPUTE SYSTEM v" + VERSION + " [Standalone EXE]\r\n"
        "cd /d \"%~dp0\"\r\n"
        "echo Starting JINXAI RF-AI COMPUTE SYSTEM v" + VERSION + " on http://127.0.0.1:8912 ...\r\n"
        "\"%~dp0JINXAI-RF-Compute.exe\" --port 8912 --open-browser %*\r\n"
        "pause\r\n",
        encoding="utf-8",
    )


def copy_clean_source_tree(src_out: Path) -> int:
    print(f"[3/5] Exporting clean source code tree to {src_out} ...")
    if src_out.exists():
        shutil.rmtree(src_out)
    src_out.mkdir(parents=True, exist_ok=True)
    copied = 0
    for root, dirs, files in os.walk(REPO_ROOT):
        dirs[:] = [d for d in dirs if d not in SOURCE_SKIP_DIRS]
        for fname in files:
            p = Path(root) / fname
            if p.suffix.lower() in SOURCE_SKIP_EXTS or fname in SOURCE_SKIP_FILES:
                continue
            rel = p.relative_to(REPO_ROOT)
            target = src_out / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, target)
            copied += 1
    return copied


def write_distribution_readme(stage_dir: Path) -> None:
    (stage_dir / "DISTRIBUTION_README.md").write_text(
        f"""# JINXAI RF-AI COMPUTE SYSTEM v{VERSION} — Official Windows x64 Distribution

This distribution bundle includes **both**:
1. **`exe/`** — Self-contained PyInstalled Windows x64 executable (`JINXAI-RF-Compute.exe`) with the full Python 3.11 runtime, Flask/NumPy/Pillow/Safetensors/Requests dependencies, WebUI (`static/`), JS-GGUF LoRA baker (`vendor/js-gguf/`), and **all 12 compiled Vulkan + Universal PC Wi-Fi RF native C++ binaries** (`bin/`).
2. **`source/`** — Complete, clean source code tree (Python server & core engine, WebUI, C++ `ggml-rf` backend + `llama.cpp` patch, RF Physics Lab, verification suite, docs, and PyInstaller build scripts).

---

## Option A: Run Immediately (Zero Python Install Required)

1. Extract this archive to any writable folder (e.g. `C:\\JINXAI-RF-Compute\\`).
2. Double-click **`exe\\LAUNCH_JINXAI_RF_COMPUTE.bat`** (or run `exe\\JINXAI-RF-Compute.exe --port 8912 --open-browser`).
3. Open **http://127.0.0.1:8912** (Main Multimodal WebUI) or **http://127.0.0.1:8912/lora-studio** (LoRA Studio, Surgical Forge & RepE CVec Steering).

### Adding Local Model Weights (Optional)
- Drop GGUF Vision-Language weights into `exe\\models\\`:
  - `Qwen2-VL-2B-Instruct-Q4_K_M.gguf`
  - `mmproj-Qwen2-VL-2B-Instruct-Q8_0.gguf`
- Drop Stable Diffusion 1.5 checkpoints into `exe\\models\\checkpoints\\`:
  - `sd15-fp16-turbosd-1step_baked.safetensors`
  - `v1-5-pruned-emaonly-fp16.safetensors`
- Or configure **GCloud / OpenAI-compatible Cloud Acceleration** directly inside the WebUI.

### Included Native Binaries (`exe\\bin\\`)
- **LLM + Vision + RF Physics (`ggml-rf` + Vulkan):** `llama-rf-pipeline.exe`, `llama-cvector-generator.exe`, `ggml-rf.dll`, `ggml-vulkan.dll`, `ggml-cpu.dll`, `ggml-base.dll`, `ggml.dll`, `llama.dll`, `llama-common.dll`, `mtmd.dll`
- **Stable Diffusion (`stable-diffusion.cpp` Vulkan):** `sd-server.exe`, `sd-cli.exe`
- **JS-GGUF Surgical LoRA Baker (`exe\\vendor\\js-gguf\\`):** `gguf-sd-lora-baker.js`, `gguf-core.js` (uses Node.js if installed for LoRA baking; FP32 block-splice/merge works natively inside the EXE via bundled `numpy` + `safetensors`!).

---

## Option B: Run or Rebuild from Source (`source/`)

```powershell
cd source
python -m pip install -r requirements.txt
# Optional: for local GPU SD 1.5 PEFT LoRA training (CUDA 12.4):
#   pip install torch --index-url https://download.pytorch.org/whl/cu124
#   pip install -r requirements-training.txt
python jinxai_server.py
```

To rebuild the PyInstalled distribution from source:
```powershell
pip install pyinstaller
python packaging\\build_release.py
```

---

## Network Safety & Wi-Fi Compatibility
`ggml-rf.dll` uses strictly **read-only** Windows Native Wi-Fi (`wlanapi.dll`). On systems with a TP-Link / Ralink RT5370 USB adapter (`802.11n`), it selects RT5370 as Default #1; on any other Windows PC, it automatically supports standard Intel, Realtek, MediaTek, Qualcomm, Killer, and Broadcom adapters across 2.4 / 5 / 6 GHz — and degrades cleanly if no Wi-Fi adapter is present. **Wired Ethernet is never touched.**

License: MIT (see `source/LICENSE`).
""",
        encoding="utf-8",
    )


def zip_directory(src_dir: Path, zip_path: Path, root_name: str) -> int:
    count = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for root, _dirs, files in os.walk(src_dir):
            for fname in files:
                fp = Path(root) / fname
                rel = fp.relative_to(src_dir)
                zf.write(fp, f"{root_name}/{rel.as_posix()}")
                count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Build JINXAI RF-AI COMPUTE SYSTEM Source + PyInstalled EXE release")
    parser.add_argument("--out-dir", default=r"E:\RELEASES\jinxai-rf-compute")
    parser.add_argument("--skip-zip", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    work_dir = REPO_ROOT / "build" / "pyinstaller_work"
    dist_dir = REPO_ROOT / "dist" / "pyinstaller_out"
    if dist_dir.exists():
        shutil.rmtree(dist_dir)

    built_exe_dir = run_pyinstaller(work_dir, dist_dir)
    pack_native_and_runtime_assets(built_exe_dir)

    stage_name = f"JINXAI-RF-AI-Compute-System-v{VERSION}-win64"
    stage_dir = out_root / stage_name
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    exe_stage = stage_dir / "exe"
    shutil.copytree(built_exe_dir, exe_stage)

    src_stage = stage_dir / "source"
    src_count = copy_clean_source_tree(src_stage)
    write_distribution_readme(stage_dir)

    # Write key binary & exe checksums inside stage_dir
    key_files = [
        exe_stage / "JINXAI-RF-Compute.exe",
        exe_stage / "bin" / "llama-rf-pipeline.exe",
        exe_stage / "bin" / "llama-cvector-generator.exe",
        exe_stage / "bin" / "ggml-rf.dll",
        exe_stage / "bin" / "ggml-vulkan.dll",
        exe_stage / "bin" / "sd-server.exe",
        exe_stage / "bin" / "sd-cli.exe",
    ]
    stage_sums = [
        f"{sha256_file(fp)}  {fp.relative_to(stage_dir).as_posix()}  ({fp.stat().st_size} bytes)"
        for fp in key_files
        if fp.is_file()
    ]
    (stage_dir / "SHA256SUMS.txt").write_text("\n".join(stage_sums) + "\n", encoding="utf-8")

    print(f"[4/5] Staged distribution folder: {stage_dir} (source files={src_count})")

    if not args.skip_zip:
        full_zip = out_root / f"{stage_name}-full-dist.zip"
        src_zip = out_root / f"JINXAI-RF-AI-Compute-System-v{VERSION}-source-only.zip"
        print(f"[5/5] Compressing distribution archives into {out_root} ...")
        n_full = zip_directory(stage_dir, full_zip, stage_name)
        n_src = zip_directory(src_stage, src_zip, f"JINXAI-RF-AI-Compute-System-v{VERSION}-source")

        top_sums = []
        for zp in (full_zip, src_zip):
            top_sums.append(f"{sha256_file(zp)}  {zp.name}  ({zp.stat().st_size} bytes)")
        (out_root / "SHA256SUMS.txt").write_text("\n".join(top_sums) + "\n", encoding="utf-8")
        print(
            f"RELEASE_BUILD_COMPLETE in {time.time() - t0:.1f}s!\n"
            f"  STAGED : {stage_dir}\n"
            f"  FULL   : {full_zip} ({full_zip.stat().st_size / 1024 / 1024:.2f} MB, {n_full} files)\n"
            f"  SOURCE : {src_zip} ({src_zip.stat().st_size / 1024 / 1024:.2f} MB, {n_src} files)\n"
            + "\n".join(top_sums)
        )
    else:
        print(f"RELEASE_STAGE_COMPLETE in {time.time() - t0:.1f}s -> {stage_dir}")


if __name__ == "__main__":
    main()
