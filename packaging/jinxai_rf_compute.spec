# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec for JINXAI RF-AI COMPUTE SYSTEM v2.3.2 (Windows x64).
Builds a self-contained portable directory bundle (JINXAI-RF-Compute.exe + _internal/)
with all server, WebUI, RF, Vision, SD, CVec, and Surgical Forge Python dependencies packed.
"""

import os
from PyInstaller.utils.hooks import collect_all

SPEC_DIR = os.path.dirname(os.path.abspath(SPEC))
REPO_ROOT = os.path.dirname(SPEC_DIR)

datas = [
    (os.path.join(REPO_ROOT, "static"), "static"),
    (os.path.join(REPO_ROOT, "jinxai_core", "train_sd15_lora_worker.py"), "jinxai_core"),
    (os.path.join(REPO_ROOT, "jinxai_core", "modal_lora_trainer.py"), "jinxai_core"),
    (os.path.join(REPO_ROOT, "LICENSE"), "."),
    (os.path.join(REPO_ROOT, "README.md"), "."),
]
binaries = []
hiddenimports = [
    "flask",
    "werkzeug",
    "werkzeug.serving",
    "jinja2",
    "markupsafe",
    "itsdangerous",
    "click",
    "blinker",
    "numpy",
    "PIL",
    "PIL.Image",
    "PIL.ImageDraw",
    "PIL.ImageFilter",
    "safetensors",
    "safetensors.numpy",
    "requests",
    "urllib3",
    "charset_normalizer",
    "certifi",
    "idna",
    "sqlite3",
    "sd_rf_pipeline",
    "jinxai_core",
    "jinxai_core.runtime_paths",
    "jinxai_core.session_log",
    "jinxai_core.memory_os",
    "jinxai_core.cloud_accel",
    "jinxai_core.guardrails",
    "jinxai_core.omni_engine",
    "jinxai_core.lora_studio",
    "jinxai_core.surgical_forge",
    "jinxai_core.cvec_studio",
    "rf_lab",
    "rf_lab.rt5370_rf",
]

for pkg in ("safetensors", "certifi"):
    try:
        p_datas, p_bins, p_hidden = collect_all(pkg)
        datas += p_datas
        binaries += p_bins
        hiddenimports += p_hidden
    except Exception:
        pass

excludes = [
    "torch",
    "torchvision",
    "torchaudio",
    "diffusers",
    "transformers",
    "peft",
    "accelerate",
    "bitsandbytes",
    "scipy",
    "matplotlib",
    "sklearn",
    "scikit-learn",
    "pandas",
    "cv2",
    "IPython",
    "jupyter",
    "notebook",
    "tkinter",
    "pytest",
    "PyQt5",
    "PyQt6",
    "PySide6",
    "wx",
    "sympy",
    "onnxruntime",
    "tensorflow",
    "jax",
]

a = Analysis(
    [os.path.join(REPO_ROOT, "jinxai_server.py")],
    pathex=[REPO_ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="JINXAI-RF-Compute",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="JINXAI-RF-Compute",
)
