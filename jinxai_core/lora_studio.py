"""
lora_studio.py — Embedded Image Library Manager, Qwen2-VL Auto-Captioner & LoRA Trainer for JINXAI RF-AI COMPUTE SYSTEM.

Embeds full LoRA dataset management & training directly inside JINXAI:
  1. Named Image Libraries persisted in SQLite WAL (jinxai_monolith.db) + jinxai_data/lora_libraries/<id>/
  2. Multi-source ingestion: browser multi-upload, local folder import (non-destructive copy),
     1-click "Save to Library" from any generated /imagine image, and inline caption editing.
  3. Local 55 tok/s Qwen2-VL Auto-Captioner writing matching <image>.txt captions with trigger words.
  4. Real multi-backend LoRA training:
     - local_sd15_peft: runs train_sd15_lora_worker.py in an isolated subprocess (automatically
       pausing warm sd-server.exe to free VRAM, pre-encoding VAE/CLIP, exporting Kohya .safetensors
       straight into the live LoRA folder for instant zero-restart playback!).
     - export_cloud_pack: generates a complete .zip + scripts for Modal L4 ($30/mo free tier),
       RunPod Spot 4090, Kohya sd-scripts, Ostris ai-toolkit (SDXL/FLUX), and Unsloth Qwen2-VL GGUF!
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

try:
    from PIL import Image
except ImportError:
    Image = None

from jinxai_core.runtime_paths import app_root, is_frozen, resolve_model_path, resolve_path
from jinxai_core.session_log import DATA_DIR, DB_PATH

REPO_ROOT = app_root()
LIBRARIES_ROOT = os.path.join(DATA_DIR, "lora_libraries")
os.makedirs(LIBRARIES_ROOT, exist_ok=True)

DEFAULT_COMFY_LORA_DIR = r"F:\COMFYUI\models\loras"
LOCAL_FALLBACK_LORA_DIR = os.path.join(DATA_DIR, "loras")
os.makedirs(LOCAL_FALLBACK_LORA_DIR, exist_ok=True)

LORA_OUTPUT_DIR = os.environ.get(
    "JINXAI_SD_LORA_DIR",
    DEFAULT_COMFY_LORA_DIR if os.path.isdir(DEFAULT_COMFY_LORA_DIR) else LOCAL_FALLBACK_LORA_DIR,
)
os.makedirs(LORA_OUTPUT_DIR, exist_ok=True)

DEFAULT_SD15_TRAIN_CKPT = resolve_model_path(
    "JINXAI_SD15_TRAIN_CKPT",
    [
        os.path.join("models", "checkpoints", "v1-5-pruned-emaonly-fp16.safetensors"),
        os.path.join("models", "v1-5-pruned-emaonly-fp16.safetensors"),
    ],
    r"F:\COMFYUI\models\checkpoints\v1-5-pruned-emaonly-fp16.safetensors",
)
WORKER_SCRIPT = resolve_path(
    "JINXAI_TRAIN_WORKER_SCRIPT",
    [
        os.path.join("jinxai_core", "train_sd15_lora_worker.py"),
        os.path.join("vendor", "train_sd15_lora_worker.py"),
    ],
    [os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_sd15_lora_worker.py")],
)
MODAL_WORKER_SCRIPT = resolve_path(
    "JINXAI_MODAL_TRAIN_SCRIPT",
    [
        os.path.join("jinxai_core", "modal_lora_trainer.py"),
        os.path.join("vendor", "modal_lora_trainer.py"),
    ],
    [os.path.join(os.path.dirname(os.path.abspath(__file__)), "modal_lora_trainer.py")],
)
SSD_DIFFUSERS_CACHE_DIR = os.path.join(DATA_DIR, "diffusers_cache")
os.makedirs(SSD_DIFFUSERS_CACHE_DIR, exist_ok=True)


def discover_modal_python() -> Tuple[Optional[str], bool]:
    """
    Fast (< 1 ms) check for a local Python with the `modal` SDK installed
    and active Modal credentials (~/.modal.toml or MODAL_TOKEN_ID).
    POLICY: Modal is used strictly for GPU LoRA TRAINING ONLY (never inference).
    """
    home = os.path.expanduser("~")
    has_auth = bool(
        os.path.isfile(os.path.join(home, ".modal.toml"))
        or (os.environ.get("MODAL_TOKEN_ID", "").strip() and os.environ.get("MODAL_TOKEN_SECRET", "").strip())
    )
    candidates: List[str] = []
    env_py = os.environ.get("JINXAI_TRAIN_PYTHON", "").strip()
    if env_py:
        candidates.append(env_py)
    candidates += [
        os.path.join(home, "AppData", "Local", "Programs", "Python", "Python311", "python.exe"),
        os.path.join(home, "AppData", "Local", "Programs", "Python", "Python312", "python.exe"),
        r"C:\Python311\python.exe",
        r"C:\Python312\python.exe",
        os.path.join(REPO_ROOT, ".venv", "Scripts", "python.exe"),
    ]
    which_py = shutil.which("python")
    if which_py:
        candidates.append(which_py)
    if not is_frozen():
        candidates.append(sys.executable)

    seen = set()
    for py_exe in candidates:
        ap = os.path.abspath(py_exe)
        if ap in seen or not os.path.isfile(ap):
            continue
        seen.add(ap)
        py_dir = os.path.dirname(ap)
        if os.path.isdir(os.path.join(py_dir, "Lib", "site-packages", "modal")):
            return ap, has_auth
    return None, has_auth


def discover_best_trainer_python() -> Tuple[str, str, Optional[str]]:
    """
    Fast (< 1 ms) pure-filesystem scan to prefer a local CUDA-enabled Python
    (e.g., Python 3.11 torch 2.6.0+cu124) over a CPU-only interpreter (e.g., Py3.15 +cpu).
    Returns: (python_executable, torch_version, cuda_version_or_None)
    """
    home = os.path.expanduser("~")
    candidates: List[str] = []
    env_py = os.environ.get("JINXAI_TRAIN_PYTHON", "").strip()
    if env_py:
        candidates.append(env_py)
    candidates += [
        os.path.join(home, "AppData", "Local", "Programs", "Python", "Python311", "python.exe"),
        os.path.join(home, "AppData", "Local", "Programs", "Python", "Python312", "python.exe"),
        r"C:\Python311\python.exe",
        r"C:\Python312\python.exe",
        os.path.join(REPO_ROOT, ".venv", "Scripts", "python.exe"),
    ]
    which_py = shutil.which("python")
    if which_py:
        candidates.append(which_py)
    if not is_frozen():
        candidates.append(sys.executable)

    best_cpu: Optional[Tuple[str, str, Optional[str]]] = None
    seen = set()
    for py_exe in candidates:
        ap = os.path.abspath(py_exe)
        if ap in seen or not os.path.isfile(ap):
            continue
        seen.add(ap)
        py_dir = os.path.dirname(ap)
        sp_dirs = [
            os.path.join(py_dir, "Lib", "site-packages"),
            os.path.join(os.path.dirname(py_dir), "Lib", "site-packages"),
        ]
        # Also inspect user site-packages for current sys.executable
        if ap.lower() == os.path.abspath(sys.executable).lower():
            ver_tag = f"Python{sys.version_info.major}{sys.version_info.minor}"
            sp_dirs.append(os.path.join(home, "AppData", "Roaming", "Python", ver_tag, "site-packages"))

        for sp in sp_dirs:
            vfile = os.path.join(sp, "torch", "version.py")
            if not os.path.isfile(vfile):
                continue
            # Ensure diffusers + peft + safetensors + PIL exist in same site-packages or sibling
            req_ok = all(
                any(os.path.isdir(os.path.join(d, pkg)) for d in sp_dirs)
                for pkg in ("diffusers", "peft", "safetensors", "PIL")
            )
            if not req_ok:
                continue
            try:
                txt = Path(vfile).read_text(encoding="utf-8", errors="replace")
                m_ver = re.search(r"__version__\s*=\s*['\"]([^'\"]+)['\"]", txt)
                m_cu = re.search(r"cuda(?:\s*:\s*[^=]+)?\s*=\s*['\"]([^'\"]+)['\"]", txt)
                t_ver = m_ver.group(1) if m_ver else "unknown"
                cu_ver = m_cu.group(1) if m_cu else None
                if cu_ver:
                    return (ap, t_ver, cu_ver)
                if best_cpu is None:
                    best_cpu = (ap, t_ver, None)
            except OSError:
                continue

    return best_cpu or (sys.executable, "unknown", None)


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", (name or "library").strip().lower()).strip("_")
    return (s or "library")[:42]


class LoRAStudioManager:
    def __init__(self, db_path: str = DB_PATH) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._active_procs: Dict[str, subprocess.Popen] = {}
        self._caption_state: Dict[str, Dict] = {}
        self._init_db()
        # Mark any orphaned 'running'/'starting' jobs left in SQLite from prior server restarts
        with self._lock, self._conn() as c:
            c.execute(
                "UPDATE lora_jobs SET status='interrupted', finished_at=?, error='Server restarted before job completed.' "
                "WHERE status IN ('running', 'starting')",
                (time.time(),),
            )
            c.commit()
        # Quarantine any previously unlinked/stale files in existing libraries right at boot
        for _lib in self.list_libraries():
            try:
                self._sync_library_active_files(_lib["library_id"])
            except Exception:
                pass

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.db_path, timeout=15.0)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL;")
        c.execute("PRAGMA synchronous=NORMAL;")
        return c

    def _init_db(self) -> None:
        with self._lock, self._conn() as c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS lora_libraries (
                    library_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    trigger_word TEXT NOT NULL,
                    base_model TEXT NOT NULL DEFAULT 'sd15',
                    rank INTEGER NOT NULL DEFAULT 8,
                    steps INTEGER NOT NULL DEFAULT 150,
                    lr REAL NOT NULL DEFAULT 0.0001,
                    resolution INTEGER NOT NULL DEFAULT 384,
                    description TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS lora_images (
                    image_id TEXT PRIMARY KEY,
                    library_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    rel_path TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    width INTEGER NOT NULL DEFAULT 0,
                    height INTEGER NOT NULL DEFAULT 0,
                    caption TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL DEFAULT 'upload',
                    rf_sweep INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_lora_imgs_lib ON lora_images(library_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS lora_jobs (
                    job_id TEXT PRIMARY KEY,
                    library_id TEXT NOT NULL,
                    backend TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress REAL NOT NULL DEFAULT 0.0,
                    current_step INTEGER NOT NULL DEFAULT 0,
                    total_steps INTEGER NOT NULL DEFAULT 0,
                    loss REAL,
                    eta_s REAL,
                    output_lora_path TEXT NOT NULL DEFAULT '',
                    export_zip_path TEXT NOT NULL DEFAULT '',
                    log_tail TEXT NOT NULL DEFAULT '',
                    error TEXT NOT NULL DEFAULT '',
                    started_at REAL NOT NULL,
                    finished_at REAL
                );
                CREATE INDEX IF NOT EXISTS idx_lora_jobs_ts ON lora_jobs(started_at DESC);
                """
            )
            # Ensure a default starter library exists so the UI is immediately ready
            cur = c.execute("SELECT COUNT(*) AS n FROM lora_libraries").fetchone()
            if cur and int(cur["n"]) == 0:
                now = time.time()
                c.execute(
                    """
                    INSERT INTO lora_libraries
                    (library_id, name, trigger_word, base_model, rank, steps, lr, resolution, description, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "xeno_rf_style",
                        "XENO-RF Style Starter",
                        "jinx_xeno",
                        "sd15",
                        8,
                        150,
                        1e-4,
                        384,
                        "Default embedded image library — upload references, import a folder, or click SAVE TO LIBRARY on any generated image.",
                        now,
                        now,
                    ),
                )
            c.commit()

    def _lib_dir(self, library_id: str) -> str:
        d = os.path.join(LIBRARIES_ROOT, _slugify(library_id))
        os.makedirs(os.path.join(d, "images"), exist_ok=True)
        os.makedirs(os.path.join(d, "archived"), exist_ok=True)
        os.makedirs(os.path.join(d, "exports"), exist_ok=True)
        return d

    def _quarantine_file(self, library_id: str, abs_img_path: str) -> None:
        """Moves a removed/orphaned image + caption sidecar into archived/ without deleting user files."""
        arch_dir = os.path.join(self._lib_dir(library_id), "archived")
        for src in (abs_img_path, os.path.splitext(abs_img_path)[0] + ".txt"):
            if src and os.path.isfile(src):
                dst = os.path.join(arch_dir, os.path.basename(src))
                if os.path.exists(dst):
                    stem, ext = os.path.splitext(os.path.basename(src))
                    dst = os.path.join(arch_dir, f"{stem}_{int(time.time())}{ext}")
                try:
                    shutil.move(src, dst)
                except OSError:
                    pass

    def _sync_library_active_files(self, library_id: str) -> Tuple[str, List[Dict]]:
        """
        Ensures images/ contains ONLY images currently active in SQLite lora_images (moving any
        previously removed/orphaned images into archived/), updates .txt captions, and writes
        active_manifest.json so training NEVER picks up removed images.
        """
        lib = self.get_library(library_id)
        if not lib:
            raise ValueError(f"Library not found: {library_id}")
        lib_dir = self._lib_dir(library_id)
        img_dir = os.path.join(lib_dir, "images")

        active_basenames = set()
        manifest_items: List[Dict] = []
        for img in lib["images"]:
            abs_p = os.path.abspath(os.path.join(DATA_DIR, img["rel_path"]))
            if not os.path.isfile(abs_p):
                continue
            active_basenames.add(os.path.basename(abs_p).lower())
            cap = (img.get("caption") or lib["trigger_word"]).strip()
            self._write_caption_sidecar(abs_p, cap)
            manifest_items.append({
                "image_id": img["image_id"],
                "path": abs_p,
                "caption": cap,
                "sha256": img.get("sha256", ""),
            })

        # Quarantine any stale/removed image files still sitting in images/ from prior unlinks
        exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        if os.path.isdir(img_dir):
            for fname in list(os.listdir(img_dir)):
                full = os.path.join(img_dir, fname)
                if not os.path.isfile(full):
                    continue
                if os.path.splitext(fname)[1].lower() in exts and fname.lower() not in active_basenames:
                    self._quarantine_file(library_id, full)

        manifest_path = os.path.join(lib_dir, "active_manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as mf:
            json.dump({"library_id": library_id, "trigger_word": lib["trigger_word"], "items": manifest_items}, mf, indent=2)
        return manifest_path, manifest_items

    # ------------------------------------------------------------------
    # Library CRUD
    # ------------------------------------------------------------------
    def list_libraries(self) -> List[Dict]:
        with self._conn() as c:
            rows = c.execute(
                """
                SELECT l.*,
                       (SELECT COUNT(*) FROM lora_images i WHERE i.library_id = l.library_id) AS image_count,
                       (SELECT COUNT(*) FROM lora_images i WHERE i.library_id = l.library_id AND length(trim(i.caption)) > 0) AS captioned_count
                FROM lora_libraries l
                ORDER BY l.updated_at DESC
                """
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["caption_job"] = self._caption_state.get(d["library_id"])
            out.append(d)
        return out

    def get_library(self, library_id: str) -> Optional[Dict]:
        with self._conn() as c:
            row = c.execute("SELECT * FROM lora_libraries WHERE library_id = ?", (library_id,)).fetchone()
            if not row:
                return None
            imgs = c.execute(
                "SELECT * FROM lora_images WHERE library_id = ? ORDER BY created_at DESC",
                (library_id,),
            ).fetchall()
        d = dict(row)
        d["images"] = [dict(i) for i in imgs]
        d["image_count"] = len(d["images"])
        d["captioned_count"] = sum(1 for i in d["images"] if (i.get("caption") or "").strip())
        d["caption_job"] = self._caption_state.get(library_id)
        return d

    def create_library(
        self,
        name: str,
        trigger_word: str = "",
        base_model: str = "sd15",
        rank: int = 8,
        steps: int = 150,
        lr: float = 1e-4,
        resolution: int = 384,
        description: str = "",
    ) -> Dict:
        base_slug = _slugify(name)
        lib_id = base_slug
        with self._lock, self._conn() as c:
            exists = c.execute("SELECT 1 FROM lora_libraries WHERE library_id = ?", (lib_id,)).fetchone()
            if exists:
                lib_id = f"{base_slug}_{uuid.uuid4().hex[:5]}"
            trig = (trigger_word or f"jinx_{base_slug[:12]}").strip()
            now = time.time()
            c.execute(
                """
                INSERT INTO lora_libraries
                (library_id, name, trigger_word, base_model, rank, steps, lr, resolution, description, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    lib_id,
                    name.strip() or lib_id,
                    trig,
                    base_model if base_model in ("sd15", "sdxl", "flux", "qwen2vl") else "sd15",
                    max(2, min(64, int(rank))),
                    max(10, min(5000, int(steps))),
                    float(lr),
                    max(256, min(1024, (int(resolution) // 64) * 64)),
                    description.strip(),
                    now,
                    now,
                ),
            )
            c.commit()
        self._lib_dir(lib_id)
        return self.get_library(lib_id) or {"library_id": lib_id}

    def update_library(self, library_id: str, patch: Dict) -> Optional[Dict]:
        lib = self.get_library(library_id)
        if not lib:
            return None
        fields = {
            "name": str(patch.get("name", lib["name"])).strip() or lib["name"],
            "trigger_word": str(patch.get("trigger_word", lib["trigger_word"])).strip() or lib["trigger_word"],
            "base_model": str(patch.get("base_model", lib["base_model"])).strip() or "sd15",
            "rank": max(2, min(64, int(patch.get("rank", lib["rank"])))),
            "steps": max(10, min(5000, int(patch.get("steps", lib["steps"])))),
            "lr": float(patch.get("lr", lib["lr"])),
            "resolution": max(256, min(1024, (int(patch.get("resolution", lib["resolution"])) // 64) * 64)),
            "description": str(patch.get("description", lib["description"])),
            "updated_at": time.time(),
        }
        with self._lock, self._conn() as c:
            c.execute(
                """
                UPDATE lora_libraries
                SET name=?, trigger_word=?, base_model=?, rank=?, steps=?, lr=?, resolution=?, description=?, updated_at=?
                WHERE library_id=?
                """,
                (
                    fields["name"], fields["trigger_word"], fields["base_model"],
                    fields["rank"], fields["steps"], fields["lr"], fields["resolution"],
                    fields["description"], fields["updated_at"], library_id,
                ),
            )
            c.commit()
        return self.get_library(library_id)

    # ------------------------------------------------------------------
    # Image Ingestion & Captioning
    # ------------------------------------------------------------------
    def _write_caption_sidecar(self, abs_img_path: str, caption: str) -> None:
        txt_path = os.path.splitext(abs_img_path)[0] + ".txt"
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write((caption or "").strip() + "\n")

    def add_image_bytes(
        self,
        library_id: str,
        raw_bytes: bytes,
        filename: str = "image.png",
        caption: str = "",
        source: str = "upload",
        rf_sweep: int = 0,
    ) -> Dict:
        lib = self.get_library(library_id)
        if not lib:
            raise ValueError(f"Library not found: {library_id}")

        sha = hashlib.sha256(raw_bytes).hexdigest()
        with self._conn() as c:
            dup = c.execute(
                "SELECT * FROM lora_images WHERE library_id = ? AND sha256 = ?",
                (library_id, sha),
            ).fetchone()
            if dup:
                d = dict(dup)
                d["duplicate"] = True
                return d

        lib_dir = self._lib_dir(library_id)
        img_id = f"img_{uuid.uuid4().hex[:10]}"
        out_name = f"{img_id}.png"
        abs_path = os.path.join(lib_dir, "images", out_name)
        rel_path = os.path.relpath(abs_path, DATA_DIR)

        w, h = 0, 0
        if Image is not None:
            im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            w, h = im.size
            # Cap extreme uploads at 1536px max side to keep embedded storage crisp & fast
            if max(w, h) > 1536:
                im.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
                w, h = im.size
            im.save(abs_path, format="PNG")
        else:
            with open(abs_path, "wb") as f:
                f.write(raw_bytes)

        cap_clean = (caption or "").strip()
        trig = lib["trigger_word"]
        if cap_clean and trig and trig.lower() not in cap_clean.lower():
            cap_clean = f"{trig}, {cap_clean}"
        self._write_caption_sidecar(abs_path, cap_clean or trig)

        now = time.time()
        with self._lock, self._conn() as c:
            c.execute(
                """
                INSERT INTO lora_images
                (image_id, library_id, filename, rel_path, sha256, width, height, caption, source, rf_sweep, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (img_id, library_id, filename[:120], rel_path, sha, w, h, cap_clean, source, int(rf_sweep), now),
            )
            c.execute("UPDATE lora_libraries SET updated_at = ? WHERE library_id = ?", (now, library_id))
            c.commit()

        return {
            "image_id": img_id,
            "library_id": library_id,
            "filename": filename[:120],
            "rel_path": rel_path,
            "width": w,
            "height": h,
            "caption": cap_clean,
            "source": source,
            "duplicate": False,
        }

    def add_image_data_url(
        self,
        library_id: str,
        data_url: str,
        filename: str = "generated.png",
        caption: str = "",
        source: str = "imagine",
        rf_sweep: int = 0,
    ) -> Dict:
        if "," in data_url and data_url.startswith("data:"):
            _, b64 = data_url.split(",", 1)
        else:
            b64 = data_url
        raw = base64.b64decode(b64)
        return self.add_image_bytes(library_id, raw, filename=filename, caption=caption, source=source, rf_sweep=rf_sweep)

    def import_local_folder(self, library_id: str, folder_path: str, max_images: int = 120) -> Dict:
        folder = os.path.abspath(os.path.expanduser(folder_path.strip()))
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"Folder does not exist: {folder}")
        exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        added = 0
        skipped_dup = 0
        errors = 0
        for name in sorted(os.listdir(folder)):
            if added >= max_images:
                break
            full = os.path.join(folder, name)
            if not os.path.isfile(full) or os.path.splitext(name)[1].lower() not in exts:
                continue
            try:
                with open(full, "rb") as f:
                    raw = f.read()
                cap = ""
                txt_p = os.path.splitext(full)[0] + ".txt"
                if os.path.isfile(txt_p):
                    with open(txt_p, "r", encoding="utf-8", errors="replace") as tf:
                        cap = tf.read().strip()
                res = self.add_image_bytes(library_id, raw, filename=name, caption=cap, source="folder_import")
                if res.get("duplicate"):
                    skipped_dup += 1
                else:
                    added += 1
            except Exception:
                errors += 1
        return {"folder": folder, "added": added, "duplicates_skipped": skipped_dup, "errors": errors}

    def get_image_file_path(self, image_id: str) -> Optional[str]:
        with self._conn() as c:
            row = c.execute("SELECT rel_path FROM lora_images WHERE image_id = ?", (image_id,)).fetchone()
        if not row:
            return None
        full = os.path.join(DATA_DIR, row["rel_path"])
        return full if os.path.isfile(full) else None

    def update_image_caption(self, image_id: str, caption: str) -> Optional[Dict]:
        with self._lock, self._conn() as c:
            row = c.execute("SELECT * FROM lora_images WHERE image_id = ?", (image_id,)).fetchone()
            if not row:
                return None
            cap_clean = (caption or "").strip()
            c.execute("UPDATE lora_images SET caption = ? WHERE image_id = ?", (cap_clean, image_id))
            c.execute("UPDATE lora_libraries SET updated_at = ? WHERE library_id = ?", (time.time(), row["library_id"]))
            c.commit()
        abs_path = os.path.join(DATA_DIR, row["rel_path"])
        if os.path.isfile(abs_path):
            self._write_caption_sidecar(abs_path, cap_clean)
        d = dict(row)
        d["caption"] = cap_clean
        return d

    def unlink_image_from_library(self, image_id: str) -> bool:
        """Removes image entry from SQLite library index and moves its file into archived/ so training never sees it."""
        with self._lock, self._conn() as c:
            row = c.execute("SELECT library_id, rel_path FROM lora_images WHERE image_id = ?", (image_id,)).fetchone()
            if not row:
                return False
            lib_id = row["library_id"]
            rel_path = row["rel_path"]
            c.execute("DELETE FROM lora_images WHERE image_id = ?", (image_id,))
            c.execute("UPDATE lora_libraries SET updated_at = ? WHERE library_id = ?", (time.time(), lib_id))
            c.commit()
        abs_path = os.path.join(DATA_DIR, rel_path)
        self._quarantine_file(lib_id, abs_path)
        return True

    # ------------------------------------------------------------------
    # Local 55 tok/s Qwen2-VL Auto-Captioner
    # ------------------------------------------------------------------
    def start_auto_caption(
        self,
        library_id: str,
        caption_fn: Callable[[str, str], str],
        overwrite: bool = False,
    ) -> Dict:
        lib = self.get_library(library_id)
        if not lib:
            raise ValueError(f"Library not found: {library_id}")
        cur = self._caption_state.get(library_id)
        if cur and cur.get("running"):
            return cur

        targets = [
            img for img in lib["images"]
            if overwrite or not (img.get("caption") or "").strip()
        ]
        state = {
            "library_id": library_id,
            "running": True,
            "done": 0,
            "total": len(targets),
            "last_caption": "",
            "error": "",
            "started_at": time.time(),
        }
        self._caption_state[library_id] = state

        if not targets:
            state["running"] = False
            state["last_caption"] = "All images already have captions."
            return state

        trig = lib["trigger_word"]

        def _worker():
            try:
                for img in targets:
                    abs_path = os.path.join(DATA_DIR, img["rel_path"])
                    if not os.path.isfile(abs_path):
                        state["done"] += 1
                        continue
                    # Downscale to 256px PNG data URL for ultra-fast local Qwen2-VL vision prefill
                    if Image is not None:
                        im = Image.open(abs_path).convert("RGB")
                        im.thumbnail((256, 256), Image.Resampling.LANCZOS)
                        buf = io.BytesIO()
                        im.save(buf, format="PNG")
                        b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
                    else:
                        with open(abs_path, "rb") as f:
                            b64 = "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")

                    desc = caption_fn(b64, trig).strip().replace("\n", " ")
                    desc = re.sub(r"\s+", " ", desc)[:360]
                    if trig and trig.lower() not in desc.lower():
                        desc = f"{trig}, {desc}" if desc else trig
                    self.update_image_caption(img["image_id"], desc)
                    state["done"] += 1
                    state["last_caption"] = desc
            except Exception as exc:
                state["error"] = str(exc)[:240]
            finally:
                state["running"] = False

        threading.Thread(target=_worker, name=f"jinxai-caption-{library_id}", daemon=True).start()
        return state

    # ------------------------------------------------------------------
    # Doctor / Hardware Preflight
    # ------------------------------------------------------------------
    def trainer_doctor(self) -> Dict:
        import importlib.util

        pkgs = ["torch", "diffusers", "peft", "accelerate", "transformers", "safetensors", "PIL"]
        installed = {p: bool(importlib.util.find_spec(p)) for p in pkgs}
        local_ckpt = DEFAULT_SD15_TRAIN_CKPT if os.path.isfile(DEFAULT_SD15_TRAIN_CKPT) else ""
        tr_py, tr_torch, tr_cuda = discover_best_trainer_python()
        modal_py, modal_auth = discover_modal_python()
        modal_ready = bool(modal_py and modal_auth and os.path.isfile(MODAL_WORKER_SCRIPT))
        return {
            "python": sys.executable,
            "trainer_python": tr_py,
            "trainer_torch": tr_torch,
            "trainer_cuda": tr_cuda,
            "trainer_cuda_ready": bool(tr_cuda),
            "packages": installed,
            "local_sd15_ready": bool(tr_cuda) or all(installed[p] for p in ("torch", "diffusers", "peft", "safetensors", "PIL")),
            "local_sd15_checkpoint": local_ckpt,
            "ssd_cache_dir": SSD_DIFFUSERS_CACHE_DIR,
            "lora_output_dir": LORA_OUTPUT_DIR,
            "modal_cli": bool(shutil.which("modal") or modal_py),
            "modal_python": modal_py or "",
            "modal_auth_present": modal_auth,
            "modal_train_ready": modal_ready,
            "modal_policy": "TRAINING_ONLY",
            "runpod_api_key_set": bool(os.environ.get("RUNPOD_API_KEY", "").strip()),
            "llama_convert_lora_py": os.path.isfile(r"D:\llama.cpp\convert_lora_to_gguf.py"),
            "notes": [
                f"Modal L4 Cloud Trainer (TRAINING ONLY): {'READY (' + modal_py + ')' if modal_ready else 'needs modal SDK + ~/.modal.toml'} — inference on Modal is disabled.",
                f"Local CUDA Trainer fallback: {os.path.basename(os.path.dirname(tr_py))}/python.exe (torch {tr_torch}, CUDA={tr_cuda or 'CPU-only'}).",
                "arXiv acceleration stack active: Min-SNR-5 (2303.09556), Logit-Normal t (2403.03206), LoRA+ 8x (2402.12354), optional B-LoRA (2403.14572).",
            ],
        }

    # ------------------------------------------------------------------
    # Cloud Pack Exporter (Modal L4 + RunPod 4090 + Kohya + ai-toolkit + Unsloth Qwen2-VL)
    # ------------------------------------------------------------------
    def export_training_pack(self, library_id: str) -> Dict:
        lib = self.get_library(library_id)
        if not lib:
            raise ValueError(f"Library not found: {library_id}")
        if lib["image_count"] < 1:
            raise ValueError("Add at least 1 image to this library before exporting a training pack.")

        lib_dir = self._lib_dir(library_id)
        export_dir = os.path.join(lib_dir, "exports")
        slug = _slugify(lib["name"])
        trig = lib["trigger_word"]
        rank = int(lib["rank"])
        steps = int(lib["steps"])
        lr = float(lib["lr"])
        res = int(lib["resolution"])
        base = lib["base_model"]

        # 1. Kohya SD 1.5 TOML
        kohya_toml = f"""# Auto-generated by JINXAI RF-AI COMPUTE SYSTEM v2.2.0 LoRA Studio
pretrained_model_name_or_path = "sd-legacy/stable-diffusion-v1-5"
train_data_dir = "./dataset"
output_dir = "./output"
output_name = "{slug}_sd15_r{rank}"
save_model_as = "safetensors"
resolution = "{max(512, res)},{max(512, res)}"
network_module = "networks.lora"
network_dim = {rank}
network_alpha = {rank}
learning_rate = {lr}
max_train_steps = {max(400, steps)}
train_batch_size = 2
mixed_precision = "bf16"
lr_scheduler = "cosine_with_restarts"
optimizer_type = "AdamW8bit"
cache_latents = true
"""

        # 2. Ostris ai-toolkit YAML (SDXL / FLUX)
        flux_or_sdxl = "black-forest-labs/FLUX.1-schnell" if base == "flux" else "stabilityai/stable-diffusion-xl-base-1.0"
        ai_toolkit_yaml = f"""# Ostris ai-toolkit config — Auto-generated by JINXAI RF-AI COMPUTE SYSTEM v2.2.0
job: extension
config:
  name: "{slug}_{base}_r{rank}"
  process:
    - type: sd_trainer
      training_folder: "./output"
      device: cuda:0
      trigger_word: "{trig}"
      network:
        type: "lora"
        linear: {rank}
        linear_alpha: {rank}
      datasets:
        - folder_path: "./dataset"
          caption_ext: "txt"
          resolution: [512, 768, 1024]
      train:
        batch_size: 1
        steps: {max(800, steps)}
        lr: {lr}
        dtype: bf16
      model:
        name_or_path: "{flux_or_sdxl}"
        is_flux: {"true" if base == "flux" else "false"}
"""

        # 3. Turnkey Modal L4 Serverless Trainer ($30/mo free starter credits!)
        modal_py = f'''"""
Turnkey Modal L4 (24 GB) LoRA Trainer — Generated by JINXAI RF-AI COMPUTE SYSTEM v2.2.0
Usage:
  pip install modal && modal setup
  modal run modal_train_lora.py
Output .safetensors is downloaded straight into your local ./output/ folder!
"""
import modal, os, pathlib

app = modal.App("jinxai-lora-{slug}")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "diffusers", "peft", "accelerate", "transformers", "safetensors", "pillow", "numpy")
    .add_local_dir("./dataset", remote_path="/workspace/dataset")
    .add_local_file("./train_sd15_lora_worker.py", remote_path="/workspace/train_sd15_lora_worker.py")
)

@app.function(image=image, gpu="L4", timeout=1800)
def train_on_l4() -> bytes:
    import subprocess
    out = "/workspace/{slug}_r{rank}_s{steps}.safetensors"
    cmd = [
        "python", "/workspace/train_sd15_lora_worker.py",
        "--dataset-dir", "/workspace/dataset",
        "--output-path", out,
        "--trigger-word", "{trig}",
        "--rank", "{rank}",
        "--alpha", "{rank}",
        "--steps", "{max(400, steps)}",
        "--lr", "{lr}",
        "--resolution", "{max(512, res)}",
        "--device", "cuda",
    ]
    subprocess.run(cmd, check=True)
    return pathlib.Path(out).read_bytes()

@app.local_entrypoint()
def main():
    data = train_on_l4.remote()
    out_dir = pathlib.Path("./output")
    out_dir.mkdir(exist_ok=True)
    dst = out_dir / "{slug}_r{rank}_s{steps}.safetensors"
    dst.write_bytes(data)
    print(f"Downloaded trained LoRA: {{dst}} ({{len(data)/1e6:.2f}} MB)")
    print(f"Drop into {LORA_OUTPUT_DIR} for immediate zero-restart playback in JINXAI!")
'''

        # 4. Paired Visual-Verbal Brand Twin Dataset (Unsloth Qwen2-VL JSONL + GGUF converter)
        jsonl_lines = []
        for img in lib["images"]:
            cap = (img.get("caption") or trig).strip()
            sample = {
                "messages": [
                    {"role": "system", "content": f"You are JINXAI Prompt Architect trained for the '{lib['name']}' visual LoRA (trigger: {trig})."},
                    {"role": "user", "content": f"Write a production Stable Diffusion prompt in the {trig} style for: {img['filename']}"},
                    {"role": "assistant", "content": cap},
                ]
            }
            jsonl_lines.append(json.dumps(sample, ensure_ascii=False))

        convert_bat = f"""@echo off
REM Convert your trained Unsloth/PEFT Qwen2-VL adapter into a GGUF LoRA for llama-rf-pipeline.exe!
python D:\\llama.cpp\\convert_lora_to_gguf.py .\\qwen2vl_lora_adapter --outfile .\\{slug}_qwen2vl_lora.gguf --outtype f16
echo Done! Load {slug}_qwen2vl_lora.gguf in JINXAI RF-AI COMPUTE SYSTEM.
pause
"""

        zip_name = f"jinxai_lora_pack_{slug}.zip"
        zip_path = os.path.join(export_dir, zip_name)

        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("kohya_sd15_train.toml", kohya_toml)
            zf.writestr("ai_toolkit_config.yaml", ai_toolkit_yaml)
            zf.writestr("modal_train_lora.py", modal_py)
            zf.writestr("unsloth_qwen2vl_lora.jsonl", "\n".join(jsonl_lines) + "\n")
            zf.writestr("convert_to_gguf.bat", convert_bat)
            if os.path.isfile(WORKER_SCRIPT):
                zf.write(WORKER_SCRIPT, arcname="train_sd15_lora_worker.py")
            for idx, img in enumerate(lib["images"]):
                abs_p = os.path.join(DATA_DIR, img["rel_path"])
                if not os.path.isfile(abs_p):
                    continue
                stem = f"{idx+1:04d}_{img['image_id']}"
                zf.write(abs_p, arcname=f"dataset/{stem}.png")
                cap = (img.get("caption") or trig).strip()
                zf.writestr(f"dataset/{stem}.txt", cap + "\n")

        size_mb = round(os.path.getsize(zip_path) / (1024 * 1024), 2)
        return {
            "library_id": library_id,
            "zip_name": zip_name,
            "zip_path": zip_path,
            "size_mb": size_mb,
            "image_count": lib["image_count"],
            "download_url": f"/api/lora/libraries/{library_id}/download-pack",
        }

    # ------------------------------------------------------------------
    # Training Job Orchestration
    # ------------------------------------------------------------------
    def list_jobs(self, limit: int = 20) -> List[Dict]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM lora_jobs ORDER BY started_at DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def get_job(self, job_id: str) -> Optional[Dict]:
        with self._conn() as c:
            row = c.execute("SELECT * FROM lora_jobs WHERE job_id = ?", (job_id,)).fetchone()
        return dict(row) if row else None

    def _update_job(self, job_id: str, **fields) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k}=?" for k in fields.keys())
        vals = list(fields.values()) + [job_id]
        with self._lock, self._conn() as c:
            c.execute(f"UPDATE lora_jobs SET {cols} WHERE job_id=?", vals)
            c.commit()

    def cancel_job(self, job_id: str) -> bool:
        proc = self._active_procs.pop(job_id, None)
        if proc and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=4)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        job = self.get_job(job_id)
        if job and job.get("status") in ("running", "starting"):
            self._update_job(job_id, status="cancelled", finished_at=time.time(), error="Cancelled by operator.")
            return True
        return proc is not None

    def cancel_all_jobs(self) -> int:
        """Terminates all active local trainer subprocesses and marks any running/starting DB jobs cancelled."""
        count = 0
        for jid in list(self._active_procs.keys()):
            if self.cancel_job(jid):
                count += 1
        with self._lock, self._conn() as c:
            cur = c.execute(
                "UPDATE lora_jobs SET status='cancelled', finished_at=?, error='Cancelled by operator.' "
                "WHERE status IN ('running', 'starting')",
                (time.time(),),
            )
            count += max(0, cur.rowcount)
            c.commit()
        return count

    def start_training_job(
        self,
        library_id: str,
        backend: str = "local_sd15_peft",
        overrides: Optional[Dict] = None,
        before_local_gpu_hook: Optional[Callable[[], None]] = None,
    ) -> Dict:
        lib = self.get_library(library_id)
        if not lib:
            raise ValueError(f"Library not found: {library_id}")
        if lib["image_count"] < 1:
            raise ValueError("Image library is empty. Upload or import images first!")

        # Apply optional runtime overrides
        ov = overrides or {}
        rank = max(2, min(64, int(ov.get("rank", lib["rank"]))))
        steps = max(10, min(5000, int(ov.get("steps", lib["steps"]))))
        lr = float(ov.get("lr", lib["lr"]))
        res = max(256, min(768, (int(ov.get("resolution", lib["resolution"])) // 64) * 64))
        device = str(ov.get("device", "auto"))
        if device not in ("auto", "cuda", "cpu"):
            device = "auto"
        custom_ckpt = str(ov.get("base_checkpoint") or "").strip()
        if custom_ckpt and not os.path.isfile(custom_ckpt):
            raise FileNotFoundError(f"Selected custom base checkpoint not found: {custom_ckpt}")
        chosen_ckpt = custom_ckpt or (DEFAULT_SD15_TRAIN_CKPT if os.path.isfile(DEFAULT_SD15_TRAIN_CKPT) else "")
        min_snr_gamma = float(ov.get("min_snr_gamma", 5.0))
        logit_normal = bool(ov.get("logit_normal", True))
        loraplus_ratio = float(ov.get("loraplus_ratio", 8.0))
        blora = bool(ov.get("blora", False))
        curriculum = bool(ov.get("curriculum", True))
        trainer_py, trainer_torch, trainer_cuda = discover_best_trainer_python()

        # Prune finished handles; optionally replace active job if force_replace=True
        force_replace = bool(ov.get("force_replace", False))
        for jid, pr in list(self._active_procs.items()):
            if pr.poll() is not None:
                self._active_procs.pop(jid, None)
                continue
            if force_replace:
                self.cancel_job(jid)
            else:
                raise RuntimeError(f"Another training job ({jid}) is already running. Wait or cancel it first.")

        job_id = f"job_{uuid.uuid4().hex[:10]}"
        now = time.time()

        # Instant Cloud Export Pack path
        if backend == "export_cloud_pack":
            pack = self.export_training_pack(library_id)
            with self._lock, self._conn() as c:
                c.execute(
                    """
                    INSERT INTO lora_jobs
                    (job_id, library_id, backend, status, progress, current_step, total_steps, export_zip_path, log_tail, started_at, finished_at)
                    VALUES (?, ?, ?, 'completed', 1.0, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job_id, library_id, backend, steps, steps, pack["zip_path"],
                        f"Exported turnkey Cloud Training Pack ({pack['size_mb']} MB, {pack['image_count']} images) with Modal L4, Kohya TOML, ai-toolkit YAML, and Unsloth Qwen2-VL JSONL.",
                        now, time.time(),
                    ),
                )
                c.commit()
            return self.get_job(job_id) or {"job_id": job_id}

        # Modal L4 Cloud GPU Trainer (TRAINING ONLY — zero inference endpoints, $0 idle!)
        use_modal = backend in ("modal_l4_lora", "modal_l4", "modal")
        slug = _slugify(lib["name"])
        stamp = time.strftime("%m%d_%H%M")
        dataset_dir = os.path.join(self._lib_dir(library_id), "images")

        # Sync active files, quarantine any previously removed/orphaned files, and write exact active_manifest.json
        manifest_path, manifest_items = self._sync_library_active_files(library_id)
        if not manifest_items:
            raise ValueError("No active image files remain in this library after syncing.")

        if use_modal:
            modal_py, modal_auth = discover_modal_python()
            if not modal_py:
                raise RuntimeError("Modal SDK is not installed. Run: pip install modal")
            if not modal_auth:
                raise RuntimeError("Modal credentials not found (~/.modal.toml or MODAL_TOKEN_ID). Run: modal setup")
            if not os.path.isfile(MODAL_WORKER_SCRIPT):
                raise FileNotFoundError(f"Modal trainer script missing: {MODAL_WORKER_SCRIPT}")
            out_file = os.path.join(LORA_OUTPUT_DIR, f"{slug}_modal_l4_r{rank}_s{steps}_{stamp}.safetensors")
            stage_zip = os.path.join(self._lib_dir(library_id), f"_modal_ds_{job_id}.zip")
            with zipfile.ZipFile(stage_zip, "w", zipfile.ZIP_DEFLATED) as zf:
                for item in manifest_items:
                    img_abs = item["path"]
                    bn = os.path.basename(img_abs)
                    zf.write(img_abs, bn)
                    cap = (item.get("caption") or lib["trigger_word"] or "").strip()
                    zf.writestr(os.path.splitext(bn)[0] + ".txt", cap)
            job_backend = "modal_l4_lora"
            init_log = (
                f"Launching ephemeral Modal NVIDIA L4 (24 GB) trainer [TRAINING ONLY] "
                f"with {len(manifest_items)} active images (local GPU stays free)..."
            )
        else:
            out_file = os.path.join(LORA_OUTPUT_DIR, f"{slug}_r{rank}_s{steps}_{stamp}.safetensors")
            stage_zip = ""
            job_backend = "local_sd15_peft"
            init_log = "Preparing VRAM and launching local SD 1.5 PEFT LoRA worker..."

        with self._lock, self._conn() as c:
            c.execute(
                """
                INSERT INTO lora_jobs
                (job_id, library_id, backend, status, progress, current_step, total_steps, output_lora_path, log_tail, started_at)
                VALUES (?, ?, ?, 'starting', 0.0, 0, ?, ?, ?, ?)
                """,
                (job_id, library_id, job_backend, steps, out_file, init_log, now),
            )
            c.commit()

        _modal_step_re = re.compile(
            r"step\s+(\d+)/(\d+)\s*\|\s*loss=([\d.]+)(?:\s*\(ema=([\d.]+)\))?.*?(?:ETA\s+([\d.]+)s)?",
            re.IGNORECASE,
        )

        def _runner():
            logs: List[str] = []
            try:
                if use_modal:
                    cmd = [
                        modal_py,
                        "-m",
                        "modal",
                        "run",
                        MODAL_WORKER_SCRIPT,
                        "--dataset-zip", stage_zip,
                        "--output-path", out_file,
                        "--trigger-word", lib["trigger_word"],
                        "--rank", str(rank),
                        "--alpha", str(rank),
                        "--steps", str(steps),
                        "--lr", str(lr),
                        "--resolution", str(res),
                        "--min-snr-gamma", str(min_snr_gamma),
                        "--loraplus-ratio", str(loraplus_ratio),
                    ]
                    if not logit_normal:
                        cmd.append("--no-logit-normal")
                    if blora:
                        cmd.append("--blora")
                    logs.append(f"Modal L4 Trainer (TRAINING ONLY): {modal_py} -m modal run ({len(manifest_items)} active images)")
                    self._update_job(job_id, log_tail="\n".join(logs[-18:]))
                else:
                    if before_local_gpu_hook:
                        logs.append("Releasing warm sd-server.exe VRAM before PyTorch LoRA training...")
                        self._update_job(job_id, log_tail="\n".join(logs[-18:]))
                        before_local_gpu_hook()

                    cmd = [
                        trainer_py,
                        WORKER_SCRIPT,
                        "--dataset-dir", dataset_dir,
                        "--manifest", manifest_path,
                        "--output-path", out_file,
                        "--ssd-cache-dir", SSD_DIFFUSERS_CACHE_DIR,
                        "--trigger-word", lib["trigger_word"],
                        "--rank", str(rank),
                        "--alpha", str(rank),
                        "--steps", str(steps),
                        "--lr", str(lr),
                        "--resolution", str(res),
                        "--device", device,
                        "--min-snr-gamma", str(min_snr_gamma),
                        "--loraplus-ratio", str(loraplus_ratio),
                    ]
                    if logit_normal:
                        cmd.append("--logit-normal")
                    if blora:
                        cmd.append("--blora")
                    if curriculum:
                        cmd.append("--curriculum")
                    if chosen_ckpt and os.path.isfile(chosen_ckpt):
                        cmd += ["--base-checkpoint", chosen_ckpt]
                    logs.append(f"Trainer runtime: {trainer_py} (torch {trainer_torch}, CUDA={trainer_cuda or 'CPU'})")
                    self._update_job(job_id, log_tail="\n".join(logs[-18:]))

                creationflags = 0
                if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
                    creationflags = subprocess.CREATE_NO_WINDOW

                run_env = os.environ.copy()
                run_env["PYTHONIOENCODING"] = "utf-8"
                run_env["PYTHONUTF8"] = "1"
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    env=run_env,
                    creationflags=creationflags,
                )
                self._active_procs[job_id] = proc
                self._update_job(job_id, status="running")

                done_ok = False
                last_loss_val = 0.0
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    line = raw_line.strip()
                    if not line:
                        continue
                    if line.startswith("{") and line.endswith("}"):
                        try:
                            ev = json.loads(line)
                            etype = ev.get("event")
                            if etype == "status":
                                logs.append(f"[{ev.get('stage','info')}] {ev.get('message','')}")
                                self._update_job(job_id, log_tail="\n".join(logs[-18:]))
                            elif etype == "step":
                                st = int(ev.get("step", 0))
                                tot = max(1, int(ev.get("total", steps)))
                                loss_v = float(ev.get("ema_loss", ev.get("loss", 0.0)))
                                last_loss_val = loss_v
                                eta_s = float(ev.get("eta_s", 0.0))
                                logs.append(
                                    f"step {st}/{tot} | loss={ev.get('loss')} (ema={loss_v}) | {ev.get('sec_per_step')}s/it | ETA {eta_s}s"
                                )
                                self._update_job(
                                    job_id,
                                    current_step=st,
                                    total_steps=tot,
                                    progress=round(min(0.99, st / tot), 4),
                                    loss=loss_v,
                                    eta_s=eta_s,
                                    log_tail="\n".join(logs[-18:]),
                                )
                            elif etype == "done":
                                done_ok = True
                                logs.append(
                                    f"DONE! Saved {ev.get('filename')} ({ev.get('size_mb')} MB, {ev.get('layers_saved')} layers, loss={ev.get('final_loss')}) in {ev.get('elapsed_s')}s"
                                )
                                self._update_job(
                                    job_id,
                                    status="completed",
                                    progress=1.0,
                                    current_step=steps,
                                    loss=float(ev.get("final_loss", 0.0)),
                                    eta_s=0.0,
                                    output_lora_path=str(ev.get("output_path", out_file)),
                                    log_tail="\n".join(logs[-18:]),
                                    finished_at=time.time(),
                                )
                            elif etype == "error":
                                err_msg = str(ev.get("message", "Unknown trainer error"))
                                logs.append(f"ERROR: {err_msg}")
                                self._update_job(
                                    job_id,
                                    status="failed",
                                    error=err_msg[:500],
                                    log_tail="\n".join(logs[-18:]),
                                    finished_at=time.time(),
                                )
                            continue
                        except json.JSONDecodeError:
                            pass

                    # Parse live Modal L4 step progress lines too!
                    m_st = _modal_step_re.search(line)
                    if m_st:
                        st = int(m_st.group(1))
                        tot = max(1, int(m_st.group(2)))
                        loss_v = float(m_st.group(4) or m_st.group(3))
                        last_loss_val = loss_v
                        eta_s = float(m_st.group(5)) if m_st.group(5) else 0.0
                        logs.append(line[:240])
                        self._update_job(
                            job_id,
                            current_step=st,
                            total_steps=tot,
                            progress=round(min(0.99, st / tot), 4),
                            loss=loss_v,
                            eta_s=eta_s,
                            log_tail="\n".join(logs[-18:]),
                        )
                        continue

                    if line.startswith("DONE:") and os.path.isfile(out_file):
                        done_ok = True
                        logs.append(line[:240])
                        self._update_job(
                            job_id,
                            status="completed",
                            progress=1.0,
                            current_step=steps,
                            loss=last_loss_val,
                            eta_s=0.0,
                            output_lora_path=out_file,
                            log_tail="\n".join(logs[-18:]),
                            finished_at=time.time(),
                        )
                        continue

                    logs.append(line[:240])
                    self._update_job(job_id, log_tail="\n".join(logs[-18:]))

                rc = proc.wait()
                if not done_ok:
                    cur_job = self.get_job(job_id) or {}
                    if cur_job.get("status") not in ("failed", "cancelled", "completed"):
                        self._update_job(
                            job_id,
                            status="completed" if rc == 0 and os.path.isfile(out_file) else "failed",
                            progress=1.0 if rc == 0 else cur_job.get("progress", 0.0),
                            error="" if rc == 0 else f"Worker exited with code {rc}",
                            log_tail="\n".join(logs[-18:]),
                            finished_at=time.time(),
                        )
            except Exception as exc:
                logs.append(f"EXCEPTION: {exc}")
                self._update_job(
                    job_id,
                    status="failed",
                    error=str(exc)[:400],
                    log_tail="\n".join(logs[-18:]),
                    finished_at=time.time(),
                )
            finally:
                self._active_procs.pop(job_id, None)

        threading.Thread(target=_runner, name=f"jinxai-lora-train-{job_id}", daemon=True).start()
        return self.get_job(job_id) or {"job_id": job_id}


lora_studio = LoRAStudioManager()
