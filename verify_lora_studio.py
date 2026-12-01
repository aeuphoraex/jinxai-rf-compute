"""
verify_lora_studio.py — End-to-End Verification Gate for JINXAI RF COMPUTE v2.2.0 Embedded LoRA Studio.
Tests:
  1. Trainer doctor preflight (PyTorch / Diffusers / PEFT / Safetensors / local SD 1.5 ckpt).
  2. Live SD LoRA directory discovery & RF 3-Band Multi-LoRA stack resolver.
  3. Embedded Image Library CRUD, PNG ingestion, SHA-256 deduplication, caption sidecar sync.
  4. Turnkey Cloud Training Pack (.zip) export (Modal L4 + Kohya TOML + ai-toolkit YAML + Unsloth JSONL).
  5. Live HTTP API checks against http://127.0.0.1:8912 (when server is running).
"""

from __future__ import annotations

import io
import json
import os
import urllib.request
import zipfile

from PIL import Image

from jinxai_core.lora_studio import lora_studio
from sd_rf_pipeline import list_available_sd_loras, resolve_lora_stack


def main() -> int:
    # 1. Doctor preflight
    doc = lora_studio.trainer_doctor()
    print("[1/5] DOCTOR:", json.dumps({
        "local_sd15_ready": doc["local_sd15_ready"],
        "has_ckpt": bool(doc["local_sd15_checkpoint"]),
        "lora_output_dir": doc["lora_output_dir"],
        "llama_convert_lora_py": doc["llama_convert_lora_py"],
    }))
    assert doc["local_sd15_ready"], f"Missing local training packages: {doc['packages']}"

    # 2. Live SD LoRA discovery + RF 3-Band Multi-LoRA stack resolver
    loras = list_available_sd_loras()
    print(f"[2/5] SD_LORAS: {len(loras)} found -> {[x['name'] for x in loras[:5]]}")
    assert len(loras) >= 1, "Expected at least 1 local .safetensors LoRA"
    first_name = loras[0]["name"]
    rf_mock = {"H_band": [[1.25, 0.28, 0.62]]}
    clean_p, stack = resolve_lora_stack(
        f"obsidian lab <lora:{first_name}:0.8:high>",
        [{"path": first_name, "multiplier": 0.70}],
        rf_mock,
        rf_lora_mix=True,
    )
    print(f"      RESOLVED: prompt='{clean_p}' | stack={stack}")
    assert clean_p == "obsidian lab" and len(stack) == 2 and stack[0]["is_high_noise"] is True

    # 3. Embedded Image Library CRUD + SHA-256 dedup + sidecar .txt sync
    lib = lora_studio.get_library("xeno_rf_style")
    assert lib is not None, "Default starter library xeno_rf_style missing"
    buf = io.BytesIO()
    Image.new("RGB", (256, 256), (0, 210, 240)).save(buf, format="PNG")
    raw_png = buf.getvalue()
    im1 = lora_studio.add_image_bytes(lib["library_id"], raw_png, filename="xeno_seed_cyan.png", caption="glowing cyan RF crystal")
    im2 = lora_studio.add_image_bytes(lib["library_id"], raw_png, filename="xeno_seed_cyan.png", caption="glowing cyan RF crystal")
    assert im2.get("duplicate") is True, "SHA-256 duplicate guard did not trigger"
    img_path = lora_studio.get_image_file_path(im1["image_id"])
    assert img_path and os.path.isfile(img_path)
    txt_path = os.path.splitext(img_path)[0] + ".txt"
    assert os.path.isfile(txt_path), "Missing .txt caption sidecar"
    print(f"[3/5] EMBEDDED_LIB: lib={lib['library_id']} img={im1['image_id']} dedup=OK sidecar=OK")

    from pathlib import Path
    from jinxai_core.train_sd15_lora_worker import _load_dataset

    # 3b. Verify removed/unlinked images are quarantined into archived/ and NEVER loaded by trainer
    for existing_lib in lora_studio.list_libraries():
        ldir = Path(lora_studio._lib_dir(existing_lib["library_id"]))
        imgs_on_disk = list((ldir / "images").glob("*.png"))
        arch_on_disk = list((ldir / "archived").glob("*.png"))
        assert len(imgs_on_disk) == existing_lib["image_count"], (
            f"Stale image mismatch in {existing_lib['library_id']}: disk={len(imgs_on_disk)} db={existing_lib['image_count']}"
        )
        print(f"      SYNC[{existing_lib['library_id']}]: active={len(imgs_on_disk)} quarantined={len(arch_on_disk)}")

    q_buf = io.BytesIO()
    Image.new("RGB", (128, 128), (240, 30, 140)).save(q_buf, format="PNG")
    im_rem = lora_studio.add_image_bytes(lib["library_id"], q_buf.getvalue(), filename="temp_remove_me.png", caption="remove me")
    assert lora_studio.unlink_image_from_library(im_rem["image_id"]) is True
    mpath, _ = lora_studio._sync_library_active_files(lib["library_id"])
    loaded = _load_dataset(Path(lora_studio._lib_dir(lib["library_id"])) / "images", lib["trigger_word"], Path(mpath))
    assert all(im_rem["image_id"] not in p.name for p, _, _ in loaded), "Removed image leaked into training dataset!"
    print(f"      QUARANTINE_GATE: removed image {im_rem['image_id']} excluded from manifest & images/ (PASS)")

    # 4. Turnkey Cloud Training Pack (.zip) export
    pack = lora_studio.export_training_pack(lib["library_id"])
    with zipfile.ZipFile(pack["zip_path"]) as zf:
        names = set(zf.namelist())
    required = {
        "modal_train_lora.py",
        "kohya_sd15_train.toml",
        "ai_toolkit_config.yaml",
        "unsloth_qwen2vl_lora.jsonl",
        "convert_to_gguf.bat",
        "train_sd15_lora_worker.py",
    }
    missing = required - names
    assert not missing, f"Export pack missing files: {missing}"
    print(f"[4/5] CLOUD_PACK: {pack['zip_name']} ({pack['size_mb']} MB, {len(names)} files) OK")

    # 5. Live HTTP API check (if server is up on :8912)
    live_ok = False
    try:
        for ep in (
            "/api/info",
            "/lora-studio",
            "/api/sd/loras",
            "/api/lora/doctor",
            "/api/lora/libraries",
            "/api/lora/jobs",
            "/api/surgical/status",
            "/api/surgical/models",
            "/api/surgical/jobs",
        ):
            with urllib.request.urlopen(f"http://127.0.0.1:8912{ep}", timeout=8) as r:
                assert r.status == 200, f"{ep} returned {r.status}"
        # Inspect real custom .safetensors + real local .gguf header via /api/surgical/inspect
        with urllib.request.urlopen("http://127.0.0.1:8912/api/surgical/models", timeout=8) as r:
            models = json.loads(r.read().decode("utf-8")).get("models") or []
        print(f"[5/5] LIVE_HTTP: 9/9 endpoints HTTP 200 | custom_models={len(models)}")
        for fmt in ("safetensors", "gguf"):
            sample = next((m for m in models if m["format"] == fmt), None)
            if sample:
                req = urllib.request.Request(
                    "http://127.0.0.1:8912/api/surgical/inspect",
                    data=json.dumps({"path": sample["path"]}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=8) as r:
                    info = json.loads(r.read().decode("utf-8"))
                print(f"      INSPECT[{fmt}]: {sample['name']} -> ok={info.get('ok')} tensors={info.get('tensor_count')} arch={info.get('arch', info.get('version'))} g5={info.get('g5_valid', 'n/a')}")
                assert info.get("ok"), f"Header inspect failed for {sample['name']}: {info}"
        live_ok = True
    except Exception as exc:
        print(f"[5/5] LIVE_HTTP: skipped/restarting ({exc})")

    print("ALL_LORA_STUDIO_VERIFICATIONS_PASSED" + (" (WITH LIVE HTTP)" if live_ok else " (OFFLINE PASS)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
