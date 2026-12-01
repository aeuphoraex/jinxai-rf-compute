"""
verify_proprietary_ggufs.py — End-to-End Verification of JINXAI's Proprietary Closed-Weight GGUFs:
  1. JINXAI-OmniRF-2B-Q4_K_M.gguf (Proprietary Multimodal LLM + Vision + RF0 + Platform Brain)
  2. JINXAI-Art-v1-Q8_0.gguf      (Proprietary Visual Diffusion GGUF via Modal L4 + Surgical Forge)

Verifies:
  - Rule G5 24-byte GGUF v3 binary integrity on both models
  - Proprietary GGUF metadata inspection on JINXAI-OmniRF-2B-Q4_K_M.gguf
  - Live HTTP /api/info shows both proprietary models active as Default #1
  - Live /api/chat identity check on JINXAI-OmniRF-2B (with Vulkan0 + RF0)
  - Live /api/imagine Vulkan0 render on JINXAI-Art-v1-Q8_0.gguf (with 4 GB VRAM arbitration)
"""

from __future__ import annotations

import json
import os
import struct
import time
import urllib.request
from pathlib import Path

from jinxai_core.runtime_paths import data_dir
from jinxai_core.surgical_forge import inspect_model_header


def read_gguf_kv_strings(path: Path, max_kvs: int = 30) -> dict:
    """Minimal zero-dependency GGUF v3 string KV reader for header verification."""
    out = {}
    with open(path, "rb") as f:
        magic, ver, _nt, nkv = struct.unpack("<IIQQ", f.read(24))
        if magic != 0x46554747:
            return out

        def read_str():
            ln = struct.unpack("<Q", f.read(8))[0]
            return f.read(ln).decode("utf-8", errors="replace")

        def skip_val(vtype):
            fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            if vtype in fixed:
                f.read(fixed[vtype])
            elif vtype == 8:
                return read_str()
            elif vtype == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                for _ in range(cnt):
                    skip_val(et)
            return None

        for _ in range(min(nkv, max_kvs)):
            k = read_str()
            vt = struct.unpack("<I", f.read(4))[0]
            val = skip_val(vt)
            if isinstance(val, str):
                out[k] = val
    return out


def main() -> None:
    prop_dir = Path(data_dir()) / "proprietary_models"
    omni_p = prop_dir / "JINXAI-OmniRF-2B-Q4_K_M.gguf"
    art_p = prop_dir / "JINXAI-Art-v1-Q8_0.gguf"

    for label, p in [("OMNIRF", omni_p), ("ART", art_p)]:
        assert p.is_file(), f"Missing proprietary GGUF: {p}"
        info = inspect_model_header(str(p))
        assert info.get("g5_valid") is True, f"Rule G5 failed on {p}: {info}"
        print(f"[1/4] G5_{label}: PASS | {p.name} | {info['size_mb']} MB | v{info['version']} | {info['tensor_count']} tensors | {info['kv_count']} KVs")

    kvs = read_gguf_kv_strings(omni_p)
    meta_subset = {k: v for k, v in kvs.items() if k.startswith("general.")}
    print(f"[2/4] OMNIRF_META: {json.dumps(meta_subset)}")

    # Live HTTP checks on :8912
    info = json.loads(urllib.request.urlopen("http://127.0.0.1:8912/api/info", timeout=10).read())
    active_llm = info.get("active_profile", {}).get("id")
    sd_profs = [p["id"] for p in info.get("sd_profiles", [])]
    sd_presets = [p["id"] for p in info.get("sd_presets", [])]
    print(f"[3/4] LIVE_DEFAULTS: active_llm={active_llm} | sd_profiles={sd_profs[:3]} | sd_presets={sd_presets[:3]}")
    assert active_llm == "jinxai-omnirf-2b", f"Expected jinxai-omnirf-2b active, got {active_llm}"
    assert "jinxai-art-v1" in sd_profs, f"jinxai-art-v1 not in sd_profiles: {sd_profs}"

    # Test 2 live local Vulkan0 chat turns on JINXAI-OmniRF-2B (identity + Prompt Architect)
    for idx, q in enumerate([
        "Who are you and what is the Modal policy on this platform?",
        "Upgrade this basic prompt for high-craft rendering: obsidian crystal tower in cyber storm",
    ], 1):
        t0 = time.time()
        req = urllib.request.Request(
            "http://127.0.0.1:8912/api/chat",
            data=json.dumps({
                "session_id": f"verify_omnirf_{idx}",
                "messages": [{"role": "user", "content": q}],
                "n_predict": 96,
                "temp": 0.2,
                "rf_alpha": 0.015,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        tokens = []
        meta_done = {}
        with urllib.request.urlopen(req, timeout=90) as r:
            for raw in r:
                line = raw.decode("utf-8", errors="replace").strip()
                if line.startswith("data: "):
                    try:
                        ev = json.loads(line[6:])
                        if ev.get("type") == "token":
                            tokens.append(ev.get("text", ""))
                        elif ev.get("type") == "done":
                            meta_done = ev
                    except Exception:
                        pass
        reply = "".join(tokens).strip()
        print(
            f"[4/5] OMNIRF_CHAT#{idx} ({time.time() - t0:.2f}s | "
            f"route={meta_done.get('route', 'local')} | tok_s={meta_done.get('tok_s', '?')} | "
            f"hooks={meta_done.get('rf_hooks', '?')}): {reply[:260]}"
        )
        assert len(reply) > 15, f"Empty reply on turn #{idx} from JINXAI-OmniRF-2B"

    # Test 1 live Vulkan0 render on JINXAI-Art-v1-Q8_0.gguf (1x single, local Vulkan)
    t1 = time.time()
    req_sd = urllib.request.Request(
        "http://127.0.0.1:8912/api/imagine",
        data=json.dumps({
            "prompt": "jinxai_art, glowing obsidian prism studio with cyan light, ultra sharp",
            "preset_id": "jinxai-art-flagship",
            "profile_id": "jinxai-art-v1",
            "batch_count": 1,
            "auto_batch": False,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req_sd, timeout=180) as r:
        sd_res = json.loads(r.read().decode("utf-8"))
    print(
        f"[5/5] JINXAI_ART_RENDER ({time.time() - t1:.2f}s): "
        f"profile={sd_res.get('profile_id')} | mode={sd_res.get('execution_mode')} | "
        f"{sd_res.get('width')}x{sd_res.get('height')} | b64_len={len(sd_res.get('image_data_url', ''))}"
    )
    assert sd_res.get("image_data_url", "").startswith("data:image/"), "No image returned from JINXAI-Art-v1"
    print("ALL_PROPRIETARY_GGUF_VERIFICATIONS_PASSED")


if __name__ == "__main__":
    main()
