"""
verify_warm_autobatch.py — Verifies JINXAI v2.2.3 Warm Auto-Batch Variant Generation live on :8912.
  Run 1 (Cold or Warm): sends /api/imagine with auto_batch=True
  Run 2 (Guaranteed Warm): sends /api/imagine with auto_batch=True -> must auto-emit >= 2 fast variants!
"""

from __future__ import annotations

import json
import urllib.request


def _imagine(payload: dict) -> dict:
    req = urllib.request.Request(
        "http://127.0.0.1:8912/api/imagine",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=240) as r:
        assert r.status == 200, f"HTTP {r.status}"
        return json.loads(r.read().decode("utf-8"))


def main() -> int:
    prompt = "obsidian cyberpunk crystal lattice glowing cyan, studio lighting"
    print("[1/2] Triggering Run 1 (auto_batch=True, Turbo 1-step 512x512)...")
    r1 = _imagine({"prompt": prompt, "preset_id": "turbo-fast", "auto_batch": True})
    print(
        f"      Run 1: mode={r1.get('execution_mode')} was_warm={r1.get('was_warm')} "
        f"batch_count={r1.get('batch_count')} total={r1.get('elapsed_ms')}ms "
        f"ms/img={r1.get('ms_per_image')}ms"
    )

    print("[2/2] Triggering Run 2 (Guaranteed Warm, auto_batch=True, Turbo 1-step 512x512)...")
    r2 = _imagine({"prompt": prompt, "preset_id": "turbo-fast", "auto_batch": True})
    print(
        f"      Run 2: mode={r2.get('execution_mode')} was_warm={r2.get('was_warm')} "
        f"auto_batched={r2.get('auto_batched')} batch_count={r2.get('batch_count')} "
        f"total={r2.get('elapsed_ms')}ms ms/img={r2.get('ms_per_image')}ms"
    )
    assert r2.get("was_warm") is True, "Run 2 should have detected warm sd-server"
    assert r2.get("batch_count", 0) >= 2, f"Expected >=2 warm auto-batched variants, got {r2.get('batch_count')}"
    assert len(r2.get("images") or []) == r2.get("batch_count")
    print("WARM_AUTOBATCH_VERIFICATION_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
