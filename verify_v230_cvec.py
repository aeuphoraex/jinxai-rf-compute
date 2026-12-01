"""
verify_v230_cvec.py — Live End-to-End Verification for JINXAI v2.3.0:
  1. Trains a real RepE Control Vector (.gguf) locally via llama-cvector-generator.exe on Vulkan0 ($0).
  2. Hot-applies the Control Vector live into llama-rf-pipeline.exe via CVEC_SET (zero restart).
  3. Runs a live OpenAI /v1/chat/completions steered generation and measures tok/s.
  4. Cleanly clears CVEC back to unsteered base model.
"""

from __future__ import annotations

import json
import time
import urllib.request


def _get(path: str) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:8912{path}", timeout=15) as r:
        assert r.status == 200, f"GET {path} -> {r.status}"
        return json.loads(r.read().decode("utf-8"))


def _post(path: str, body: dict, timeout: int = 60) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:8912{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        assert r.status == 200, f"POST {path} -> {r.status}"
        return json.loads(r.read().decode("utf-8"))


def main() -> int:
    # 1. Status check
    st = _get("/api/cvec/status")
    assert st.get("cvec_generator_ready") is True, f"cvector-generator not ready: {st}"
    print(f"[1/4] CVEC_STATUS: ready=True | presets={list((st.get('presets') or {}).keys())}")

    # 2. Live zero-cloud local Control Vector training on GTX 1050 Ti Vulkan0
    t0 = time.perf_counter()
    res = _post("/api/cvec/train", {"name": "prompt_architect_live", "preset": "prompt_architect", "method": "mean"})
    job_id = res["job"]["job_id"]
    print(f"[2/4] CVEC_TRAIN: launched {job_id} on Vulkan0...")
    out_path = ""
    for _ in range(120):
        jobs = _get("/api/cvec/jobs").get("jobs") or []
        j = next((x for x in jobs if x["job_id"] == job_id), None)
        if j and j["status"] in ("completed", "failed"):
            assert j["status"] == "completed", f"CVec training failed: {j}"
            out_path = j["output_path"]
            break
        time.sleep(1.0)
    assert out_path, "CVec training timed out"
    train_s = time.perf_counter() - t0
    print(f"      CVEC_TRAINED in {train_s:.1f}s -> {out_path}")

    # 3. Live hot-swap CVEC_SET (zero restart!) + steered inference benchmark
    ap = _post("/api/llm/cvec", {"path": out_path, "scale": 0.75, "il_start": 8, "il_end": 22})
    assert ap.get("ok") and ap.get("layers", 0) > 0, f"CVEC_SET failed: {ap}"
    print(f"[3/4] CVEC_HOT_APPLY: layers={ap['layers']} [{ap['il_start']}..{ap['il_end']}] @ scale={ap['scale']} (ZERO RESTART!)")

    chat = _post("/v1/chat/completions", {
        "messages": [{"role": "user", "content": "Write a 20-word cinematic visual prompt for a glowing quantum crystal."}],
        "max_tokens": 48,
        "temperature": 0.6,
    }, timeout=60)
    txt = chat["choices"][0]["message"]["content"].strip()
    tele = chat.get("jinxai_telemetry") or {}
    print(f"      STEERED_OUT ({tele.get('tok_s')} tok/s, hooks={tele.get('hooks_fired')}): {txt[:140]}")

    # 4. Cleanly clear CVEC back to base
    clr = _post("/api/llm/cvec", {"path": "", "scale": 0.0})
    assert clr.get("ok"), f"CVEC clear failed: {clr}"
    print("[4/4] CVEC_CLEAR: OK -> restored base unsteered weights")
    print("ALL_V230_CVEC_AND_HOTSWAP_TESTS_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
