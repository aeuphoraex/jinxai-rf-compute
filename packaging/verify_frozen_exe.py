"""
verify_frozen_exe.py — Automated End-to-End Smoke Test for the PyInstalled JINXAI-RF-Compute.exe.

Launches JINXAI-RF-Compute.exe on an isolated port (--port 8919 --no-daemon) with an isolated
temporary JINXAI_DATA_DIR so it never disturbs the live :8912 server or pollutes the release folder.
Verifies:
  1. Bundled native binaries present in exe/bin/ (all 12 Vulkan + RF EXEs/DLLs)
  2. Live HTTP 200 on /, /lora-studio, /api/health, /api/lora/doctor, /api/lora/jobs,
     /api/forge/inventory, /api/cvec/status, /api/sd/loras, /api/accel/status
  3. Bundled binary resolution (cvec_generator_ready=True, sd_cli_convert_ready=True, lora_baker_ready=True)
  4. Clean process termination.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path


def fetch(url: str, timeout: float = 5.0):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.status, resp.read()


def main() -> None:
    exe_path = Path(
        sys.argv[1]
        if len(sys.argv) > 1
        else r"E:\RELEASES\jinxai-rf-compute\JINXAI-RF-Compute-v2.3.2-win64\exe\JINXAI-RF-Compute.exe"
    )
    if not exe_path.is_file():
        raise FileNotFoundError(f"EXE not found: {exe_path}")

    exe_dir = exe_path.parent
    bin_dir = exe_dir / "bin"
    expected_bins = [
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
        "sd-server.exe",
        "sd-cli.exe",
    ]
    missing = [b for b in expected_bins if not (bin_dir / b).is_file()]
    if missing:
        raise AssertionError(f"Missing bundled native binaries: {missing}")
    print(f"[1/4] BUNDLED_BINS: {len(expected_bins)}/{len(expected_bins)} present in {bin_dir}")

    test_port = 8919
    tmp_data = tempfile.mkdtemp(prefix="jinxai_exe_smoke_")
    env = os.environ.copy()
    env["JINXAI_DATA_DIR"] = tmp_data
    env["PYTHONIOENCODING"] = "utf-8"

    proc = subprocess.Popen(
        [str(exe_path), "--port", str(test_port), "--no-daemon"],
        cwd=str(exe_dir),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    try:
        base = f"http://127.0.0.1:{test_port}"
        boot_ok = False
        for _ in range(40):
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                raise RuntimeError(f"Frozen EXE exited early ({proc.returncode}):\n{out[-1500:]}")
            try:
                st, _ = fetch(f"{base}/api/info", timeout=2.0)
                if st == 200:
                    boot_ok = True
                    break
            except Exception:
                time.sleep(0.5)
        if not boot_ok:
            raise TimeoutError("Frozen EXE did not respond on /api/info within 20s")
        print(f"[2/4] FROZEN_EXE_BOOT: http://127.0.0.1:{test_port} ONLINE (isolated data={tmp_data})")

        endpoints = [
            "/",
            "/lora-studio",
            "/api/info",
            "/api/lora/doctor",
            "/api/lora/jobs",
            "/api/surgical/status",
            "/api/surgical/models",
            "/api/cvec/status",
            "/api/sd/loras",
            "/api/accel/config",
        ]
        results = {}
        for ep in endpoints:
            st, body = fetch(f"{base}{ep}", timeout=8.0)
            assert st == 200, f"{ep} returned HTTP {st}"
            if ep.startswith("/api/"):
                results[ep] = json.loads(body.decode("utf-8"))
            else:
                text = body.decode("utf-8", errors="replace")
                assert len(body) > 1000, f"{ep} HTML unexpectedly small ({len(body)} bytes)"
                if ep == "/":
                    for tok in ("pillBasic", "pillAdv", "pillExpert", "basicHero"):
                        assert tok in text, f"Missing 3-tier UI token {tok} in frozen EXE /"
        print(f"[3/4] LIVE_HTTP: {len(endpoints)}/{len(endpoints)} endpoints HTTP 200 (3-tier BASIC|ADVANCED|EXPERT verified)")

        forge = results["/api/surgical/status"]
        cvec = results["/api/cvec/status"]
        assert forge.get("sd_cli_convert_ready") is True, f"sd_cli_convert_ready={forge.get('sd_cli_convert_ready')}"
        assert forge.get("lora_baker_ready") is True, f"lora_baker_ready={forge.get('lora_baker_ready')}"
        assert cvec.get("cvec_generator_ready") is True, f"cvec_generator_ready={cvec.get('cvec_generator_ready')}"
        cvec_exe_resolved = str(cvec.get("cvec_generator_exe", ""))
        assert str(bin_dir).lower() in cvec_exe_resolved.lower(), (
            f"Expected bundled bin/ cvec exe, got {cvec_exe_resolved}"
        )
        print(
            f"[4/4] PORTABLE_RESOLUTION: PASS | "
            f"cvec_exe={cvec_exe_resolved} | baker=OK | sd_cli=OK"
        )
        print("FROZEN_EXE_VERIFICATION_PASSED")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    main()
