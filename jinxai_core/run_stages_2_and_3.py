"""
run_stages_2_and_3.py — Hands-free Stage 2 (JINXAI-OmniRF-8B) -> Stage 3 (JINXAI-TE-v1) orchestrator.
Waits for Stage 1's distilled English-only corpus to finish downloading, then executes:
  - Stage 2: English-Only Vocab-Pruned JINXAI-OmniRF-8B training + Q4_K_M / Q3_K_M GGUF export on Modal A100-80GB
  - Stage 3: JINXAI-TE-v1 Cross-Modal Text Encoder training on Modal A100-80GB + local download
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROP = ROOT / "jinxai_data" / "proprietary_models"
S1_CORPUS = PROP / "jinxai_omnirf_8b_distilled.jsonl"
S1_TE = PROP / "jinxai_te_prompts.jsonl"


def main() -> None:
    print("[pipeline] Waiting for Stage 1 distilled datasets to land on disk...", flush=True)
    for _ in range(360):
        if S1_CORPUS.is_file() and S1_TE.is_file() and S1_CORPUS.stat().st_size > 10_000 and S1_TE.stat().st_size > 10_000:
            time.sleep(3)  # ensure modal volume get finished flushing
            break
        time.sleep(2)
    else:
        raise TimeoutError("Timed out waiting for Stage 1 outputs.")

    print(
        f"[pipeline] Stage 1 ready: corpus={S1_CORPUS.stat().st_size/1024:.1f} KB | "
        f"te_prompts={S1_TE.stat().st_size/1024:.1f} KB",
        flush=True,
    )

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"

    print("[pipeline] === STARTING STAGE 2: JINXAI-OmniRF-8B (Vocab-Pruned + Dual GGUF) ===", flush=True)
    subprocess.run(
        [sys.executable, "-m", "modal", "run", str(ROOT / "jinxai_core" / "modal_omnirf_8b_trainer.py"), "--download-compact"],
        cwd=str(ROOT),
        env=env,
        check=True,
    )

    print("[pipeline] === STARTING STAGE 3: JINXAI-TE-v1 (Cross-Modal Text Encoder) ===", flush=True)
    subprocess.run(
        [sys.executable, "-m", "modal", "run", str(ROOT / "jinxai_core" / "modal_jinxai_te_trainer.py")],
        cwd=str(ROOT),
        env=env,
        check=True,
    )
    print("ALL_3_STAGES_MANUFACTURED_SUCCESS", flush=True)


if __name__ == "__main__":
    main()
