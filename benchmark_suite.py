"""
benchmark_suite.py — Comprehensive Live Benchmark Suite for JINXAI RF COMPUTE.

Measures real end-to-end performance across:
  1. Native C++ ggml-rf backend (--rf-bench: seqlock ns/read, dual-rail MUL_MAT exactness, RF-coupled us/graph)
  2. LLM Decode A/B: cb_eval OFF (alpha=0.0, beta=0.0) vs cb_eval ON (alpha=0.015, beta=0.02)
  3. Multimodal Vision-Language (Qwen2-VL + mmproj): 128x128 & 384x384 PNG prefill + decode
  4. Stable Diffusion Vulkan (sd-cli.exe on GTX 1050 Ti) x RT5370:
       - txt2img (2-step Turbo, 512x512, hardware RF entropy seed)
       - RF Wave-Field img2img (live 2.4 GHz interference init canvas -> 512x512)
       - Closed-loop SD -> Qwen2-VL Vision inspection
"""

from __future__ import annotations

import argparse
import base64
import json
import struct
import time
import urllib.request
import zlib

BASE = "http://127.0.0.1:8912"


def make_pattern_png(width: int, height: int) -> str:
    rows = []
    cx, cy, r2 = width // 2, height // 2, (width // 3) ** 2
    for y in range(height):
        row = bytearray([0])
        for x in range(width):
            if (x - cx) ** 2 + (y - cy) ** 2 <= r2:
                row.extend((235, 35, 35))
            else:
                row.extend((20, 65, 220))
        rows.append(bytes(row))
    raw = b"".join(rows)
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def run_chat_bench(prompt: str, n_predict: int, rf_alpha: float, rf_log_beta: float, images=None):
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "images": images or [],
        "n_predict": n_predict,
        "temp": 0.5,
        "rf_alpha": rf_alpha,
        "rf_log_beta": rf_log_beta,
        "inject_rf_context": True,
        "use_rf_rng": True,
    }
    req = urllib.request.Request(
        BASE + "/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft_ms = None
    tokens = []
    done_ev = None
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            ev = json.loads(line[5:].strip())
            if ev["type"] == "token":
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                tokens.append(ev["text"])
            elif ev["type"] == "done":
                done_ev = ev
                break
            elif ev["type"] == "error":
                raise RuntimeError(ev["message"])
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "reply": "".join(tokens).strip(),
        "ttft_ms": round(ttft_ms or wall_ms, 1),
        "wall_ms": round(wall_ms, 1),
        "done": done_ev,
    }


def run_sd_bench(prompt: str, preset_id: str, wave_init: bool):
    payload = {
        "prompt": prompt,
        "preset_id": preset_id,
        "use_rf_seed": True,
        "use_rf_wave_init": wave_init,
    }
    req = urllib.request.Request(
        BASE + "/api/imagine",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=240) as r:
        res = json.loads(r.read().decode("utf-8"))
    res["http_wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-sd", action="store_true")
    ap.add_argument("--only-sd", action="store_true")
    args = ap.parse_args()

    info = None
    for _ in range(45):
        try:
            with urllib.request.urlopen(BASE + "/api/info", timeout=10) as r:
                info = json.loads(r.read().decode("utf-8"))
                break
        except Exception:
            time.sleep(1.0)
    assert info is not None, "JINXAI RF COMPUTE server did not start on 127.0.0.1:8912"

    rf = info.get("rf") or {}
    print("=============================================================================")
    print(f"  JINXAI RF COMPUTE BENCHMARK  |  v{info.get('version')}  |  {info['active_profile']['name']}")
    print(f"  RF0: Sweep #{rf.get('sweep_seq')} | {rf.get('num_emitters')} emitters | peak {rf.get('primary_rssi_dbm')} dBm")
    print(f"  Vision: {info.get('vision_ready')} | Stable Diffusion: {info.get('sd_ready', False)}")
    print("=============================================================================")

    if not args.only_sd:
        prompt = "Explain why memory bandwidth limits single-token LLM decoding on DDR3 versus GDDR5 in 3 concise bullet points."

        # 1. LLM Baseline (cb_eval OFF: alpha=0, beta=0)
        b_off = run_chat_bench(prompt, n_predict=64, rf_alpha=0.0, rf_log_beta=0.0)
        d0 = b_off["done"]
        print(
            f"[LLM cb_eval OFF] prompt={d0['n_prompt']}t ({d0['prompt_ms']} ms) | "
            f"gen={d0['n_gen']}t @ {d0['tok_s']} tok/s | TTFT={b_off['ttft_ms']} ms | "
            f"hooks={d0['hooks_fired']} | ||dh||/||h||={d0['mean_rel_delta']}"
        )

        # 2. LLM RF-Coupled (cb_eval ON: alpha=0.015, beta=0.02)
        b_on = run_chat_bench(prompt, n_predict=64, rf_alpha=0.015, rf_log_beta=0.02)
        d1 = b_on["done"]
        overhead_pct = ((d0["tok_s"] - d1["tok_s"]) / d0["tok_s"] * 100.0) if d0["tok_s"] > 0 else 0.0
        print(
            f"[LLM cb_eval ON ] prompt={d1['n_prompt']}t ({d1['prompt_ms']} ms) | "
            f"gen={d1['n_gen']}t @ {d1['tok_s']} tok/s | TTFT={b_on['ttft_ms']} ms | "
            f"hooks={d1['hooks_fired']} | ||dh||/||h||={d1['mean_rel_delta']} | delta_tok_s={-overhead_pct:+.1f}%"
        )

        # 3. Vision-Language 128x128 & 384x384
        for sz in (128, 384):
            img = make_pattern_png(sz, sz)
            bv = run_chat_bench("State the shape and two colors in one short sentence.", n_predict=32, rf_alpha=0.015, rf_log_beta=0.02, images=[img])
            dv = bv["done"]
            print(
                f"[VL {sz}x{sz} + RF] prefill+ViT={dv['prompt_ms']} ms ({dv['n_prompt']} tok) | "
                f"gen={dv['n_gen']}t @ {dv['tok_s']} tok/s | hooks={dv['hooks_fired']} | reply=\"{bv['reply'][:70]}\""
            )

    if not args.skip_sd and info.get("sd_ready"):
        # 4A. SD 1.5 Turbo 1-Step txt2img + Physical RT5370 RF Entropy Seed
        sd1 = run_sd_bench(
            "glowing cyan electromagnetic waves in a futuristic physics lab, crisp detailed render",
            preset_id="turbo-fast",
            wave_init=False,
        )
        print(
            f"[SD Turbo 1-Step ] {sd1['width']}x{sd1['height']} ({sd1['steps']} step) | "
            f"sd_cli={sd1['elapsed_ms']} ms | wall={sd1['http_wall_ms']} ms | "
            f"RF seed={sd1['seed']} (0x{sd1['rf_entropy_hex']}) | CFG {sd1['base_cfg']}->{sd1['effective_cfg']}"
        )

        # 4B. SD 1.5 Turbo RF Wave-Field img2img
        sd2 = run_sd_bench(
            "abstract iridescent radio wave interference mandala, neon studio lighting",
            preset_id="rf-wave-art",
            wave_init=True,
        )
        print(
            f"[SD RF Wave-Field] {sd2['width']}x{sd2['height']} ({sd2['steps']} steps, img2img) | "
            f"sd_cli={sd2['elapsed_ms']} ms | wall={sd2['http_wall_ms']} ms | "
            f"RF seed={sd2['seed']} | RT5370 #{sd2['rf_sweep_seq']} ({sd2['rf_peak_dbm']} dBm)"
        )

        # 4C. Closed-Loop SD -> Qwen2-VL Vision
        bv2 = run_chat_bench(
            "In one concise sentence, describe the image generated by Stable Diffusion.",
            n_predict=40,
            rf_alpha=0.015,
            rf_log_beta=0.02,
            images=[sd1["image_data_url"]],
        )
        dv2 = bv2["done"]
        print(
            f"[Closed-Loop SD->VL] prefill={dv2['prompt_ms']} ms | gen={dv2['n_gen']}t @ {dv2['tok_s']} tok/s | "
            f"reply=\"{bv2['reply'][:90]}\""
        )


if __name__ == "__main__":
    main()
