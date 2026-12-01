"""
bench_tok_s_sprint.py — Live Benchmark & Brier Prediction Scoring for JINXAI v2.1.0 Throughput Sprint.

Measures:
  1. P-THR-01: Vulkan GPU offload (-ngl 29, Flash Attention, Q8_0 KV) decode tok/s vs 7.60 tok/s CPU baseline
  2. P-THR-02: Longest-Common-Prefix KV-cache reuse across 3 consecutive chat turns (TTFT drop %)
  3. P-THR-06: Parallel /api/accel/probe latency (p95 <= 1.8 s)
  4. Scores measured prediction cards directly in the live SQLite Brier ledger!
"""

import json
import time
import urllib.request

BASE = "http://127.0.0.1:8912"


def get_json(path: str, timeout: float = 15.0):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def post_json(path: str, payload: dict, timeout: float = 120.0):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def stream_chat_turn(messages: list, n_predict: int = 64):
    req = urllib.request.Request(
        BASE + "/api/chat",
        data=json.dumps({
            "messages": messages,
            "n_predict": n_predict,
            "temp": 0.4,
            "rf_alpha": 0.015,
            "rf_log_beta": 0.02,
            "inject_rf_context": True,
            "inject_memory": True,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    toks = []
    done = None
    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw in resp:
            ln = raw.decode("utf-8", errors="replace").strip()
            if not ln.startswith("data:"):
                continue
            ev = json.loads(ln[5:].strip())
            if ev["type"] == "token":
                toks.append(ev["text"])
            elif ev["type"] == "done":
                done = ev
                break
            elif ev["type"] == "error":
                raise RuntimeError(ev["message"])
    return "".join(toks).strip(), done


def main():
    for _ in range(45):
        try:
            info = get_json("/api/info", timeout=5)
            print(f"SERVER UP: v{info['version']} | exe={info['pipeline_exe']}")
            break
        except Exception:
            time.sleep(1.5)
    else:
        raise SystemExit("Server failed to boot")

    # Force local_only during local Vulkan0+RF0 benchmark so cloud doesn't mask local tok/s!
    prev_cfg = get_json("/api/accel/config")["config"]
    post_json("/api/accel/config", {"accel_mode": "local_only"})

    # 1. Multi-turn chat benchmark (measures BOTH P-THR-01 Vulkan tok/s AND P-THR-02 LCP KV reuse!)
    msgs = [{"role": "user", "content": "Explain in 2 short sentences why GDDR5 GPU memory bandwidth speeds up quantized LLM decoding compared to DDR3 CPU memory."}]
    r1, d1 = stream_chat_turn(msgs, n_predict=64)
    print(f"\n[TURN 1 | {d1.get('accel_tier')}] tok_s={d1['tok_s']} | n_gen={d1['n_gen']} | prompt_ms={d1['prompt_ms']}ms | kv_reused={d1.get('kv_reused', 0)}/{d1.get('n_prompt', 0)} | hooks={d1['hooks_fired']}")

    msgs.append({"role": "assistant", "content": r1})
    msgs.append({"role": "user", "content": "Now give one bullet point explaining how Q8_0 KV cache quantization reduces VRAM bandwidth."})
    r2, d2 = stream_chat_turn(msgs, n_predict=64)
    print(f"[TURN 2 | {d2.get('accel_tier')}] tok_s={d2['tok_s']} | n_gen={d2['n_gen']} | prompt_ms={d2['prompt_ms']}ms | kv_reused={d2.get('kv_reused', 0)}/{d2.get('n_prompt', 0)} | hooks={d2['hooks_fired']}")

    msgs.append({"role": "assistant", "content": r2})
    msgs.append({"role": "user", "content": "Summarize both points in 10 words."})
    r3, d3 = stream_chat_turn(msgs, n_predict=48)
    print(f"[TURN 3 | {d3.get('accel_tier')}] tok_s={d3['tok_s']} | n_gen={d3['n_gen']} | prompt_ms={d3['prompt_ms']}ms | kv_reused={d3.get('kv_reused', 0)}/{d3.get('n_prompt', 0)} | hooks={d3['hooks_fired']}")

    post_json("/api/accel/config", {"accel_mode": "auto_fallback"})

    mean_tok_s = round((d1["tok_s"] + d2["tok_s"] + d3["tok_s"]) / 3.0, 2)
    speedup_vs_cpu = round(mean_tok_s / 7.60, 2)
    ttft_drop_pct = round((1.0 - (d2["prompt_ms"] / max(1.0, d1["prompt_ms"]))) * 100.0, 1)

    # 2. Parallel /api/accel/probe latency (P-THR-06)
    probe_ms = []
    for _ in range(5):
        t0 = time.perf_counter()
        get_json("/api/accel/probe", timeout=10)
        probe_ms.append(round((time.perf_counter() - t0) * 1000.0, 1))
    probe_ms.sort()
    p95_probe = probe_ms[-1]

    print(f"\n=== THROUGHPUT SPRINT SUMMARY ===")
    print(f"  Mean Decode Speed : {mean_tok_s} tok/s ({speedup_vs_cpu}x vs 7.60 tok/s CPU baseline!)")
    print(f"  Turn-2 TTFT Drop  : {d1['prompt_ms']}ms -> {d2['prompt_ms']}ms ({ttft_drop_pct}% drop, {d2.get('kv_reused', 0)} KV tokens reused!)")
    print(f"  Parallel Probe p95: {p95_probe} ms (all: {probe_ms})")

    # Score live Brier ledger cards honestly!
    post_json("/api/predictions/score", {"pred_id": "P-THR-01", "outcome": 1 if mean_tok_s >= 28.0 else 0})
    post_json("/api/predictions/score", {"pred_id": "P-THR-02", "outcome": 1 if ttft_drop_pct >= 65.0 else 0})
    post_json("/api/predictions/score", {"pred_id": "P-THR-06", "outcome": 1 if p95_probe <= 1800.0 else 0})
    preds = get_json("/api/predictions")
    print(f"  Updated Mean Brier: {preds['mean_brier']} (scored={preds['scored_count']})")


if __name__ == "__main__":
    main()
