# JINXAI RF COMPUTE v2.0 MONOLITH — Throughput Maximization & Bottleneck-Avoidance Predictions

**Methodology:** Strict `predictive-software-engineering` (`arXiv:2507.09089` calibration prior, 5-field falsifiable Prediction Cards, measured baselines on `i5-4460 4C/4T + GTX 1050 Ti 4 GB Vulkan0 + F:\ HDD + TP-Link RT5370 + GCloud/cGPU`).  
**Objective:** Identify **every remaining serial stall, bandwidth wall, cold-reload penalty, and UI reflow bottleneck** across the monolithic stack and provide exact, falsifiable throughput predictions for eliminating them straight to output (`TTFT`, `tok/s`, `img/s`, and `agent-loop wall-clock`).

---

## 1. End-to-End Bottleneck Map (Measured Baselines → Predicted Post-Fix Output)

| # | Subsystem & Exact File | Current Measured Baseline | Root Bottleneck Mechanism | Fix to Maximize Direct Output | Predicted Result | Confidence `p` |
|---|---|---|---|---|---|---|
| **`P-THR-01`** | LLM Decode (`D:\llama.cpp\tools\rf-pipeline\rf-pipeline.cpp`) | **`7.60 tok/s`** (`Qwen2-VL-2B-Q4_K_M`, CPU DDR3-1600) | Memory-bandwidth wall: DDR3-1600 (`~17 GB/s`) vs GTX 1050 Ti GDDR5 (`112.1 GB/s`, **`6.6×` higher**) | Build `llama-rf-pipeline.exe` with `-DGGML_VULKAN=ON`, offload `-ngl 28` + Flash Attention + `Q8_0` KV cache (`1.12 GB` VRAM) + auto-evict `sd-server` when idle | **`28–42 tok/s`** (`3.7×–5.5×` decode speedup) with `cb_eval` still active | **`0.80`** |
| **`P-THR-02`** | Multi-Turn Prefill (`rf-pipeline.cpp --daemon`) | **`~6.5–18 s` TTFT** on turns 2–10 | Full KV-cache clear on every `CHAT` command re-prefills system + Memory OS + history from token `0` | Longest-Common-Prefix KV reuse (`llama_memory_seq_rm(mem, 0, lcp, -1)`) | **`>= 65%` TTFT reduction** (`6.5 s → < 1.8 s`) on turns 2–10 | **`0.88`** |
| **`P-THR-03`** | Vision Encode (`jinxai_server.py` → `libmtmd`) | **`24.97 s`** (`384×384`) / **`51.8 s`** (`512×512`) | Unresized images force CPU ViT to evaluate `256–1024` vision tokens before token 1 | Adaptive Pillow Lanczos pre-resize (`max_side=336` fast / `448` detail) before `libmtmd` | **`55%–70%` faster Vision TTFT** (`51.8 s → ~16 s`) | **`0.90`** |
| **`P-THR-04`** | First-Click `/imagine` (`sd_rf_pipeline.py`) | **`141.53 s`** cold boot (`9.87 s` warm repeat) | Cold sequential/random read of `2.0 GB` checkpoint from mechanical `F:\` HDD on first click | Stage active `2.0 GB` Turbo checkpoint on fastest SSD/NVMe + async background pre-warm of `sd-server.exe` at server boot | First-click `/imagine` drops **`141.5 s → < 12 s`** (`11.8×` faster) | **`0.92`** |
| **`P-THR-05`** | Multi-Agent / LATS (`jinxai_core/omni_engine.py`) | **`32.75 s`** 3-node DAG, `32.75 s` blank wait | Serial execution of LATS branches + non-streaming JSON HTTP response blocks until final node finishes | Parallel hybrid LATS (`Branch A` Local RF0 `||` `Branch B` Cloud GPU via `ThreadPoolExecutor`) + SSE per-node streaming straight to UI | **`>= 42%` lower wall-clock**, perceived TTFT **`32.7 s → < 2.5 s`** | **`0.82`** |
| **`P-THR-06`** | HTTP Probing & Local Server (`jinxai_server.py`, `cloud_accel.py`) | **`4.2–5.7 s`** `/api/accel/probe` | Sequential `urllib.request` probes (each down endpoint waits full timeout in series) + Werkzeug dev server | Parallel `ThreadPoolExecutor(4)` probes + persistent keep-alive HTTP client + `waitress` production WSGI server | **`>= 60%` faster `/api/accel/probe`** (`< 1.8 s` worst-case) | **`0.85`** |
| **`P-THR-07`** | Cloud GPU Failover (`jinxai_core/cloud_accel.py`) | Up to **`90 s`** timeout stall or repeated `HTTP 402` round-trip | Single `90 s` socket timeout for connect+stream AND no negative cache/circuit breaker on `402/503` providers | Split **`6 s` connect/TTFB timeout** + **`60 s` circuit breaker** caching known `402/503` providers to bypass dead hops at `0 ms` | Worst-case failover **`90 s → < 6 s`**; repeat clicks **`0 ms`** penalty | **`0.94`** |
| **`P-THR-08`** | WebUI Streaming Paint (`static/index.html`) | Synchronous reflow on every token + 60 FPS canvas always on | `bot.content.textContent = fullReply` + `scrollTop = scrollHeight` per token + continuous `rAF` wave canvas | Coalesce SSE token appends into 1 `requestAnimationFrame` flush + pause canvas/RF polling when `document.hidden` | **`>= 50%` lower browser main-thread CPU** during `80–150 tok/s` Cloud GPU bursts | **`0.85`** |

---

## 2. Falsifiable 5-Field Prediction Cards (`predictive-software-engineering`)

Every prediction below is seeded into `jinxai_data/jinxai_monolith.db` (`prediction_ledger`) and visible live in **ADVANCED → `GUARD+MCP` → `PREDICTIVE BRIER LEDGER`**.

### `P-THR-01` — Vulkan GPU Layer Offload + Q8_0 KV Cache for `llama-rf-pipeline.exe`
```text
PREDICT: Compiling llama-rf-pipeline.exe with -DGGML_VULKAN=ON and offloading Qwen2-VL-2B-Q4_K_M (-ngl 28,
         Q8_0 KV cache, Flash Attention) onto GTX 1050 Ti Vulkan0 increases decode speed from 7.60 tok/s
         to >= 28.0 tok/s while keeping ggml-rf cb_eval active (overhead <= 3%).
BY:      v2.1.0 Vulkan-LLM build
TEST:    llama-rf-pipeline.exe -m Qwen2-VL-2B-Q4_K_M.gguf -ngl 28 -fa 1 -ctk q8_0 -ctv q8_0 -n 64 --rf-alpha 0.015
FAILS IF: Measured decode < 28.0 tok/s OR VRAM exceeds 3,400 MiB OR cb_eval breaks under Vulkan backend.
SCORE:   [PENDING — p = 0.80]
```

### `P-THR-02` — Longest-Common-Prefix (LCP) KV-Cache Reuse in `--daemon`
```text
PREDICT: Retaining the common prefix in llama_memory across consecutive turns in rf-pipeline.cpp cuts
         turn-2..turn-10 prompt prefill latency (TTFT) by >= 65% compared to full KV clear.
BY:      v2.1.0 daemon update
TEST:    python bench_kv_prefix.py --turns 6 --compare-clear-vs-reuse
FAILS IF: Mean TTFT reduction on turns 2-6 is < 65% OR generated output diverges at temp=0 vs clean replay.
SCORE:   [PENDING — p = 0.88]
```

### `P-THR-03` — Adaptive Pre-Resize Before `libmtmd` Vision Encode
```text
PREDICT: Pre-resizing uploaded images to max_side=336px (Lanczos) in jinxai_server.py cuts 512x512
         SD->Qwen2-VL Vision prefill latency from 51.8 s to <= 20.0 s (>= 61% speedup) with >= 90%
         semantic agreement on a 10-image object-identification check.
BY:      v2.0.2 quick-win sprint
TEST:    python verify_sd.py (measure prompt_ms on 512x512 closed-loop image)
FAILS IF: Vision prefill > 20.0 s OR Qwen2-VL fails to identify primary subject on >= 2/10 test images.
SCORE:   [PENDING — p = 0.90]
```

### `P-THR-04` — SSD Staging + Async Background `sd-server.exe` Pre-Warm
```text
PREDICT: Copying sd15-fp16-turbosd-1step_baked.safetensors (2.0 GB) to SSD and spawning WarmSDServerManager
         asynchronously on jinxai_server.py boot reduces first-user-click /imagine latency from 141.53 s
         to <= 12.0 s (11.8x speedup).
BY:      v2.0.2 quick-win sprint
TEST:    Boot jinxai_server.py, wait 25s background warmup, time first POST /api/imagine (turbo-fast 512x512).
FAILS IF: First-click /imagine exceeds 12.0 s OR background warmup blocks /api/info readiness beyond 5 s.
SCORE:   [PENDING — p = 0.92]
```

### `P-THR-05` — Parallel Hybrid LATS (Local RF0 || Cloud GPU) + SSE Node Streaming
```text
PREDICT: Running LATS Branch A (Local RF0) concurrently with Branch B (Cloud GPU) and streaming each node
         via SSE cuts 3-stage LATS wall-clock latency by >= 42% and cuts first visible output from 32.7 s
         to <= 2.5 s.
BY:      v2.1.0 omni-engine streaming sprint
TEST:    python bench_lats_parallel.py --runs 5 --compare-serial-vs-parallel
FAILS IF: Mean wall-clock speedup < 42% OR first SSE node event arrives after 2.5 s.
SCORE:   [PENDING — p = 0.82]
```

### `P-THR-06` — Parallel `/api/accel/probe` + Keep-Alive + Waitress WSGI
```text
PREDICT: Parallelizing probe_all() via ThreadPoolExecutor(4) and serving jinxai_server.py via waitress
         cuts worst-case /api/accel/probe latency from ~5.7 s to <= 1.8 s (>= 68% reduction) under
         concurrent SSE + RF polling traffic.
BY:      v2.0.2 quick-win sprint
TEST:    Measure 10 consecutive GET /api/accel/probe calls while polling /api/rf every 1s.
FAILS IF: p95 /api/accel/probe latency > 1.8 s.
SCORE:   [PENDING — p = 0.85]
```

### `P-THR-07` — 6-Second Cloud Connect/TTFB Timeout + 60s Circuit Breaker
```text
PREDICT: Splitting cloud connect/TTFB timeout to 6 s and adding a 60 s failure circuit breaker on HTTP
         402/503/timeout cuts worst-case failover latency from 90 s to <= 6 s and eliminates repeat
         cloud-error overhead to <= 1 ms on subsequent requests during cooldown.
BY:      v2.0.2 quick-win sprint
TEST:    Trigger 2 consecutive /api/imagine calls in gcloud_cgpu_first mode against an HTTP 402 provider;
         verify call 2 bypasses cloud in < 1 ms and renders on warm-sd-server in <= 12 s.
FAILS IF: Failover exceeds 6 s OR call 2 retries the tripped 402 provider before 60 s cooldown expires.
SCORE:   [PENDING — p = 0.94]
```

### `P-THR-08` — Coalesced `rAF` SSE DOM Batching + Background Tab Pause
```text
PREDICT: Coalescing incoming SSE tokens into a single requestAnimationFrame DOM flush and pausing the
         polar wave canvas + /api/rf polling when document.hidden is true cuts Chrome main-thread
         scripting time by >= 50% during 100 tok/s Cloud GPU streaming.
BY:      v2.0.2 quick-win sprint
TEST:    Chrome DevTools Performance trace (10 s burst at 100 tok/s) comparing per-token vs rAF-batched DOM.
FAILS IF: Scripting time reduction < 50% OR visual token latency increases by > 20 ms.
SCORE:   [PENDING — p = 0.85]
```

---

## 3. Recommended Execution Order (Highest Speedup per Engineering Hour)

1. **Tier 1 — Instant Pure-Python / JS Quick Wins (`~2 hours total`, `0` C++ rebuilds):**
   - `P-THR-07` (**6s Circuit Breaker** — eliminates `88s` HTTP 402 / dead-cloud stalls immediately!)
   - `P-THR-04` (**Async Background `sd-server` Pre-Warm** — first `/imagine` drops `141.5s → ~10s`!)
   - `P-THR-03` (**Adaptive `336px` Vision Pre-Resize** — Vision TTFT drops `51.8s → ~16s`!)
   - `P-THR-06` + `P-THR-08` (**Parallel Probes + `rAF` SSE Token Batching** — zero UI jank!)
2. **Tier 2 — Native C++ `llama.cpp` Throughput Multipliers (`~4–6 hours`, `3.7×–5.5×` LLM decode jump):**
   - `P-THR-02` (**LCP KV-Cache Reuse** in `rf-pipeline.cpp` — `65%+` multi-turn TTFT drop)
   - `P-THR-01` (**Vulkan `-DGGML_VULKAN=ON` build** of `llama-rf-pipeline.exe` — **`7.6 → 28–42 tok/s`** on your GTX 1050 Ti!)
3. **Tier 3 — Parallel Hybrid Local+Cloud AGI Loops (`~3 hours`):**
   - `P-THR-05` (**Parallel Hybrid LATS + SSE Node Streaming** — combines Local `RF0` + Cloud GPU concurrently!)

**Combined Predicted End-to-End Output Gain (All 8 Applied):**
- **Text Decode:** `7.60 tok/s` → **`28–42 tok/s` local** (or **`80–150 tok/s`** via GCloud/cGPU)
- **Multi-Turn TTFT:** `6.5–18 s` → **`< 1.8 s`**
- **Vision TTFT (`512×512`):** `51.8 s` → **`~16 s`**
- **First-Click `/imagine` (`512×512`):** `141.5 s` → **`~10 s`** (and **`< 3 s`** on Cloud Run L4 / Vertex Imagen 3)
- **Failover Penalty:** up to `90 s` → **`< 6 s` first hit / `0 ms` cached**
