# JINXAI RF COMPUTE — Complete End-to-End Bottleneck Audit (LLM + Vision + Stable Diffusion + RT5370 RF)

This audit covers **every measured and predicted bottleneck** across all six layers of the `JINXAI RF COMPUTE` stack on your exact hardware:
- **CPU:** Intel Core i5-4460 @ 3.20 GHz (4C/4T Haswell, AVX2/FMA/F16C, dual-channel DDR3-1600 `25.6 GB/s` peak / `~12–16 GB/s` sustained)
- **GPU:** NVIDIA GeForce GTX 1050 Ti (`4,218 MiB` total / `3,565 MiB` free VRAM, Pascal `112.1 GB/s` GDDR5, `int dot: 1`, **`fp16: 0`**, `warp size: 32`)
- **RF Hardware:** TP-Link / Ralink RT5370 (`Wi-Fi 2`, 1T1R 2.4 GHz, USB 2.0, Windows `wlanapi.dll`)

---

## Executive Bottleneck Matrix (Ranked by Real Wall-Clock Impact)

| Rank | Layer | Bottleneck | Exact Code Location | Measured / Predicted Cost | Fix & Predicted Gain |
|---|---|---|---|---|---|
| **1** | **VRAM Co-Residency** | **4 GiB VRAM OOM / WDDM Spill** if Vulkan LLM + `mmproj` (`1.93 GiB`) + FP16 SD 1.5 (`2.5 GiB`) run simultaneously (`4.43 GiB > 3.56 GiB` free) | `jinxai_server.py` + `sd_rf_pipeline.py` | **`4×–10×` cliff** or `VK_ERROR_OUT_OF_DEVICE_MEMORY` | Quantize SD UNet (`Q4_K`/`Q8_0` $\to$ `~1.1 GiB`) OR exclusive GPU VRAM lease between LLM & SD |
| **2** | **LLM Decode** | **DDR3 Bandwidth Wall** (CPU-only `build-rf-ninja`, `-ngl 0`) reading `935 MiB` weights per token at `~7.1 GB/s` | `rf-pipeline.cpp:626`, `jinxai_server.py:132` | **`131–151 ms/tok` (`6.6–7.6 tok/s`)** | Enable `-DGGML_VULKAN=ON -ngl 99` on GTX 1050 Ti $\to$ **`28–44 tok/s` (`4.0×–5.8×`)** |
| **3** | **Stable Diffusion** | **Cold `sd-cli.exe` Subprocess & 2 GB FP16 Checkpoint Reload** on every `/api/imagine` call | `sd_rf_pipeline.py:194` | **`3.5–9.0 s` wasted per image** (exceeds 2-step Turbo compute time!) | Keep SD model warm via persistent `sd-server` / daemon $\to$ **`3×–6×` faster end-to-end** |
| **4** | **Vision (`mtmd`)** | **CPU-Only ViT Vision Encoder** (`mctx_params.use_gpu = false`) running `677 MiB` projector on 4 Haswell cores | `rf-pipeline.cpp:803` | **`8,642 ms`** even for `128×128` PNG | Enable Vulkan GPU in `mtmd` (`use_gpu = true`) $\to$ **`1.6–2.5 s` (`3.5×–5.5×`)** |
| **5** | **LLM Multi-Turn** | **Full KV-Cache Wipe Every Turn** (`llama_memory_clear`) + dynamic RF telemetry placed in system prompt (busts prefix cache) | `rf-pipeline.cpp:445`, `jinxai_server.py:224` | Re-decodes `200–1,200` tokens every turn (`3.5–20 s` TTFT on CPU) | Move RF telemetry to latest user turn + longest-common-prefix KV reuse (`llama_memory_seq_rm`) $\to$ **`1.5×–3.5×` TTFT** |
| **6** | **GPU `cb_eval` Hook** | **Synchronous PCIe GPU→CPU→GPU Stall** inside `rf_eval_callback` once Vulkan is enabled (`tensor_get`/`set`) | `rf-pipeline.cpp:62-84` | `<0.05 ms` on CPU, but **`0.8–2.5 ms/tok` (`10–35%` loss)** on Vulkan | Fused Vulkan `subgroupAdd` compute shader reading `H_band[3][3]` via 36-byte push constants (`<0.015 ms`) |
| **7** | **SD Pascal FP16** | **Pascal (`GTX 1050 Ti`) has `fp16: 0`** (1/64th native FP16 rate; emulates FP16 in FP32) + 2 GB FP16 checkpoint bandwidth | `sd15-fp16-turbosd-1step_baked.safetensors` | `2×` weight traffic + FP16 conversion overhead | Use `Q8_0` / `Q4_K` quantized SD GGUF UNet (halves VRAM & bandwidth, leverages Pascal `int dot: 1`) |
| **8** | **RT5370 RF Rate** | **Windows `WlanScan` Full 11-Channel Sweep Latency** (`~2.1–3.8 s/sweep` = `0.3–0.45 Hz`) + `2 dB` RSSI quantization | `ggml-rf.cpp:397` (`WlanScan`) | Coarse `0.4 Hz` refresh; cannot track fast sub-second gestures | Elevated Npcap Monitor Mode (`WlanHelper mode monitor`) on fixed Ch 1/11 $\to$ **`10–60 Hz` (`25×–100×` faster RF rate)** |
| **9** | **CPU Codegen** | **MSVC + `GGML_OPENMP=OFF` + `171` Tensors Skipping `CPU_REPACK`** | `D:\llama.cpp\build-rf-ninja` | Leaves `12–25%` Haswell AVX2 decode speed on the table | Build with Clang 20 + `GGML_OPENMP=ON` + `Q4_0_4_8` repacked weights $\to$ **`8.5–9.6 tok/s` CPU** |
| **10** | **Sampler & IPC** | **CPU-Side Logit Download (`608 KB/tok`)** + per-turn sync `STATE` IPC + PNG temp disk round-trip | `llama-sampler.cpp:4440`, `jinxai_server.py:92,250` | `~0.2 ms/tok` PCIe logits copy on GPU; `~50 ms` disk image I/O | GPU `backend_apply` for `top_k(40)` (`1,900×` smaller transfer) + `mtmd_helper_bitmap_init_from_buf` |

---

## Detailed Layer-by-Layer Audit

### 1. Memory & VRAM Budget Audit (GTX 1050 Ti — `3,565 MiB` Free)
| Component | Resident Size | Safe Simultaneous Fit? |
|---|---|---|
| `Qwen2-VL-2B-Instruct-Q4_K_M` + `2048` F16 KV + compute | `~1,250 MiB` (`~1,050 MiB` with `Q8_0` KV) | Yes |
| `mmproj-Qwen2-VL-2B-Q8_0` | `~677 MiB` | Yes with LLM (`1.93 GiB` total) |
| `SD 1.5 FP16` (UNet + CLIP + VAE + Vulkan scratch) | `~2,350 – 2,800 MiB` | **NO alongside Vulkan LLM (`4.43 GiB > 3.56 GiB`)!** |
| `SD 1.5 Q4_K / Q8_0 GGUF` + VAE tiling | `~1,100 – 1,400 MiB` | **YES alongside Vulkan LLM (`~2.45 GiB < 3.56 GiB`)!** |

**Critical Operational Rule:** Until SD 1.5 is quantized or an explicit VRAM lease lock is added, **never offload both `Qwen2-VL + mmproj` and `SD 1.5 FP16` to Vulkan simultaneously** on a 4 GiB card. Keeping `Qwen2-VL` on CPU while `sd-cli` runs ephemerally on Vulkan (or swapping VRAM lease on demand) prevents silent WDDM shared-memory thrashing.

### 2. LLM Pipeline (`llama.cpp` + `ggml-rf`)
- **Measured `ggml-rf` overhead:** `51.7 ns` lock-free seqlock read (`<0.0001%` of token time) and `37.21 µs` for a `64×64×8` dual-rail RF matmul. **The RF physics backend itself is NOT a bottleneck on CPU.**
- **True LLM bottlenecks:**
  1. DDR3 bandwidth (`7.1 GB/s` achieved) vs GDDR5 (`112 GB/s` peak).
  2. `llama_memory_clear()` on every turn (`rf-pipeline.cpp:445`) forces full quadratic-attention history re-prefill.
  3. Placing `[LIVE RT5370 TELEMETRY]` in the system prompt (`jinxai_server.py:224`) changes token 40 on every turn, breaking KV-prefix caching even after prefix reuse is implemented.
  4. On Vulkan, `cb_eval` (`rf-pipeline.cpp:62-84`) will stall the GPU command queue every token unless moved to a Vulkan subgroup compute shader (`subgroupAdd`).

### 3. Vision Pipeline (`libmtmd`)
- `8.64 s` prefill for a `128×128` PNG is ~95% ViT CPU GEMM time (`mctx_params.use_gpu = false`).
- Secondary waste: `jinxai_server.py` encodes PNG to disk and `mtmd_helper_bitmap_init_from_file` re-reads and re-decodes it via `stb_image`.

### 4. Stable Diffusion Pipeline (`stable-diffusion.cpp` + `sd_rf_pipeline.py`)
- **Biggest latency sink:** Cold-starting `sd-cli.exe` reloads `2,034 MiB` from `F:\` + compiles/loads Vulkan pipelines on every image (`3.5–9 s`) whereas 2-step Turbo denoising on GTX 1050 Ti takes only `~1–2 s`.
- **Second sink:** `synthesize_rf_wave_field_png` runs `10 × 512 × 512` NumPy trig ops (`~150 ms`) + disk write + VAE encode (`~0.8 s`) when RF Wave-Field `img2img` is enabled. Generating at `256×256` (or directly in latent `64×64×4` space inside C++!) removes both the NumPy cost and the VAE encode pass completely.

### 5. RT5370 RF Hardware Layer (`ggml-rf.cpp`)
- `WlanScan` dwell across 11 channels takes `~2.1–3.8 s` (`~0.4 Hz`) and can experience transient empty BSS flushes when a second process (`rf_lab/server.py`) scans `Wi-Fi 2` simultaneously (guarded in `ggml-rf.cpp:443`, but still splits scan duty cycle).
- **Fix:** Stop duplicate scanners when running `jinxai_server.py` (single `ggml-rf` owner), and optionally add an elevated Npcap Monitor-Mode driver for `10–60 Hz` single-channel Radiotap frame capture.
