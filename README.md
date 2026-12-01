# JINXAI RF-AI COMPUTE SYSTEM

**Native `llama.cpp` + Multimodal Vision (`mtmd`) + Live 2.4 GHz USB Wi-Fi RF Physics Backend (`ggml-rf`)**

`JINXAI RF-AI COMPUTE SYSTEM` adapts [llama.cpp](https://github.com/ggml-org/llama.cpp) at the C++ `ggml` backend, compute-graph callback (`cb_eval`), and native sampler (`llama_sampler_i`) layers to couple a real off-the-shelf USB Wi-Fi adapter (**TP-Link / Ralink RT5370**, `USB\VID_148F&PID_5370`) directly into local Vision-Language LLM inference — paired with a clean **Basic / Advanced** multimodal WebUI.

---

## Architecture

```mermaid
flowchart LR
    RF["TP-Link RT5370 USB Wi-Fi\n(Wi-Fi 2 · 2.4 GHz · Read-Only wlanapi.dll)"] --> BG["ggml-rf.dll\nLock-Free Seqlock (~52 ns)\nJacobi SVD · 3x3 H_band(t) · RF Entropy"]
    BG --> CB["llama_decode() cb_eval Hook\nNorm-Bounded 3-Band Residual Projection\nh' = g_log·h + α·P·H_band·Pᵀ·h"]
    BG --> SMP["llama_sampler_init_rf_physics()\nAnalog Log-RSSI Temp Coupling\n+ Whitened RF Multipath RNG"]
    IMG["Image Input (PNG/JPG/WEBP)\nClick · Drag-Drop · Ctrl+V"] --> MTMD["libmtmd (mmproj)\nQwen2-VL / Qwen2.5-VL\nM-RoPE Vision Chunks"]
    MTMD --> LLAMA["llama-rf-pipeline.exe --daemon\n(Hot GGUF in RAM · NDJSON Stream)"]
    CB --> LLAMA
    SMP --> LLAMA
    LLAMA --> WEB["JINXAI RF-AI COMPUTE SYSTEM WebUI\nBasic Chatbot | Advanced RF Deck\n(http://127.0.0.1:8912)"]
```

---

## WebUI Modes (`XENO-RF v2.0 MONOLITH`)

### Basic Mode (Default)
- Clean, consumer-ready multimodal chatbot interface with high-contrast dark-themed dropdowns (`color-scheme: dark`).
- Full Vision-Language image input via **+ IMG** button, **drag-and-drop**, or **clipboard paste (`Ctrl+V`)** with inline thumbnail previews.
- One-click **IMAGINE** Vulkan Stable Diffusion presets, **GCloud / cGPU Acceleration** switcher (`Auto Fallback` / `GCloud/cGPU First` / `Local Only`), and unified slash commands (`/imagine`, `/swarm`, `/lats`, `/dag`, `/code`, `/rag`, `/web`, `/remember`, `/skill`).

### Advanced Mode (Monolithic Seamless Do-All Command Deck)
Toggling **BASIC | ADVANCED** in the header opens all 13 `agentlist.top/en/` AI Agent categories inside one unified HUD (zero extra apps or databases):
- **Left Deck (`NEURAL` | `MEMORY` | `GUARD+MCP`):**
  - **NEURAL:** Live SVD & RF Log-Amp gauges, Hot VL Model switcher, **GCloud / cGPU Acceleration & Automatic Fallback** (auto-detects local `gcloud` SDK + Bearer identity/access tokens + OpenAI/SDAPI endpoints + local `:8765` GGUF fallback), and `cb_eval` RF sliders.
  - **MEMORY:** **Letta 3-Tier Core/Recall/Archival Memory OS**, **Graphiti Bitemporal Knowledge Graph** (auto-superseding facts), and **ChunkHound cAST Local Workspace RAG** (AST/Markdown SQLite FTS5).
  - **GUARD+MCP:** **NeMo/Coral Deterministic `Allow/Ask/Block` Guardrails** (Ethernet protection, delete lock, secret scrubber), **Coral Single Unified MCP JSON-RPC 2.0 Gateway (`/api/mcp`)**, and **Predictive Brier Calibration Ledger**.
- **Right Deck (`RF0+SD` | `AGENTS` | `TRACES`):**
  - **RF0+SD:** Live 13-channel RT5370 spectrum, `3×3 H_band(t)` matrix, detected emitters, and Warm Vulkan SD presets.
  - **AGENTS:** **Multi-Agent Swarm** (`Architect → Builder → Verifier`), **2-Branch LATS Reflexion**, **Cyclic Active-Inference RF0 DAG**, **Smolagents AST-Verified CodeAct Sandbox**, **Voyager/Coral Skill Forge**, and **Browser-Use Semantic DOM Reader**.
  - **TRACES:** **DeepSeek Harness `SessionEvent` Log + Spill Store + Session Fork/Branch** and **Langfuse-style OTel Trace Spans**.

---

## Verified Hardware Measurements & Honest Physics Boundaries

All measurements below were captured live on Windows 10/11 x64 (`Intel Core i5-4460 AVX2`, `NVIDIA GeForce GTX 1050 Ti Vulkan0`, **TP-Link / Ralink RT5370** on `Wi-Fi 2`, wired Ethernet untouched):

| Subsystem | Verified Measurement |
|---|---|
| Registered `ggml` device | `[0] RF0 \| TP-Link RT5370 RF Physics Engine` alongside `[1] CPU` |
| Lock-free seqlock snapshot read | **`51.7 ns/read`** (100,000 reads, zero mutex contention on token hot-path) |
| Dual-rail `GGML_OP_MUL_MAT` exactness ($\alpha=0$) | **`max_abs_err = 0.000e+00`** (`PASS`, IEEE-754 bit-exact) |
| Live RF-coupled `GGML_OP_MUL_MAT` ($\alpha=0.05$) | **`\|\|dY\|\|/\|\|Y\|\| = 0.00995`** in `37.21 µs/graph` (`64×64×8`) |
| LLM Decode A/B (`Qwen2-VL-2B-Q4_K_M`, CPU baseline) | `7.65 tok/s` (`cb_eval` OFF) vs `7.60 tok/s` (`cb_eval` ON, 65 hooks, `\|\|dh\|\|/\|\|h\|\|=0.01293` $\implies$ **`-0.7%` overhead**) |
| **LLM Decode (`v2.1.0` Vulkan0 + RF0 + FlashAttn + `Q8_0` KV + LCP Reuse)** | **`55.54 tok/s` peak / `46.50 tok/s` mean** on GTX 1050 Ti (**`7.31×` speedup** over CPU!) with live `cb_eval` active (`65` hooks), **`0.56 s` TTFT** (`258/453` KV tokens reused), `2,247 MiB` VRAM, **`1.02 s`** parallel probe `p95`, Mean Brier **`0.0249`** (`4/4` HIT) |
| Vision-Language (`libmtmd` + `mmproj-Q8_0`) | `128×128`: `6.90 s` prefill (`8.69 tok/s`) · `384×384`: `24.97 s` prefill (`6.99 tok/s`) |
| Stable Diffusion Vulkan × RT5370 (`sd-server.exe` + `sd-cli.exe` on GTX 1050 Ti) | Online by default with **5 one-click presets** (`Turbo 1-Step`, `RF Wave Art img2img`, `LCM 4-Step`, `384 Preview`, `High Detail`); persistent warm Vulkan daemon renders repeat `512×512` Turbo in **`9.87 s`** (`141.5 s` first cold HDD boot, CFG doubling guard `1.0 → 1.0`, `sd15-base` hot-swap `cfg 7.0 → 7.78`, `5.04 s` untiled VAE decode) |
| Closed-Loop `SD → Qwen2-VL Vision` | Generated `512×512` SD image fed straight into `Qwen2-VL` Vision + `cb_eval` (`51.8 s` ViT + `3.68 tok/s`) |

See full roofline optimization analysis, bottleneck audit, Single-EXE / Cloud roadmap, 13-category `agentlist.top` + AGI Evolution Plan, and MLOps/Creator Monetization Playbook:
- [`docs/TOK_S_OPTIMIZATION_PREDICTIONS.md`](docs/TOK_S_OPTIMIZATION_PREDICTIONS.md)
- [`docs/SYSTEM_BOTTLENECK_AUDIT.md`](docs/SYSTEM_BOTTLENECK_AUDIT.md)
- [`docs/SINGLE_EXE_AND_CLOUD_ROADMAP.md`](docs/SINGLE_EXE_AND_CLOUD_ROADMAP.md)
- [`docs/JINXAI_AGI_AGENT_EVOLUTION_PLAN.md`](docs/JINXAI_AGI_AGENT_EVOLUTION_PLAN.md)
- [`docs/JINXAI_MONETIZATION_AND_MLOPS_PLAYBOOK.md`](docs/JINXAI_MONETIZATION_AND_MLOPS_PLAYBOOK.md)
- [`docs/THROUGHPUT_BOTTLENECK_PREDICTIONS_V2.md`](docs/THROUGHPUT_BOTTLENECK_PREDICTIONS_V2.md)
- [`docs/JINXAI_NOVEL_TEXT_IMAGE_LORA_BLUEPRINT.md`](docs/JINXAI_NOVEL_TEXT_IMAGE_LORA_BLUEPRINT.md)

### Honest Hardware Limits (RT5370 1T1R)
- **What executes in real physics:** (1) Speed-of-light 3D room multipath wave superposition across ambient 2.4 GHz transmitters, (2) hardware analog logarithmic RSSI detection inside the RT5370 RF front-end ($\text{dBm} = 10\log_{10} P$, converting Beer-Lambert attenuation multiplication into analog log addition), and (3) real physical RF thermal/multipath + microsecond AP TSF timing jitter for entropy extraction.
- **What a single 1T1R RT5370 cannot do:** Active multi-antenna TX phase beamforming (requires $\ge 2$ coherent TX chains) or Windows NDIS per-subcarrier complex OFDM phase CSI ($\phi_k$).

---

## Repository Structure

```text
jinxai-rf-compute/
├── jinxai_server.py                 # Branded SSE streaming WebUI server (port 8912)
├── static/index.html                # Basic / Advanced multimodal Chatbot WebUI
├── launch_jinxai_rf_compute.bat     # Windows one-click launcher
├── verify_jinxai.py                 # Automated live VL vision + RT5370 SSE test
├── requirements.txt                 # Python dependencies (flask, numpy, pillow)
├── cpp/
│   ├── llama-cpp-rf.patch           # Clean git patch for upstream llama.cpp
│   ├── ggml-rf/                     # Native C++ ggml-rf backend (ggml-rf.h / .cpp / CMakeLists.txt)
│   └── tools-rf-pipeline/           # Native llama-rf-pipeline executable (mtmd + cb_eval + daemon)
└── rf_lab/                          # Standalone RF Physics Lab (Beer-Lambert Multiplier, SVD, RF Reservoir)
```

---

## Quickstart

### 1. Build `llama.cpp` with `-DGGML_RF=ON`
Apply `cpp/llama-cpp-rf.patch` and copy `cpp/ggml-rf/` and `cpp/tools-rf-pipeline/` into your `llama.cpp` checkout:

```powershell
# Inside your llama.cpp checkout:
Copy-Item cpp\ggml-rf\ggml-rf.h ggml\include\
New-Item -ItemType Directory -Force ggml\src\ggml-rf, tools\rf-pipeline
Copy-Item cpp\ggml-rf\ggml-rf.cpp, cpp\ggml-rf\CMakeLists.txt ggml\src\ggml-rf\
Copy-Item cpp\tools-rf-pipeline\* tools\rf-pipeline\
git apply cpp\llama-cpp-rf.patch

# Configure & build with MSVC + Ninja (x64):
cmake -S . -B build-rf-ninja -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DGGML_RF=ON -DGGML_OPENMP=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build build-rf-ninja --target llama-rf-pipeline -j 8
```

### 2. Run the JINXAI RF-AI COMPUTE SYSTEM WebUI
```powershell
pip install -r requirements.txt
# Optional environment overrides:
#   $env:JINXAI_RF_PIPELINE_EXE = "D:\llama.cpp\build-rf-ninja\bin\llama-rf-pipeline.exe"
#   $env:JINXAI_RF_MODEL        = "F:\models\Qwen2-VL-2B-Instruct-Q4_K_M.gguf"
#   $env:JINXAI_RF_MMPROJ       = "F:\models\mmproj-Qwen2-VL-2B-Instruct-Q8_0.gguf"
python jinxai_server.py
```
Open **http://127.0.0.1:8912** in your browser.

### 3. Run Automated Live Verification
```powershell
python verify_jinxai.py
```

---

## Network Safety Guarantee
`ggml-rf` and `rf_lab/rt5370_rf.py` invoke only read-only Windows Native Wi-Fi (`wlanapi.dll`: `WlanEnumInterfaces`, `WlanScan`, `WlanGetNetworkBssList`) strictly scoped to the USB 802.11n adapter (`Wi-Fi 2`). Wired Ethernet adapters, IP routing, and active connections are never touched.

## License
MIT — see [LICENSE](LICENSE).
