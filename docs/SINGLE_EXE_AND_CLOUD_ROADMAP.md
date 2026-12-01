# JINXAI RF COMPUTE — Single-EXE Architecture, Brand Image Generator & Cloud Deployment Roadmap

This blueprint details **two engineering tracks** to evolve `JINXAI RF COMPUTE` from a local developer stack into:
1. A **single, self-contained Windows executable (`JINXAI-RF-Compute.exe`)** with zero Python/setup friction.
2. A **branded JINXAI Image Generator** (model + custom workflow/node pack) deployable on AI Art marketplaces (**Civitai, SeaArt, Tensor.Art, RunningHub**) and cloud GPU hosts (**RunPod, MimicPC, RunningHub, Hugging Face Spaces**).

---

## Track 1: Packaging Everything as a Single Windows `.exe` (`JINXAI-RF-Compute.exe`)

### Option A (Flagship Recommended): Pure-C++ Monolithic Native Binary (~18–28 MB, Zero Python)
Since `llama.cpp`, `ggml-rf`, `libmtmd`, `stable-diffusion.cpp`, and `cpp-httplib` are **all C++17 libraries built on `ggml`**, they can be compiled into **one native Windows `.exe`** with zero Python runtime, zero Flask, and zero subprocess cold-starts:

```text
JINXAI-RF-Compute.exe (~22 MB standalone binary)
├── ggml-base + ggml-cpu (AVX2) + ggml-vulkan (GTX/RTX/AMD/Intel) + ggml-rf (RT5370 wlanapi.dll)
├── libllama + libmtmd (Qwen2-VL / Qwen2.5-VL hot in RAM/VRAM)
├── libstable-diffusion (SD 1.5 / SDXL / Flux / Wan2.1 — hot in-process, NO 47s cold reload!)
├── Shared VRAM Lease Manager (automatically swaps Vulkan0 VRAM cleanly between LLM & SD on 4–8 GB GPUs)
├── vendor/cpp-httplib embedded HTTP + SSE server (127.0.0.1:8912)
├── Embedded Stitch XENO-RF UI (static/index.html compiled as C++ byte array via xxd/CMake)
├── Optional Win32 WebView2 native desktop window (looks like a native app, no browser bar!)
└── First-Run Hugging Face Model Downloader (downloads chosen GGUF/SD checkpoints into %LOCALAPPDATA%\JINXAI\models)
```

**Why Option A is a game-changer:**
- **Eliminates the #1 SD bottleneck:** Keeping `sd_ctx_t` in-process instead of spawning `sd-cli.exe` removes the `4.3–47.8 s` checkpoint reload on every image!
- **Eliminates the #1 4 GB VRAM hazard:** One unified C++ VRAM coordinator evicts LLM layers or parks SD weights cleanly before switching tasks — zero OOM crashes!
- **Zero dependencies for end users:** Double-click `JINXAI-RF-Compute.exe` $\to$ opens native WebView2 window with the Stitch Xeno-RF UI $\to$ works immediately (gracefully switches `ggml-rf` to synthetic/offline simulation mode if the user doesn't own a TP-Link RT5370!).

### Option B (Fastest 1-Day Ship): Hybrid Bundle (`Nuitka` / `PyInstaller --onefile` + Inno Setup)
If you want a shippable `.exe` installer tomorrow before merging `llama.cpp` + `stable-diffusion.cpp`'s `ggml` versions:
1. Compile `jinxai_server.py` + `sd_rf_pipeline.py` + `static/` with `PyInstaller --onefile --add-data "static;static" --add-binary "llama-rf-pipeline.exe;bin" --add-binary "sd-cli.exe;bin"`.
2. Wrap with **Inno Setup** (`JINXAI-RF-Compute-Setup-v1.2.exe`, ~45 MB) with a first-run Model Manager UI that pulls weights from your Hugging Face Hub repo (`aeuphoraex/jinxai-rf-models`).

---

## Track 2: Creating a Real "JINXAI Brand Image Generator" for AI Art Sites & Cloud Hosts

### Key Architectural Truth: Separate the *Visual Identity* from the *USB Dongle*
Cloud servers (**RunPod, MimicPC, RunningHub, Hugging Face**) do **not** have a physical TP-Link RT5370 USB dongle plugged in. To make **JINXAI** recognizable and usable across AI art sites and cloud platforms, split the brand generator into **two synergistic artifacts**:

#### Artifact 1: The JINXAI Brand Model (`JINXAI-XenoRF-v1.safetensors`)
- **What it is:** A genuinely distinctive **LoRA (64–150 MB)** or **Fine-Tuned Checkpoint** trained on a curated dataset (60–150 high-resolution images with consistent JINXAI neuromorphic, holographic, bioluminescent obsidian/cyan/magenta lighting, architectural, or character aesthetics).
- **Recommended Base Architectures (2026 Ecosystem):**
  - **Flux.1-dev / Z-Image-Turbo LoRA:** Highest visual fidelity + immediate demand on Civitai, Tensor.Art, SeaArt, RunningHub, and Hugging Face.
  - **SDXL / Pony / Illustrious LoRA:** Widest compatibility across MimicPC, SeaArt, and 4–8 GB local GPUs.
  - **SD 1.5 Turbo Distilled Checkpoint (`JINXAI-Turbo-SD15.safetensors`):** Runs locally in your `JINXAI-RF-Compute.exe` on 4 GB cards AND on free-tier cloud GPUs!
- **Training Stack:** Train cleanly on a single **RunPod RTX 4090 / A100 Pod** (`~$0.44–$1.50/hr`, total LoRA training cost **`<$2`**) using `ai-toolkit` (Ostris) or `kohya_ss`, then publish directly to **Hugging Face Hub** (`aeuphoraex/jinxai-brand-gen`) and **Civitai**!

#### Artifact 2: Portable `ComfyUI-JINXAI-RF` Custom Node Pack
A lightweight GitHub custom node pack (`ComfyUI-JINXAI-RF`) that brings the exact **JINXAI RF Wave-Field Physics** into any local or cloud ComfyUI installation:
- **`JINXAIRFWaveLatentNode`**: Generates the 2.4 GHz multipath interference pattern directly in **latent space (`B × C × H/8 × W/8`)** (skipping PNG/VAE encode overhead!) with two modes:
  - `mode="live_rt5370"` — pulls live `H_band(t)` + emitter RSSI from your local `JINXAI RF COMPUTE` API (`http://127.0.0.1:8912/api/rf`) or via an authenticated WebSocket relay!
  - `mode="synthetic_rf_field"` — deterministic physical multi-emitter 2.4 GHz wave superposition (Ch 1 / Ch 6 / Ch 11 wavelengths + controllable room perturbation $\|\Delta H\|_2$) so **anyone on RunPod, MimicPC, RunningHub, or Hugging Face** gets the exact signature JINXAI RF aesthetic with zero USB hardware required!
- **`JINXAIRFSchedulerModNode`**: Applies analog log-RSSI CFG modulation & dual-rail harmonic noise shaping during sampling.

---

## Track 3: Platform-by-Platform Deployment Blueprint

| Platform | Best Deployment Format | How JINXAI Ships There | Billing / Monetization Model |
|---|---|---|---|
| **RunPod (Serverless & Pods)** | Custom Docker image (`Dockerfile`) running `ComfyUI` + `ComfyUI-JINXAI-RF` + `JINXAI-XenoRF` weights on a **RunPod Network Volume** (or `stable-diffusion.cpp` CUDA/Vulkan worker) | Deploy as a **RunPod Serverless Queue Endpoint** with FlashBoot (`<3 s` cold start) behind your own JINXAI web app / API | Pay-per-second active GPU (`RTX 4090` / `L4` / `A40`), `$0` idle when `workersMin=0`; charge users per credit/generation |
| **Hugging Face (Hub + Spaces)** | 1) Model Repo (`aeuphoraex/jinxai-rf-diffusion`) holding `.safetensors` + `.gguf` + Model Card<br>2) **Docker Space** serving the exact Stitch `XENO-RF` WebUI on **ZeroGPU (A100/H200)** or T4/L4 | Free public discovery + interactive live demo using the exact Stitch Xeno-RF UI; powers auto-downloads for `JINXAI-RF-Compute.exe` | Free Hub hosting + ZeroGPU community demo; drives traffic to your RunPod API / paid desktop app / Civitai |
| **RunningHub** | **ComfyUI Workflow JSON + `ComfyUI-JINXAI-RF` GitHub node pack** + HF/Civitai model links | Upload your JINXAI ComfyUI workflow as a **RunningHub AI App** with clean Basic-mode inputs (Prompt, Preset, RF Wave Strength) | Built-in cloud GPU execution + RunningHub creator share / pay-per-run monetization with zero server ops |
| **MimicPC** | **ComfyUI Template + Workflow + LoRA/Checkpoint URLs** | Share a 1-click MimicPC ComfyUI workspace preloaded with `ComfyUI-JINXAI-RF` + JINXAI brand LoRA | Users pay MimicPC directly for their own cloud GPU session; zero infra bill for JINXAI |
| **AI Art Sites (Civitai / SeaArt / Tensor.Art)** | Published **LoRA / Checkpoint (`JINXAI-XenoRF-v1.safetensors`)** with trigger word (`jinxai_xenorf`), sample gallery, and recommended sampler/CFG metadata | Upload `.safetensors` directly to Civitai / SeaArt / Tensor.Art; users generate directly on-site using the platform's GPUs | Creator tips / Buzz / platform generation rewards + brand distribution funnel back to `github.com/aeuphoraex/jinxai-rf-compute` |

---

## Concrete Execution Sequence (Next 4 Milestones)
1. **Milestone 1 (Desktop Single-EXE MVP):** Merge `llama-rf-pipeline` + `sd-cli` + `cpp-httplib` + embedded Stitch `index.html` into one CMake target `JINXAI-RF-Compute.exe` with `-DGGML_VULKAN=ON` (giving **`28–44 tok/s`** LLM + **`~3–6 s`** hot in-process Vulkan SD!).
2. **Milestone 2 (JINXAI Brand LoRA):** Curate 80–120 JINXAI signature images $\to$ train `JINXAI-XenoRF-v1.safetensors` on a 1-hour RunPod GPU Pod $\to$ publish on Hugging Face + Civitai + SeaArt/Tensor.Art.
3. **Milestone 3 (`ComfyUI-JINXAI-RF` Node Pack):** Ship the PyTorch latent RF wave-field node + ComfyUI workflow JSON $\to$ publish 1-click AI Apps on **RunningHub** and **MimicPC**.
4. **Milestone 4 (RunPod Serverless + HF Space):** Push Docker worker to **RunPod Serverless** (Network Volume + FlashBoot) and live public demo to **Hugging Face Spaces** using the exact Stitch `XENO-RF` UI.
