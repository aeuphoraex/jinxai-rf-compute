---
license: other
license_name: jinxai-proprietary-community
tags:
  - rf-ai
  - gguf
  - fp32
  - llama-cpp
  - stable-diffusion
  - multimodal
  - agentic-swarm
  - bitwise-llm
  - local-first
  - jinxai
pipeline_tag: text-generation
library_name: gguf
---

# JINXAI RF-AI COMPUTE SYSTEM — Official Release (`v4.4.0`)

> **First consumer-runnable native C++ `ggml-rf` RF-Coupled AI Compute & Inference System** running live on commodity 2.4 GHz Wi-Fi hardware (`TP-Link RT5370` / Windows `wlanapi.dll`) + **4 GB VRAM** (`GTX 1050 Ti`, Vulkan0).

- **Live Web Studio & WebOS:** https://ai.dubwarz.live/ & https://ai.dubwarz.live/webos
- **Source Repository:** https://github.com/aeuphoraex/jinxai-rf-compute
- **Remote CLI + TUI + MCP + Skills Installer:** `irm https://ai.dubwarz.live/install.ps1 | iex`

---

## Scientific Positioning: RF-AI Compute & Inference

Academic literature explores two early tracks in Radio-Frequency AI:
1. **Disaggregated Analog RF Matrix Multiplication (Lab/Custom Hardware):** Proposals such as *AIR-LLM* and *MIWEN* (MIT/Duke) broadcast weights from a 5G base station so custom passive RF mixers perform analog GEMV, while *MAFT-ONN* maps RF into microwave photonics.
2. **Digital Models Trained on RF Spectrograms:** Frameworks such as *RF-Diffusion*, *RF-GPT*, and *E-SpecFormer* run standard GPU/FPGA inference on digitized IQ/spectrogram data.

**What JINXAI RF-AI COMPUTE SYSTEM ships first in production on consumer hardware:**
- Native C++ `ggml-rf` (`llama-rf-pipeline.exe`) + `stable-diffusion.cpp` directly coupling **live read-only 2.4 GHz Wi-Fi multipath, AP TSF timing jitter entropy, and analog log-RSSI room perturbation (`||ΔH||₂`)** into real-time LLM logit/temperature sampling, Diffusion latent wave-field seeding, and a biologically-wired GGUF v3 Q4_0 brain.
- Runs **Pure Unquantized IEEE-754 FP32** locally on 4 GB VRAM (`JINXAI-RF-AI-Compute-System-OmniRF-0.5B-FP32.gguf`, `1,890.26 MB`, `290` tensors, **`31.55 tok/s`** measured live).

---

## Included Model Suite & Benchmarks (4 GB VRAM Verified)

| Model Artifact | Precision | Size | Role | Verified Metric |
| :--- | :--- | ---: | :--- | :--- |
| `JINXAI-RF-AI-Compute-System-OmniRF-0.5B-FP32.gguf` | **Pure IEEE-754 FP32** | 1,890.26 MB | Local FP32 Flagship | **31.55 tok/s** · `G5=PASS` · `ema_loss=0.0157` |
| `JINXAI-RF-AI-Compute-System-Router-0.5B-Q4_K_M.gguf` | Q4_K_M | 379.38 MB | Fast Intent Router | `G5=PASS` · `ema_loss=0.0161` |
| `JINXAI-RF-AI-Compute-System-Coder-1.5B-Q4_K_M.gguf` | Q4_K_M | 940.37 MB | Autonomous Coder | `G5=PASS` · `ema_loss=0.1744` |
| `JINXAI-RF-AI-Compute-System-OmniRF-1.5B-v2-Q4_K_M.gguf` | Q4_K_M | 940.37 MB | OmniRF v2 General | `G5=PASS` · `ema_loss=0.2137` |
| `JINXAI-RF-AI-Compute-System-Art-v1-Q8_0.gguf` | Q8_0 Diffusion | ~1.0 GB | Artistic & Photorealistic Image | 4–6 step Vulkan0 calibrated |
| 7 Neural SafeTensors Specialists | FP32/FP16 | <50 MB | Reranker, Guardrail (`96.14%`), BrierOracle (`0.1731`), RF-Presence (`100%`), RF-EntropyVAE, RF-Forecast, Hopfield-SDM | Verified local |

---

## Quickstart with Hugging Face CLI (`hf`)

```bash
# Authenticate once
hf auth login

# Download release files
hf download AEUPH/JINXAI-RF-AI-Compute-System --local-dir ./jinxai-rf-compute-release
```

## Platform Capabilities (`v4.4.0`)
- **Extreme-Harness Autonomous Agentic Swarm** (`/api/agentic/*`) — dynamic task spawning, auto-progress loop, solve/jobs/invent/classify/monitor events.
- **Unified Studio Ecosystem** — AI/ML Ops Hub, Live Hosted **WebSim** Artifacts (`/artifacts/<slug>`), **Create Games** Forge, **Perchance** Free Grammar Engine, and Exclusive **Creator Community**.
- **Multiplication-Free Bitwise GGUF Engine** + Vulkan GLSL & WebGPU WGSL Megakernels.
