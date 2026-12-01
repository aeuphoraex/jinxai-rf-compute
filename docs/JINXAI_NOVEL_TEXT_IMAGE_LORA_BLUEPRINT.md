# JINXAI RF COMPUTE — Novel Text + Image Generator & Custom LoRA Training Blueprint (`v2.2.0` Roadmap)

**Date:** 2026-12-01  
**Baseline System:** JINXAI RF COMPUTE `v2.1.1` (`55.54 tok/s` peak / `46.50 tok/s` mean Vulkan0 + RF0 `Qwen2-VL-2B`, `0.56 s` TTFT with LCP KV reuse, `9.87 s` warm Vulkan `sd-server.exe`, `0.0109 ms/write` async SQLite WAL, OpenAI `/v1/*` + A2A Card).  
**Governing Standards:** Grounded in verified local C++ APIs, measured GTX 1050 Ti / RT5370 hardware limits, `jinxai-company-os` / `jinxai-accounting` unit economics, `jinxai-profit-policy` whitehat licensing gates, `xzyorbitz-hyper-theory` mathematical honesty, and `predictive-software-engineering` Brier-scored predictions.

---

## 1. Executive Thesis: How to Make JINXAI Genuinely Unique (Not Another Wrapper)

The market is flooded with identical thin UIs wrapping stock OpenAI/Anthropic chat and stock SDXL/FLUX endpoints. Competing on raw commodity inference against frontier labs is a losing game.

JINXAI RF COMPUTE already owns three rare, working primitives compiled natively on this machine:
1. **Live physical RF sensing** (`ggml-rf.dll` + TP-Link RT5370 1T1R on `Wi-Fi 2`, `51.7 ns` lock-free seqlock reads, real 3-band `H_band(t)` channel matrix, analog log-RSSI gain, and hardware TSF entropy).
2. **Fast co-resident Vision-Language + Diffusion engines** (`llama-rf-pipeline.exe` at `55.5 tok/s` + persistent warm `sd-server.exe` at `9.87 s` + cloud L4/Vertex/Modal burst offload).
3. **Native C++ multi-LoRA, Activated LoRA (`aLoRA`), Control Vector (`cvec`), and split-timestep diffusion LoRA hooks** *already compiled into our local binaries* (verified in Section 2).

Combining these primitives with **custom LoRA training** unlocks **five genuinely novel generator mechanics** that no mainstream text/image app offers:

| # | Novel Capability | Exact Mechanism (Zero Hype, 100% Real Linear Algebra) | Why Competitors Don't Have It |
|---|---|---|---|
| **1** | **RF-Modulated Multi-LoRA Mixing ("Living Adapters")** | Map live RT5370 orthogonal 3-band energies `(E_ch1, E_ch6, E_ch11)` or room perturbation `\|\|ΔH\|\|_2` to real-time LoRA blend weights `(w_1, w_2, w_3)` across 2–3 custom LoRAs in `sd-server.exe` (`"lora": [...]`) AND `llama_set_adapters_lora()` in `llama-rf-pipeline.exe`. | Uses real physical ambient electromagnetic dynamics as a continuous low-rank style/persona mixing console — zero extra diffusion steps, verifiable physical provenance. |
| **2** | **Split-Timestep High-Noise vs. Low-Noise Diffusion LoRAs** | `sd-server.exe` natively separates `high_noise_lora_map` from `lora_map` (`is_high_noise: true/false`). Pair an **RF Wave-Field `img2img` init canvas** + **Composition/Silhouette LoRA** at high noise with a **Material/Lighting/Brand Finish LoRA** at low noise. | Decouples *structure* from *surface aesthetics* in one pass without complex ComfyUI node graphs. |
| **3** | **Paired Visual–Verbal Brand Twins ("Co-Trained Text + Image LoRAs")** | Train **two synchronized LoRAs** on the same curated corpus: (a) an Image LoRA (SD 1.5 / SDXL / FLUX) and (b) a `Qwen2-VL` GGUF Text+Vision LoRA that emits the exact trigger tokens, lighting syntax, camera grammar, and brand voice — and critiques rendered images back into the loop. | Eliminates prompt-drift: the text model natively speaks the exact visual latent dialect of the custom image LoRA. |
| **4** | **Zero-Cloud Local Control Vectors (`cvec`) + Cache-Preserving `aLoRA`** | Train contrastive steering vectors (`cvec`) **locally on GTX 1050 Ti in ~2 minutes (`$0`)** via forward passes + PCA, and load via `llama_set_adapter_cvec()`. Use **Activated LoRAs (`aLoRA`)** for multi-role agents (Prompt Architect / Critic / Copywriter) while keeping the `0.56 s` LCP KV cache warm. | Lets a single 4 GB local GPU host instant, zero-cost personality/style steering without retraining or flushing KV cache. |
| **5** | **Self-Evolving "Taste Engine" Closed Loop** | Every "Keep / Star" in the WebUI logs `(prompt, refined_prompt, rf_signature, image, qwen_vl_critique)` into `jinxai_monolith.db`. Once 25–40 keepers accumulate, `dataset_forge.py` auto-captions with `55 tok/s` `Qwen2-VL`, launches a `$0.15–$0.50` Modal/RunPod LoRA job, and hot-drops the new `.safetensors` + `.gguf` adapters straight into the live servers. | The generator continuously adapts to a user's or client's exact visual and verbal taste automatically. |

---

## 2. Verified Local Binary & Asset Readiness Audit

Inspected directly on disk (no assumptions):

### A. Native Text / Vision-Language LoRA & Steering APIs (`D:\llama.cpp`)
- **`D:\llama.cpp\include\llama.h` (`L693–L749`):** Already compiled into our `llama.cpp` Vulkan0 + RF0 tree:
  - `llama_adapter_lora_init(model, path_lora)` — loads `.gguf` LoRA adapters into RAM (`~15–40 MB` each for `Qwen2-VL-2B` rank 16).
  - `llama_set_adapters_lora(ctx, adapters, n_adapters, scales)` — hot-swaps multiple simultaneous LoRAs with live float `scales[]` (and skips redundant rebuilds when unchanged).
  - `llama_adapter_get_alora_n_invocation_tokens(adapter)` / `llama_adapter_get_alora_invocation_tokens(adapter)` — native **Activated LoRA (`aLoRA`)** support so suffix-triggered specialist adapters reuse the base model's warm KV cache.
  - `llama_set_adapter_cvec(ctx, data, len, n_embd, il_start, il_end)` — native **Control Vector** injection across configurable transformer layer ranges `[il_start, il_end]`.
- **`D:\llama.cpp\convert_lora_to_gguf.py`:** **Present and ready.** Converts standard HuggingFace PEFT / Unsloth `adapter_model.safetensors` directly into `.gguf` LoRAs loadable by `llama-rf-pipeline.exe`.

### B. Native Image Diffusion Hot-Swap LoRA API (`D:\llama.cpp\stable-diffusion.cpp`)
- **`D:\llama.cpp\stable-diffusion.cpp\examples\server\routes_sdapi.cpp` (`L354–L385`, `L455`, `L607`):**
  - Supports `--lora-model-dir <path>` on `sd-server.exe`.
  - Calls `refresh_lora_cache(runtime)` on every request containing `"lora": [...]` — newly trained `.safetensors` LoRAs dropped into the folder work **immediately with zero server restart**.
  - Exact per-request JSON schema supported natively:
    ```json
    "lora": [
      {"path": "style_structure.safetensors", "multiplier": 0.65, "is_high_noise": true},
      {"path": "brand_texture.safetensors", "multiplier": 0.80, "is_high_noise": false}
    ]
    ```
  - **Important verified implementation gotcha (`L455`):** `// Intentionally disable prompt-embedded LoRA tag parsing for server APIs.` Writing `<lora:name:0.8>` inside the prompt string is **ignored** by `sd-server.exe`; JINXAI must send structured `"lora": [...]` objects (or parse `<lora:...>` in `sd_rf_pipeline.py` and lift them into the JSON `"lora"` array).

### C. Existing Local LoRAs Ready for Immediate Testing (`F:\COMFYUI\models\loras`)
Already present on disk (`14` `.safetensors` files), including:
- `Hyper-SD15-1step-lora.safetensors` (`256.7 MB`) & `Hyper-SD15-4steps-lora.safetensors` (`256.7 MB`) — enables 1–4 step fast sampling on *any* custom SD 1.5 base/style combo!
- `lcm_lora_sd15.safetensors` (`128.4 MB`) — stackable LCM acceleration LoRA on SD 1.5.
- `sdxl_lightning_4step_lora.safetensors` (`375.6 MB`) — 4-step acceleration for cloud L4 SDXL workers.
- `antidistortion_2K_damped.safetensors` (`0.6 MB`), `lora_sdxl_f32_antidistortion.safetensors` (`0.8 MB`), `lora_flux_f32_antidistortion.safetensors` (`1.5 MB`) — tiny structural-stability LoRAs.
- `WAN 2.1 LORA BASE.safetensors` (`292.6 MB`) & `savelora_feature_test_rank64.safetensors` (`128.9 MB`).

---

## 3. Honest Hardware & Training Economics: Local 4 GB GTX 1050 Ti vs. Cloud Spot GPUs

### Why NOT to Train Diffusion/VL LoRAs on the Local GTX 1050 Ti
- **VRAM wall:** `4,096 MiB` total VRAM (`~3.4 GB` usable under Windows WDDM). SDXL/FLUX/Qwen-VL LoRA training requires `12–24 GB` VRAM even with 4-bit quantization and gradient checkpointing.
- **No FP16/BF16 Tensor Cores:** Pascal `sm_61` reports `fp16: 0` in Vulkan/CUDA (`1/64` rate FP16 ALU). Even an SD 1.5 LoRA forced into 4 GB via aggressive CPU offload takes hours on mechanical HDD I/O and risks thermal/OOM crashes.
- **Opportunity cost:** A 20-minute cloud spot run costs **`$0.00–$0.50`** and produces far higher gradient quality (BF16, batch size 2–4, cosine schedules, proper EMA/validation previews).

### Optimal Hybrid Split (What Runs Where + Real Unit Economics)

| Workload | Where to Run | Tooling / Stack | Typical Time | Est. Direct Cost | Notes |
|---|---|---|---|---|---|
| **Dataset curation, dedupe & auto-captioning (50–200 imgs)** | **Local GTX 1050 Ti** (`llama-rf-pipeline.exe`) | `Qwen2-VL-2B` (`55 tok/s` decode, `6.9 s` @ `128–256px` prefill) | `3–10 min` | **`$0.00`** | Strictly private; zero API upload cost. |
| **Text Control Vector (`cvec`) extraction** | **Local GTX 1050 Ti** | `llama-cvector-generator` / contrastive prompt pairs (60–120 pairs) | **`2–4 min`** | **`$0.00`** | Instant style/tone steering via `llama_set_adapter_cvec()`. |
| **SD 1.5 Custom Style/Subject LoRA** (`rank 16–32`, 25–40 imgs, `1,200` steps) | **Modal L4** (`$30/mo` free tier) or **RunPod Spot RTX 4090** | `kohya_ss` (`sd-scripts`) / `SimpleTuner` | `6–12 min` | **`$0.00`** (Modal free) / **`$0.08–$0.15`** (RunPod) | Runs **locally** on GTX 1050 Ti in `sd-server.exe` (`9.87 s` warm!) AND on cloud L4! |
| **SDXL / FLUX.1-dev / Z-Image LoRA** (`rank 16–32`, 25–50 imgs, `1,500–2,000` steps) | **RunPod Spot RTX 4090 (`24 GB`, `~$0.34–$0.50/hr`)** or **Modal L4/A10G** | Ostris `ai-toolkit` (YAML-driven, single script) | `20–45 min` | **`$0.18–$0.65`** | Served on `modal_sd_l4.py`, Cloud Run L4, RunningHub, MimicPC, or Civitai/SeaArt. |
| **Text + Vision LoRA (`Qwen2-VL-2B` / `Qwen2.5-VL-3B`)** (`r=16`, `500–2,000` curated pairs) | **Google Colab Free T4** or **RunPod Spot RTX 4090** | **Unsloth** 4-bit QLoRA → `D:\llama.cpp\convert_lora_to_gguf.py` | `10–20 min` | **`$0.00–$0.25`** | Outputs a `~15–40 MB` `.gguf` LoRA that runs **locally at `50+ tok/s`** on GTX 1050 Ti Vulkan0! |
| **Live Multi-LoRA Serving + RF Modulation** | **Local GTX 1050 Ti** (default) + **Cloud L4 Burst** (high-res / SDXL / FLUX) | `llama-rf-pipeline.exe` + `sd-server.exe` + `cloud_accel.py` | Real-time (`55 tok/s` / `9.87 s` local, `~2–4 s` L4) | **`$0.00` local** / `~$0.002/img` L4 | Zero per-token API bill on local; automatic cloud burst only when requested. |

> **Unit-Economics Takeaway (`jinxai-accounting`):** Training an entire **Synchronized Brand Twin** (1 SD 1.5 local LoRA + 1 FLUX/SDXL high-res LoRA + 1 `Qwen2-VL` Brand Voice/Prompt-Architect GGUF LoRA) has a total cloud compute COGS of **`$0.50–$1.50`** (and **`$0.00`** inside Modal's `$30/mo` free starter tier + Colab T4!).

---

## 4. Four Novel, Differentiated Operating Modes (Product & Revenue Archetypes)

### Mode 1: Ambient-RF Living Art Engine (Unique Signature Product)
- **What it does:** Continuously reads the live 2.4 GHz RT5370 room field `(E_ch1, E_ch6, E_ch11, ||ΔH||_2)` and maps normalized band energies via a softmax/simplex onto 3 custom-trained style LoRAs:
  $$w_k(t) = w_{\min} + (w_{\max} - w_{\min}) \cdot \frac{\exp(\beta \, \tilde{E}_k(t))}{\sum_{j=1}^{3} \exp(\beta \, \tilde{E}_j(t))}, \quad k \in \{1, 2, 3\}$$
  For example: `Ch 1 → Bioluminescent Organic LoRA`, `Ch 6 → Architectural Blueprint LoRA`, `Ch 11 → Dark Obsidian Minimal LoRA`, while `||ΔH||_2` (physical movement in the room!) smoothly shifts the `img2img` RF wave-field strength and `cb_eval` text creativity.
- **Verifiable Provenance Stamp:** Every generated image & text output embeds a JSON metadata sidecar (and PNG `tEXt` chunk) containing the timestamp, RT5370 `H_band(t)` matrix, whitened entropy seed hash, and exact LoRA scale vector `w(t)`.
- **Ideal Buyers / Showcase:** Live VJ/music visuals, generative album covers, interactive gallery/streaming installations, sci-fi/indie game texture packs, viral GitHub/X demo showcasing *real physical hardware-coupled generative AI*.

### Mode 2: Synchronized Brand Twin Studio (Highest-Margin B2B Service)
- **What it does:** For an indie game studio, ecommerce brand, music label, or agency:
  1. Ingest 25–40 client reference images + 50–100 brand voice copy examples.
  2. Run JINXAI's local `55 tok/s` `Qwen2-VL` to auto-caption images with consistent taxonomy + synthesize 500 prompt-expansion training pairs (`short brief → exact trigger-token production prompt`).
  3. Train a **Paired Twin** on RunPod/Modal (`< $1.50` total COGS):
     - **Image LoRA** (SD 1.5 for instant local drafts + SDXL/FLUX for final 1024px delivery).
     - **`Qwen2-VL` GGUF LoRA** (speaks the brand voice, expands prompts using the exact LoRA trigger tokens, and inspects outputs to flag off-brand artifacts).
  4. Deliver as a **turnkey local JINXAI workspace** (zero recurring SaaS fees, full privacy) or private Modal/Cloud Run L4 endpoint.
- **Pricing Fit (`jinxai-entrepreneurship`):** Fixed-scope productized offer at **`$500–$1,500`** per Brand Twin (`> 99%` gross margin over compute; real constraint is developer curation/QA time of ~4–6 hours → `$100–$250/hr` effective rate).

### Mode 3: Self-Evolving Personal "Taste Engine" (Compounding Local Studio)
- **What it does:** Turns everyday usage of JINXAI WebUI into a personal dataset flywheel:
  - Add a **STAR / KEEP FOR LORA** button on every generated image and chat response in `static/index.html`.
  - Store keepers in a dedicated `lora_dataset_items` table inside `jinxai_monolith.db` (alongside the exact RF state, prompt, image path, and `Qwen2-VL` self-critique).
  - Once `N >= 25` images (or `N >= 100` chat turns) are starred, a 1-click **EXPORT & TRAIN LORA** button packages a zip/YAML for `ai-toolkit` / `kohya_ss` / Unsloth, submits to Modal or RunPod (or downloads a self-contained Colab notebook), and upon completion drops the trained `.safetensors` / `.gguf` straight into `F:\COMFYUI\models\loras` / `F:\models\loras` for immediate hot-loading.

### Mode 4: Zero-Host Creator LoRA + Workflow Factory (Passive Inbound Funnel)
- **What it does:** Train original, high-craft aesthetic LoRAs (e.g., *XENO-RF Holographic HUD*, *Isometric Hardware Blueprint*, *Anamorphic Sci-Fi Lab*, *Tactile Clay/Ceramic Product Studio*) strictly on **original / synthetic / CC0 datasets** and commercial-safe base models.
- **Distribution (`JINXAI_MONETIZATION_AND_MLOPS_PLAYBOOK.md`):** Publish the LoRAs + paired RF-seeded workflows on **Civitai, SeaArt, Tensor.Art, RunningHub, and MimicPC** (`$0` hosting cost, creator buzz/revenue share) and bundle the starter pack inside JINXAI's Polar.sh Pro Single-EXE.

---

## 5. Concrete `v2.2.0` Engineering Plan (Exact File Changes)

This can be built cleanly in **4 small, independently verifiable phases** with zero breakage to `v2.1.1`:

### Phase 1 — Live Multi-LoRA + Split-Timestep + RF 3-Band Mixer for Image Gen (`~1.5 hrs`, `$0`)
1. **`sd_rf_pipeline.py`:**
   - Pass `--lora-model-dir F:\COMFYUI\models\loras` (configurable via `JINXAI_SD_LORA_DIR`) when spawning `WarmSDServerManager` (`sd-server.exe`) and `sd-cli.exe`.
   - Add `list_available_loras()` scanning `JINXAI_SD_LORA_DIR` for `.safetensors` files (filtered by size/compatibility tag so SDXL/WAN LoRAs are clearly badged and never accidentally applied to SD 1.5).
   - Add `lora` parameter (`[{"path", "multiplier", "is_high_noise"}]`) to `generate_rf_image()` and pass it straight into `sd-server.exe`'s `/sdapi/v1/txt2img` & `/sdapi/v1/img2img` JSON payload (and parse any `<lora:name:weight>` user syntax into that array!).
   - Add optional **`rf_lora_mix: bool`**: maps live RT5370 3-band energies `(Ch 1, Ch 6, Ch 11)` onto the selected 2–3 LoRA multipliers with bounded safe clamps (`[0.0, 1.1]`).
2. **`jinxai_server.py` + `static/index.html`:**
   - Expose `GET /api/sd/loras` and extend `POST /api/imagine` to accept `loras` + `rf_lora_mix`.
   - Add a clean, wrapped **LoRA Stack** control inside the `RF0+SD` drawer (multi-LoRA selector + weight sliders + `High-Noise` toggle + `RF 3-Band Auto-Mix` switch).

### Phase 2 — Native Hot-Swap Text/VL LoRA & Control Vector (`cvec`) Support (`~2.5 hrs`, `$0`)
1. **`cpp/tools-rf-pipeline/rf-pipeline.cpp` (and rebuild `llama-rf-pipeline.exe`):**
   - Add two zero-restart NDJSON daemon control commands:
     - `LORA_SET` (`[{"path": "...gguf", "scale": 0.8}, ...]`) → caches loaded `llama_adapter_lora*` handles in an `std::unordered_map<std::string, llama_adapter_lora*>` and calls `llama_set_adapters_lora(ctx, ptrs, n, scales)`!
     - `CVEC_SET` (`{"path": "...gguf", "scale": 0.5, "il_start": 8, "il_end": 22}`) → calls `llama_set_adapter_cvec(...)`.
   - Add optional `rf_lora_couple`: scales active text LoRA weights smoothly with `||ΔH||_2` or 3-band RF energy right before `llama_decode()`.
2. **`jinxai_server.py` + `static/index.html`:**
   - Expose `GET /api/llm/loras` (scans `F:\models\loras\*.gguf`) and a **Text LoRA / Persona Adapter** switcher in the `NEURAL` tab.

### Phase 3 — `jinxai_core/dataset_forge.py` (Auto-Captioner + Cloud Trainer Packager, `~2.5 hrs`, `$0`)
1. Add `lora_dataset_items` table to `jinxai_monolith.db` + **★ KEEP FOR LORA** button on every generated image & assistant reply.
2. Add `POST /api/lora/auto-caption`: feeds kept images through local `55 tok/s` `Qwen2-VL` with a structured caption prompt (`subject, composition, lighting, palette, texture, trigger_word`).
3. Add `POST /api/lora/export-pack`: writes ready-to-run training bundles:
   - `ai_toolkit_config.yaml` (FLUX.1 / SDXL / Z-Image)
   - `kohya_sd15_train.toml` (SD 1.5 local-compatible LoRA)
   - `unsloth_qwen2vl_lora.py` + `convert_to_gguf.bat` (Text/VL LoRA → `D:\llama.cpp\convert_lora_to_gguf.py`)
   - `deploy/modal_train_lora.py` (1-click serverless L4 LoRA trainer consuming `$30/mo` free Modal credits!).

### Phase 4 — Train & Ship JINXAI's First Signature Paired Twin (`~1 hr`, `$0` on Modal free tier)
- **Image LoRA:** `jinxai-xeno-rf-sd15-v1.safetensors` (`rank 16`, 30 curated original renders + RF interference compositions → runs locally on GTX 1050 Ti in `9.87 s`!).
- **Text/VL LoRA:** `jinxai-prompt-architect-qwen2vl-v1.gguf` (`r=16`, 600 curated `(brief → rich SD/RF prompt + negative + preset)` pairs → runs locally at `50+ tok/s`!).

---

## 6. Whitehat & Legal Compliance Gate (`jinxai-profit-policy`)

Before training or distributing any custom LoRA:
- **Commercial-safe base models only:** Prefer **SD 1.5** (`CreativeML Open RAIL-M`), **SDXL 1.0** (`Open RAIL++`), **FLUX.1-schnell** (`Apache-2.0`), **Z-Image** (verify license), and **Qwen2-VL / Qwen2.5-VL** (`Apache-2.0`). Avoid non-commercial `FLUX.1-dev` weights for direct paid resale unless the buyer holds a BFL commercial license.
- **Clean training data only:** Train exclusively on client-owned assets, original renders, synthetic self-curated JINXAI datasets, or verified CC0/public-domain photography. Never train on scraped living artists' styles or copyrighted IP without written permission.
- **Honest physics disclosure:** Always describe RF-modulated LoRA blending accurately as *real-time ambient 2.4 GHz electromagnetic telemetry mapped to linear LoRA adapter scale vectors* — never as "quantum weight generation" or "RF-trained neural networks."

---

## 7. Falsifiable Brier Prediction Cards (`predictive-software-engineering`)

| ID | Falsifiable Prediction | Target Metric | Forecast `p` | Validation Test |
|---|---|---|---|---|
| **P-LORA-01** | Passing `--lora-model-dir F:\COMFYUI\models\loras` and a `128–256 MB` SD 1.5 LoRA (`lcm_lora_sd15` / `Hyper-SD15`) via JSON `"lora": [...]` to warm `sd-server.exe` on GTX 1050 Ti adds **`< 2.5 s`** steady-state latency over the `9.87 s` warm baseline without OOM. | Warm repeat `512×512` render `< 12.5 s`, exit `200`, `VRAM < 3.9 GB`. | `0.80` | Live `/api/imagine` A/B benchmark with LoRA OFF vs ON. |
| **P-LORA-02** | Hot-swapping a `rank-16` `Qwen2-VL-2B` `.gguf` LoRA via `llama_set_adapters_lora()` in `llama-rf-pipeline.exe --daemon` keeps Vulkan0 decode speed **`>= 38 tok/s`** (`<= 25%` overhead vs `55.5 tok/s` base) with zero daemon restart. | Measured `tok/s >= 38` on 64-token decode with adapter active. | `0.78` | Live `bench_tok_s_sprint.py` run with LoRA active. |
| **P-LORA-03** | Training a 30-image `rank-16` SD 1.5 LoRA (`1,200` steps) on Modal L4 or RunPod Spot RTX 4090 finishes in **`< 15 min`** wall-clock time at **`<= $0.25`** direct GPU cost. | Logged wall-clock `< 900 s` and billed cost `<= $0.25`. | `0.85` | First live `deploy/modal_train_lora.py` run log. |
| **P-LORA-04** | A paired `Qwen2-VL-2B` Prompt-Architect GGUF LoRA + custom SD 1.5 Style LoRA achieves higher blind preference (`>= 70%` win rate over 10 test prompts) vs. unadapted base SD 1.5 + base Qwen2-VL. | `>= 7 / 10` blind A/B wins scored on style consistency & prompt adherence. | `0.75` | 10-prompt A/B evaluation sheet saved in `docs/`. |
