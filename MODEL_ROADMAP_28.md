# JINXAI RF-AI COMPUTE SYSTEM — 28-Model Frontier Architecture Roadmap (2026–2030)

**System:** `JINXAI RF-AI COMPUTE SYSTEM` (`E:\PROJECTS\jinxai-rf-compute`)  
**Hardware Envelope:** Local 4 GB VRAM GPU (Vulkan0, ~112 GB/s memory bandwidth) + Host RAM + Read-Only Wi-Fi RF0 (`wlanapi.dll` / TP-Link RT5370)  
**Training Policy:** Modal Cloud A100-80GB / L4 strictly **`TRAINING_ONLY`** (`$0` idle; zero cloud inference lock-in)  
**Design Principle:** *A futurist AI system is not one monolithic 100B parameter weight file — it is a tiered, memory-bandwidth-optimal cognitive operating system combining always-resident sub-500M routers, matched-vocab speculative drafting, multiplication-free bitwise/ternary megakernels, constant-memory state-space/TTT layers, and wake/sleep hippocampal GGUF consolidation.*

---

## 1. Cognitive System Topology & Memory Residency Tiers

```mermaid
flowchart TD
    IN["User Prompt + Files + URLs + Live RF0 Sweep"] --> L0["L0 Always-Resident Cortex (< 1.1 GB VRAM)\nRouter-0.5B · QueryForge-0.5B · Reranker-110M · Guardrail-80M · SpecDraft-135M"]
    L0 -->|Simple / Vision / Fast| B2["L1 Fast Multimodal Core\nOmniRF-2B-v2 (940 MB) + Vision-mmproj (677 MB)"]
    L0 -->|Deep Reasoning / SuperAgents| B8["L2 Flagship Core + Speculative Draft\nOmniRF-8B-v2 (3.65 GB Q3_K_M) + SpecDraft-135M (2.5x speedup)"]
    L0 -->|Code / G3 Ladder / Self-Program| BC["L2 Code & Audit Core\nCoder-3B + PatchDiff-1.5B + AST-Auditor-3B"]
    L0 -->|Zero-Mul / Infinite Context| BM["L1 Next-Gen Bitwise & SSM Core\nBitNet-2B-1.58b · MambaRF-1.4B · Hopfield-SDM-128M"]
    L0 -->|Image / Video / Audio| MM["L2 Cross-Modal Studio\nTE-v2-Multi · Art-v2-LCM · MotionInterp-45M · Voice-Kokoro-82M"]
    B2 & B8 & BC & BM --> VER["Verification & Calibration Gate\nVerifier-Gate-0.5B · BrierOracle-60M · Double-EOM (--- / ---)"]
    VER -->|High-Surprise Episodes| SLEEP["L3 Sleep Consolidation Loop\nBioCortex-64D + MetaSkill-1.5B -> Permanent GGUF v3 Skills"]
```

### VRAM Residency Policy (Strict 4 GB Budget)
- **`L0` Always-Resident (`<= 950 MB` total):** Sub-500M models & draft heads pinned in VRAM/CPU-L3 so routing, query rewriting, reranking, and guardrails run in `< 45 ms` with zero cold-start swaps.
- **`L1` Hot-Active (`<= 2.2 GB`):** `OmniRF-2B-v2`, `BitNet-2B-1.58b`, `MambaRF-1.4B`, or `BioCortex` — coexist with `L0` with zero eviction.
- **`L2` Exclusive-Active (`<= 3.8 GB`):** `OmniRF-8B-v2` (with `SpecDraft-135M`), `Coder-3B`, or `Art-v2-LCM` — coordinated by the VRAM arbiter (`daemon.park_for_vram`).
- **`L3` Offline Sleep-Phase:** Runs during idle periods to distill high-surprise episodes into permanent `ttl=0` GGUF v3 Q4_0 skill segments.

---

## 2. The 28 Frontier Models — Full Engineering Specification

### Family A — Always-Resident Micro-Cortex (`L0`: Routing, Retrieval, Verification & Memory)

| # | Model Identifier | Params / Footprint | Architecture & Quant | Exact Engineering Role & Falsifiable Target |
|---|---|---|---|---|
| **01** | `JINXAI-Router-0.5B` | `490M` · `360 MB` (`Q4_K_M`) | Pruned Qwen2.5-0.5B + multi-head classification head | Replaces regex rules in `omni_awareness.py`; predicts 12D intent, sentiment, urgency, web-need & `2B/8B/Coder/SuperAgent` routing in `< 35 ms` (`>= 94%` macro-F1 on 500 labeled turns). |
| **02** | `JINXAI-QueryForge-0.5B` | `490M` · `360 MB` (`Q4_K_M`) | Seq2Seq query decomposer trained on multi-turn dialogues | Rewrites ambiguous follow-ups into 1–3 high-recall search queries + `/rag` symbol filters; target `+25%` Recall@3 on `web_rag.py` & `/rag`. |
| **03** | `JINXAI-Reranker-110M` | `110M` · `110 MB` (`FP16` SafeTensors) | DeBERTa-v3-small / ModernBERT bi-attention cross-encoder | Scores `(query, chunk)` across DDG, Wikipedia, GitHub & cAST `/rag` chunks; trims context to top `650` tokens (`MRR@3 >= 0.86`, `< 18 ms` CPU/Vulkan). |
| **04** | `JINXAI-Verifier-Gate-0.5B` | `490M` · `380 MB` (`Q4_K_M`) | Claim-decomposition + NLI entailment verifier | Audits every `[1]`/`[2]` citation and powers `p3-verifier` in `Verified-Answer` SuperAgent (`>= 91%` hallucination catch rate on TruthfulQA/RAG-Truth). |
| **05** | `JINXAI-Guardrail-80M` | `82M` · `85 MB` (`FP16` SafeTensors) | Multi-label encoder for prompt injection, secret leakage & destructive AST ops | Sub-`8 ms` gate before `/api/chat` and `/api/awareness/self-program`; `0%` false-negative rate on destructive shell/FS patterns. |
| **06** | `JINXAI-MemoryCompactor-0.5B` | `490M` · `360 MB` (`Q4_K_M`) | Structured JSON-schema entity/goal/fact distiller | Compresses 20-turn histories into `<= 180` tokens of lossless facts in `memory_os.py` & `awareness_state.db` (`>= 95%` entity retention). |

---

### Family B — Flagship Reasoning, Coding & Autonomous Engineering Brains (`L1/L2`)

| # | Model Identifier | Params / Footprint | Architecture & Quant | Exact Engineering Role & Falsifiable Target |
|---|---|---|---|---|
| **07** | `JINXAI-OmniRF-2B-v2` | `1.8B` · `940 MB` (`Q4_K_M`) | Re-trained multimodal Qwen2-VL-2B + RF0 + v2 JINXAI SFT (`2,000` examples) | Default instant brain (`>= 52 tok/s` Vulkan0); native `---\n---` double-EOM (`>= 97%` self-seal rate), native `[1]` citations, native `/rag` & 12D awareness fluency. |
| **08** | `JINXAI-OmniRF-8B-v2` | `7.7B` · `3.65 GB` (`Q3_K_M`) | English-pruned (`151,936 -> 94,848` vocab, `-467.7M` params) Qwen3-8B + DeepSeek-R1 + v2 SFT | Flagship reasoning & `HyperAgent Council` brain; target `+15pp` over v1 on multi-hop citation synthesis & real non-simulated `D:\SUPERAGENTS` A/B lift. |
| **09** | `JINXAI-Coder-3B` | `3.1B` · `1.85 GB` (`Q4_K_M`) | `Qwen2.5-Coder-3B` + LoRA on repo AST, Python/JS/GLSL/Vulkan & G3 Red-Proof tests | Powers `Code`, `Code Genius Ladder` & `Self-Program`; target `>= 72%` HumanEval-plus & `>= 90%` `py_compile` first-try pass rate. |
| **10** | `JINXAI-PatchDiff-1.5B` | `1.5B` · `920 MB` (`Q4_K_M`) | Diff-specialized coder trained strictly on minimal `TARGET -> REPLACEMENT` hunks | Powers `predictive_engineer.py` continuous `Complete -> Over-Complete -> Innovate` loop without rewriting whole files (`< 2%` patch-apply failure). |
| **11** | `JINXAI-AST-Auditor-3B` | `3.1B` · `1.85 GB` (`Q4_K_M`) | Security-tuned coder trained on CWE/CVE diffs, race conditions & SQLi/XSS traps | Powers `AST Code Auditor` & Pro Tier `AST Security Audit` with concrete line-anchored exploit + hardened patch pairs. |
| **12** | `JINXAI-SQL-Schema-1.5B` | `1.5B` · `920 MB` (`Q4_K_M`) | Text-to-SQLite (WAL + FTS5 + JSON1) specialist | Turns natural language into safe read-only analytics across `jinxai_monolith.db`, `web_rag_cache.db`, and `awareness_state.db`. |
| **13** | `JINXAI-BrierOracle-60M` | `60M` · `65 MB` (`FP16` SafeTensors) | Dual-tower (diff-AST + text) probabilistic forecaster trained strictly on Brier/log-loss | Predicts commit break probability, effort hours & risk in `predictive_engineer.py` (falsifier: beats naive base-rate Brier score by `>= 20%`). |

---

### Family C — Futurist Multiplication-Free, Bitwise, SSM & Biologically-Wired Brains

| # | Model Identifier | Params / Footprint | Architecture & Quant | Exact Engineering Role & Falsifiable Target |
|---|---|---|---|---|
| **14** | `JINXAI-BitNet-2B-1.58b` | `2.0B` · `580 MB` (`TQ2_0` / PoT) | Native 1.58-bit ternary (`{-1, 0, +1}`) + Power-of-Two shifts + 4-bit T-MAC LUT (`0` float muls) | Executes directly inside `shaders/bitwise_megakernel.comp` (Vulkan subgroup arithmetic); target `>= 80 tok/s` at `< 650 MB` VRAM with `<= 3%` perplexity gap vs Q4_K_M. |
| **15** | `JINXAI-BioCortex-128D` | `~4M` active · `< 6 MB` (`GGUF v3 Q4_0`) | Scaled `BioLatentBrain` (`d=128, rank=16, top_k=4`), 3-factor local plasticity + wake/sleep replay | Continuous online adaptation with zero backprop during wake; distills permanent `ttl=0` GGUF v3 skills during sleep (`>= 40%` post-sleep surprise reduction). |
| **16** | `JINXAI-SSM-MambaRF-1.4B` | `1.4B` · `820 MB` (`Q4_K_M`) | Mamba-2 Selective State Space Model with constant $O(1)$ per-token memory (no growing KV cache) | Handles 100K+ token continuous logs, RF telemetry streams, and infinite engineering sessions inside `< 1.1 GB` VRAM. |
| **17** | `JINXAI-TTT-FastWeight-1.5B` | `1.5B` · `940 MB` (`Q4_K_M`) | Test-Time Training (TTT-Linear / DeltaNet) inner-loop fast-weight hidden state | Adapts hidden weights on-the-fly to a user's brand-new codebase or domain rules within 1 prompt without fine-tuning. |
| **18** | `JINXAI-Hopfield-SDM-128M` | `128M` · `130 MB` (Bitplane + LSH) | 4-bit SimHash LSH-indexed Modern Hopfield / Sparse Distributed Memory (`O(K·d)`, not `O(P^2)`) | Associative reflection across `1M+` episodic vectors in `< 2 ms` using single-cycle XNOR + `bitCount()` (popcount). |
| **19** | `JINXAI-SpecDraft-135M` | `135M` · `95 MB` (`Q4_K_M`) | **Vocab-matched (`94,848` English BPE)** speculative draft model paired with `OmniRF-8B-v2` | **Lossless 2.0–2.8× tokens/sec speedup** on `OmniRF-8B-Q3_K_M` via EAGLE/speculative tree verification (mathematically identical output distribution). |

---

### Family D — RF Physics, Signal Intelligence & Environmental Sensing (`< 40 MB`)

| # | Model Identifier | Params / Footprint | Architecture & Quant | Exact Engineering Role & Falsifiable Target |
|---|---|---|---|---|
| **20** | `JINXAI-RF-Presence-12M` | `12M` · `14 MB` (`FP16` SafeTensors) | 1D-CNN + temporal attention on read-only `wlanapi.dll` RSSI/AP entropy matrices | Real-time room occupancy, motion state & RF anomaly detection in RF Lab (`>= 92%` held-out accuracy across calibrated room states). |
| **21** | `JINXAI-RF-EntropyNet-8M` | `8M` · `10 MB` (`FP16` SafeTensors) | Denoising VAE projecting raw Wi-Fi sweeps into normalized 12-D RF conditioning vectors | Drives `JINXAI-TE-v1/v2` RF virtual prefix (`rf_zero_exact_err = 0.0`) & `ggml-rf` stochastic seeding. |
| **22** | `JINXAI-RF-Forecast-25M` | `25M` · `28 MB` (`FP16` SafeTensors) | PatchTST / Liquid Time-Constant forecaster | Predicts RF link-quality drops & interference spikes 30 seconds ahead for adaptive sensing. |

---

### Family E — Cross-Modal Vision, Image, Video & Studio Audio (`L2`)

| # | Model Identifier | Params / Footprint | Architecture & Quant | Exact Engineering Role & Falsifiable Target |
|---|---|---|---|---|
| **23** | `JINXAI-TE-v2-Multi` | `64M` · `115 MB` (`FP16` SafeTensors) | Upgraded `JINXAI-TE-v1` (Perceiver + SwiGLU + RF prefix) jointly aligned to CLIP-L + T5-XXL semantics | Replaces stock CLIP text encoders; target `R@1 >= 99.0%`, `val_seq_cos >= 0.96`, `rf_zero_exact_err = 0.0`. |
| **24** | `JINXAI-Art-v2-LCM-Q8` | `860M` · `1.72 GB` (`Q8_0` GGUF) | 2-to-4-step Latent Consistency / Turbo UNet fine-tuned on photoreal, UI & storyboard art | Upgrades `/api/imagine` & `/api/video` keyframes with sharper anatomy, lighting & prompt adherence on 4 GB Vulkan0. |
| **25** | `JINXAI-MotionInterp-45M` | `45M` · `48 MB` (`FP16` SafeTensors) | Lightweight RIFE-class bidirectional optical-flow interpolator on Vulkan | Upgrades `/api/video` from cosine cross-dissolve to genuine fluid 24fps optical-flow camera motion (`< 150 ms/frame`). |
| **26** | `JINXAI-Voice-Kokoro-82M` | `82M` · `85 MB` (ONNX / SafeTensors) | StyleTTS2 / Kokoro-82M neural speech synthesizer (`> 3×` faster than real-time on CPU) | Upgrades `/api/audio` from Windows SAPI to studio-grade neural voice synthesis (Pro Tier flagship!). |
| **27** | `JINXAI-AudioCraft-Mini-150M` | `150M` · `160 MB` (`FP16` SafeTensors) | Residual-VQ latent audio transformer for 48kHz stereo SFX, ambient pads & stems | Upgrades `/api/audio` Pro 48kHz Stereo Mastering from procedural DSP to neural sound design. |

---

### Family F — Meta-Orchestration & Autonomous Self-Evolution

| # | Model Identifier | Params / Footprint | Architecture & Quant | Exact Engineering Role & Falsifiable Target |
|---|---|---|---|---|
| **28** | `JINXAI-MetaSkill-1.5B` | `1.5B` · `920 MB` (`Q4_K_M`) | Trained on verified `jinxai_data/self_skills/` + `D:\SUPERAGENTS` persona splits & A/B promotion contracts | Autonomously designs new verified Python skills, splits monolithic prompts into 4-persona SuperAgents, and emits statistical A/B falsifiers. |

---

## 3. Execution Order, Modal A100 Cost & Kill Criteria

| Wave | Models Built | Est. Modal A100 Cost (`TRAINING_ONLY`) | Measurable Win (Kill Criterion if Missed) |
|---|---|---:|---|
| **Wave 1 (Immediate)** | `#19 SpecDraft-135M`, `#07 OmniRF-2B-v2`, `#08 OmniRF-8B-v2` | `~$2.50` | `>= 2.0×` speedup on `OmniRF-8B-Q3_K_M` + `>= 95%` native `---\n---` EOM & `[1]` citation compliance. |
| **Wave 2 (Intelligence)** | `#01 Router-0.5B`, `#02 QueryForge-0.5B`, `#03 Reranker-110M`, `#09 Coder-3B` | `~$3.50` | `+25%` `/rag` & Web RAG Recall@3 + `>= 90%` first-try `py_compile` on `Code`/`Self-Program`. |
| **Wave 3 (Pro Media)** | `#25 MotionInterp-45M`, `#26 Voice-Kokoro-82M`, `#23 TE-v2-Multi` | `~$4.00` | Real optical-flow 24fps `/api/video` + studio neural TTS in `/api/audio` (directly justifies `$19/mo` Pro Tier). |
| **Wave 4 (Frontier)** | `#14 BitNet-2B-1.58b`, `#16 MambaRF-1.4B`, `#17 TTT-FastWeight-1.5B`, `#18 Hopfield-SDM-128M` | `~$12.00` | `>= 80 tok/s` zero-float-multiply Vulkan megakernel + constant-memory 100K-token sessions on 4 GB VRAM. |
