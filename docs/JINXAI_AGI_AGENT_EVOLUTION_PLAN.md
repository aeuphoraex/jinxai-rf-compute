# JINXAI RF COMPUTE → JINXAI OMNI-AGENT OS
## Predictive Evolution Plan, `agentlist.top` 13-Category Coverage & Full AI Agent / AGI Architectural Synthesis

**Version Baseline:** `JINXAI RF COMPUTE v1.2.1` (Verified live: `llama.cpp` + `ggml-rf` `51.7 ns` seqlock + `libmtmd` Qwen2-VL + persistent warm Vulkan `sd-server.exe` at **`9.87 s`** repeat `512×512` on GTX 1050 Ti + Stitch `XENO-RF` UI)  
**Methodology:** Grounded in `predictive-software-engineering` (`arXiv:2507.09089` METR `1.19×` integration-tax prior, `arXiv:2608.13867` *Harness Beats Model*, `arXiv:2103.07068` JIT effort-aware triage, and falsifiable 5-field Brier-scored prediction cards).  
**Source Directory Audited:** `https://www.agentlist.top/en/` (all 13 live `/en/category/*` domains + 39 head-to-head comparison benchmarks + 2025–2026 frontier agent & AGI architectures).

---

## 1. Executive Thesis: "Harness = Body, Model = Brain, RF0 = Physical Senses"

Empirical evidence (`arXiv:2608.13867`) shows that **agent reliability is governed more by the harness (event state, memory paging, tool sandboxing, verification, guardrails, and trace observability) than by raw base-model parameters**. Meanwhile, 99% of open-source AI agents are disembodied text loops running on pseudo-random software state.

**JINXAI RF COMPUTE** already owns a rare, real-hardware foundation:
1. **Native C++ Inference Core (`D:\llama.cpp`):** `ggml-rf.dll` (`RF0`), `cb_eval` tensor hook (`-0.7%` overhead), `libmtmd` vision, and `llama-rf-pipeline.exe --daemon`.
2. **Warm Vulkan Image Core (`sd-server.exe`):** Persistent GTX 1050 Ti Vulkan0 daemon (`9.87 s` warm `512×512` Turbo, `0 s` checkpoint reload, CFG doubling guard).
3. **Physical RF Sensory Substrate (`Wi-Fi 2` TP-Link RT5370, Ethernet untouched):** Real 2.4 GHz multipath scattering matrix $H_{\text{band}}(t)$, Jacobi SVD spectral entropy, room perturbation $\|\Delta H\|_2$, analog log-RSSI front-end, and hardware TSF/multipath entropy.
4. **Consumer + Telemetry Dual-Mode UI (`XENO-RF`):** Clean Basic chatbot + full Advanced live telemetry deck.

**Strategic Goal:** Clean-room clone and unify the **winning architectural primitive** from **every single one of the 13 categories on `agentlist.top/en/`** AND **every major AGI / self-improving paradigm** into **6 lean, local-first, single-EXE-packable subsystems**—avoiding dependency bloat while remaining 100% runnable on local 4 GB VRAM hardware and horizontally scalable to RunPod / Hugging Face cloud GPUs.

---

## 2. Complete Mapping of All 13 `agentlist.top/en/` Categories

Every live category at `https://www.agentlist.top/en/category/*` mapped to its benchmark leaders, extracted **core architectural invariant**, JINXAI clean-room clone module, and honest RT5370 RF synergy:

| # | `agentlist.top` Category | Benchmark Codebases Studied | Reverse-Engineered Winning Primitive | JINXAI Target Module | Honest `RF0` Synergy |
|---|---|---|---|---|---|
| 1 | **`agent-framework`** (`/en/category/agent-framework/`) | LangGraph, CrewAI, AutoGen, PydanticAI, Smolagents, Mastra, OpenAI Agents SDK, Google ADK, DeepSeek Harness | **Append-only `SessionEvent` log** (`deepseek-harness`) + **cyclic checkpointed state graph** (`LangGraph`) + **Code-as-Action execution** (`Smolagents`) + **typed schema validation** (`PydanticAI`) | `jinxai_core/graph_runtime.py` + `session_log.py` | Hardware RF entropy seeds non-degenerate branching in LATS/MCTS rollouts; room perturbation triggers adaptive check-in policies |
| 2 | **`agent-memory`** (`/en/category/agent-memory/`) | Letta (MemGPT), Mem0, Graphiti, Zep, Hermes Agent (`MEMORY.md` + FTS5) | **OS-style 3-tier self-editing memory** (Core RAM block / Recall SQLite FTS5 / Archival) + **bitemporal facts** (`t_valid` vs `t_recorded`, Graphiti) + **head/tail-preserving context compression** (Hermes) | `jinxai_core/memory_os.py` | Episodes tagged with live 2.4 GHz room RF signature ($H_{\text{band}}$, sweep seq) for physical presence/context recall; optional `D=10,240`-bit HDC sketch benchmarked vs SQLite FTS5 |
| 3 | **`agent-tools`** (`/en/category/agent-tools/`) | Firecrawl, Ragas, DeepEval, ChunkHound, Deslop-Please, NVIDIA SkillEvaluator | **Crystallized Skill Library** (Voyager/Coral: validated multi-step tool scripts promoted to 1-call deterministic tools) + **automated eval harness** (Ragas/DeepEval) | `jinxai_core/skill_forge.py` + `eval_harness.py` | Hardware RNG for unbiased randomized eval sampling & Monte Carlo ablation tests |
| 4 | **`browser-agent`** (`/en/category/browser-agent/`) | Browser-Use, Skyvern, Agent-Browser, Playwright MCP, Chrome DevTools MCP | **Compressed DOM accessibility tree + numbered visual bounding-box overlay** fed into native Vision-Language (`Qwen2-VL`/`Qwen2.5-VL`) for resilient element targeting | `jinxai_core/browser_driver.py` | Uses existing local `libmtmd` vision pipeline directly—zero paid vision API required |
| 5 | **`chat-ui`** (`/en/category/chat-ui/`) | Open WebUI, AnythingLLM, LobeChat, Cherry Studio, NextChat | **Dual-mode Basic/Advanced UI** + **session branching/forking** (derived from `SessionEvent` log) + multimodal drag/paste + artifacts/canvas viewer + model/preset switcher | `static/index.html` (`XENO-RF v2.0+`) | Already live! Upgrade with live Trace Tree drawer, Memory Inspector, Branch/Fork tree, and Workflow DAG canvas |
| 6 | **`coding-agent`** (`/en/category/coding-agent/`) | Claude Code, Aider, Cline, OpenHands, Continue, Cody, Gemini CLI, Hermes Agent, OpenCode | **Tree-sitter repo-map + AST-scoped surgical edits + atomic git commits** (`arXiv:2607.03332` anti-lumping rule) + test-driven edit-verify loop | `jinxai_core/coder_agent.py` | Uses `predictive-software-engineering` JIT risk scoring on changed lines before committing |
| 7 | **`mcp-tools`** (`/en/category/mcp-tools/`) | Playwright MCP, Chrome DevTools MCP, Backplane, Coral Protocol, FastMCP | **Single Unified MCP Gateway** (Coral pattern: 1 compact tool router instead of dumping 80 raw tool schemas into a 2048–4096 token context window) + outbound credential vaulting | `jinxai_core/mcp_gateway.py` | Exposes `RF0` live telemetry, `Qwen2-VL`, and warm Vulkan `sd-server` as native MCP tools to any external host (Claude, Cursor, Antigravity) |
| 8 | **`multi-agent`** (`/en/category/multi-agent/`) | CrewAI, AutoGen, MetaGPT, CAMEL, AutoGPT, OpenAI Swarm / Agents SDK, Coral | **Typed Handoffs** (Agents SDK) + **SOP structured artifact contracts** (MetaGPT: PRD→Spec→Code→Test) + **bounded-depth subagents** (Hermes: max depth 2, isolated toolsets & contexts) | `jinxai_core/swarm_router.py` | Multi-agent roles multiplex over the single resident `llama-rf-pipeline --daemon` + optional RunPod cloud burst |
| 9 | **`observability`** (`/en/category/observability/`) | Langfuse, Helicone, Arize Phoenix, SigNoz | **Nested OpenTelemetry-compatible Trace Spans** recording every LLM turn, tool call, `cb_eval` hook count, `tok/s`, VRAM/RAM delta, and USD/kWh cost attribution | `jinxai_core/telemetry_tracer.py` | Unifies software trace spans with live physical RF sweeps (`sweep_seq`, `||ΔH||`, `H_spec`) in one SQLite timeline |
| 10 | **`rag-tools`** (`/en/category/rag-tools/`) | LlamaIndex, Haystack, RAGFlow, MaxKB, ChunkHound | **cAST (Context-Aware Syntax Tree) chunking + hybrid BM25 (SQLite FTS5) + vector + BFS graph expansion** (ChunkHound) + spill-store for large tool outputs (`deepseek-harness`) | `jinxai_core/hybrid_rag.py` | Zero external DB server required (pure local SQLite FTS5 + `numpy` quantized cosine index) |
| 11 | **`sandbox-execution`** (`/en/category/sandbox-execution/`) | E2B, CubeSandbox, Docker, Pyodide/Wasm, Windows Job Objects | **Tiered Isolation Executor:** Level 0 (AST-restricted Python / Wasm in-process), Level 1 (restricted OS subprocess with Windows Job Object CPU/RAM/timeout caps), Level 2 (Docker / E2B cloud MicroVM) | `jinxai_core/sandbox_exec.py` | Strict network policy ensures sandboxed code can NEVER alter Ethernet or hardware interfaces |
| 12 | **`security-guardrails`** (`/en/category/security-guardrails/`) | NeMo Guardrails, Guardrails AI, DeepSeek Harness | **Deterministic Pre/Post Policy Engine (`Allow / Ask / Block`)** outside LLM weights: secret scrubbing, path allowlists, destructive-command interceptors, prompt-injection delimiter isolation | `jinxai_core/guardrails.py` | Enforces JINXAI's permanent hard invariants (Ethernet untouched, no unapproved deletions, cost caps) in deterministic Python/C++ |
| 13 | **`workflow`** (`/en/category/workflow/`) | Dify, n8n, Langflow, LangGraph | **JSON/YAML-serializable Cyclic DAG + Webhook/Cron Trigger Engine** with durable SQLite checkpoints and visual node editor in Advanced Mode | `jinxai_core/workflow_dag.py` | Supports hardware-triggered workflows (e.g., RF room perturbation event $\|\Delta H\|_2 > \tau$ triggers vision snapshot or alert pipeline) |

---

## 3. Deep Reverse-Engineering Matrix: Frontier AI Agent & AGI Paradigms

Beyond standard directory frameworks, true evolution toward **AGI-grade autonomy** requires replicating the **mathematical and algorithmic primitives** from frontier research codebases—stripped of hype and grounded in testable local implementations:

| Paradigm / Codebase | Core Algorithmic Secret | What Fails in Naive Clones | Clean-Room JINXAI Implementation | Local 4 GB Box Feasibility |
|---|---|---|---|---|
| **DeepSeek Harness (`dsh`)** | Everything is an append-only `SessionEvent` log; UI state, context compression, branching/forking, and crash recovery are pure projections; huge tool outputs go to a **spill store** | Mutable in-memory chat arrays (`history = []`) lose tool traces, break on crash, and blow up small 2K–4K context windows | Replace `history = []` with SQLite `session_events(id, parent_id, kind, payload, spill_ref, rf_sweep)` | **100% Native** (< 2 MB RAM, < 1 ms write) |
| **Nous Hermes Agent** | **"Harness is Body, Model is Brain"**; swappable LLM backends with isolated histories; closed learning loop (`MEMORY.md` + FTS5 + autonomous skill authoring); head/tail-preserving middle compression | Re-explaining preferences every session; losing early system instructions when summarizing long threads | `memory_os.py` + `skill_forge.py` with swappable brains (`local llama.cpp`, `localhost:8765 GGUF`, `RunPod vLLM`, `API`) | **100% Native** |
| **Letta (MemGPT)** | Agent invokes explicit memory syscalls (`core_memory_replace`, `archival_insert`, `archival_search`, `recall_search`) to page knowledge in/out of limited context RAM | Stuffing raw chat transcripts into context until `n_ctx` overflows and silently truncates | 5 built-in memory tools exposed via unified `mcp_gateway.py` with token budget enforcement | **100% Native** (huge win for local 2K–4K `n_ctx`!) |
| **Graphiti / Zep** | **Bitemporal Knowledge Graph**: every edge stores `(valid_from, valid_to, recorded_at)` so contradicted facts are superseded, never blindly duplicated | Vector RAG retrieves outdated facts alongside new facts with equal similarity scores | SQLite edge table `(src, rel, dst, valid_from, valid_to, recorded_at, confidence)` queried alongside FTS5 | **100% Native** |
| **Smolagents (`CodeAgent`)** | LLM writes compact Python code blocks to compose loops, conditionals, and multiple tool calls in **1 turn** instead of 6 sequential JSON tool round-trips | Small 2B–7B models waste 60% of tokens on nested JSON escaping and multi-turn schema overhead | AST-validated restricted Python executor in `sandbox_exec.py` exposing typed tool functions | **100% Native** (`3–5×` fewer LLM turns!) |
| **Coral Protocol** | **Single Unified MCP Server** + **Workflow-to-Tool Crystallization** (successful multi-step scripts saved as 1-call deterministic tools) + credential isolation outside LLM context | Loading 30 MCP servers burns 4,000+ prompt tokens before the user even speaks; leaking API keys into prompts | `mcp_gateway.py` exposes 4 meta-tools (`discover_tools`, `call_tool`, `run_crystallized_skill`, `save_skill`) + `.env` vault injection | **100% Native** |
| **Voyager** | **Automatic Curriculum + Vector-Indexed Executable Skill Library**: agent stores verified code skills, retrieves top-$k$ skills by task embedding, and composes harder skills recursively | Repeating identical debugging journeys across sessions | `skill_forge.py` stores verified Python/workflow skills with unit tests; auto-retrieved into system context on similar tasks | **100% Native** |
| **Reflexion + LATS (MCTS)** | **Verbal Reinforcement Learning** (store concise failure reflections in episodic memory) + **Language Agent Tree Search** (branch $k$ candidate plans, score via deterministic verifier/critic, backpropagate UCB1 value) | Linear ReAct loops commit blindly to the first bad hypothesis and spiral | `reasoning_engine.py`: 2-branch LATS on local 2B/3B (or 4-branch on RunPod 32B+) backed by **real compiler/test/lint verifiers** + RT5370 hardware RNG tie-breaking | **Local: $k=2$ Fast; Cloud: $k=4–8$** |
| **DSPy + TextGrad** | **Declarative Typed Signatures** + **Automated Prompt/Few-Shot Compilation** against a real quantitative evaluation metric (optimize prompt/workflow weights via textual critique gradients) | Hand-tweaking prompts blindly with zero regression benchmark | `optimizer_loop.py`: stores `(signature, metric_fn, devset)` and iteratively mutates system prompts/few-shots, keeping mutations ONLY when devset score improves | **Local: Overnight Batch; Cloud: Fast** |
| **ADAS / AFlow** | **Automated Search over Agent Graph Topologies** (mutating DAG nodes: ensemble, debate, reflect, verify, code-exec) scored on held-out tasks | Static hand-wired workflows underperform on new task families | `workflow_dag.py` JSON graphs can be mutated & benchmarked by `dgm_evolver.py` against `eval_harness.py` | **Local: Offline Eval; Cloud: Full Search** |
| **Darwin Gödel Machine (DGM) & Sakana AI Scientist** | **Empirical Open-Ended Self-Modification Archive**: maintain a population archive of agent harness variants; mutate code in an isolated git worktree/sandbox; keep ONLY variants that strictly improve deterministic benchmark scores (and pass all guardrails) | Unverified "self-modifying AI" destroys its own repo or overfits to training examples | `dgm_evolver.py` (strictly sandboxed git branch + immutable `eval_harness.py` + `predictive-software-engineering` Brier ledger + human `Allow` gate before merge!) | **Strict Sandbox Only (v4.0+)** |
| **OpenCog Hyperon (Neuro-Symbolic)** | **Typed Atomspace / Metagraph** uniting LLM heuristic intuition with exact symbolic rule chaining, constraint solving, and mathematical verification | LLMs hallucinate arithmetic, logic constraints, and state invariants | Hybrid solver layer: LLM proposes structured hypotheses; deterministic Python/Z3/graph rules verify invariants before action | **100% Native (lightweight Python/SQLite metagraph)** |
| **Yann LeCun JEPA (World Model)** | **Abstract Latent-Space State Prediction**: predict *next abstract state vector* $s_{t+1} = f_\theta(s_t, a_t)$ rather than predicting raw pixels/tokens—enabling fast mental simulation before acting | Generating full pixel rollouts or verbose text chains to simulate every candidate action is $100\times$ too slow | **Task/Environment State Predictor**: predict compact state deltas (file-graph diff risk, VRAM/time cost, test-pass probability) before executing actions; score every prediction in the Brier ledger! | **100% Native (zero heavy GPU training needed for operational world-model)** |
| **Active Inference (Free Energy Principle)** | **Unified Perception-Action Loop minimizing Expected Free Energy (Epistemic Value + Pragmatic Value)**: take actions that maximally reduce uncertainty when uncertain, and exploit when confident | Agents either guess wildly without checking tools OR over-search endlessly without acting | `active_inference_policy.py`: scores candidate tools by `info_gain - token_cost - risk`; couples directly to live RT5370 room perturbation $\|\Delta H\|_2$ as a real physical surprise signal! | **100% Native** |

---

## 4. Unified Target Architecture (`JINXAI OMNI-AGENT OS`)

Rather than bolting on 13 separate servers, all 13 `agentlist.top` categories and AGI loops converge into **6 cleanly separated, single-EXE-packable core layers** around our existing native C++ engines:

```mermaid
flowchart TB
    subgraph SENSES["PHYSICAL & MULTIMODAL SENSES (Already Built)"]
        RF["TP-Link RT5370 (RF0)\n51.7 ns Seqlock · H_band · SVD · Hardware RNG"]
        VIS["libmtmd Vision (Qwen2-VL / 2.5-VL)\nImage Input + Browser DOM Screenshots"]
        SD["Warm Vulkan sd-server.exe\n9.87 s Repeat 512x512 · RF Wave img2img"]
    end

    subgraph BRAIN["SWAPPABLE BRAIN ROUTER (Hermes Pattern)"]
        LOCAL["Local llama-rf-pipeline --daemon\n(CPU + ggml-rf cb_eval)"]
        GGUF["Local GGUF Server :8765"]
        CLOUD["Cloud Burst Router\n(RunPod vLLM / HF / API)"]
    end

    subgraph HARNESS["JINXAI AGENT HARNESS CORE (6 Modules, 13 Categories)"]
        LOG["1. SessionEvent Log & Spill Store\n(deepseek-harness: Fork · Replay · Trace · OTel)"]
        MEM["2. Memory OS & Hybrid cAST RAG\n(Letta 3-Tier · Graphiti Bitemporal · ChunkHound FTS5)"]
        GRAPH["3. Cyclic DAG + Multi-Agent + LATS Engine\n(LangGraph · Smolagents CodeAct · Active Inference)"]
        MCP["4. Unified MCP/A2A Gateway + Skill Forge\n(Coral 1-Gateway · Voyager Skills · Browser-Use)"]
        SAFE["5. Tiered Sandbox + Deterministic Guardrails\n(Allow/Ask/Block · Job Objects · Docker/E2B)"]
        EVO["6. Predictive Brier Ledger + DGM/DSPy Evolver\n(Eval Harness · TextGrad · Sandboxed Self-Mutation)"]
    end

    UI["XENO-RF Dual-Mode WebUI + Single EXE + MCP Server\nBasic Chat | Advanced RF/Trace/Memory/DAG Deck"]

    SENSES --> HARNESS
    BRAIN <--> HARNESS
    HARNESS <--> UI
```

---

## 5. Phased Predictive Roadmap (v1.3 → v5.0) with Falsifiable Prediction Cards

Following `predictive-software-engineering`:
- **Base rate:** Measured from our own JINXAI v1.0–v1.2.1 build velocity (`~120–180 LOC/hr` for solo+agent authored greenfield Python/JS, **`1.19×` METR integration tax** applied to vendored C++/browser/sandbox integrations, and explicit `3-point` ranges).
- **Horizons strictly separated:** Change / Task / Release / Market never mixed.
- **Hardware constraint honored:** Every phase MUST run cleanly on local `i5-4460 (4C/4T) + GTX 1050 Ti (4 GB VRAM)` with cloud offload strictly optional.

### Phase A — `v1.3`: Event-Sourced Harness, Memory OS & Deterministic Guardrails
**Categories Covered:** `agent-framework`, `agent-memory`, `observability`, `security-guardrails`, `chat-ui`  
**Primitives Cloned:** `deepseek-harness` (`SessionEvent` log + spill store + session forking), `Letta/MemGPT` (3-tier self-editing memory), `Graphiti` (bitemporal facts), `Langfuse` (nested trace spans), `NeMo Guardrails` (`Allow/Ask/Block` engine).
- **Estimate (3-point, Task Horizon):** Optimistic `6 h` | Reference-Class `11 h` (`×1.19` tax = `13 h`) | Worst-Case `20 h`.
- **VRAM / RAM Delta:** `+0 MB VRAM`, `+25 MB RAM` (SQLite WAL).

```text
PREDICT: Replacing mutable chat history with SQLite SessionEvent + Letta 3-tier Memory OS + Spill Store
         keeps prompt size <= 1,800 tokens across a 50-turn conversation with < 5 ms p95 log latency
         and 0% loss of pinned core facts.
BY:      v1.3.0 release commit
TEST:    python verify_v13_harness.py --turns 50 --assert-p95-ms 5 --assert-core-recall 1.0
FAILS IF: p95 SQLite write > 5 ms, prompt exceeds 1,800 tokens, or any pinned fact is dropped after compression.
SCORE:   [PENDING — p = 0.85, Brier to be scored at v1.3.0]
```

### Phase B — `v1.4`: Unified MCP Gateway, Smolagents CodeAct & Tiered Sandbox
**Categories Covered:** `mcp-tools`, `agent-tools`, `sandbox-execution`, `rag-tools`, `coding-agent`  
**Primitives Cloned:** `Coral Protocol` (1 unified MCP gateway + credential isolation + skill crystallization), `Smolagents` (AST-sandboxed Python CodeAct), `ChunkHound` (`cAST` Tree-sitter/AST code chunking + SQLite FTS5 hybrid search), `Aider/Cline` (surgical diff-edit + atomic git commit check), `E2B` interface contract (local Job-Object sandbox + optional Docker/E2B backend).
- **Estimate (3-point, Task Horizon):** Optimistic `10 h` | Reference-Class `18 h` (`×1.19` = `21.5 h`) | Worst-Case `34 h`.
- **VRAM / RAM Delta:** `+0 MB VRAM`, `+60 MB RAM`.

```text
PREDICT: Using Coral's 1-gateway MCP router + Smolagents CodeAct reduces average multi-step tool-task
         LLM turns by >= 40% and prompt tool-schema overhead by >= 70% compared to raw multi-MCP JSON schemas
         on a 10-task local Qwen2.5-VL-3B benchmark.
BY:      v1.4.0 release commit
TEST:    python bench_codeact_vs_json.py --tasks 10 --model qwen2.5-vl-3b
FAILS IF: CodeAct turn reduction < 40% OR schema token overhead reduction < 70% OR sandbox escapes path allowlist.
SCORE:   [PENDING — p = 0.75, Brier to be scored at v1.4.0]
```

### Phase C — `v2.0`: Cyclic Workflow DAG, Multi-Agent Swarm & Local Vision Browser Agent
**Categories Covered:** `workflow`, `multi-agent`, `browser-agent`  
**Primitives Cloned:** `LangGraph` (cyclic checkpointed state graphs + HITL pause/resume), `MetaGPT/CrewAI/Agents SDK` (SOP artifact contracts + typed handoffs + bounded depth-2 subagents), `Browser-Use/Playwright MCP` (compressed DOM + numbered screenshot boxes routed to local `Qwen2-VL` + `sd-server`), `Active Inference` (epistemic vs pragmatic tool selection + live RT5370 $\|\Delta H\|_2$ physical workflow triggers).
- **Estimate (3-point, Task Horizon):** Optimistic `14 h` | Reference-Class `24 h` (`×1.19` = `28.5 h`) | Worst-Case `45 h`.
- **VRAM / RAM Delta:** `+0 MB VRAM` (Playwright headless runs on CPU; shares resident `Qwen2-VL` + warm `sd-server`).

```text
PREDICT: A cyclic LangGraph-style checkpointed DAG with local Playwright + Qwen2-VL vision completes
         >= 7/10 deterministic local web/UI tasks end-to-end and resumes cleanly after simulated process kill
         from the last SQLite checkpoint with 0 duplicated side-effect calls.
BY:      v2.0.0 release commit
TEST:    python verify_v20_dag_browser.py --tasks 10 --inject-crash-step 2
FAILS IF: < 7/10 tasks pass OR crash-recovery replays an already-committed side-effect node.
SCORE:   [PENDING — p = 0.70, Brier to be scored at v2.0.0]
```

### Phase D — `v3.0`: Voyager Skill Forge, LATS Tree Search & Hybrid Cloud/Single-EXE Packaging
**Categories Covered:** Frontier reasoning + Single-EXE productization + AI Art / RunPod / Hugging Face cloud burst  
**Primitives Cloned:** `Voyager` (automatic skill library with unit-test verification), `Reflexion + LATS` (MCTS branching with compiler/verifier reward + RT5370 hardware RNG), `OpenCog-style` neuro-symbolic invariant verifier, **Nuitka/PyInstaller + Rust Tauri single `JINXAI-RF-Compute.exe`**, and **RunPod / Hugging Face / MimicPC / RunningHub** cloud brain + JINXAI Brand Image Generator burst (see [`SINGLE_EXE_AND_CLOUD_ROADMAP.md`](./SINGLE_EXE_AND_CLOUD_ROADMAP.md)).
- **Estimate (3-point, Task Horizon):** Optimistic `18 h` | Reference-Class `32 h` (`×1.19` = `38 h`) | Worst-Case `60 h`.
- **Release Horizon Test:** Clean Windows VM clone + single-EXE launch with zero preinstalled Python/CUDA/Vulkan SDK.

```text
PREDICT: Voyager Skill Forge + 2-branch LATS increases pass@1 on a held-out 20-task JINXAI coding+RF
         benchmark by >= +15 percentage points over linear ReAct on the same local 3B GGUF brain,
         and the single-EXE installer boots on a clean Windows machine in <= 15 seconds.
BY:      v3.0.0 release tag
TEST:    python eval_lats_voyager.py --tasks 20 && Measure-Command { .\JINXAI-RF-Compute.exe --self-test }
FAILS IF: pass@1 gain < +15 pp OR clean-machine EXE boot > 15s OR any DLL missing.
SCORE:   [PENDING — p = 0.65, Brier to be scored at v3.0.0]
```

### Phase E — `v4.0 → v5.0`: DSPy/TextGrad Compiler, JEPA Operational World Model & Sandboxed Darwin Gödel Machine (DGM)
**Categories Covered:** Recursive Self-Improvement & AGI-Class Autonomy  
**Primitives Cloned:** `DSPy + TextGrad` (automated prompt/signature optimization), `ADAS/AFlow` (automated DAG topology search), `JEPA`-inspired abstract operational world-model (predicts action cost/risk/pass-probability in latent state space without slow token rollouts), and **`Darwin Gödel Machine` (DGM)** empirical evolutionary archive running strictly inside isolated git worktrees + immutable evaluation benchmarks + mandatory human merge gate.
- **Estimate (3-point, Task Horizon):** Optimistic `25 h` | Reference-Class `45 h` (`×1.19` = `53.5 h`) | Worst-Case `85 h`.
- **Safety Invariant (Non-Negotiable):** DGM mutations can NEVER modify `guardrails.py`, `eval_harness.py`, network/Ethernet code, or merge to `main` without passing 100% of deterministic tests + human `Allow`.

```text
PREDICT: Running 20 sandboxed DGM + DSPy/TextGrad generations against a frozen 30-task held-out benchmark
         discovers >= 1 harness/prompt variant that improves held-out score by >= +10 pp with zero
         guardrail violations and improves Brier calibration score by >= 0.03 vs uncalibrated baseline.
BY:      v4.0.0 milestone
TEST:    python dgm_evolver.py --generations 20 --heldout eval_heldout_30.json --strict-guardrails
FAILS IF: Best variant gain < +10 pp on held-out set OR any guardrail violation OR overfitting drop > 5 pp on unseen split.
SCORE:   [PENDING — p = 0.55, Brier to be scored at v4.0.0]
```

---

## 6. Risk Triage & Anti-Failure Engineering Rules (Derived from Literature)

1. **No Microservice Sprawl (`arXiv:2608.13867`):** Every feature ships as a pure Python/SQLite or native C++ module inside `jinxai_core/`. Zero mandatory Redis, Postgres, Neo4j, Kafka, or Docker Desktop for baseline local operation.
2. **No Uncalibrated "AGI" Claims (`arXiv:2507.09089`, `arXiv:2103.07068`):** Every claimed capability improvement MUST be measured on a **held-out test split** excluded from prompt/skill optimization (preventing the `38–45%` data-leakage illusion documented in `JITLine`).
3. **No Same-File Lumping (`arXiv:2607.03332`):** All coding-agent commits must be atomic by intent (feature / fix / config separated).
4. **Honest HDC Constraint (`xzyorbitz-hyper-theory`):** If an associative hypervector sketch is added to `memory_os.py`, it MUST use `D >= 10,240` bits, report its measured top-1 retrieval curve vs $N$ bound items, never claim "lossless", and beat plain SQLite FTS5 on hit-rate per byte before replacing it.
5. **Hardware Honesty (`GTX 1050 Ti 4 GB` + `i5-4460` + `RT5370 1T1R`):** Never claim active TX beamforming or per-subcarrier OFDM phase CSI on 1T1R RT5370; never run > 4 GB VRAM models locally without explicit quantization/offload or RunPod cloud burst.

---

## 7. Calibration Scoreboard (Living Brier Ledger)

| ID | Milestone | Claim Summary | Stated `p` | Outcome `o` | Brier `(p - o)^2` |
|---|---|---|---|---|---|
| `P-000` | `v1.2.1` (Completed) | Warm Vulkan `sd-server.exe` + CFG guard cuts repeat `512×512` Turbo render to `< 15 s` (from `180 s` timeout) | `0.85` | **`1` (`9.87 s` measured)** | **`0.0225`** |
| `P-001` | `v1.3.0` | `SessionEvent` + Letta Memory OS (`<= 1,800 tok`, `< 5 ms` p95, `100%` core recall) | `0.85` | Pending | — |
| `P-002` | `v1.4.0` | Unified Coral MCP Gateway + Smolagents CodeAct (`>= 40%` fewer turns, `>= 70%` less schema bloat) | `0.75` | Pending | — |
| `P-003` | `v2.0.0` | Cyclic Checkpointed DAG + Local Qwen2-VL Browser Agent (`>= 7/10` tasks + crash resume) | `0.70` | Pending | — |
| `P-004` | `v3.0.0` | Voyager Skill Forge + 2-Branch LATS (`>= +15 pp`) + Single EXE clean boot (`<= 15 s`) | `0.65` | Pending | — |
| `P-005` | `v4.0.0` | Sandboxed DGM + DSPy/TextGrad (`>= +10 pp` held-out, `0` guardrail violations, `-0.03` Brier) | `0.55` | Pending | — |

---

## 8. Recommended Immediate Next Build Sprint (`v1.3.0`)

Build the **foundational 4 files** inside `E:\PROJECTS\jinxai-rf-compute\jinxai_core\` right now—zero breaking changes to the live `XENO-RF` UI or `llama.cpp` daemon:
1. `jinxai_core/session_log.py` — Append-only SQLite `SessionEvent` log, spill store for large outputs, session branching/forking, and nested OpenTelemetry-style trace spans (`deepseek-harness` + `Langfuse`).
2. `jinxai_core/memory_os.py` — Letta 3-tier Core/Recall/Archival memory + Graphiti bitemporal fact store + SQLite FTS5 retrieval + head/tail-preserving context compressor (`Letta` + `Graphiti` + `Hermes`).
3. `jinxai_core/guardrails.py` — Deterministic `Allow / Ask / Block` policy gate enforcing JINXAI's invariants (Ethernet protection, no unapproved deletes, secret redaction, cost/step limits) (`NeMo Guardrails` + `Coral`).
4. `jinxai_core/mcp_gateway.py` — Single unified MCP tool router exposing `RF0`, `Qwen2-VL`, warm Vulkan `sd-server`, Memory OS, and Voyager Skill Forge as compact tools (`MCP` + `Coral` + `Voyager`).
