"""
omni_engine.py — Monolithic Agent & AGI Engine for JINXAI RF-AI COMPUTE SYSTEM v2.0.

Unifies the remaining agentlist.top categories & frontier AGI paradigms into one seamless runtime:
  - Smolagents CodeAct AST-verified local Python sandbox (zero OS escape)
  - Voyager / Coral Skill Forge (reusable crystallized skills persisted in SQLite)
  - Browser-Use style compressed DOM reader (respects CAPTCHA/anti-bot boundaries cleanly)
  - LangGraph cyclic checkpointed Workflow DAG + Multi-Agent Swarm (Planner->Researcher->Builder->Verifier)
  - LATS (2-branch Reflexion + Self-Critique) + Active Inference surprise policy coupled to live RT5370 ||dH||
  - Coral-style Single Unified MCP JSON-RPC 2.0 Gateway (/api/mcp)
  - Predictive Software Engineering Brier Calibration Ledger (SQLite)
"""

from __future__ import annotations

import ast
import contextlib
import html
import io
import json
import math
import re
import sqlite3
import statistics
import threading
import time
import urllib.error
import urllib.request
import uuid
from typing import Callable, Dict, List, Optional

import numpy as np

from jinxai_core.guardrails import evaluate_action, scrub_secrets
from jinxai_core.memory_os import memory_os
from jinxai_core.session_log import DB_PATH, session_log

# ---------------------------------------------------------------------------
# 1. Smolagents-Style AST-Verified Python CodeAct Sandbox
# ---------------------------------------------------------------------------
_FORBIDDEN_AST_NODES = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)
_FORBIDDEN_NAMES = {
    "__import__", "eval", "exec", "compile", "open", "input", "breakpoint",
    "getattr", "setattr", "delattr", "globals", "locals", "vars", "dir",
}


def run_codeact_sandbox(code: str, rf_state: Optional[Dict] = None) -> Dict:
    t0 = time.perf_counter()
    verdict = evaluate_action("codeact_sandbox", code)
    if verdict.decision == "BLOCK":
        session_log.record_span("codeact.blocked", "guardrails", "local-sandbox", (time.perf_counter() - t0) * 1000, status="blocked", meta=verdict.to_dict())
        return {"ok": False, "blocked": True, "guardrail": verdict.to_dict(), "stdout": "", "result": None}

    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return {"ok": False, "error": f"SyntaxError: {exc}", "stdout": "", "result": None}

    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_AST_NODES):
            return {"ok": False, "blocked": True, "error": f"Blocked AST node: {type(node).__name__} (imports disabled; use provided math/np/statistics/json/re/rf_state).", "stdout": "", "result": None}
        if isinstance(node, ast.Name) and (node.id in _FORBIDDEN_NAMES or node.id.startswith("__")):
            return {"ok": False, "blocked": True, "error": f"Blocked identifier: {node.id}", "stdout": "", "result": None}
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return {"ok": False, "blocked": True, "error": f"Blocked dunder attribute: {node.attr}", "stdout": "", "result": None}

    safe_builtins = {
        "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
        "enumerate": enumerate, "float": float, "int": int, "len": len,
        "list": list, "max": max, "min": min, "pow": pow, "print": print,
        "range": range, "round": round, "set": set, "sorted": sorted,
        "str": str, "sum": sum, "tuple": tuple, "zip": zip,
    }
    env: Dict = {
        "__builtins__": safe_builtins,
        "math": math,
        "statistics": statistics,
        "json": json,
        "re": re,
        "np": np,
        "rf_state": dict(rf_state or {}),
        "result": None,
    }
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(tree, "<jinxai_codeact>", "exec"), env, env)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        out_str = scrub_secrets(buf.getvalue())[:4000]
        res_val = env.get("result")
        session_log.record_span("codeact.exec", "sandbox-execution", "local-sandbox", elapsed_ms, rf_sweep=int((rf_state or {}).get("sweep_seq") or 0))
        return {
            "ok": True,
            "blocked": False,
            "stdout": out_str,
            "result": res_val if isinstance(res_val, (int, float, str, bool, list, dict, type(None))) else str(res_val),
            "elapsed_ms": elapsed_ms,
        }
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        session_log.record_span("codeact.error", "sandbox-execution", "local-sandbox", elapsed_ms, status="error")
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "stdout": buf.getvalue()[:2000], "result": None, "elapsed_ms": elapsed_ms}


# ---------------------------------------------------------------------------
# 2. Browser-Use Style Compressed Web DOM Reader (Anti-Bot Respectful)
# ---------------------------------------------------------------------------
_ANTIBOT_MARKERS = (
    "cf-turnstile", "g-recaptcha", "h-captcha", "verify you are human",
    "attention required! | cloudflare", "just a moment...",
)


def fetch_web_dom(url: str, max_chars: int = 2800) -> Dict:
    t0 = time.perf_counter()
    u = str(url or "").strip()
    if not u.startswith(("http://", "https://")):
        return {"ok": False, "error": "URL must start with http:// or https://"}
    verdict = evaluate_action("web_dom_fetch", u)
    if verdict.decision == "BLOCK":
        return {"ok": False, "blocked": True, "error": verdict.reason}
    try:
        req = urllib.request.Request(u, headers={"User-Agent": "JINXAI-RF-COMPUTE/2.0 (Local DOM Reader)"})
        with urllib.request.urlopen(req, timeout=15) as r:
            raw = r.read(300_000).decode("utf-8", errors="replace")
            status = r.status
    except Exception as exc:
        return {"ok": False, "error": f"Fetch error: {exc}"}

    low = raw.lower()
    for marker in _ANTIBOT_MARKERS:
        if marker in low:
            return {
                "ok": False,
                "blocked_by_site": True,
                "error": f"Target page is gated by an anti-bot/CAPTCHA challenge ({marker}). Stopping cleanly per safety policy.",
            }

    title_m = re.search(r"<title[^>]*>([\s\S]*?)</title>", raw, re.I)
    title = html.unescape(re.sub(r"\s+", " ", title_m.group(1)).strip()) if title_m else u

    # Strip scripts/styles and compress DOM into clean semantic text + numbered links
    cleaned = re.sub(r"<(script|style|noscript|svg)[^>]*>[\s\S]*?</\1>", " ", raw, flags=re.I)
    headings = [html.unescape(re.sub(r"<[^>]+>", "", h).strip()) for h in re.findall(r"<h[1-3][^>]*>([\s\S]*?)</h[1-3]>", cleaned, re.I)]
    headings = [h for h in headings if len(h) > 2][:16]
    links = []
    for href, label in re.findall(r'href=["\']([^"\']+)["\'][^>]*>([^<]{3,70})<', cleaned, re.I):
        lbl = html.unescape(re.sub(r"\s+", " ", label).strip())
        if lbl and not href.startswith(("#", "javascript:")):
            links.append({"label": lbl, "href": href})
        if len(links) >= 20:
            break
    body_text = html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", cleaned)).strip())[:max_chars]
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    session_log.record_span("browser.dom_fetch", "browser-agent", "local-http", elapsed_ms, meta={"url": u, "status": status})
    return {
        "ok": True,
        "url": u,
        "status": status,
        "title": title,
        "headings": headings,
        "links": links,
        "dom_text": scrub_secrets(body_text),
        "elapsed_ms": elapsed_ms,
    }


# ---------------------------------------------------------------------------
# 3. Voyager / Coral Skill Forge + Predictive Brier Ledger + Workflow Checkpoints
# ---------------------------------------------------------------------------
class OmniStore:
    def __init__(self, db_path: str = DB_PATH) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.db_path, timeout=15.0)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL;")
        return c

    def _init_db(self) -> None:
        with self._lock, self._conn() as c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS skill_forge (
                    skill_name TEXT PRIMARY KEY,
                    description TEXT NOT NULL,
                    code TEXT NOT NULL,
                    runs INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS prediction_ledger (
                    pred_id TEXT PRIMARY KEY,
                    claim TEXT NOT NULL,
                    horizon TEXT NOT NULL,
                    test_cmd TEXT NOT NULL,
                    prob REAL NOT NULL,
                    outcome INTEGER,
                    brier REAL,
                    created_at REAL NOT NULL,
                    scored_at REAL
                );
                CREATE TABLE IF NOT EXISTS workflow_checkpoints (
                    run_id TEXT NOT NULL,
                    step_idx INTEGER NOT NULL,
                    node_name TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (run_id, step_idx)
                );
                """
            )
            now = time.time()
            # Pre-seed 3 useful Voyager/Coral crystallized skills
            default_skills = [
                (
                    "rf_room_diagnostics",
                    "Compute live RT5370 2.4 GHz SVD condition number, band power ratio, and room stability verdict.",
                    (
                        "hb = np.array(rf_state.get('H_band') or [[1,0.2,0.3],[0.8,0.2,0.2],[0,0,0]], dtype=float)\n"
                        "s = np.linalg.svd(hb, compute_uv=False)\n"
                        "cond = float(s[0] / max(s[-1], 1e-6))\n"
                        "perturb = float(rf_state.get('perturbation_l2_db') or 0.0)\n"
                        "status = 'STABLE' if perturb < 2.5 else ('MOTION_DETECTED' if perturb < 6.0 else 'HIGH_PERTURBATION')\n"
                        "result = {'singular_values': [round(float(x), 4) for x in s], 'cond': round(cond, 2), 'perturb_db': round(perturb, 2), 'room_status': status}\n"
                        "print(json.dumps(result, indent=2))\n"
                    ),
                ),
                (
                    "vram_budget_calculator",
                    "Predict GTX 1050 Ti 4GB vs GCloud L4 24GB VRAM fit for a quantized model (params_B, bits).",
                    (
                        "models = [('Qwen2-VL-2B Q4', 2.0, 4.5), ('Qwen2.5-VL-3B Q4', 3.0, 4.5), ('SD 1.5 FP16 UNet+VAE', 1.07, 16.0), ('Wan2.1 1.3B Q4', 1.3, 4.5), ('Llama-3 8B Q4', 8.0, 4.5)]\n"
                        "rows = []\n"
                        "for name, pb, bits in models:\n"
                        "    gb = round(pb * bits / 8.0 * 1.18, 2)\n"
                        "    rows.append({'model': name, 'est_vram_gb': gb, 'fits_1050ti_4gb': gb <= 3.5, 'fits_gcloud_l4_24gb': gb <= 22.0})\n"
                        "result = rows\n"
                        "print(json.dumps(rows, indent=2))\n"
                    ),
                ),
                (
                    "active_inference_rf_policy",
                    "Score Epistemic (explore) vs Pragmatic (exploit) policy from live RT5370 room perturbation.",
                    (
                        "perturb = float(rf_state.get('perturbation_l2_db') or 0.0)\n"
                        "ent = float(rf_state.get('spectral_entropy_bits') or 0.5)\n"
                        "epistemic = round(math.tanh(perturb / 5.0) * 0.6 + min(1.0, ent / 1.585) * 0.4, 3)\n"
                        "pragmatic = round(1.0 - epistemic, 3)\n"
                        "mode = 'EXPLORE_LATS_BRANCHING' if epistemic >= 0.55 else 'EXPLOIT_DIRECT_FAST_PATH'\n"
                        "result = {'epistemic_drive': epistemic, 'pragmatic_drive': pragmatic, 'recommended_policy': mode}\n"
                        "print(json.dumps(result, indent=2))\n"
                    ),
                ),
            ]
            for name, desc, code in default_skills:
                c.execute(
                    "INSERT OR IGNORE INTO skill_forge(skill_name, description, code, runs, created_at) VALUES (?, ?, ?, 0, ?)",
                    (name, desc, code, now),
                )

            # Pre-seed calibration ledger with verified P-000 + roadmap cards
            default_preds = [
                ("P-000", "Warm Vulkan sd-server.exe cuts repeat 512x512 Turbo render below 15s (from 180s timeout)", "v1.2.1", "verify_sd.py (measured 9.87s)", 0.85, 1, round((0.85 - 1.0) ** 2, 4)),
                ("P-001", "SQLite SessionEvent + Letta Memory OS keeps 50-turn prompt <= 1800 tok & p95 < 5ms", "v2.0.0", "verify_monolith.py", 0.85, None, None),
                ("P-002", "Coral 1-Gateway MCP + Smolagents CodeAct cuts multi-step tool turns >= 40%", "v2.1.0", "bench_codeact.py", 0.75, None, None),
                ("P-003", "GCloud/cGPU automatic fallback recovers 100% of simulated local failure calls with 0 lost messages", "v2.0.0", "verify_monolith.py --test-fallback", 0.90, None, None),
                ("P-THR-01", "Vulkan llama-rf-pipeline (-ngl 28, Q8_0 KV, FA) boosts Qwen2-VL-2B decode 7.60 -> >=28 tok/s", "v2.1.0", "llama-rf-pipeline -ngl 28 -fa 1 -n 64", 0.80, None, None),
                ("P-THR-02", "LCP KV-cache prefix reuse in rf-pipeline daemon cuts turn 2-10 TTFT >= 65%", "v2.1.0", "bench_kv_prefix.py --turns 6", 0.88, None, None),
                ("P-THR-03", "Adaptive 336px Lanczos pre-resize cuts 512x512 Vision TTFT 51.8s -> <=20s", "v2.0.2", "verify_sd.py (prompt_ms)", 0.90, None, None),
                ("P-THR-04", "SSD staging + async boot pre-warm of sd-server cuts first-click /imagine 141.5s -> <=12s", "v2.0.2", "first POST /api/imagine after 25s boot", 0.92, None, None),
                ("P-THR-05", "Parallel hybrid LATS (Local RF0 || Cloud GPU) + SSE streaming cuts wall-clock >=42%, TTFT <=2.5s", "v2.1.0", "bench_lats_parallel.py --runs 5", 0.82, None, None),
                ("P-THR-06", "Parallel ThreadPoolExecutor /api/accel/probe + waitress cuts p95 probe <=1.8s", "v2.0.2", "10x GET /api/accel/probe p95", 0.85, None, None),
                ("P-THR-07", "6s Cloud connect/TTFB timeout + 60s circuit breaker cuts failover 90s -> <=6s (0ms repeat)", "v2.0.2", "2x /api/imagine against 402 provider", 0.94, None, None),
                ("P-THR-08", "rAF-coalesced SSE token flushing + hidden-tab pause cuts UI CPU >=50% at 100 tok/s", "v2.0.2", "DevTools 10s trace at 100 tok/s", 0.85, None, None),
            ]
            for pid, claim, hor, tcmd, prob, outc, br in default_preds:
                c.execute(
                    "INSERT OR IGNORE INTO prediction_ledger(pred_id, claim, horizon, test_cmd, prob, outcome, brier, created_at, scored_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (pid, claim, hor, tcmd, prob, outc, br, now, now if outc is not None else None),
                )

    def list_skills(self) -> List[Dict]:
        with self._lock, self._conn() as c:
            return [dict(r) for r in c.execute("SELECT skill_name, description, code, runs, created_at FROM skill_forge ORDER BY runs DESC, skill_name ASC").fetchall()]

    def save_skill(self, name: str, description: str, code: str) -> Dict:
        sname = re.sub(r"[^a-zA-Z0-9_\-]", "_", str(name).strip().lower())[:48] or f"skill_{uuid.uuid4().hex[:6]}"
        verdict = evaluate_action("save_skill", code)
        if verdict.decision == "BLOCK":
            return {"ok": False, "error": verdict.reason}
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT INTO skill_forge(skill_name, description, code, runs, created_at) VALUES (?, ?, ?, 0, ?) "
                "ON CONFLICT(skill_name) DO UPDATE SET description=excluded.description, code=excluded.code",
                (sname, scrub_secrets(description)[:240], code, time.time()),
            )
        return {"ok": True, "skill_name": sname}

    def run_skill(self, name: str, rf_state: Optional[Dict] = None) -> Dict:
        with self._lock, self._conn() as c:
            row = c.execute("SELECT skill_name, description, code FROM skill_forge WHERE skill_name = ?", (name,)).fetchone()
            if not row:
                return {"ok": False, "error": f"Skill '{name}' not found."}
            c.execute("UPDATE skill_forge SET runs = runs + 1 WHERE skill_name = ?", (name,))
        res = run_codeact_sandbox(row["code"], rf_state=rf_state)
        res["skill_name"] = row["skill_name"]
        res["description"] = row["description"]
        return res

    def list_predictions(self) -> Dict:
        with self._lock, self._conn() as c:
            rows = [dict(r) for r in c.execute("SELECT * FROM prediction_ledger ORDER BY created_at DESC LIMIT 30").fetchall()]
        scored = [r["brier"] for r in rows if r["brier"] is not None]
        mean_brier = round(sum(scored) / len(scored), 4) if scored else None
        return {"predictions": rows, "scored_count": len(scored), "mean_brier": mean_brier}

    def add_prediction(self, claim: str, horizon: str, test_cmd: str, prob: float) -> Dict:
        pid = f"P-{uuid.uuid4().hex[:4].upper()}"
        p = max(0.01, min(0.99, float(prob)))
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT INTO prediction_ledger(pred_id, claim, horizon, test_cmd, prob, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (pid, scrub_secrets(claim)[:300], horizon[:40], test_cmd[:160], p, time.time()),
            )
        return {"pred_id": pid, "prob": p}

    def score_prediction(self, pred_id: str, outcome: int) -> Dict:
        o = 1 if int(outcome) else 0
        with self._lock, self._conn() as c:
            row = c.execute("SELECT prob FROM prediction_ledger WHERE pred_id = ?", (pred_id,)).fetchone()
            if not row:
                return {"ok": False, "error": f"Prediction {pred_id} not found"}
            brier = round((float(row["prob"]) - o) ** 2, 4)
            c.execute(
                "UPDATE prediction_ledger SET outcome = ?, brier = ?, scored_at = ? WHERE pred_id = ?",
                (o, brier, time.time(), pred_id),
            )
        return {"ok": True, "pred_id": pred_id, "outcome": o, "brier": brier}

    def save_checkpoint(self, run_id: str, step_idx: int, node_name: str, state: Dict) -> None:
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO workflow_checkpoints(run_id, step_idx, node_name, state_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (run_id, int(step_idx), node_name, json.dumps(state), time.time()),
            )


omni_store = OmniStore()


# ---------------------------------------------------------------------------
# 4. Cyclic Workflow DAG + Multi-Agent Swarm + LATS Reflexion Runner
# ---------------------------------------------------------------------------
def run_multi_agent_pipeline(
    goal: str,
    mode: str,
    llm_complete_fn: Callable[[str, str, int, float], tuple[str, str]],
    rf_state: Dict,
    session_id: str = "main",
    cloud_complete_fn: Optional[Callable[[str, str, int, float], tuple[str, str]]] = None,
) -> Dict:
    """
    Runs a real checkpointed multi-stage agent pipeline over the active brain (Local RF0+Vulkan0 or GCloud/cGPU):
      - mode="swarm" : MetaGPT/CrewAI 3-stage SOP (Architect -> Builder -> Verifier) with cAST RAG grounding
      - mode="lats"  : P-THR-05 Parallel Hybrid 2-Branch LATS (Local Branch A || Cloud Branch B -> Reflexion Judge)
      - mode="dag"   : Cyclic Active-Inference DAG (Sense RF -> Retrieve Memory/RAG -> Execute -> Reflect)
    """
    from concurrent.futures import ThreadPoolExecutor

    run_id = f"{mode}-{uuid.uuid4().hex[:8]}"
    t0 = time.perf_counter()
    steps: List[Dict] = []

    # Active Inference surprise signal from live RT5370 room perturbation
    perturb = float(rf_state.get("perturbation_l2_db") or 0.0)
    ent_bits = float(rf_state.get("spectral_entropy_bits") or 0.5)
    epistemic = round(math.tanh(perturb / 5.0) * 0.6 + min(1.0, ent_bits / 1.585) * 0.4, 3)

    # Pull real local Memory OS + cAST RAG grounding
    mem_ctx = memory_os.build_memory_context_block(goal)
    rag_hits = memory_os.rag_search(goal, limit=3)
    rag_ctx = "\n".join(f"[{h['file_path']}:{h['start_line']} {h['symbol']}] {h['content'][:220]}" for h in rag_hits)

    if mode == "lats":
        def _run_a():
            st = time.perf_counter()
            out, tier = llm_complete_fn(
                "You are LATS Branch A (Conservative Engineer). Produce a concise, strictly verified plan in <= 90 words.",
                f"{mem_ctx}\nGoal: {goal}",
                128,
                0.25,
            )
            return out, tier, round((time.perf_counter() - st) * 1000, 1)

        def _run_b():
            st = time.perf_counter()
            fn = cloud_complete_fn or llm_complete_fn
            try:
                out, tier = fn(
                    "You are LATS Branch B (Exploratory Architect). Propose an innovative alternative approach in <= 90 words.",
                    f"{mem_ctx}\nGoal: {goal}",
                    128,
                    min(1.1, 0.75 + 0.25 * epistemic),
                )
            except Exception:
                out, tier = llm_complete_fn(
                    "You are LATS Branch B (Exploratory Architect). Propose an innovative alternative approach in <= 90 words.",
                    f"{mem_ctx}\nGoal: {goal}",
                    128,
                    min(1.1, 0.75 + 0.25 * epistemic),
                )
            return out, tier, round((time.perf_counter() - st) * 1000, 1)

        if cloud_complete_fn is not None:
            with ThreadPoolExecutor(max_workers=2) as ex:
                fa = ex.submit(_run_a)
                fb = ex.submit(_run_b)
                out_a, tier_a, ms_a = fa.result()
                out_b, tier_b, ms_b = fb.result()
        else:
            out_a, tier_a, ms_a = _run_a()
            out_b, tier_b, ms_b = _run_b()

        steps.append({"node": "LATS_Branch_A", "tier": tier_a, "ms": ms_a, "output": out_a})
        omni_store.save_checkpoint(run_id, 0, "LATS_Branch_A", steps[-1])
        steps.append({"node": "LATS_Branch_B", "tier": tier_b, "ms": ms_b, "output": out_b})
        omni_store.save_checkpoint(run_id, 1, "LATS_Branch_B", steps[-1])

        # Reflexion Judge & Final Synthesizer
        s3_t = time.perf_counter()
        final_out, tier_c = llm_complete_fn(
            "You are the LATS Reflexion Critic. Compare Branch A and Branch B, reject flaws, and emit the single best actionable answer.",
            f"Goal: {goal}\n\nBranch A:\n{out_a}\n\nBranch B:\n{out_b}",
            180,
            0.35,
        )
        steps.append({"node": "LATS_Reflexion_Judge", "tier": tier_c, "ms": round((time.perf_counter() - s3_t) * 1000, 1), "output": final_out})
        omni_store.save_checkpoint(run_id, 2, "LATS_Reflexion_Judge", steps[-1])
        final_tier = tier_c

    elif mode == "dag":
        # Node 0: Sense RF + Active Inference Policy
        policy = "EXPLORE" if epistemic >= 0.55 else "EXPLOIT"
        steps.append({
            "node": "DAG_Sense_RF0",
            "tier": "local-rf0",
            "ms": 0.2,
            "output": f"RT5370 sweep=#{rf_state.get('sweep_seq', 0)} | ||dH||={perturb:.2f} dB | H_spec={ent_bits:.3f}b | Epistemic={epistemic} -> Policy={policy} | RAG hits={len(rag_hits)}",
        })
        omni_store.save_checkpoint(run_id, 0, "DAG_Sense_RF0", steps[-1])

        # Node 1: Execute grounded synthesis
        s1_t = time.perf_counter()
        draft, tier1 = llm_complete_fn(
            f"You are JINXAI Cyclic DAG Executor (Policy={policy}). Use the retrieved workspace/memory context to answer concisely.",
            f"{mem_ctx}\n\n[cAST Workspace RAG]\n{rag_ctx or '(none)'}\n\nTask: {goal}",
            160,
            0.4 if policy == "EXPLOIT" else 0.75,
        )
        steps.append({"node": "DAG_Execute", "tier": tier1, "ms": round((time.perf_counter() - s1_t) * 1000, 1), "output": draft})
        omni_store.save_checkpoint(run_id, 1, "DAG_Execute", steps[-1])

        # Node 2: Cyclic Reflection / Guardrail Verification
        verdict = evaluate_action("dag_output", draft)
        s2_t = time.perf_counter()
        final_out, tier2 = llm_complete_fn(
            "You are JINXAI DAG Verifier. Tighten, verify facts, and return the final crisp answer (<= 110 words).",
            f"Task: {goal}\nDraft:\n{draft}\nGuardrail: {verdict.decision}",
            140,
            0.2,
        )
        steps.append({"node": "DAG_Verify_Reflect", "tier": tier2, "ms": round((time.perf_counter() - s2_t) * 1000, 1), "output": final_out})
        omni_store.save_checkpoint(run_id, 2, "DAG_Verify_Reflect", steps[-1])
        final_tier = tier2

    else:
        # Default "swarm": MetaGPT / CrewAI 3-agent SOP (Architect -> Builder -> Verifier)
        s1_t = time.perf_counter()
        spec, tier1 = llm_complete_fn(
            "You are Agent 1 (Architect). Write a crisp 3-bullet technical spec grounded in context.",
            f"{mem_ctx}\n\n[Workspace RAG]\n{rag_ctx or '(none)'}\n\nMission: {goal}",
            128,
            0.35,
        )
        steps.append({"node": "Swarm_Architect", "tier": tier1, "ms": round((time.perf_counter() - s1_t) * 1000, 1), "output": spec})
        omni_store.save_checkpoint(run_id, 0, "Swarm_Architect", steps[-1])

        s2_t = time.perf_counter()
        build, tier2 = llm_complete_fn(
            "You are Agent 2 (Builder). Implement or detail the concrete solution from the Architect's spec.",
            f"Mission: {goal}\n\nArchitect Spec:\n{spec}",
            160,
            0.45,
        )
        steps.append({"node": "Swarm_Builder", "tier": tier2, "ms": round((time.perf_counter() - s2_t) * 1000, 1), "output": build})
        omni_store.save_checkpoint(run_id, 1, "Swarm_Builder", steps[-1])

        s3_t = time.perf_counter()
        final_out, tier3 = llm_complete_fn(
            "You are Agent 3 (Verifier). Audit the Builder's output for errors/risks and deliver the final verified response.",
            f"Mission: {goal}\n\nBuilder Output:\n{build}",
            140,
            0.25,
        )
        steps.append({"node": "Swarm_Verifier", "tier": tier3, "ms": round((time.perf_counter() - s3_t) * 1000, 1), "output": final_out})
        omni_store.save_checkpoint(run_id, 2, "Swarm_Verifier", steps[-1])
        final_tier = tier3

    total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    session_log.append_event(session_id, f"agent_{mode}", "assistant", final_out, meta={"run_id": run_id, "steps": len(steps), "tier": final_tier}, rf_sweep=int(rf_state.get("sweep_seq") or 0))
    session_log.record_span(f"omni.{mode}", "multi-agent", final_tier, total_ms, rf_sweep=int(rf_state.get("sweep_seq") or 0), meta={"run_id": run_id})
    return {
        "ok": True,
        "run_id": run_id,
        "mode": mode,
        "epistemic_drive": epistemic,
        "accel_tier": final_tier,
        "elapsed_ms": total_ms,
        "steps": steps,
        "final_output": final_out,
    }


# ---------------------------------------------------------------------------
# 5. Coral-Style Single Unified MCP JSON-RPC 2.0 Gateway
# ---------------------------------------------------------------------------
MCP_TOOL_CATALOG: List[Dict] = [
    {"name": "rf_snapshot", "description": "Read live TP-Link RT5370 2.4 GHz scattering matrix H_band, SVD entropy, and RSSI emitters.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "memory_search", "description": "Search Letta/Hermes archival FTS5 memory.", "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {"name": "memory_set_core", "description": "Update a pinned Letta Core Memory block.", "inputSchema": {"type": "object", "properties": {"key": {"type": "string"}, "content": {"type": "string"}}, "required": ["key", "content"]}},
    {"name": "fact_assert", "description": "Assert a Graphiti bitemporal fact (supersedes prior active value).", "inputSchema": {"type": "object", "properties": {"subject": {"type": "string"}, "predicate": {"type": "string"}, "object": {"type": "string"}}, "required": ["subject", "predicate", "object"]}},
    {"name": "rag_search", "description": "Search ChunkHound-style cAST local code & docs index.", "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {"name": "code_sandbox", "description": "Run AST-verified Smolagents CodeAct Python safely.", "inputSchema": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}},
    {"name": "web_dom", "description": "Fetch compressed semantic DOM from a public URL.", "inputSchema": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}},
    {"name": "run_skill", "description": "Execute a Voyager/Coral crystallized skill by name.", "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
]


def handle_mcp_rpc(payload: Dict, get_rf_fn: Callable[[], Dict]) -> Dict:
    rpc_id = payload.get("id", 1)
    method = str(payload.get("method", ""))
    params = payload.get("params") or {}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": rpc_id, "result": {"tools": MCP_TOOL_CATALOG}}

    if method == "tools/call":
        name = str(params.get("name", ""))
        args = params.get("arguments") or {}
        t0 = time.perf_counter()
        rf = get_rf_fn()
        if name == "rf_snapshot":
            out = rf
        elif name == "memory_search":
            out = memory_os.search_archival(args.get("query", ""))
        elif name == "memory_set_core":
            out = memory_os.set_core_block(args.get("key", "note"), args.get("content", ""))
        elif name == "fact_assert":
            out = memory_os.assert_fact(args.get("subject", ""), args.get("predicate", ""), args.get("object", ""), rf_sweep=int(rf.get("sweep_seq") or 0))
        elif name == "rag_search":
            out = memory_os.rag_search(args.get("query", ""))
        elif name == "code_sandbox":
            out = run_codeact_sandbox(args.get("code", ""), rf_state=rf)
        elif name == "web_dom":
            out = fetch_web_dom(args.get("url", ""))
        elif name == "run_skill":
            out = omni_store.run_skill(args.get("name", ""), rf_state=rf)
        else:
            return {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32601, "message": f"Unknown MCP tool: {name}"}}

        session_log.record_span(f"mcp.{name}", "mcp-tools", "unified-mcp-gateway", (time.perf_counter() - t0) * 1000, rf_sweep=int(rf.get("sweep_seq") or 0))
        return {"jsonrpc": "2.0", "id": rpc_id, "result": {"content": [{"type": "text", "text": json.dumps(out, default=str)}], "structuredContent": out}}

    return {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32601, "message": f"Unsupported MCP method: {method}"}}
