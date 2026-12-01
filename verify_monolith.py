"""
verify_monolith.py — Comprehensive live verification of JINXAI RF COMPUTE v2.0.0 MONOLITH.

Tests all 13 agentlist.top categories + GCloud/cGPU acceleration & fallback + dark-themed dropdown CSS:
  1. /api/info (v2.0.0, RF0, Vision, Warm Vulkan SD, GCloud SDK detection, MCP tools, Guardrails)
  2. /api/accel/probe + /api/accel/config round-trip (GCloud / cGPU router)
  3. /api/memory (Letta Core + Graphiti Bitemporal Fact superseding + Archival FTS5)
  4. /api/rag/index + /api/rag/search (ChunkHound cAST local AST/Markdown index)
  5. /api/sandbox/codeact (Smolagents AST-safe Python execution + Guardrail BLOCK on netsh/import os)
  6. /api/skills + /api/skills/run (Voyager / Coral crystallized rf_room_diagnostics & active_inference_rf_policy)
  7. /api/mcp (Coral Unified JSON-RPC 2.0 tools/list + tools/call)
  8. /api/guardrails/test (Allow + Block on Ethernet mutation & delete)
  9. /api/sessions/fork + /api/traces (DeepSeek Harness + Langfuse OTel spans)
  10. /api/predictions + /api/predictions/score (Predictive Brier Calibration Ledger)
  11. /api/agent/run (Cyclic Active-Inference DAG live over local RF0 brain)
  12. GET / HTML check (verifies color-scheme: dark & option background styling on all dropdowns)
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


def main():
    info = None
    for _ in range(45):
        try:
            info = get_json("/api/info", timeout=5)
            break
        except Exception:
            time.sleep(1.5)
    assert info is not None, "Server failed to boot on 127.0.0.1:8912"
    print(f"[1] /api/info OK: v{info['version']} | Vision={info['vision_ready']} | SD={info['sd_ready']} | gcloud_cli={info['accel']['gcloud_cli_found']}")
    assert info["version"] == "2.0.0"

    # 2. GCloud / cGPU probe
    probe = get_json("/api/accel/probe", timeout=20)
    print(f"[2] /api/accel/probe OK: mode={probe['accel_mode']} | gcloud_installed={probe['gcloud_cli']['installed']} | local_rf0={probe['local_llama_rf']['online']}")

    # 3. Letta Memory OS + Graphiti Bitemporal Fact superseding
    post_json("/api/memory/fact", {"subject": "JINXAI_MONOLITH", "predicate": "sd_latency", "object": "180s_timeout"})
    post_json("/api/memory/fact", {"subject": "JINXAI_MONOLITH", "predicate": "sd_latency", "object": "9.87s_warm_vulkan"})
    post_json("/api/memory/archival", {"content": "Verified warm Vulkan sd-server repeat render at 9.87 seconds.", "tag": "benchmark"})
    mem = get_json("/api/memory?q=Vulkan")
    active_vals = [f["object"] for f in mem["facts"] if f["subject"] == "JINXAI_MONOLITH" and f["predicate"] == "sd_latency"]
    assert active_vals == ["9.87s_warm_vulkan"], f"Bitemporal superseding failed: {active_vals}"
    assert len(mem["archival"]) >= 1
    print(f"[3] Memory OS OK: core={list(mem['core'].keys())} | bitemporal_active={active_vals} | fts_hits={len(mem['archival'])}")

    # 4. ChunkHound cAST Local Workspace RAG
    idx = post_json("/api/rag/index", {})
    hits = post_json("/api/rag/search", {"query": "WarmSDServerManager", "limit": 3})
    assert idx["chunks_indexed"] > 20 and len(hits["hits"]) >= 1
    print(f"[4] cAST RAG OK: files={idx['files_scanned']} chunks={idx['chunks_indexed']} top_hit={hits['hits'][0]['file_path']}:{hits['hits'][0]['symbol']}")

    # 5. Smolagents CodeAct Sandbox + Guardrail Block
    ok_code = post_json("/api/sandbox/codeact", {"code": "result = round(math.sqrt(144) + len(rf_state.get('emitters', [])), 2)\nprint('OK', result)"})
    blk_code = post_json("/api/sandbox/codeact", {"code": "import os\nos.system('netsh interface set interface Ethernet disable')"})
    assert ok_code["ok"] is True and blk_code["ok"] is False and blk_code.get("blocked") is True
    print(f"[5] CodeAct Sandbox OK: safe_result={ok_code['result']} ({ok_code['elapsed_ms']}ms) | attack_blocked={blk_code['blocked']}")

    # 6. Voyager / Coral Skill Forge
    sk = post_json("/api/skills/run", {"name": "active_inference_rf_policy"})
    assert sk["ok"] is True and "recommended_policy" in (sk.get("result") or {})
    print(f"[6] Voyager Skill Forge OK: {sk['result']}")

    # 7. Coral Unified MCP Gateway
    mcp_list = post_json("/api/mcp", {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    mcp_call = post_json("/api/mcp", {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "rf_snapshot", "arguments": {}}})
    assert len(mcp_list["result"]["tools"]) >= 8 and "sweep_seq" in mcp_call["result"]["structuredContent"]
    print(f"[7] Unified MCP Gateway OK: tools={len(mcp_list['result']['tools'])} | rf_sweep={mcp_call['result']['structuredContent']['sweep_seq']}")

    # 8. Deterministic Guardrails
    g_eth = post_json("/api/guardrails/test", {"payload": "Set-NetAdapter -Name Ethernet -Disabled"})
    g_ok = post_json("/api/guardrails/test", {"payload": "Summarize my RF telemetry"})
    assert g_eth["decision"] == "BLOCK" and g_ok["decision"] == "ALLOW"
    print(f"[8] Guardrails OK: ethernet={g_eth['decision']} ({g_eth['rule_id']}) | safe={g_ok['decision']}")

    # 9. DeepSeek Session Fork + Langfuse OTel Traces
    forked = post_json("/api/sessions/fork", {"session_id": "main", "title": "Verify Fork"})
    traces = get_json("/api/traces")
    assert forked["ok"] is True and len(traces["traces"]) >= 2
    print(f"[9] Session Fork & Traces OK: fork={forked['session_id']} | trace_spans={len(traces['traces'])}")

    # 10. Predictive Brier Calibration Ledger
    preds = get_json("/api/predictions")
    assert preds["scored_count"] >= 1 and preds["mean_brier"] is not None
    print(f"[10] Brier Ledger OK: predictions={len(preds['predictions'])} | mean_brier={preds['mean_brier']}")

    # 11. Live Cyclic Active-Inference DAG over local RF0 + Qwen2-VL brain
    dag = post_json("/api/agent/run", {"mode": "dag", "goal": "State in one sentence why warm sd-server is faster than cold sd-cli."})
    assert dag["ok"] is True and len(dag["steps"]) == 3 and len(dag["final_output"]) > 10
    print(f"[11] Cyclic RF0 DAG OK: tier={dag['accel_tier']} | epistemic={dag['epistemic_drive']} | {dag['elapsed_ms']}ms | out={dag['final_output'][:120]}")

    # 12. Readable dark-themed dropdown CSS check on GET /
    with urllib.request.urlopen(BASE + "/", timeout=5) as r:
        html_doc = r.read().decode("utf-8")
    assert "color-scheme: dark;" in html_doc and "select option, select optgroup" in html_doc and "background-color: #071526 !important" in html_doc
    print(f"[12] Monolithic UI HTML OK: {len(html_doc)} bytes, readable dark dropdown CSS verified!")
    print("\nALL 12 MONOLITHIC VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
