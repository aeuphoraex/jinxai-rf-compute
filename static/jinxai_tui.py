#!/usr/bin/env python3
"""
jinxai_tui.py — JINXAI RF-AI COMPUTE SYSTEM Interactive Terminal Interface (TUI)
================================================================================
Stdlib-only Python 3.10+ ANSI TUI (zero external pip dependencies).
Connects to local `http://127.0.0.1:8912` (default) or `--remote https://ai.dubwarz.live`.

Run:
  python jinxai_tui.py
  python jinxai_tui.py --remote
  python jinxai_tui.py --once "/status"
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

# Enable ANSI escape sequences on Windows 10/11 consoles
if os.name == "nt":
    os.system("")

# ANSI Color Palette (Obsidian / Cyan / Violet / Emerald / Amber)
RST = "\x1b[0m"
BOLD = "\x1b[1m"
DIM = "\x1b[2m"
CYAN = "\x1b[38;2;56;224;255m"
VIOLET = "\x1b[38;2;167;139;250m"
GREEN = "\x1b[38;2;52;211;153m"
AMBER = "\x1b[38;2;245;158;11m"
ROSE = "\x1b[38;2;244;63;94m"
MUTED = "\x1b[38;2;148;163;184m"
WHITE = "\x1b[38;2;238;244;255m"

MODEL_ALIASES = {
    "2b": "jinxai-omnirf-2b",
    "8b": "jinxai-omnirf-8b",
    "coder": "jinxai-coder-1.5b",
    "router": "jinxai-router-0.5b",
    "1.5b": "jinxai-omnirf-1.5b-v2",
    "fp32": "jinxai-omnirf-fp32",
}


class JinxaiTUI:
    def __init__(self, base_url: str) -> None:
        self.base = base_url.rstrip("/")
        self.web_mode = "auto"
        self.history: List[Dict[str, str]] = []
        self.session_id = "tui_main"

    def _req(self, path: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 35.0) -> Tuple[int, str]:
        headers = {"User-Agent": "JINXAI-TUI/4.3"}
        body = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.base + path, data=body, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, resp.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode("utf-8", "replace")
        except Exception as exc:
            return 0, json.dumps({"error": str(exc)})

    def _get_json(self, path: str) -> Dict[str, Any]:
        st, txt = self._req(path, timeout=8.0)
        try:
            return json.loads(txt)
        except Exception:
            return {"ok": False, "status": st, "error": txt[:200]}

    def draw_header(self) -> None:
        cols = max(68, min(108, shutil.get_terminal_size((88, 24)).columns))
        info = self._get_json("/api/info")
        swap = self._get_json("/api/swap/status")
        ap = info.get("active_profile") or {}
        model_id = ap.get("id", "offline")
        ram = swap.get("system_ram") or {}
        ram_str = f"{ram.get('ram_used_pct', '--')}% ({ram.get('avail_ram_gb', '--')} GB free)" if ram else "--"
        slot = "LLM" if swap.get("llm_resident") else ("IMG" if swap.get("visual_resident") else "PARKED")

        top = f"{CYAN}╭{'─' * (cols - 2)}╮{RST}"
        bot = f"{CYAN}╰{'─' * (cols - 2)}╯{RST}"
        mid = f"{CYAN}├{'─' * (cols - 2)}┤{RST}"
        title = f" ⚡ JINXAI RF-AI COMPUTE SYSTEM · Terminal UI (v4.3)  [{self.base}]"
        stat1 = f" Brain: {model_id}   |   Swap: {slot}   |   RAM: {ram_str}   |   Web: {self.web_mode}"
        cmds = " /model <2b|8b|coder|router|fp32> · /web <auto|on|off> · /rag · /bio · /bitwise · /te16k · /ws · /park"

        print(top)
        print(f"{CYAN}│{RST}{BOLD}{WHITE}{title[:cols-2].ljust(cols-2)}{RST}{CYAN}│{RST}")
        print(mid)
        print(f"{CYAN}│{RST}{GREEN}{stat1[:cols-2].ljust(cols-2)}{RST}{CYAN}│{RST}")
        print(f"{CYAN}│{RST}{MUTED}{cmds[:cols-2].ljust(cols-2)}{RST}{CYAN}│{RST}")
        print(bot)

    def print_help(self) -> None:
        print(f"\n{BOLD}{CYAN}JINXAI TUI Commands:{RST}")
        print(f"  {WHITE}<message>{RST}                          Stream 12D-aware Chat + Auto-Web citations")
        print(f"  {CYAN}/model <2b|8b|coder|router|fp32>{RST}   Instant non-blocking GGUF brain switch")
        print(f"  {CYAN}/web <auto|on|off>{RST}                 Set live Web RAG grounding mode")
        print(f"  {CYAN}/rag <list|index|read FILE|QUERY>{RST}  Browse, index, read, or search workspace files")
        print(f"  {CYAN}/superagent <id> <task>{RST}            Run verified-answer | code-genius-ladder | code-auditor")
        print(f"  {CYAN}/te16k <prompt>{RST}                    Run 3-pass 16K VLM 2x micro-detailing")
        print(f"  {CYAN}/bio <status|wake|sleep|think ...>{RST} Run Bio-Latent GGUF v3 Q4_0 Brain cycles")
        print(f"  {CYAN}/bitwise <run|pot|lut|ssm|sdm ...>{RST} Run 0-Mul Bitwise Engine & 4 plugins")
        print(f"  {CYAN}/ws <list|post TXT|ask TXT>{RST}        Collaborative Workspaces & in-room AI")
        print(f"  {CYAN}/park{RST}                              Park all resident GGUFs to free RAM/VRAM")
        print(f"  {CYAN}/status · /clear · /quit{RST}           Refresh telemetry, clear screen, or exit\n")

    def stream_chat(self, prompt: str) -> None:
        self.history.append({"role": "user", "content": prompt})
        payload = {
            "session_id": self.session_id,
            "messages": self.history[-10:],
            "web_mode": self.web_mode,
            "n_predict": 224,
        }
        req = urllib.request.Request(
            self.base + "/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "JINXAI-TUI/4.3"},
        )
        print(f"\n{BOLD}{VIOLET}JINXAI ▸{RST} ", end="", flush=True)
        reply_parts: List[str] = []
        sources: List[Dict[str, Any]] = []
        done_meta: Dict[str, Any] = {}
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    try:
                        ev = json.loads(line[5:].strip())
                    except Exception:
                        continue
                    etype = ev.get("type")
                    if etype == "sources":
                        sources = ev.get("sources") or []
                    elif etype == "token":
                        txt = ev.get("text", "")
                        reply_parts.append(txt)
                        sys.stdout.write(txt)
                        sys.stdout.flush()
                    elif etype == "done":
                        done_meta = ev
                    elif etype == "error":
                        print(f"\n{ROSE}[Error: {ev.get('message')}]{RST}")
        except Exception as exc:
            print(f"\n{ROSE}[Chat error: {exc}]{RST}")
            return

        print()
        if sources:
            print(f"{MUTED}🌐 Sources:{RST}")
            for i, s in enumerate(sources, 1):
                print(f"  {CYAN}[{i}]{RST} {s.get('title', 'Source')} {DIM}({s.get('url', '')}){RST}")
        if done_meta:
            tok_s = done_meta.get("tok_s", "--")
            eom = done_meta.get("eom_status", "--")
            print(f"{DIM}  [{tok_s} tok/s · EOM: {eom}]{RST}")
        full = "".join(reply_parts).strip()
        if full:
            self.history.append({"role": "assistant", "content": full})

    def handle_line(self, line: str) -> bool:
        txt = line.strip()
        if not txt:
            return True
        if txt in ("/quit", "/exit", "exit", "quit"):
            return False
        if txt in ("/help", "help", "?"):
            self.print_help()
            return True
        if txt == "/clear":
            os.system("cls" if os.name == "nt" else "clear")
            self.draw_header()
            return True
        if txt == "/status":
            self.draw_header()
            return True
        if txt == "/park":
            st, body = self._req("/api/swap/park", {})
            print(f"{GREEN}[PARK HTTP {st}]{RST} {body[:260]}")
            return True
        if txt.startswith("/web"):
            mode = txt[4:].strip().lower() or "auto"
            if mode in ("auto", "on", "off", "deep"):
                self.web_mode = mode
                print(f"{CYAN}[Web RAG mode -> {self.web_mode}]{RST}")
            else:
                print(f"{AMBER}Use: /web auto | on | off{RST}")
            return True
        if txt.startswith("/model"):
            arg = txt[6:].strip().lower()
            pid = MODEL_ALIASES.get(arg, arg)
            if not pid:
                print(f"{AMBER}Aliases: {', '.join(MODEL_ALIASES.keys())}{RST}")
                return True
            st, body = self._req("/api/profile", {"id": pid})
            d = json.loads(body) if body.startswith("{") else {"raw": body}
            if st == 200:
                print(f"{GREEN}[Model Active]{RST} {(d.get('active_profile') or {}).get('name', pid)}")
            else:
                print(f"{ROSE}[Switch Error {st}]{RST} {d.get('error', body[:160])}")
            return True
        if txt.startswith("/rag"):
            rest = txt[4:].strip()
            if not rest or rest.lower().startswith("list"):
                st, body = self._req("/api/rag/files")
                d = json.loads(body)
                for e in (d.get("entries") or [])[:35]:
                    tag = f"{CYAN}[DIR] {RST}" if e.get("is_dir") else f"{MUTED}[FILE]{RST}"
                    print(f"  {tag} {e.get('name')}")
            elif rest.lower().startswith("index"):
                st, body = self._req("/api/rag/index", {})
                print(f"{GREEN}[RAG INDEX]{RST} {body}")
            elif rest.lower().startswith("read "):
                st, body = self._req("/api/rag/read", {"path": rest[5:].strip(), "max_chars": 2000})
                d = json.loads(body)
                print(d.get("content") if d.get("ok") else f"{ROSE}{d.get('error')}{RST}")
            else:
                st, body = self._req("/api/rag/search", {"query": rest, "limit": 5})
                d = json.loads(body)
                for h in d.get("hits") or []:
                    print(f"{CYAN}[{h['file_path']}:{h['start_line']}]{RST} {h['content'][:160].replace(chr(10), ' ')}")
            return True
        if txt.startswith("/te16k"):
            p = txt[6:].strip() or "obsidian glass studio with glowing cyan neon tubes"
            st, body = self._req("/api/te/detail", {"prompt": p, "passes": 3, "use_vlm": True}, timeout=60)
            d = json.loads(body)
            print(f"{VIOLET}[TE-v2-16K]{RST} {d.get('detail_multiplier_final')} · {d.get('base_tokens')}->{d.get('final_tokens')} tok · objects={d.get('anchored_objects')}")
            print(f"{DIM}{str(d.get('detailed_prompt', ''))[:420]}{RST}")
            return True
        if txt.startswith("/bio"):
            parts = txt[4:].strip().split(None, 1)
            sub = parts[0].lower() if parts else "status"
            arg = parts[1] if len(parts) > 1 else ""
            if sub == "wake": st, body = self._req("/api/bio-brain/wake", {"steps": 15, "use_rf": True})
            elif sub == "sleep": st, body = self._req("/api/bio-brain/sleep", {"replay_steps": 35})
            elif sub == "think": st, body = self._req("/api/bio-brain/think", {"prompt": arg or "tui pulse", "ticks": 6})
            else: st, body = self._req("/api/bio-brain/status")
            print(f"{AMBER}[BIO-BRAIN {st}]{RST} {body[:420]}")
            return True
        if txt.startswith("/bitwise"):
            parts = txt[8:].strip().split(None, 1)
            sub = parts[0].lower() if parts else "run"
            arg = parts[1] if len(parts) > 1 else "tui bitwise pulse"
            pmap = {"pot": "gguf_pot_transcoder", "lut": "tmac_lut_compiler", "ssm": "ssm_fastweight_bridge", "sdm": "lsh_hopfield_sdm"}
            if sub in pmap:
                st, body = self._req("/api/bitwise/plugins/run", {"plugin_id": pmap[sub], "prompt": arg})
            else:
                st, body = self._req("/api/bitwise/run", {"prompt": arg})
            print(f"{CYAN}[BITWISE {st}]{RST} {body[:420]}")
            return True
        if txt.startswith("/superagent"):
            parts = txt[11:].strip().split(None, 1)
            aid = parts[0] if len(parts) == 2 else "verified-answer"
            task = parts[1] if len(parts) == 2 else (parts[0] if parts else "summarize system status")
            st, body = self._req("/api/superagents/run", {"agent_id": aid, "task": task}, timeout=90)
            d = json.loads(body)
            print(f"{VIOLET}[SUPERAGENT {aid}]{RST}\n{d.get('output', body[:420])}")
            return True
        if txt.startswith("/ws"):
            rest = txt[3:].strip()
            if not rest or rest == "list":
                st, body = self._req("/api/workspaces")
                print(f"{CYAN}[WORKSPACES]{RST} {body[:420]}")
            elif rest.startswith("post "):
                st, body = self._req("/api/workspaces/main/post", {"author": "TUI-Operator", "content": rest[5:].strip()})
                print(f"{GREEN}[POSTED]{RST} {body[:260]}")
            elif rest.startswith("ask "):
                st, body = self._req("/api/workspaces/main/ask-ai", {"author": "TUI-Operator", "prompt": rest[4:].strip()}, timeout=60)
                print(f"{VIOLET}[ROOM AI]{RST} {body[:420]}")
            return True

        self.stream_chat(txt)
        return True

    def run_repl(self) -> None:
        self.draw_header()
        while True:
            try:
                line = input(f"\n{BOLD}{CYAN}jinxai ❯ {RST}")
            except (EOFError, KeyboardInterrupt):
                print(f"\n{MUTED}Goodbye.{RST}")
                break
            if not self.handle_line(line):
                break


def main() -> None:
    parser = argparse.ArgumentParser(description="JINXAI RF-AI COMPUTE SYSTEM Terminal UI")
    parser.add_argument("--url", default=os.environ.get("JINXAI_API_URL", "http://127.0.0.1:8912"))
    parser.add_argument("--remote", action="store_true", help="Connect to https://ai.dubwarz.live")
    parser.add_argument("--once", default="", help="Execute a single command and exit")
    args = parser.parse_args()

    url = "https://ai.dubwarz.live" if args.remote else args.url
    tui = JinxaiTUI(url)
    if args.once:
        tui.handle_line(args.once)
    else:
        tui.run_repl()


if __name__ == "__main__":
    main()
