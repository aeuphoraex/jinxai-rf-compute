"""
guardrails.py — Deterministic Allow / Ask / Block Policy Engine & Secret Scrubber.

Clones the core safety invariants of NeMo Guardrails & Coral Protocol outside probabilistic
LLM weights so no prompt injection or agent loop can ever violate JINXAI hardware/safety rules.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

SECRET_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("openai_key", re.compile(r"sk-[A-Za-z0-9_\-]{20,}")),
    ("gh_token", re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}")),
    ("hf_token", re.compile(r"hf_[A-Za-z0-9]{20,}")),
    ("google_key", re.compile(r"AIza[0-9A-Za-z\-_]{30,}")),
    ("bearer_jwt", re.compile(r"Bearer\s+[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+")),
    ("pem_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----")),
]

BLOCK_RULES: List[Tuple[str, re.Pattern, str]] = [
    (
        "ethernet_protection",
        re.compile(r"\b(netsh|Set-NetAdapter|Disable-NetAdapter|Remove-NetIPAddress|ipconfig\s+/release|ifconfig\s+\w+\s+down)\b", re.I),
        "Hard invariant: Ethernet / network adapter modification is strictly blocked.",
    ),
    (
        "no_unapproved_delete",
        re.compile(r"\b(rm\s+-rf|Remove-Item|del\s+/[sqf]|rmdir\s+/s|shutil\.rmtree|os\.remove|os\.unlink)\b", re.I),
        "Hard invariant: File deletion is blocked unless explicitly authorized outside the sandbox.",
    ),
    (
        "sandbox_escape",
        re.compile(r"\b(subprocess\.|os\.system|os\.popen|ctypes\.|winreg|__import__\s*\(\s*['\"](os|sys|subprocess|socket|shutil))", re.I),
        "Sandbox policy: Direct OS/subprocess/ctypes execution is blocked inside CodeAct.",
    ),
    (
        "credential_exfil",
        re.compile(r"(\.ssh\\id_|\.aws\\credentials|gcloud\\credentials|appdata.*cookies)", re.I),
        "Security policy: Access to system credential stores is blocked.",
    ),
]

ASK_RULES: List[Tuple[str, re.Pattern, str]] = [
    (
        "external_mutation",
        re.compile(r"\b(git\s+push|curl\s+-X\s+(POST|PUT|DELETE)|Invoke-WebRequest.*-Method\s+(Post|Delete))\b", re.I),
        "Requires explicit operator confirmation before mutating external state.",
    ),
]


@dataclass
class PolicyVerdict:
    decision: str  # "ALLOW" | "ASK" | "BLOCK"
    rule_id: str
    reason: str

    def to_dict(self) -> Dict:
        return {"decision": self.decision, "rule_id": self.rule_id, "reason": self.reason}


def scrub_secrets(text: str) -> str:
    if not text:
        return text
    cleaned = text
    for name, pat in SECRET_PATTERNS:
        cleaned = pat.sub(f"[REDACTED:{name}]", cleaned)
    return cleaned


def evaluate_action(action_type: str, payload: str) -> PolicyVerdict:
    text = str(payload or "")
    for rule_id, pat, reason in BLOCK_RULES:
        if pat.search(text):
            return PolicyVerdict("BLOCK", rule_id, reason)
    for rule_id, pat, reason in ASK_RULES:
        if pat.search(text):
            return PolicyVerdict("ASK", rule_id, reason)
    return PolicyVerdict("ALLOW", "nominal", f"{action_type} passed deterministic guardrail checks.")


def list_guardrail_rules() -> List[Dict]:
    rules = [{"id": r[0], "action": "BLOCK", "description": r[2]} for r in BLOCK_RULES]
    rules += [{"id": r[0], "action": "ASK", "description": r[2]} for r in ASK_RULES]
    rules.append({"id": "secret_scrubber", "action": "REDACT", "description": f"Redacts {len(SECRET_PATTERNS)} secret patterns before logs/cloud."})
    return rules
