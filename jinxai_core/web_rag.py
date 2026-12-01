"""
JINXAI Web RAG Engine (Zero-API-Key Live Web Access + URL Reader + SQLite Cache)
================================================================================
Stdlib-only Python 3.10+ live web grounding for JINXAI-OmniRF-2B and 8B:
  - Auto-detects freshness/factual queries & pasted http(s):// URLs
  - Conversational query rewriting from recent turns
  - Multi-source zero-key retrieval: Direct URL Reader + DuckDuckGo HTML/Instant + Wikipedia
  - BM25/token-overlap reranking trimmed to a tight ~650-token citation block
    (optimized for 2B/8B models so they stay sharp instead of drowning in HTML)
  - Persistent SQLite WAL cache (1h TTL for search, 6h TTL for URLs)
  - Pro Tier "deep" mode expands to 6 sources + page-body extraction
"""
from __future__ import annotations

import datetime
import hashlib
import html
import json
import math
import re
import sqlite3
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "jinxai_data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DB = DATA_DIR / "web_rag_cache.db"

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"

URL_RE = re.compile(r"https?://[^\s<>'\"()]+", re.IGNORECASE)
FRESHNESS_RE = re.compile(
    r"\b(latest|today|current|currently|now|news|price|weather|release|version|"
    r"2024|2025|2026|2027|who is|what is|when did|where is|stock|crypto|btc|eth|"
    r"update|score|winner|president|ceo|benchmark|arxiv|paper|github|docs|search|look up|google)\b",
    re.IGNORECASE,
)
STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "and", "or",
    "in", "on", "at", "for", "with", "about", "what", "who", "when", "where",
    "how", "why", "can", "you", "me", "tell", "give", "please", "find", "show",
    "this", "that", "it", "from", "by", "as", "do", "does", "did", "my", "your",
}


def _init_cache() -> sqlite3.Connection:
    conn = sqlite3.connect(str(CACHE_DB), timeout=10)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS web_cache (
            cache_key TEXT PRIMARY KEY,
            payload_json TEXT NOT NULL,
            created_at REAL NOT NULL,
            ttl_s INTEGER NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def _cache_get(key: str) -> Optional[Any]:
    try:
        conn = _init_cache()
        row = conn.execute(
            "SELECT payload_json, created_at, ttl_s FROM web_cache WHERE cache_key = ?",
            (key,),
        ).fetchone()
        conn.close()
        if row and (time.time() - float(row[1])) < int(row[2]):
            return json.loads(row[0])
    except Exception:
        pass
    return None


def _cache_set(key: str, payload: Any, ttl_s: int = 3600) -> None:
    try:
        conn = _init_cache()
        conn.execute(
            "INSERT OR REPLACE INTO web_cache (cache_key, payload_json, created_at, ttl_s) VALUES (?, ?, ?, ?)",
            (key, json.dumps(payload), time.time(), int(ttl_s)),
        )
        conn.commit()
        conn.close()
    except Exception:
        pass


def _http_get(url: str, timeout: float = 6.0, ua: str = USER_AGENT) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": ua,
            "Accept": "text/html,application/json;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read(350_000)
        return raw.decode("utf-8", "replace")


def _strip_html(raw_html: str) -> str:
    cleaned = re.sub(r"(?is)<(script|style|noscript|svg|header|footer|nav)[^>]*>.*?</\1>", " ", raw_html)
    cleaned = re.sub(r"(?s)<[^>]+>", " ", cleaned)
    cleaned = html.unescape(cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def should_search_web(prompt: str, web_mode: str = "auto") -> bool:
    mode = (web_mode or "auto").strip().lower()
    if mode in ("off", "false", "0", "none"):
        return False
    if mode in ("on", "true", "1", "force", "deep"):
        return True
    txt = (prompt or "").strip()
    if len(txt) < 4:
        return False
    if URL_RE.search(txt):
        return True
    if FRESHNESS_RE.search(txt):
        return True
    if txt.endswith("?") and len(txt.split()) >= 4:
        return True
    return False


def rewrite_search_query(prompt: str, history: Optional[List[Dict[str, Any]]] = None) -> str:
    """Build a crisp standalone search query from the prompt (and prior turn if ambiguous)."""
    clean = URL_RE.sub("", prompt or "").strip()
    clean = re.sub(r"^(search|look up|google|find|tell me about|what is the)\s+", "", clean, flags=re.IGNORECASE).strip()
    words = clean.split()
    if len(words) <= 4 and history:
        # Attach keywords from previous user turn for follow-ups like "what about the price?"
        for msg in reversed(history[-4:]):
            if msg.get("role") == "user":
                prev = str(msg.get("content") or "").strip()
                if prev and prev != prompt:
                    prev_terms = [w for w in re.findall(r"[A-Za-z0-9._-]+", prev) if w.lower() not in STOPWORDS][:5]
                    if prev_terms:
                        clean = " ".join(prev_terms) + " " + clean
                    break
    return clean[:160].strip()


def fetch_url_summary(url: str, max_chars: int = 1200) -> Optional[Dict[str, str]]:
    ck = "url:" + hashlib.sha256(url.encode("utf-8")).hexdigest()[:20]
    cached = _cache_get(ck)
    if cached:
        return cached
    try:
        raw = _http_get(url, timeout=6.0)
        title_m = re.search(r"(?is)<title[^>]*>(.*?)</title>", raw)
        title = html.unescape(re.sub(r"\s+", " ", title_m.group(1))).strip() if title_m else url
        text = _strip_html(raw)[:max_chars]
        if text:
            item = {"title": title[:120], "url": url, "snippet": text, "source": "url"}
            _cache_set(ck, item, ttl_s=21600)
            return item
    except Exception:
        pass
    return None


def _search_ddg_html(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    results: List[Dict[str, str]] = []
    try:
        url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote_plus(query)
        raw = _http_get(url, timeout=6.0)
        # Extract result links and snippets from DDG HTML
        blocks = re.findall(
            r'(?is)<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>.*?'
            r'(?:<a[^>]+class="result__snippet"[^>]*>(.*?)</a>|<div[^>]+class="result__snippet"[^>]*>(.*?)</div>)',
            raw,
        )
        for href, title_h, sn1, sn2 in blocks[:max_results]:
            u = html.unescape(href)
            if "uddg=" in u:
                qs = urllib.parse.parse_qs(urllib.parse.urlparse(u).query)
                if "uddg" in qs and qs["uddg"]:
                    u = qs["uddg"][0]
            if not u.startswith("http"):
                continue
            title = _strip_html(title_h)[:120]
            snippet = _strip_html(sn1 or sn2)[:340]
            if title and snippet:
                results.append({"title": title, "url": u, "snippet": snippet, "source": "ddg"})
    except Exception:
        pass
    return results


def _search_ddg_instant(query: str) -> List[Dict[str, str]]:
    results: List[Dict[str, str]] = []
    try:
        url = "https://api.duckduckgo.com/?q=" + urllib.parse.quote_plus(query) + "&format=json&no_html=1&skip_disambig=1"
        data = json.loads(_http_get(url, timeout=4.5))
        if data.get("AbstractText") and data.get("AbstractURL"):
            results.append({
                "title": str(data.get("Heading") or query)[:120],
                "url": str(data["AbstractURL"]),
                "snippet": str(data["AbstractText"])[:400],
                "source": "ddg-instant",
            })
        for topic in (data.get("RelatedTopics") or [])[:3]:
            if isinstance(topic, dict) and topic.get("Text") and topic.get("FirstURL"):
                results.append({
                    "title": str(topic["Text"]).split(" - ")[0][:100],
                    "url": str(topic["FirstURL"]),
                    "snippet": str(topic["Text"])[:300],
                    "source": "ddg-related",
                })
    except Exception:
        pass
    return results


def _search_ddg_lite(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    results: List[Dict[str, str]] = []
    try:
        url = "https://lite.duckduckgo.com/lite/?q=" + urllib.parse.quote_plus(query)
        raw = _http_get(url, timeout=6.0)
        links = re.findall(r'(?is)<a[^>]+class=[\'"]result-link[\'"][^>]+href=[\'"]([^\'"]+)[\'"][^>]*>(.*?)</a>', raw)
        snips = re.findall(r'(?is)<td[^>]+class=[\'"]result-snippet[\'"][^>]*>(.*?)</td>', raw)
        for idx, (href, title_h) in enumerate(links[:max_results]):
            u = html.unescape(href)
            if "uddg=" in u:
                qs = urllib.parse.parse_qs(urllib.parse.urlparse(u).query)
                if "uddg" in qs and qs["uddg"]:
                    u = qs["uddg"][0]
            if not u.startswith("http"):
                continue
            title = _strip_html(title_h)[:120]
            snippet = _strip_html(snips[idx])[:340] if idx < len(snips) else title
            if title and snippet:
                results.append({"title": title, "url": u, "snippet": snippet, "source": "ddg-lite"})
    except Exception:
        pass
    return results


def _search_wikipedia(query: str) -> List[Dict[str, str]]:
    results: List[Dict[str, str]] = []
    try:
        api = (
            "https://en.wikipedia.org/w/api.php?action=query&list=search&srlimit=3&format=json&srsearch="
            + urllib.parse.quote_plus(query)
        )
        data = json.loads(_http_get(api, timeout=5.0, ua="JINXAI-RF-Compute/2.8 (https://github.com/aeuphoraex/jinxai-rf-compute)"))
        for item in (data.get("query", {}).get("search") or [])[:3]:
            t = str(item.get("title") or "").strip()
            snip = _strip_html(str(item.get("snippet") or ""))
            if t and snip:
                u = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(t.replace(" ", "_"))
                results.append({"title": f"{t} (Wikipedia)", "url": u, "snippet": snip[:380], "source": "wikipedia"})
    except Exception:
        pass
    return results


def _search_github(query: str) -> List[Dict[str, str]]:
    results: List[Dict[str, str]] = []
    try:
        api = "https://api.github.com/search/repositories?sort=stars&order=desc&per_page=2&q=" + urllib.parse.quote_plus(query)
        data = json.loads(_http_get(api, timeout=5.0, ua="JINXAI-RF-Compute/2.8 (https://github.com/aeuphoraex/jinxai-rf-compute)"))
        for item in (data.get("items") or [])[:2]:
            name = str(item.get("full_name") or "").strip()
            desc = str(item.get("description") or "").strip()
            url = str(item.get("html_url") or "").strip()
            stars = int(item.get("stargazers_count") or 0)
            if name and url and desc:
                results.append({
                    "title": f"{name} (GitHub · {stars:,}★)",
                    "url": url,
                    "snippet": desc[:320],
                    "source": "github",
                })
    except Exception:
        pass
    return results


def _rerank_results(query: str, items: List[Dict[str, str]], limit: int) -> List[Dict[str, str]]:
    q_terms = [w.lower() for w in re.findall(r"[A-Za-z0-9]+", query) if len(w) > 2 and w.lower() not in STOPWORDS]
    seen_urls = set()
    scored: List[Tuple[float, Dict[str, str]]] = []
    for idx, it in enumerate(items):
        u = (it.get("url") or "").strip()
        if not u or u in seen_urls:
            continue
        seen_urls.add(u)
        blob = (it.get("title", "") + " " + it.get("snippet", "")).lower()
        hits = sum(1.0 for t in q_terms if t in blob)
        score = hits / max(1.0, math.sqrt(len(q_terms) + 1.0)) + (0.25 if it.get("source") == "url" else 0.0) - (idx * 0.02)
        scored.append((score, it))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [it for _, it in scored[:limit]]


def web_search(
    query: str,
    deep: bool = False,
    urls: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Run cached multi-source zero-key web search + optional URL reading."""
    t0 = time.perf_counter()
    query = (query or "").strip()
    urls = urls or []
    max_items = 6 if deep else 3

    ck = "q:" + ("deep:" if deep else "std:") + hashlib.sha256((query + "|" + ",".join(urls)).encode("utf-8")).hexdigest()[:24]
    cached = _cache_get(ck)
    if cached:
        cached["cached"] = True
        cached["elapsed_ms"] = int((time.perf_counter() - t0) * 1000)
        return cached

    raw_items: List[Dict[str, str]] = []
    for u in urls[:2]:
        got = fetch_url_summary(u, max_chars=1400 if deep else 850)
        if got:
            raw_items.append(got)

    if query:
        raw_items.extend(_search_ddg_lite(query, max_results=max_items + 2))
        if len(raw_items) < max_items:
            raw_items.extend(_search_ddg_html(query, max_results=max_items + 1))
        if len(raw_items) < max_items:
            raw_items.extend(_search_wikipedia(query))
        if len(raw_items) < max_items:
            raw_items.extend(_search_github(query))
        if len(raw_items) < max_items:
            raw_items.extend(_search_ddg_instant(query))

    ranked = _rerank_results(query or " ".join(urls), raw_items, limit=max_items)

    # In Pro deep mode, enrich top 1-2 DDG results with live page excerpts
    if deep:
        for item in ranked[:2]:
            if item.get("source") == "ddg" and item.get("url"):
                page = fetch_url_summary(item["url"], max_chars=650)
                if page and len(page.get("snippet", "")) > len(item.get("snippet", "")):
                    item["snippet"] = page["snippet"]

    payload = {
        "ok": True,
        "query": query,
        "deep": deep,
        "cached": False,
        "date": datetime.datetime.now().strftime("%Y-%m-%d"),
        "sources": ranked,
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
    }
    if ranked:
        _cache_set(ck, payload, ttl_s=3600)
    return payload


def build_rag_system_block(search_res: Dict[str, Any], max_chars: int = 2400) -> str:
    """Format a compact citation-enforced evidence block (~600-800 tokens) for 2B/8B models."""
    sources = search_res.get("sources") or []
    today = search_res.get("date") or datetime.datetime.now().strftime("%Y-%m-%d")
    if not sources:
        return ""
    lines = [
        f"[LIVE WEB SOURCES — {today}]",
        "Answer using the verified sources below. Cite inline as [1], [2], etc. If the sources do not contain the answer, say so explicitly instead of guessing.",
    ]
    used = 0
    for idx, src in enumerate(sources, 1):
        entry = f"[{idx}] {src.get('title', 'Source')} ({src.get('url', '')})\n{src.get('snippet', '')}"
        if used + len(entry) > max_chars and idx > 1:
            break
        lines.append(entry)
        used += len(entry)
    return "\n\n".join(lines)
