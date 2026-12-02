"""
platform_hub.py — Unified Competitive AI Platform Hub for JINXAI RF-AI COMPUTE SYSTEM.

Brings four full-stack competitive pillars natively into JINXAI:
  1. AI/ML Ops Model & Dataset Hub (HuggingFace-class):
     - Auto-catalogs every proprietary GGUF & SafeTensors model in jinxai_data/proprietary_models/
     - Rich Model Cards, format/precision badges, VRAM specs, API snippets & 1-click activation
  2. Artifact Dev & Live Hosting Studio (WebSim-class):
     - Create, AI-generate, fork/remix, and instantly host live interactive HTML/JS/WebGL2 apps
       at `/artifacts/<slug>` (local + https://ai.dubwarz.live/artifacts/<slug>)
  3. Free Instant Combinatorial Generator Engine (Perchance-class):
     - Recursive `{a|b|{c|d}}` Perchance grammar engine + built-in artistic/photo/character/world/story generators
  4. Creator Community Showcase (SeaArt Pro-class):
     - Exclusive community gallery for creators using JINXAI proprietary models
     - Publish images/artifacts/recipes, filter by style, like, fork/remix with exact model & preset params
"""

from __future__ import annotations

import json
import os
import random
import re
import sqlite3
import time
import urllib.request
import uuid
from typing import Callable, Dict, List, Optional

from jinxai_core.runtime_paths import data_dir

DB_PATH = os.path.join(data_dir(), "platform_hub.db")
MODELS_DIR = os.path.join(data_dir(), "proprietary_models")


# ---------------------------------------------------------------------------
# 1. Perchance-class Recursive Grammar Engine (Free, Unlimited, Instant)
# ---------------------------------------------------------------------------
PERCHANCE_TEMPLATES: Dict[str, Dict[str, str]] = {
    "artistic_prompt": {
        "title": "Artistic Masterpiece Prompt Forge",
        "category": "image",
        "style_mode": "artistic",
        "grammar": (
            "{Ethereal|Luminous|Baroque|Cyber-Impressionist|Neo-Art-Nouveau|Surreal} "
            "{oil painting|digital fine art|concept illustration|watercolor masterpiece} of "
            "{a floating obsidian observatory|an ancient bioluminescent library|a crystal Leviathan above storm clouds|"
            "a lone clockwork violinist on a rain-slicked bridge|a celestial greenhouse in orbit}, "
            "{chiaroscuro golden hour lighting|volumetric aurora shafts|dramatic rim light and mist|prismatic stained-glass glow}, "
            "{intricate brushwork|museum-grade composition|rich atmospheric depth|painterly texture}"
        ),
    },
    "photorealistic_prompt": {
        "title": "Photorealistic Cinema Prompt Forge",
        "category": "image",
        "style_mode": "photorealistic",
        "grammar": (
            "Candid raw photograph of {a weathered watchmaker in a sunlit Tokyo workshop|"
            "an expedition biologist standing beside an Icelandic glacier cave|"
            "a vintage 1970s sports car parked under neon rain in Seoul|"
            "an architectural glass cabin overlooking misty pine fjords}, "
            "shot on {85mm f/1.4|35mm f/1.8|50mm Leica Summilux}, "
            "{natural overcast window light|golden hour backlight|moody twilight reflections}, "
            "{crisp skin and fabric texture|authentic film grain|shallow depth of field}"
        ),
    },
    "character_forge": {
        "title": "RPG Character & Lore Generator",
        "category": "worldbuilding",
        "style_mode": "artistic",
        "grammar": (
            "**Name:** {Kaelen|Vespera|Orin|Sable|Nyx|Theron} {Vane|Solis|Kestrel|Morrow|Dusk}\n"
            "**Archetype:** {RF-Signal Cartographer|Chrono-Archivist|Solar-Sail Smuggler|Bio-Lattice Sculptor|Void Mechanic}\n"
            "**Signature Artifact:** {a resonance compass forged from meteorite glass|an encrypted brass astrolabe|"
            "a living origami drone|a zero-gravity inkloom}\n"
            "**Secret Motive:** {seeking a vanished twin across orbital stations|rebuilding a lost acoustic library|"
            "decoding a 2.4 GHz signal older than the city}"
        ),
    },
    "invention_seed": {
        "title": "Invention & Startup Concept Generator",
        "category": "brainstorm",
        "style_mode": "raw",
        "grammar": (
            "Build a {zero-latency|solar-powered|local-first|peer-to-peer|RF-coupled} "
            "{compiler|spatial audio engine|micro-satellite network|collaborative shader studio|personal knowledge graph} "
            "that uses {hyperdimensional bitvectors|pure FP32 micro-models|sparse distributed memory|WebGPU compute shaders} "
            "for {indie creators|field scientists|hardware hackers|edge robotics teams}."
        ),
    },
    "story_twist": {
        "title": "Story Hook & Plot Twist Generator",
        "category": "writing",
        "style_mode": "raw",
        "grammar": (
            "In a {subterranean tide-city|orbital greenhouse|abandoned radio observatory|desert glass foundry}, "
            "a {quiet apprentice|retired cartographer|rogue synth-tuner} discovers that "
            "{every reflection shows 30 seconds into the future|the city's Wi-Fi interference encodes a living map|"
            "the oldest machine in the vault has been writing letters to them for a decade}."
        ),
    },
}


def evaluate_perchance_grammar(grammar: str, seed: Optional[int] = None) -> str:
    """Recursively evaluates Perchance-style `{opt1|opt2|{nested1|nested2}}` expressions."""
    rng = random.Random(seed) if seed is not None else random.Random()
    text = str(grammar or "")
    # Resolve innermost `{...}` blocks iteratively (up to 64 passes for safety)
    pat = re.compile(r"\{([^{}]+)\}")
    for _ in range(64):
        m = pat.search(text)
        if not m:
            break
        choices = [c.strip() for c in m.group(1).split("|")]
        pick = rng.choice(choices) if choices else ""
        text = text[: m.start()] + pick + text[m.end() :]
    return text


# ---------------------------------------------------------------------------
# 2. Starter WebSim Artifacts
# ---------------------------------------------------------------------------
DEFAULT_WEBSIM_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>JINXAI Resonance Orb — Live WebSim Artifact</title>
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  body{background:#06080f;color:#e2e8f0;font-family:system-ui,sans-serif;overflow:hidden;display:flex;flex-direction:column;height:100vh}
  header{padding:12px 18px;display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #1e293b;background:rgba(15,23,42,.8)}
  canvas{flex:1;width:100%;height:100%;display:block}
  .badge{font-size:11px;padding:4px 10px;border-radius:999px;background:#0f766e;color:#ccfbf1;font-weight:700}
</style></head><body>
<header><strong>JINXAI Live Artifact · Resonance Field</strong><span class="badge">Hosted on JINXAI WebSim</span></header>
<canvas id="c"></canvas>
<script>
const c=document.getElementById('c'),ctx=c.getContext('2d');
let w,h,mx=0.5,my=0.5,t=0;
function resize(){w=c.width=c.clientWidth;h=c.height=c.clientHeight}
window.addEventListener('resize',resize);resize();
window.addEventListener('pointermove',e=>{mx=e.clientX/w;my=e.clientY/h});
function draw(){
  t+=0.018;
  ctx.fillStyle='rgba(6,8,15,0.16)';ctx.fillRect(0,0,w,h);
  const cx=w*(0.35+mx*0.3),cy=h*(0.35+my*0.3);
  for(let i=0;i<36;i++){
    const a=t+i*Math.PI*2/36;
    const r=60+Math.sin(t*2+i*0.4)*45+i*2.6;
    const x=cx+Math.cos(a)*r,y=cy+Math.sin(a)*r*0.72;
    ctx.beginPath();ctx.arc(x,y,2.8,0,Math.PI*2);
    ctx.fillStyle=`hsl(${(i*10+t*60)%360},90%,65%)`;ctx.fill();
  }
  requestAnimationFrame(draw);
}
draw();
</script></body></html>"""


GAME_GENRE_PRESETS: Dict[str, Dict[str, str]] = {
    "arcade_shooter": {
        "label": "Neon Arcade Space Shooter",
        "prompt": "Fast-paced neon vector space shooter with WASD/Arrow movement, auto-fire & Spacebar plasma burst, waves of glowing enemies, particle explosions, shield powerups, combo multiplier, and instant restart.",
    },
    "platformer": {
        "label": "Cyber 2D Platformer",
        "prompt": "Responsive 2D neon cyber-platformer with double-jump, dash, moving platforms, collectibles, hazards, level progression, particle trails, and speedrun timer.",
    },
    "roguelike": {
        "label": "Procedural Dungeon Roguelike",
        "prompt": "Top-down procedural grid roguelike with WASD movement, enemy AI chasers, loot chests, HP/XP HUD, room-to-room dungeon floors, and boss encounter.",
    },
    "physics_puzzle": {
        "label": "Gravity & Orbit Physics Puzzle",
        "prompt": "Interactive 2D orbital gravity puzzle where players launch luminous energy orbs around gravity wells to hit target rings with trajectory preview and 5 escalating levels.",
    },
    "rhythm_synth": {
        "label": "WebAudio Cyber Rhythm Synth",
        "prompt": "4-lane neon rhythm game with synthesized WebAudio API beats (no external MP3s), D/F/J/K key lanes, Perfect/Good/Miss judge, streak combo, and glowing visualizer.",
    },
    "rf_arena": {
        "label": "2.4 GHz RF Wave Survival Arena",
        "prompt": "Top-down survival arena where electromagnetic 2.4 GHz interference waves pulse across the map; dodge interference crests, collect signal packets, trigger EMP pulse, and climb the leaderboard.",
    },
}

DEFAULT_PLAYABLE_GAME_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>JINXAI RF-Pulse Neon Shooter</title>
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  body{background:#050816;color:#f8fafc;font-family:system-ui,sans-serif;overflow:hidden;display:flex;flex-direction:column;height:100vh}
  .hud{display:flex;justify-content:space-between;align-items:center;padding:10px 16px;background:rgba(15,23,42,.9);border-bottom:1px solid #1e293b;font-size:13px;font-weight:700}
  canvas{flex:1;width:100%;height:100%;display:block;cursor:crosshair}
  .btn{background:#f59e0b;color:#020617;border:none;border-radius:6px;padding:5px 12px;font-weight:800;cursor:pointer}
</style></head><body>
<div class="hud">
  <span>&#127918; JINXAI RF-PULSE ARENA</span>
  <span id="sc">SCORE: 0 · HP: 100 · WAVE: 1</span>
  <button class="btn" onclick="resetGame()">Restart</button>
</div>
<canvas id="g"></canvas>
<script>
const c=document.getElementById('g'),ctx=c.getContext('2d'),sc=document.getElementById('sc');
let w,h,px,py,hp,score,wave,over,keys={},bullets=[],enemies=[],parts=[],t=0;
function resize(){w=c.width=c.clientWidth;h=c.height=c.clientHeight}
window.addEventListener('resize',resize);resize();
window.addEventListener('keydown',e=>{keys[e.key.toLowerCase()]=true;if(e.code==='Space'&&over)resetGame()});
window.addEventListener('keyup',e=>{keys[e.key.toLowerCase()]=false});
c.addEventListener('pointerdown',e=>{if(over){resetGame();return}shoot(e.offsetX,e.offsetY)});
function resetGame(){px=w/2;py=h/2;hp=100;score=0;wave=1;over=false;bullets=[];enemies=[];parts=[]}
function shoot(tx,ty){const a=Math.atan2(ty-py,tx-px);bullets.push({x:px,y:py,vx:Math.cos(a)*9,vy:Math.sin(a)*9})}
function burst(x,y,col){for(let i=0;i<10;i++){const a=Math.random()*6.28,s=1+Math.random()*4;parts.push({x,y,vx:Math.cos(a)*s,vy:Math.sin(a)*s,life:24,col})}}
resetGame();
function loop(){
  t++;
  ctx.fillStyle='rgba(5,8,22,0.28)';ctx.fillRect(0,0,w,h);
  if(!over){
    if(keys['w']||keys['arrowup'])py-=4.5;
    if(keys['s']||keys['arrowdown'])py+=4.5;
    if(keys['a']||keys['arrowleft'])px-=4.5;
    if(keys['d']||keys['arrowright'])px+=4.5;
    px=Math.max(16,Math.min(w-16,px));py=Math.max(16,Math.min(h-16,py));
    if(t%14===0&&enemies.length){const e=enemies[0];shoot(e.x,e.y)}
    if(t%Math.max(20,55-wave*4)===0){
      const side=Math.floor(Math.random()*4);
      const ex=side===0?0:side===1?w:Math.random()*w, ey=side===2?0:side===3?h:Math.random()*h;
      enemies.push({x:ex,y:ey,r:12+Math.random()*6,spd:1.4+wave*0.22});
    }
    bullets=bullets.filter(b=>{b.x+=b.vx;b.y+=b.vy;ctx.fillStyle='#38bdf8';ctx.beginPath();ctx.arc(b.x,b.y,4,0,6.28);ctx.fill();return b.x>0&&b.x<w&&b.y>0&&b.y<h});
    enemies=enemies.filter(e=>{
      const a=Math.atan2(py-e.y,px-e.x);e.x+=Math.cos(a)*e.spd;e.y+=Math.sin(a)*e.spd;
      ctx.fillStyle='#f43f5e';ctx.beginPath();ctx.arc(e.x,e.y,e.r,0,6.28);ctx.fill();
      for(let i=bullets.length-1;i>=0;i--){
        if(Math.hypot(bullets[i].x-e.x,bullets[i].y-e.y)<e.r+5){
          bullets.splice(i,1);burst(e.x,e.y,'#fbbf24');score+=10;wave=1+Math.floor(score/120);return false;
        }
      }
      if(Math.hypot(px-e.x,py-e.y)<e.r+12){hp-=20;burst(px,py,'#f43f5e');if(hp<=0)over=true;return false}
      return true;
    });
  }
  parts=parts.filter(p=>{p.x+=p.vx;p.y+=p.vy;p.life--;ctx.fillStyle=p.col;ctx.fillRect(p.x,p.y,3,3);return p.life>0});
  ctx.fillStyle='#34d399';ctx.beginPath();ctx.arc(px,py,12,0,6.28);ctx.fill();
  sc.textContent=over?`GAME OVER · FINAL SCORE: ${score} (Click or Space to Restart)`:`SCORE: ${score} · HP: ${hp} · WAVE: ${wave} · Move: WASD / Arrows · Click: Shoot`;
  requestAnimationFrame(loop);
}
loop();
</script></body></html>"""


class PlatformHub:
    def __init__(self, db_path: str = DB_PATH) -> None:
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._init_db()
        self._seed_defaults()

    def _conn(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path, timeout=15.0)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=NORMAL")
        return con

    def _init_db(self) -> None:
        with self._conn() as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS hosted_artifacts (
                    slug TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    description TEXT DEFAULT '',
                    author TEXT DEFAULT 'JINXAI Creator',
                    model_used TEXT DEFAULT 'JINXAI-OmniRF-0.5B-FP32',
                    html_code TEXT NOT NULL,
                    forked_from TEXT DEFAULT '',
                    views INTEGER NOT NULL DEFAULT 0,
                    likes INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS community_posts (
                    id TEXT PRIMARY KEY,
                    creator TEXT NOT NULL,
                    title TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    style_tag TEXT NOT NULL,
                    exclusive_model TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    negative_prompt TEXT DEFAULT '',
                    preset_id TEXT DEFAULT 'jinxai-art-flagship',
                    media_url TEXT DEFAULT '',
                    artifact_slug TEXT DEFAULT '',
                    likes INTEGER NOT NULL DEFAULT 0,
                    remixes INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );
                """
            )

    def _seed_defaults(self) -> None:
        now = time.time()
        with self._conn() as con:
            cnt = con.execute("SELECT COUNT(*) AS c FROM hosted_artifacts").fetchone()["c"]
            if cnt == 0:
                con.execute(
                    """
                    INSERT INTO hosted_artifacts (slug, title, description, author, model_used, html_code, views, likes, created_at, updated_at)
                    VALUES (?,?,?,?,?,?,1,5,?,?)
                    """,
                    (
                        "jinxai-resonance-orb",
                        "JINXAI Resonance Orb",
                        "Interactive real-time particle resonance canvas hosted natively on JINXAI WebSim.",
                        "JINXAI Studio",
                        "JINXAI-OmniRF-0.5B-FP32",
                        DEFAULT_WEBSIM_HTML,
                        now,
                        now,
                    ),
                )
            pcnt = con.execute("SELECT COUNT(*) AS c FROM community_posts").fetchone()["c"]
            if pcnt == 0:
                seed_posts = [
                    (
                        "post_seed_art1",
                        "@jinxai_atelier",
                        "Bioluminescent Obsidian Observatory",
                        "image_recipe",
                        "Artistic",
                        "JINXAI-RF-AI-Compute-System-Art-v1-Q8_0.gguf",
                        "Ethereal baroque digital fine art of a floating obsidian observatory above storm clouds, chiaroscuro golden hour lighting, intricate brushwork",
                        "",
                        "jinxai-art-flagship",
                        "",
                        "",
                        14,
                        4,
                        now - 3600,
                    ),
                    (
                        "post_seed_photo1",
                        "@lenscraft_rf",
                        "Tokyo Watchmaker Studio Portrait (85mm)",
                        "image_recipe",
                        "Photorealistic",
                        "JINXAI-RF-AI-Compute-System-Art-v1-Q8_0.gguf",
                        "Candid raw photograph of a weathered watchmaker in a sunlit Tokyo workshop, shot on 85mm f/1.4, natural window light, crisp skin texture, shallow depth of field",
                        "",
                        "jinxai-photorealistic",
                        "",
                        "",
                        19,
                        7,
                        now - 1800,
                    ),
                    (
                        "post_seed_app1",
                        "@jinxai_studio",
                        "Resonance Field Interactive WebSim",
                        "artifact",
                        "Artifact App",
                        "JINXAI-RF-AI-Compute-System-OmniRF-0.5B-FP32.gguf",
                        "Interactive WebGL/Canvas orbital resonance visualizer with pointer-coupled harmonics",
                        "",
                        "jinxai-art-flagship",
                        "",
                        "jinxai-resonance-orb",
                        11,
                        3,
                        now - 900,
                    ),
                ]
                con.executemany(
                    """
                    INSERT INTO community_posts
                    (id, creator, title, kind, style_tag, exclusive_model, prompt, negative_prompt, preset_id, media_url, artifact_slug, likes, remixes, created_at)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    seed_posts,
                )

    # -----------------------------------------------------------------------
    # Pillar 1: AI/ML Ops Model Hub (HuggingFace-class)
    # -----------------------------------------------------------------------
    def list_ml_hub_models(self) -> List[Dict]:
        models: List[Dict] = []
        if os.path.isdir(MODELS_DIR):
            for fname in sorted(os.listdir(MODELS_DIR)):
                low = fname.lower()
                if not (low.endswith(".gguf") or low.endswith(".safetensors")):
                    continue
                fpath = os.path.join(MODELS_DIR, fname)
                size_mb = round(os.path.getsize(fpath) / (1024 * 1024), 2)
                fmt = "GGUF" if low.endswith(".gguf") else "SafeTensors"
                if "fp32" in low:
                    precision = "Pure IEEE-754 FP32"
                    task = "LLM · Pure FP32 Local"
                    profile_id = "jinxai-omnirf-fp32"
                elif "art" in low:
                    precision = "Q8_0 Diffusion"
                    task = "Text-to-Image (Artistic & Photorealistic)"
                    profile_id = "jinxai-art-v1"
                elif "coder" in low:
                    precision = "Q4_K_M"
                    task = "Code & Autonomous Engineering"
                    profile_id = "jinxai-coder-1.5b"
                elif "router" in low:
                    precision = "Q4_K_M"
                    task = "Ultra-Fast Intent Router"
                    profile_id = "jinxai-router-0.5b"
                elif "8b" in low:
                    precision = "Q3_K_M"
                    task = "Deep Reasoning LLM (8B)"
                    profile_id = "jinxai-8b-smart"
                elif "2b" in low or "1.5b" in low:
                    precision = "Q4_K_M"
                    task = "OmniRF Multimodal / Fast LLM"
                    profile_id = "jinxai-2b-fast"
                elif "mmproj" in low:
                    precision = "FP16 Vision Projector"
                    task = "Multimodal Vision Encoder"
                    profile_id = ""
                else:
                    precision = "FP32/FP16 Neural Specialist"
                    task = "RF / Reranker / Guardrail / Oracle Specialist"
                    profile_id = ""

                models.append(
                    {
                        "id": fname,
                        "name": fname.replace(".gguf", "").replace(".safetensors", ""),
                        "format": fmt,
                        "precision": precision,
                        "size_mb": size_mb,
                        "task": task,
                        "profile_id": profile_id,
                        "exclusivity": "JINXAI Exclusive",
                        "local_ready": True,
                        "api_snippet": f'curl -X POST https://ai.dubwarz.live/api/chat -H "Content-Type: application/json" -d \'{{"prompt":"Hello","profile_id":"{profile_id or "jinxai-omnirf-fp32"}"}}\'',
                    }
                )
        return models

    # -----------------------------------------------------------------------
    # Pillar 2: WebSim-class Artifact Dev & Live Hosting Studio
    # -----------------------------------------------------------------------
    def _slugify(self, text: str) -> str:
        s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:42]
        return s or ("app-" + uuid.uuid4().hex[:6])

    def list_artifacts(self, limit: int = 30) -> List[Dict]:
        with self._conn() as con:
            rows = con.execute(
                "SELECT slug, title, description, author, model_used, forked_from, views, likes, created_at, updated_at "
                "FROM hosted_artifacts ORDER BY updated_at DESC LIMIT ?",
                (max(1, min(100, int(limit))),),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["live_url"] = f"/artifacts/{d['slug']}"
                out.append(d)
            return out

    def get_artifact(self, slug: str, increment_view: bool = False) -> Optional[Dict]:
        with self._conn() as con:
            row = con.execute("SELECT * FROM hosted_artifacts WHERE slug=?", (slug,)).fetchone()
            if not row:
                return None
            if increment_view:
                con.execute("UPDATE hosted_artifacts SET views = views + 1 WHERE slug=?", (slug,))
            d = dict(row)
            d["live_url"] = f"/artifacts/{d['slug']}"
            return d

    def save_artifact(
        self,
        title: str,
        html_code: str,
        description: str = "",
        author: str = "JINXAI Creator",
        model_used: str = "JINXAI-OmniRF-0.5B-FP32",
        slug: Optional[str] = None,
        forked_from: str = "",
    ) -> Dict:
        title = title.strip()[:120] or "Untitled JINXAI Artifact"
        if not html_code.strip():
            raise ValueError("html_code is required")
        base_slug = self._slugify(slug or title)
        now = time.time()
        with self._conn() as con:
            existing = con.execute("SELECT slug FROM hosted_artifacts WHERE slug=?", (base_slug,)).fetchone()
            final_slug = base_slug if (existing and slug) else (f"{base_slug}-{uuid.uuid4().hex[:4]}" if existing else base_slug)
            con.execute(
                """
                INSERT INTO hosted_artifacts (slug, title, description, author, model_used, html_code, forked_from, views, likes, created_at, updated_at)
                VALUES (?,?,?,?,?,?,?,0,0,?,?)
                ON CONFLICT(slug) DO UPDATE SET
                    title=excluded.title,
                    description=excluded.description,
                    html_code=excluded.html_code,
                    model_used=excluded.model_used,
                    updated_at=excluded.updated_at
                """,
                (final_slug, title, description[:300], author[:64], model_used[:80], html_code, forked_from, now, now),
            )
        return self.get_artifact(final_slug) or {"slug": final_slug, "live_url": f"/artifacts/{final_slug}"}

    def generate_websim_artifact(
        self,
        prompt: str,
        author: str = "JINXAI Creator",
        local_llm_fn: Optional[Callable[[str, str, int], str]] = None,
    ) -> Dict:
        """Generates a complete self-contained interactive HTML/CSS/JS WebSim artifact and hosts it live."""
        sys_p = (
            "You are JINXAI WebSim Studio. Output ONLY a complete, self-contained, polished HTML5 document "
            "(starting with <!doctype html>) with inline CSS and JavaScript that works immediately in an iframe "
            "with zero external CDN dependencies. Make it interactive, visually striking, and responsive."
        )
        usr_p = f"Create an interactive web app / simulation for: {prompt.strip()}"
        raw_html = ""
        model_used = "JINXAI-WebSim-Forge"

        # Try Gemini API first if available for rich single-file web apps, then local JINXAI fallback
        try:
            from jinxai_core.cloud_accel import cloud_accel

            target = cloud_accel.resolve_active_cloud_llm()
            if target and target.get("provider") == "google-gemini-api":
                headers = cloud_accel._headers_for(target["auth_kind"])
                payload = {
                    "model": target["model"],
                    "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                    "max_tokens": 2200,
                    "temperature": 0.5,
                }
                req = urllib.request.Request(
                    target["endpoint"],
                    data=json.dumps(payload).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=40) as r:
                    resp = json.loads(r.read().decode("utf-8", "replace"))
                raw_html = (resp.get("choices") or [{}])[0].get("message", {}).get("content", "")
                model_used = f"gemini:{target['model']}"
        except Exception:
            pass

        if not raw_html.strip() and local_llm_fn is not None:
            try:
                raw_html = local_llm_fn(sys_p, usr_p, 1400)
                model_used = "JINXAI-Local-Engine"
            except Exception:
                raw_html = ""

        # Extract ```html ... ``` fence if present
        m = re.search(r"```(?:html)?\s*([\s\S]*?)```", raw_html, re.I)
        if m:
            raw_html = m.group(1).strip()
        if "<html" not in raw_html.lower() and "<!doctype" not in raw_html.lower():
            safe_title = re.sub(r"[<>]", "", prompt[:80])
            raw_html = DEFAULT_WEBSIM_HTML.replace("JINXAI Live Artifact · Resonance Field", f"JINXAI WebSim · {safe_title}")

        return self.save_artifact(
            title=prompt[:70],
            html_code=raw_html,
            description=f"AI-generated WebSim artifact for: {prompt[:200]}",
            author=author,
            model_used=model_used,
        )

    def generate_game_artifact(
        self,
        prompt: str,
        genre: str = "arcade_shooter",
        author: str = "JINXAI Game Creator",
        local_llm_fn: Optional[Callable[[str, str, int], str]] = None,
    ) -> Dict:
        """Generates a complete playable HTML5 Canvas/WebAudio game and hosts it live at /artifacts/<slug>."""
        g_spec = GAME_GENRE_PRESETS.get(genre, GAME_GENRE_PRESETS["arcade_shooter"])
        full_prompt = (prompt or "").strip() or g_spec["prompt"]
        sys_p = (
            "You are JINXAI Game Forge Studio. Output ONLY a complete, self-contained, immediately playable HTML5 game "
            "(starting with <!doctype html>) with inline CSS and JavaScript, 60fps requestAnimationFrame loop, "
            "keyboard/mouse controls, score HUD, particle effects, and an instant Restart button. Zero external CDNs."
        )
        usr_p = f"Genre: {g_spec['label']}\nDesign & build this playable HTML5 game:\n{full_prompt}"
        raw_html = ""
        model_used = "JINXAI-Game-Forge"

        try:
            from jinxai_core.cloud_accel import cloud_accel

            target = cloud_accel.resolve_active_cloud_llm()
            if target and target.get("provider") == "google-gemini-api":
                headers = cloud_accel._headers_for(target["auth_kind"])
                payload = {
                    "model": target["model"],
                    "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                    "max_tokens": 3000,
                    "temperature": 0.55,
                }
                req = urllib.request.Request(
                    target["endpoint"],
                    data=json.dumps(payload).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=45) as r:
                    resp = json.loads(r.read().decode("utf-8", "replace"))
                raw_html = (resp.get("choices") or [{}])[0].get("message", {}).get("content", "")
                model_used = f"gemini:{target['model']}"
        except Exception:
            pass

        if not raw_html.strip() and local_llm_fn is not None:
            try:
                raw_html = local_llm_fn(sys_p, usr_p, 1800)
                model_used = "JINXAI-Local-Game-Forge"
            except Exception:
                raw_html = ""

        m = re.search(r"```(?:html)?\s*([\s\S]*?)```", raw_html, re.I)
        if m:
            raw_html = m.group(1).strip()
        if "<html" not in raw_html.lower() and "<!doctype" not in raw_html.lower():
            safe_title = re.sub(r"[<>]", "", full_prompt[:64])
            raw_html = DEFAULT_PLAYABLE_GAME_HTML.replace("JINXAI RF-PULSE ARENA", f"JINXAI GAME · {safe_title}")

        return self.save_artifact(
            title=f"Game: {full_prompt[:58]}",
            html_code=raw_html,
            description=f"Playable {g_spec['label']} built in JINXAI Game Forge: {full_prompt[:180]}",
            author=author,
            model_used=model_used,
        )

    # -----------------------------------------------------------------------
    # Pillar 4: SeaArt Pro-class Creator Community (Exclusive JINXAI Models)
    # -----------------------------------------------------------------------
    def list_community_posts(self, style_tag: str = "", limit: int = 40) -> List[Dict]:
        with self._conn() as con:
            if style_tag and style_tag.lower() != "all":
                rows = con.execute(
                    "SELECT * FROM community_posts WHERE LOWER(style_tag)=LOWER(?) ORDER BY likes DESC, created_at DESC LIMIT ?",
                    (style_tag, max(1, min(100, int(limit)))),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT * FROM community_posts ORDER BY created_at DESC LIMIT ?",
                    (max(1, min(100, int(limit))),),
                ).fetchall()
            return [dict(r) for r in rows]

    def publish_community_post(
        self,
        creator: str,
        title: str,
        prompt: str,
        exclusive_model: str = "JINXAI-RF-AI-Compute-System-Art-v1-Q8_0.gguf",
        style_tag: str = "Artistic",
        kind: str = "image_recipe",
        negative_prompt: str = "",
        preset_id: str = "jinxai-art-flagship",
        media_url: str = "",
        artifact_slug: str = "",
    ) -> Dict:
        pid = "post_" + uuid.uuid4().hex[:10]
        now = time.time()
        creator_clean = (creator.strip() or "@creator")[:48]
        if not creator_clean.startswith("@"):
            creator_clean = "@" + creator_clean
        with self._conn() as con:
            con.execute(
                """
                INSERT INTO community_posts
                (id, creator, title, kind, style_tag, exclusive_model, prompt, negative_prompt, preset_id, media_url, artifact_slug, likes, remixes, created_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,1,0,?)
                """,
                (
                    pid,
                    creator_clean,
                    title.strip()[:120] or "Untitled Creation",
                    kind,
                    style_tag or "Artistic",
                    exclusive_model,
                    prompt.strip()[:1500],
                    negative_prompt.strip()[:600],
                    preset_id,
                    media_url[:500000],
                    artifact_slug,
                    now,
                ),
            )
            row = con.execute("SELECT * FROM community_posts WHERE id=?", (pid,)).fetchone()
            return dict(row)

    def like_post(self, post_id: str) -> Optional[Dict]:
        with self._conn() as con:
            con.execute("UPDATE community_posts SET likes = likes + 1 WHERE id=?", (post_id,))
            row = con.execute("SELECT * FROM community_posts WHERE id=?", (post_id,)).fetchone()
            return dict(row) if row else None

    def remix_post(self, post_id: str) -> Optional[Dict]:
        with self._conn() as con:
            con.execute("UPDATE community_posts SET remixes = remixes + 1 WHERE id=?", (post_id,))
            row = con.execute("SELECT * FROM community_posts WHERE id=?", (post_id,)).fetchone()
            return dict(row) if row else None


platform_hub = PlatformHub()
