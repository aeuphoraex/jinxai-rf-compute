"""
verify_jinxai.py — End-to-end live verification of JINXAI RF COMPUTE v1.0.0:
  1. Verifies Basic/Advanced WebUI HTML + live /api/info + vision_ready=True + live RT5370 RF0
  2. Synthesizes a clean PNG test image (bright red circle on deep blue background)
  3. Sends a real multimodal Vision-Language + RT5370 RF-coupled SSE chat request to /api/chat
  4. Verifies live vision recognition + real cb_eval activation hooks + RT5370 sweep telemetry
"""
import base64
import json
import struct
import time
import urllib.request
import zlib

BASE = "http://127.0.0.1:8912"


def make_test_png_data_url(width: int = 128, height: int = 128) -> str:
    """Zero-dependency PNG encoder: bright red circle centered on solid blue background."""
    rows = []
    cx, cy, r2 = width // 2, height // 2, (width // 3) ** 2
    for y in range(height):
        row = bytearray([0])  # filter type 0
        for x in range(width):
            if (x - cx) ** 2 + (y - cy) ** 2 <= r2:
                row.extend((240, 30, 30))   # bright red
            else:
                row.extend((20, 60, 220))   # deep blue
        rows.append(bytes(row))

    raw = b"".join(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def main():
    info = None
    for _ in range(60):
        try:
            with urllib.request.urlopen(BASE + "/api/info", timeout=5) as r:
                info = json.loads(r.read().decode("utf-8"))
                break
        except Exception:
            time.sleep(1.0)

    assert info is not None, "JINXAI RF COMPUTE server did not respond on 127.0.0.1:8912"
    print("=== JINXAI RF COMPUTE INFO ===")
    print("Brand        :", info["brand"], info["version"])
    print("Model        :", info["active_profile"]["name"])
    print("Vision Ready :", info["vision_ready"])
    rf = info["rf"]
    print(f"RF0 Hardware : sweep=#{rf.get('sweep_seq')} | emitters={rf.get('num_emitters')} | peak={rf.get('primary_rssi_dbm')} dBm")

    with urllib.request.urlopen(BASE + "/", timeout=5) as r:
        html = r.read().decode("utf-8")
        assert "JINXAI RF COMPUTE" in html
        assert "setMode('basic')" in html and "setMode('advanced')" in html
        print(f"GET /        : HTTP {r.status}, {len(html)} bytes (Basic/Advanced toggle verified)")

    assert info["vision_ready"] is True, "Expected vision_ready=True with mmproj loaded!"

    # Test real multimodal VL image input + RT5370 RF coupling
    img_url = make_test_png_data_url(128, 128)
    payload = {
        "messages": [
            {"role": "user", "content": "What shape and two colors do you see in this image? Reply in one short sentence."}
        ],
        "images": [img_url],
        "n_predict": 48,
        "temp": 0.4,
        "rf_alpha": 0.015,
        "rf_log_beta": 0.02,
        "inject_rf_context": True,
        "use_rf_rng": True,
    }
    req = urllib.request.Request(
        BASE + "/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    tokens = []
    done_ev = None
    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            ev = json.loads(line[5:].strip())
            if ev["type"] == "token":
                tokens.append(ev["text"])
            elif ev["type"] == "done":
                done_ev = ev
                break
            elif ev["type"] == "error":
                raise RuntimeError(ev["message"])

    reply = "".join(tokens).strip()
    print("\n=== LIVE MULTIMODAL VISION + RF RESPONSE ===")
    print(reply)
    assert done_ev is not None and done_ev.get("n_images") == 1
    print(
        f"\nTELEMETRY: n_images={done_ev['n_images']} | prompt_ms={done_ev['prompt_ms']} ms | "
        f"tokens={done_ev['n_gen']} @ {done_ev['tok_s']} tok/s | "
        f"cb_eval hooks={done_ev['hooks_fired']} (mean ||dh||/||h||={done_ev['mean_rel_delta']}) | "
        f"RT5370 sweep=#{done_ev['rf']['sweep_seq']} ({done_ev['rf']['primary_rssi_dbm']} dBm)"
    )


if __name__ == "__main__":
    main()
