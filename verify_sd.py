"""
verify_sd.py — Live end-to-end verification of Stable Diffusion x TP-Link RT5370 RF Physics
and closed-loop SD -> Qwen2-VL Vision inside JINXAI RF COMPUTE v1.1.0 (http://127.0.0.1:8912).
"""
import json
import time
import urllib.request

BASE = "http://127.0.0.1:8912"


def main():
    info = None
    for _ in range(45):
        try:
            with urllib.request.urlopen(BASE + "/api/info", timeout=5) as r:
                info = json.loads(r.read().decode("utf-8"))
                break
        except Exception:
            time.sleep(1.0)

    assert info is not None, "JINXAI RF COMPUTE server not responding on 127.0.0.1:8912"
    print(f"=== JINXAI RF COMPUTE v{info['version']} STATUS ===")
    print(f"Version={info['version']} | Vision={info['vision_ready']} | SD={info['sd_ready']} | WarmServer={info.get('sd_warm')}")
    print("SD Profiles:", [p["id"] for p in info.get("sd_profiles", [])])
    assert info["sd_ready"], "SD backend reported not ready!"

    # 1. Generate a 512x512 image with SD 1.5 Turbo + live RT5370 RF entropy seed + RF Wave-Field img2img!
    sd_payload = {
        "prompt": "futuristic glowing cyan radio wave oscilloscope in a dark physics laboratory, high detail",
        "profile_id": "sd15-turbo-1step",
        "width": 512,
        "height": 512,
        "steps": 2,
        "rf_cfg_couple": 0.15,
        "use_rf_seed": True,
        "use_rf_wave_init": True,
        "rf_wave_strength": 0.85,
    }
    req = urllib.request.Request(
        BASE + "/api/imagine",
        data=json.dumps(sd_payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        sd_res = json.loads(r.read().decode("utf-8"))

    print("\n=== LIVE STABLE DIFFUSION x RT5370 RESULT ===")
    print(
        f"Mode={sd_res.get('execution_mode')} | Profile={sd_res['profile_id']} | "
        f"{sd_res['width']}x{sd_res['height']} ({sd_res['steps']} steps) | "
        f"elapsed={sd_res['elapsed_ms']} ms | RF Seed={sd_res['seed']} (0x{sd_res['rf_entropy_hex']}) | "
        f"CFG {sd_res['base_cfg']}->{sd_res['effective_cfg']} | "
        f"RT5370 sweep=#{sd_res['rf_sweep_seq']} ({sd_res['rf_peak_dbm']} dBm) | "
        f"wave_init={'YES' if sd_res['rf_wave_init_url'] else 'NO'}"
    )
    assert sd_res["effective_cfg"] == 1.0, f"Turbo CFG guard failed: got {sd_res['effective_cfg']}"
    assert sd_res["image_data_url"].startswith("data:image/png;base64,")

    # 2. Closed-Loop: feed the generated SD image straight into Qwen2-VL Vision + RT5370 cb_eval!
    vl_payload = {
        "messages": [
            {"role": "user", "content": "In one concise sentence, describe the image we just generated."}
        ],
        "images": [sd_res["image_data_url"]],
        "n_predict": 48,
        "temp": 0.5,
        "rf_alpha": 0.015,
        "rf_log_beta": 0.02,
        "inject_rf_context": True,
        "use_rf_rng": True,
    }
    req2 = urllib.request.Request(
        BASE + "/api/chat",
        data=json.dumps(vl_payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    tokens = []
    done_ev = None
    with urllib.request.urlopen(req2, timeout=120) as resp:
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

    print("\n=== CLOSED-LOOP SD -> QWEN2-VL VISION RESPONSE ===")
    print("".join(tokens).strip())
    assert done_ev is not None
    print(
        f"VL Telemetry: {done_ev['n_gen']} tok @ {done_ev['tok_s']} tok/s | "
        f"cb_eval hooks={done_ev['hooks_fired']} (mean ||dh||/||h||={done_ev['mean_rel_delta']})"
    )


if __name__ == "__main__":
    main()
