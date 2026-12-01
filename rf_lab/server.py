"""
server.py — Localhost Flask server for the RT5370 RF Physics Compute Lab.
Binds strictly to 127.0.0.1:8787 and drives only Wi-Fi 2 (TP-Link RT5370).
Never touches wired Ethernet or routing.
"""

from __future__ import annotations

import atexit
import os
import sys

from flask import Flask, jsonify, request, send_from_directory

from physics_engine import RFPhysicsEngine

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")

app = Flask(__name__, static_folder=STATIC_DIR)
engine = RFPhysicsEngine(history_len=40, target_substring="802.11n")


@app.route("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/api/state")
def api_state():
    return jsonify(engine.snapshot())


@app.route("/api/baseline", methods=["POST"])
def api_baseline():
    try:
        return jsonify(engine.set_room_baseline())
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/multiplier/select", methods=["POST"])
def api_mult_select():
    data = request.get_json(force=True, silent=True) or {}
    bssid = data.get("bssid", "")
    try:
        return jsonify(engine.multiplier_select_emitter(bssid))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/multiplier/capture", methods=["POST"])
def api_mult_capture():
    data = request.get_json(force=True, silent=True) or {}
    stage = data.get("stage", "")
    try:
        return jsonify(engine.multiplier_capture(stage))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/reservoir/record", methods=["POST"])
def api_res_record():
    data = request.get_json(force=True, silent=True) or {}
    label = str(data.get("label", "")).strip()
    num_sweeps = int(data.get("num_sweeps", 4))
    try:
        return jsonify(engine.reservoir_start_recording(label, num_sweeps=num_sweeps))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/reservoir/train", methods=["POST"])
def api_res_train():
    data = request.get_json(force=True, silent=True) or {}
    ridge = float(data.get("ridge_lambda", 1.0))
    try:
        return jsonify(engine.reservoir_train(ridge_lambda=ridge))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/reservoir/clear", methods=["POST"])
def api_res_clear():
    return jsonify(engine.reservoir_clear())


@app.route("/api/matrix/input", methods=["POST"])
def api_matrix_input():
    data = request.get_json(force=True, silent=True) or {}
    x = data.get("x", [1.0, -0.5, 0.75])
    try:
        res = engine.set_input_vector([float(v) for v in x])
        return jsonify({"x": res})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


def main():
    port = int(os.environ.get("RF_LAB_PORT", "8911"))
    print("=========================================================================")
    print("  RT5370 RF PHYSICS COMPUTE LAB  —  http://127.0.0.1:%d" % port)
    print("  Adapter : %s (%s)" % (engine.sampler.interface_desc, engine.sampler.interface_guid))
    print("  Safety  : Read-only wlanapi.dll scans on Wi-Fi 2; Ethernet untouched.")
    print("=========================================================================")
    # Do one synchronous initial sweep so UI has real live data immediately
    frame = engine.single_sweep_now()
    print(f"Initial live sweep #{frame.seq}: {len(frame.emitters)} emitters in {frame.scan_duration_ms:.1f} ms")
    engine.start()
    atexit.register(engine.stop)
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
