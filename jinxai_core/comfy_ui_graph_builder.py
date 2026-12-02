"""
comfy_ui_graph_builder.py — Spec-Compliant ComfyUI LiteGraph UI Workflow JSON Builder & API->UI Converter.

Fixes `TypeError: e is not iterable` in ComfyUI Web GUI by guaranteeing valid LiteGraph UI schema:
  - Top-level `id`, `revision`, `last_node_id`, `last_link_id`, `nodes` (list), `links` (list),
    `groups` (list), `config`, `extra`, `version: 0.4`
  - Exact typed input/output slots, link IDs, widget values, and clean left-to-right canvas layout.
"""

from __future__ import annotations

import json
import os
import uuid
from typing import Any, Dict, List, Tuple

# Exact ComfyUI slot & widget schemas for standard + JINXAI custom nodes
# Format: class_type -> (input_slots: [(name, type, is_widget)], output_slots: [(name, type)], size: [w, h])
NODE_SCHEMAS: Dict[str, Tuple[List[Tuple[str, str, bool]], List[Tuple[str, str]], List[int]]] = {
    "CheckpointLoaderSimple": (
        [("ckpt_name", "STRING", True)],
        [("MODEL", "MODEL"), ("CLIP", "CLIP"), ("VAE", "VAE")],
        [320, 98],
    ),
    "CLIPTextEncode": (
        [("clip", "CLIP", False), ("text", "STRING", True)],
        [("CONDITIONING", "CONDITIONING")],
        [340, 140],
    ),
    "EmptyLatentImage": (
        [("width", "INT", True), ("height", "INT", True), ("batch_size", "INT", True)],
        [("LATENT", "LATENT")],
        [280, 106],
    ),
    "KSampler": (
        [
            ("model", "MODEL", False),
            ("positive", "CONDITIONING", False),
            ("negative", "CONDITIONING", False),
            ("latent_image", "LATENT", False),
            ("seed", "INT", True),
            ("control_after_generate", "STRING", True),
            ("steps", "INT", True),
            ("cfg", "FLOAT", True),
            ("sampler_name", "STRING", True),
            ("scheduler", "STRING", True),
            ("denoise", "FLOAT", True),
        ],
        [("LATENT", "LATENT")],
        [315, 262],
    ),
    "LatentUpscaleBy": (
        [("samples", "LATENT", False), ("upscale_method", "STRING", True), ("scale_by", "FLOAT", True)],
        [("LATENT", "LATENT")],
        [280, 82],
    ),
    "VAEDecodeTiled": (
        [("samples", "LATENT", False), ("vae", "VAE", False), ("tile_size", "INT", True)],
        [("IMAGE", "IMAGE")],
        [260, 78],
    ),
    "SaveImage": (
        [("images", "IMAGE", False), ("filename_prefix", "STRING", True)],
        [],
        [320, 270],
    ),
    # JINXAI Custom Nodes
    "JINXAI_SparkGate": (
        [
            ("prompt_in", "STRING", True),
            ("jinxai_url", "STRING", True),
            ("spark_api_token", "STRING", True),
            ("workflow_id", "STRING", True),
            ("creator_wallet", "STRING", True),
            ("cost_spk", "FLOAT", True),
        ],
        [("prompt_out", "STRING"), ("receipt_sig", "STRING"), ("remaining_spk", "FLOAT")],
        [360, 210],
    ),
    "JINXAI_RFEntropySeed": (
        [("jinxai_url", "STRING", True), ("base_cfg", "FLOAT", True), ("rf_cfg_couple", "FLOAT", True)],
        [("rf_seed", "INT"), ("coupled_cfg", "FLOAT"), ("rf_telemetry_json", "STRING")],
        [320, 130],
    ),
    "JINXAI_OmniRF_PromptExpand": (
        [("raw_prompt", "STRING", True), ("style_mode", "STRING", True), ("jinxai_url", "STRING", True)],
        [("positive_prompt", "STRING"), ("negative_prompt", "STRING")],
        [350, 155],
    ),
    "JINXAI_MeshGrid_Worker": (
        [("jinxai_url", "STRING", True), ("worker_name", "STRING", True), ("owner_handle", "STRING", True), ("vram_gb", "FLOAT", True)],
        [("worker_status_json", "STRING"), ("kudos_balance", "FLOAT")],
        [340, 145],
    ),
    "JINXAI_ZeroEndpoint_GGUF_Currency": (
        [
            ("prompt", "STRING", True),
            ("gguf_model_path", "STRING", True),
            ("style_mode", "STRING", True),
            ("brand_slug", "STRING", True),
            ("ticker", "STRING", True),
            ("payer_handle", "STRING", True),
            ("creator_handle", "STRING", True),
            ("cost_credits", "FLOAT", True),
            ("voucher_json", "STRING", True),
        ],
        [("expanded_prompt", "STRING"), ("gguf_fingerprint", "STRING"), ("offline_tx_hash", "STRING"), ("remaining_credits", "FLOAT")],
        [390, 290],
    ),
    "JINXAI_ZeroNet_VoucherMinter": (
        [
            ("brand_slug", "STRING", True),
            ("brand_name", "STRING", True),
            ("ticker", "STRING", True),
            ("buyer_handle", "STRING", True),
            ("credits", "FLOAT", True),
            ("master_secret", "STRING", True),
            ("bind_gguf_path", "STRING", True),
        ],
        [("signed_voucher_json", "STRING"), ("bound_tensor_scan_id", "STRING")],
        [360, 230],
    ),
    "JINXAI_ZeroNet_GGUF_Seed": (
        [("gguf_path", "STRING", True), ("deterministic", "BOOLEAN", True)],
        [("seed", "INT"), ("tensor_scan_id", "STRING")],
        [340, 106],
    ),
    "JINXAI_ZeroNet_GGUF_Currency": (
        [
            ("prompt", "STRING", True),
            ("gguf_path", "STRING", True),
            ("style_mode", "STRING", True),
            ("brand_slug", "STRING", True),
            ("ticker", "STRING", True),
            ("payer_handle", "STRING", True),
            ("creator_handle", "STRING", True),
            ("cost_credits", "FLOAT", True),
            ("master_secret", "STRING", True),
            ("voucher_json", "STRING", True),
            ("optional_llama_bin", "STRING", True),
        ],
        [("positive_prompt", "STRING"), ("negative_prompt", "STRING"), ("tensor_scan_id", "STRING"), ("tx_hash", "STRING"), ("remaining_credits", "FLOAT")],
        [400, 340],
    ),
    "JINXAI_ZeroNet_EarnReward": (
        [
            ("activity", "STRING", True),
            ("user_handle", "STRING", True),
            ("gguf_path", "STRING", True),
            ("brand_slug", "STRING", True),
            ("ticker", "STRING", True),
            ("master_secret", "STRING", True),
            ("multiplier", "FLOAT", True),
        ],
        [("earned_credits", "FLOAT"), ("new_balance", "FLOAT"), ("tx_hash", "STRING")],
        [360, 220],
    ),
    "JINXAI_ZeroNet_AuditLedger": (
        [("brand_slug", "STRING", True), ("master_secret", "STRING", True)],
        [("audit_report_json", "STRING"), ("integrity_ok", "BOOLEAN")],
        [320, 100],
    ),
}


def api_graph_to_comfy_ui(api_graph: Dict[str, Any], title: str = "JINXAI Workflow") -> Dict[str, Any]:
    """
    Converts a ComfyUI API-format graph (`{"1": {"class_type": ..., "inputs": ...}}`)
    into a 100% valid ComfyUI LiteGraph UI Workflow JSON (`nodes[]`, `links[]`, `groups[]`).
    """
    if isinstance(api_graph.get("nodes"), list) and isinstance(api_graph.get("links"), list):
        return api_graph  # Already valid LiteGraph UI format!

    # Collect numeric node entries sorted by ID
    items = []
    for k, v in api_graph.items():
        if str(k).isdigit() and isinstance(v, dict) and "class_type" in v:
            items.append((int(k), v))
    items.sort(key=lambda x: x[0])

    nodes_out: List[Dict[str, Any]] = []
    links_out: List[List[Any]] = []
    # Map (from_node_id, from_slot_idx) -> list of link_ids
    out_slot_links: Dict[Tuple[int, int], List[int]] = {}
    link_id_counter = 0

    # First pass: create link table and per-node input slots
    node_inputs_map: Dict[int, List[Dict[str, Any]]] = {}
    node_widgets_map: Dict[int, List[Any]] = {}

    for nid, spec in items:
        ctype = str(spec["class_type"])
        raw_inputs = spec.get("inputs") or {}
        schema_in, schema_out, _ = NODE_SCHEMAS.get(ctype, ([], [], [320, 140]))

        ui_inputs: List[Dict[str, Any]] = []
        widgets: List[Any] = []

        for s_name, s_type, is_widget in schema_in:
            # Special ComfyUI KSampler virtual widget `control_after_generate`
            if ctype == "KSampler" and s_name == "control_after_generate":
                widgets.append("randomize")
                continue

            val = raw_inputs.get(s_name)
            is_link = isinstance(val, list) and len(val) == 2 and str(val[0]).isdigit()
            if is_link:
                from_nid = int(val[0])
                from_slot = int(val[1])
                link_id_counter += 1
                lid = link_id_counter
                to_slot_idx = len(ui_inputs)
                slot_obj: Dict[str, Any] = {"name": s_name, "type": s_type, "link": lid}
                if is_widget:
                    slot_obj["widget"] = {"name": s_name}
                    widgets.append(0 if s_type in ("INT", "FLOAT") else "")
                ui_inputs.append(slot_obj)
                links_out.append([lid, from_nid, from_slot, nid, to_slot_idx, s_type])
                out_slot_links.setdefault((from_nid, from_slot), []).append(lid)
            else:
                if is_widget:
                    widgets.append("" if val is None else val)
                else:
                    ui_inputs.append({"name": s_name, "type": s_type, "link": None})

        node_inputs_map[nid] = ui_inputs
        node_widgets_map[nid] = widgets

    # Second pass: assemble LiteGraph nodes with clean 3-column grid positioning
    for order_idx, (nid, spec) in enumerate(items):
        ctype = str(spec["class_type"])
        _, schema_out, size = NODE_SCHEMAS.get(ctype, ([], [], [320, 140]))
        ui_outputs = []
        for slot_idx, (o_name, o_type) in enumerate(schema_out):
            ui_outputs.append({
                "name": o_name,
                "type": o_type,
                "links": out_slot_links.get((nid, slot_idx), []),
                "slot_index": slot_idx,
            })

        col = order_idx % 4
        row = order_idx // 4
        nodes_out.append({
            "id": nid,
            "type": ctype,
            "pos": [60 + col * 430, 80 + row * 380],
            "size": list(size),
            "flags": {},
            "order": order_idx,
            "mode": 0,
            "inputs": node_inputs_map[nid],
            "outputs": ui_outputs,
            "properties": {"Node name for S&R": ctype},
            "widgets_values": node_widgets_map[nid],
        })

    max_nid = max((n["id"] for n in nodes_out), default=0)
    return {
        "id": str(uuid.uuid4()),
        "revision": 0,
        "last_node_id": max_nid,
        "last_link_id": link_id_counter,
        "nodes": nodes_out,
        "links": links_out,
        "groups": [],
        "config": {},
        "extra": {
            "ds": {"scale": 0.85, "offset": [0, 0]},
            "jinxai_title": title,
        },
        "version": 0.4,
    }


def build_all_in_one_master_workflow() -> Dict[str, Any]:
    """
    Builds ONE single self-contained ComfyUI LiteGraph UI JSON combining:
      - ZeroNet Voucher Minter (PBKDF2-HMAC)
      - ZeroNet GGUF Tensor-ID Seed (Merkle 6-slice scan)
      - ZeroNet GGUF Currency & Prompt Expander (Read-Only Temp-Writable Vault)
      - 4GB VRAM Artistic/Photorealistic KSampler + VAEDecodeTiled + SaveImage
      - ZeroNet Earn-As-You-Use Reward Node (+1.5 SPK on image_gen)
      - ZeroNet Cryptographic Balance & Hash-Chain Auditor
    """
    gguf_default = r"E:\PROJECTS\jinxai-rf-compute\jinxai_data\proprietary_models\JINXAI-RF-AI-Compute-System-OmniRF-0.5B-FP32.gguf"
    api_master = {
        "1": {
            "class_type": "JINXAI_ZeroNet_VoucherMinter",
            "inputs": {
                "brand_slug": "jinxai-spark",
                "brand_name": "JINXAI RF-AI Studio",
                "ticker": "SPK",
                "buyer_handle": "@offline_buyer",
                "credits": 50.0,
                "master_secret": "jinxai-zeronet-master-key",
                "bind_gguf_path": gguf_default,
            },
        },
        "2": {
            "class_type": "JINXAI_ZeroNet_GGUF_Seed",
            "inputs": {"gguf_path": gguf_default, "deterministic": False},
        },
        "3": {
            "class_type": "JINXAI_ZeroNet_GGUF_Currency",
            "inputs": {
                "prompt": "luminous emerald glass observatory floating above misty pine forest, golden volumetric rays",
                "gguf_path": gguf_default,
                "style_mode": "artistic",
                "brand_slug": "jinxai-spark",
                "ticker": "SPK",
                "payer_handle": "@offline_buyer",
                "creator_handle": "@jinxai_atelier",
                "cost_credits": 2.0,
                "master_secret": "jinxai-zeronet-master-key",
                "voucher_json": ["1", 0],
                "optional_llama_bin": "",
            },
        },
        "4": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": "sd15-fp16-lcm_baked.safetensors"},
        },
        "5": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["4", 1], "text": ["3", 0]},
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["4", 1], "text": ["3", 1]},
        },
        "7": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": 512, "height": 512, "batch_size": 1},
        },
        "8": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["4", 0],
                "positive": ["5", 0],
                "negative": ["6", 0],
                "latent_image": ["7", 0],
                "seed": ["2", 0],
                "steps": 6,
                "cfg": 2.0,
                "sampler_name": "lcm",
                "scheduler": "sgm_uniform",
                "denoise": 1.0,
            },
        },
        "9": {
            "class_type": "VAEDecodeTiled",
            "inputs": {"samples": ["8", 0], "vae": ["4", 2], "tile_size": 512},
        },
        "10": {
            "class_type": "SaveImage",
            "inputs": {"images": ["9", 0], "filename_prefix": "JINXAI_AllInOne_Master"},
        },
        "11": {
            "class_type": "JINXAI_ZeroNet_EarnReward",
            "inputs": {
                "activity": "image_gen",
                "user_handle": "@offline_buyer",
                "gguf_path": gguf_default,
                "brand_slug": "jinxai-spark",
                "ticker": "SPK",
                "master_secret": "jinxai-zeronet-master-key",
                "multiplier": 1.0,
            },
        },
        "12": {
            "class_type": "JINXAI_ZeroNet_AuditLedger",
            "inputs": {
                "brand_slug": "jinxai-spark",
                "master_secret": "jinxai-zeronet-master-key",
            },
        },
    }
    return api_graph_to_comfy_ui(api_master, title="JINXAI ALL-IN-ONE MASTER WORKFLOW (ZeroNet GGUF + Currency + Earn + Audit)")


def validate_comfy_ui_workflow(wf: Dict[str, Any]) -> Tuple[bool, str]:
    """Validates that a workflow JSON will load cleanly in ComfyUI LiteGraph GUI without `e is not iterable`."""
    if not isinstance(wf, dict):
        return False, "Root is not a JSON object"
    for req_list in ("nodes", "links", "groups"):
        if not isinstance(wf.get(req_list), list):
            return False, f"Missing or non-list `{req_list}` (causes TypeError: e is not iterable)"
    node_ids = set()
    for n in wf["nodes"]:
        if not isinstance(n, dict) or "id" not in n or "type" not in n:
            return False, "Invalid node entry"
        if not isinstance(n.get("inputs"), list) or not isinstance(n.get("outputs"), list):
            return False, f"Node {n.get('id')} inputs/outputs must be lists"
        node_ids.add(n["id"])
    for lk in wf["links"]:
        if not isinstance(lk, list) or len(lk) < 6:
            return False, f"Invalid link entry: {lk}"
        if lk[1] not in node_ids or lk[3] not in node_ids:
            return False, f"Link {lk[0]} references missing node ({lk[1]} -> {lk[3]})"
    return True, f"VALID LiteGraph UI workflow ({len(wf['nodes'])} nodes, {len(wf['links'])} links)"
