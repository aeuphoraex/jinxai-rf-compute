"""
bio_latent_brain.py
Full Biologically-Wired Latent Brain -> Hyper-Autoencoder -> GGUF v3 Q4_0 Engine.
Wires: Predictive Coding, 3-Factor Local Plasticity, Sparse k-WTA,
Homeostasis, Closed-Loop Sensorimotor Agency, Live RF Sensory Coupling,
and Wake/Sleep Consolidation.
Stdlib-only Python 3.10+.
"""

from __future__ import annotations

import hashlib
import math
import os
import random
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# =============================================================================
# 1. GGUF v3 & BUS CONSTANTS
# =============================================================================

GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 64

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8
GGUF_TYPE_UINT64 = 10

GGML_TYPE_Q4_0 = 2
Q4_0_BLOCK_WEIGHTS = 32
Q4_0_BLOCK_BYTES = 18

BUS_SENSORY = 0
BUS_PREDICTION = 1
BUS_ERROR = 2
BUS_ACTION = 3

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_BIO_STORE = BASE_DIR / "jinxai_data" / "bio_brain_gguf_store"


def align_offset(offset_bytes: int, alignment_bytes: int) -> int:
    remainder = offset_bytes % alignment_bytes
    if remainder == 0:
        return offset_bytes
    return offset_bytes + (alignment_bytes - remainder)


def pack_gguf_string(text_value: str) -> bytes:
    encoded_bytes = text_value.encode("utf-8")
    return struct.pack("<Q", len(encoded_bytes)) + encoded_bytes


def unpack_gguf_string(buffer_bytes: bytes, cursor_pos: int) -> Tuple[str, int]:
    string_length = struct.unpack_from("<Q", buffer_bytes, cursor_pos)[0]
    cursor_pos += 8
    raw_slice = buffer_bytes[cursor_pos : cursor_pos + string_length]
    cursor_pos += string_length
    return raw_slice.decode("utf-8"), cursor_pos


# =============================================================================
# 2. REAL Q4_0 BLOCK QUANTIZER / DEQUANTIZER
# =============================================================================

def quantize_q4_0_bytes(flat_weights: List[float]) -> bytes:
    if len(flat_weights) % Q4_0_BLOCK_WEIGHTS != 0:
        raise ValueError("Weight count must be a multiple of 32 for Q4_0.")
    output_chunks: List[bytes] = []
    block_index = 0
    total_weights = len(flat_weights)
    while block_index < total_weights:
        block_slice = flat_weights[block_index : block_index + Q4_0_BLOCK_WEIGHTS]
        max_abs_value = 0.0
        for weight_val in block_slice:
            abs_val = abs(weight_val)
            if abs_val > max_abs_value:
                max_abs_value = abs_val

        if max_abs_value < 1e-8:
            scale_fp16 = 0.0
            inv_scale = 0.0
        else:
            scale_fp16 = max_abs_value / 7.0
            if scale_fp16 > 65504.0:
                scale_fp16 = 65504.0
            inv_scale = 1.0 / scale_fp16

        packed_nibbles = bytearray(16)
        for pair_idx in range(16):
            low_val = block_slice[pair_idx]
            high_val = block_slice[pair_idx + 16]

            q_low = int(round(low_val * inv_scale)) + 8
            if q_low < 0:
                q_low = 0
            elif q_low > 15:
                q_low = 15

            q_high = int(round(high_val * inv_scale)) + 8
            if q_high < 0:
                q_high = 0
            elif q_high > 15:
                q_high = 15

            packed_nibbles[pair_idx] = (q_low & 0x0F) | ((q_high & 0x0F) << 4)

        output_chunks.append(struct.pack("<e", scale_fp16) + bytes(packed_nibbles))
        block_index += Q4_0_BLOCK_WEIGHTS
    return b"".join(output_chunks)


def dequantize_q4_0_bytes(raw_q4_bytes: bytes) -> List[float]:
    if len(raw_q4_bytes) % Q4_0_BLOCK_BYTES != 0:
        raise ValueError("Raw Q4_0 byte length must be a multiple of 18.")
    reconstructed: List[float] = []
    byte_cursor = 0
    total_bytes = len(raw_q4_bytes)
    while byte_cursor < total_bytes:
        scale_val = struct.unpack_from("<e", raw_q4_bytes, byte_cursor)[0]
        nibble_slice = raw_q4_bytes[byte_cursor + 2 : byte_cursor + 18]
        low_half = [0.0] * 16
        high_half = [0.0] * 16
        for pair_idx in range(16):
            byte_val = nibble_slice[pair_idx]
            q_low = (byte_val & 0x0F) - 8
            q_high = ((byte_val >> 4) & 0x0F) - 8
            low_half[pair_idx] = float(q_low) * scale_val
            high_half[pair_idx] = float(q_high) * scale_val
        reconstructed.extend(low_half)
        reconstructed.extend(high_half)
        byte_cursor += Q4_0_BLOCK_BYTES
    return reconstructed


# =============================================================================
# 3. GGUF v3 WIRED SEGMENT SERIALIZER & PARSER (W_DOWN, W_UP, ROUTING KEY)
# =============================================================================

@dataclass
class WiredSegmentHeader:
    segment_id: int
    bus_in: int
    bus_out: int
    gate_alpha: float
    op_topology: int
    d_model: int
    rank: int
    norm_eps: float
    ttl_ticks: int


@dataclass
class WiredSegmentSlot:
    file_path: str
    header: WiredSegmentHeader
    w_down_q4: bytes
    w_up_q4: bytes
    key_q4: bytes
    shadow_w_down: List[float]
    shadow_w_up: List[float]
    key_vec: List[float]
    elig_w_down: List[float]
    elig_w_up: List[float]
    firing_threshold: float
    remaining_ttl: int
    fire_count: int


def serialize_wired_segment_gguf(
    header: WiredSegmentHeader,
    w_down_flat: List[float],
    w_up_flat: List[float],
    key_flat: List[float],
) -> bytes:
    w_down_q4 = quantize_q4_0_bytes(w_down_flat)
    w_up_q4 = quantize_q4_0_bytes(w_up_flat)
    key_q4 = quantize_q4_0_bytes(key_flat)

    metadata_entries: List[Tuple[str, int, object]] = [
        ("general.architecture", GGUF_TYPE_STRING, "wired_segment"),
        ("general.alignment", GGUF_TYPE_UINT32, GGUF_DEFAULT_ALIGNMENT),
        ("wired.segment_id", GGUF_TYPE_UINT64, header.segment_id),
        ("wired.bus_in", GGUF_TYPE_UINT32, header.bus_in),
        ("wired.bus_out", GGUF_TYPE_UINT32, header.bus_out),
        ("wired.gate_alpha", GGUF_TYPE_FLOAT32, header.gate_alpha),
        ("wired.op_topology", GGUF_TYPE_UINT32, header.op_topology),
        ("wired.d_model", GGUF_TYPE_UINT32, header.d_model),
        ("wired.rank", GGUF_TYPE_UINT32, header.rank),
        ("wired.norm_eps", GGUF_TYPE_FLOAT32, header.norm_eps),
        ("wired.ttl_ticks", GGUF_TYPE_UINT32, header.ttl_ticks),
    ]

    buffer_parts: List[bytes] = []
    buffer_parts.append(
        struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, 3, len(metadata_entries))
    )

    for key_name, value_type, value_obj in metadata_entries:
        buffer_parts.append(pack_gguf_string(key_name))
        buffer_parts.append(struct.pack("<I", value_type))
        if value_type == GGUF_TYPE_STRING:
            buffer_parts.append(pack_gguf_string(str(value_obj)))
        elif value_type == GGUF_TYPE_UINT32:
            buffer_parts.append(struct.pack("<I", int(value_obj)))
        elif value_type == GGUF_TYPE_UINT64:
            buffer_parts.append(struct.pack("<Q", int(value_obj)))
        elif value_type == GGUF_TYPE_FLOAT32:
            buffer_parts.append(struct.pack("<f", float(value_obj)))

    offset_w_down = 0
    offset_w_up = align_offset(len(w_down_q4), GGUF_DEFAULT_ALIGNMENT)
    offset_key = align_offset(offset_w_up + len(w_up_q4), GGUF_DEFAULT_ALIGNMENT)

    tensor_specs = [
        ("seg.w_down", [header.rank, header.d_model], GGML_TYPE_Q4_0, offset_w_down),
        ("seg.w_up", [header.d_model, header.rank], GGML_TYPE_Q4_0, offset_w_up),
        ("seg.key", [header.d_model], GGML_TYPE_Q4_0, offset_key),
    ]
    for tensor_name, dims_list, ggml_type_id, rel_offset in tensor_specs:
        buffer_parts.append(pack_gguf_string(tensor_name))
        buffer_parts.append(struct.pack("<I", len(dims_list)))
        for dim_size in dims_list:
            buffer_parts.append(struct.pack("<Q", dim_size))
        buffer_parts.append(struct.pack("<IQ", ggml_type_id, rel_offset))

    prefix_bytes = b"".join(buffer_parts)
    aligned_data_start = align_offset(len(prefix_bytes), GGUF_DEFAULT_ALIGNMENT)
    pad_0 = aligned_data_start - len(prefix_bytes)
    pad_1 = offset_w_up - len(w_down_q4)
    pad_2 = offset_key - (offset_w_up + len(w_up_q4))

    return (
        prefix_bytes
        + (b"\x00" * pad_0)
        + w_down_q4
        + (b"\x00" * pad_1)
        + w_up_q4
        + (b"\x00" * pad_2)
        + key_q4
    )


def parse_wired_segment_gguf(file_path: str) -> WiredSegmentSlot:
    with open(file_path, "rb") as file_handle:
        raw_bytes = file_handle.read()

    magic_val, version_val, tensor_count, kv_count = struct.unpack_from(
        "<IIQQ", raw_bytes, 0
    )
    if magic_val != GGUF_MAGIC or version_val != GGUF_VERSION:
        raise ValueError("Invalid GGUF v3 segment file.")

    cursor_pos = 24
    metadata_map: Dict[str, object] = {}
    for _ in range(kv_count):
        key_name, cursor_pos = unpack_gguf_string(raw_bytes, cursor_pos)
        value_type = struct.unpack_from("<I", raw_bytes, cursor_pos)[0]
        cursor_pos += 4
        if value_type == GGUF_TYPE_STRING:
            val_str, cursor_pos = unpack_gguf_string(raw_bytes, cursor_pos)
            metadata_map[key_name] = val_str
        elif value_type == GGUF_TYPE_UINT32:
            metadata_map[key_name] = struct.unpack_from("<I", raw_bytes, cursor_pos)[0]
            cursor_pos += 4
        elif value_type == GGUF_TYPE_UINT64:
            metadata_map[key_name] = struct.unpack_from("<Q", raw_bytes, cursor_pos)[0]
            cursor_pos += 8
        elif value_type == GGUF_TYPE_FLOAT32:
            metadata_map[key_name] = struct.unpack_from("<f", raw_bytes, cursor_pos)[0]
            cursor_pos += 4

    alignment_bytes = int(metadata_map.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
    tensor_records: Dict[str, Tuple[List[int], int, int]] = {}
    for _ in range(tensor_count):
        tensor_name, cursor_pos = unpack_gguf_string(raw_bytes, cursor_pos)
        n_dims = struct.unpack_from("<I", raw_bytes, cursor_pos)[0]
        cursor_pos += 4
        dims_list: List[int] = []
        for _ in range(n_dims):
            dims_list.append(struct.unpack_from("<Q", raw_bytes, cursor_pos)[0])
            cursor_pos += 8
        ggml_type_id, rel_offset = struct.unpack_from("<IQ", raw_bytes, cursor_pos)
        cursor_pos += 12
        tensor_records[tensor_name] = (dims_list, ggml_type_id, rel_offset)

    data_start = align_offset(cursor_pos, alignment_bytes)

    def extract_q4(name_key: str) -> bytes:
        dims_list, _, rel_offset = tensor_records[name_key]
        num_elements = 1
        for dim_val in dims_list:
            num_elements *= dim_val
        byte_size = (num_elements // Q4_0_BLOCK_WEIGHTS) * Q4_0_BLOCK_BYTES
        abs_start = data_start + rel_offset
        return raw_bytes[abs_start : abs_start + byte_size]

    header = WiredSegmentHeader(
        segment_id=int(metadata_map["wired.segment_id"]),
        bus_in=int(metadata_map["wired.bus_in"]),
        bus_out=int(metadata_map["wired.bus_out"]),
        gate_alpha=float(metadata_map["wired.gate_alpha"]),
        op_topology=int(metadata_map["wired.op_topology"]),
        d_model=int(metadata_map["wired.d_model"]),
        rank=int(metadata_map["wired.rank"]),
        norm_eps=float(metadata_map["wired.norm_eps"]),
        ttl_ticks=int(metadata_map["wired.ttl_ticks"]),
    )

    w_down_q4 = extract_q4("seg.w_down")
    w_up_q4 = extract_q4("seg.w_up")
    key_q4 = extract_q4("seg.key")

    shadow_down = dequantize_q4_0_bytes(w_down_q4)
    shadow_up = dequantize_q4_0_bytes(w_up_q4)
    key_vec = dequantize_q4_0_bytes(key_q4)

    return WiredSegmentSlot(
        file_path=file_path,
        header=header,
        w_down_q4=w_down_q4,
        w_up_q4=w_up_q4,
        key_q4=key_q4,
        shadow_w_down=shadow_down,
        shadow_w_up=shadow_up,
        key_vec=key_vec,
        elig_w_down=[0.0] * len(shadow_down),
        elig_w_up=[0.0] * len(shadow_up),
        firing_threshold=0.0,
        remaining_ttl=header.ttl_ticks,
        fire_count=0,
    )


# =============================================================================
# 4. MATH HELPERS
# =============================================================================

def rmsnorm(vec_in: List[float], eps_val: float = 1e-5) -> List[float]:
    sum_sq = 0.0
    for val in vec_in:
        sum_sq += val * val
    inv_rms = 1.0 / math.sqrt((sum_sq / len(vec_in)) + eps_val)
    return [val * inv_rms for val in vec_in]


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    dot_val = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for idx in range(len(vec_a)):
        a_val = vec_a[idx]
        b_val = vec_b[idx]
        dot_val += a_val * b_val
        norm_a += a_val * a_val
        norm_b += b_val * b_val
    denom = math.sqrt(norm_a * norm_b) + 1e-8
    return dot_val / denom


def clamp_bus_energy(bus_vec: List[float], max_rms: float = 1.5) -> None:
    sum_sq = 0.0
    for val in bus_vec:
        sum_sq += val * val
    current_rms = math.sqrt(sum_sq / len(bus_vec))
    if current_rms > max_rms:
        scale_factor = max_rms / current_rms
        for idx in range(len(bus_vec)):
            bus_vec[idx] *= scale_factor


def silu_scalar(x_val: float) -> float:
    if x_val < -40.0:
        return 0.0
    if x_val > 40.0:
        return x_val
    return x_val / (1.0 + math.exp(-x_val))


def silu_derivative(x_val: float) -> float:
    if x_val < -40.0:
        return 0.0
    if x_val > 40.0:
        return 1.0
    sig = 1.0 / (1.0 + math.exp(-x_val))
    return sig * (1.0 + x_val * (1.0 - sig))


def encode_text_and_rf_to_sensory(
    prompt: str,
    d_model: int = 32,
    rf_state: Optional[Dict[str, Any]] = None,
) -> List[float]:
    """Deterministically project text + optional live RF sensor telemetry into d_model."""
    digest = hashlib.sha256((prompt or "jinxai-bio-idle").encode("utf-8")).digest()
    vec = [((digest[i % len(digest)] / 127.5) - 1.0) * 0.75 for i in range(d_model)]
    if isinstance(rf_state, dict):
        # Modulate with live read-only Wi-Fi RF signal features if present
        rssi = float(rf_state.get("avg_rssi", rf_state.get("rssi", -60.0)) or -60.0)
        entropy = float(rf_state.get("entropy", rf_state.get("rf_entropy", 0.5)) or 0.5)
        ap_count = float(rf_state.get("ap_count", rf_state.get("networks", 4)) or 4.0)
        rf_mod = [
            math.tanh((rssi + 65.0) / 25.0),
            math.tanh(entropy),
            math.tanh(ap_count / 12.0),
        ]
        for i in range(d_model):
            vec[i] = max(-2.0, min(2.0, vec[i] + 0.25 * rf_mod[i % 3]))
    return vec


# =============================================================================
# 5. CLOSED-LOOP SENSORIMOTOR ENVIRONMENT
# =============================================================================

class NonlinearWaveEnvironment:
    """Continuous-state environment: the brain must predict and stabilize a drifting wave."""

    def __init__(self, d_model: int, seed_val: int = 11) -> None:
        self.d_model = d_model
        self.rng = random.Random(seed_val)
        self.state: List[float] = [
            math.sin(0.3 * idx) * 0.6 for idx in range(d_model)
        ]
        self.tick_num = 0

    def observe(self) -> List[float]:
        return list(self.state)

    def inject_stimulus(self, stimulus: List[float], blend: float = 0.5) -> None:
        for i in range(min(self.d_model, len(stimulus))):
            self.state[i] = max(-2.0, min(2.0, (1.0 - blend) * self.state[i] + blend * stimulus[i]))

    def step(self, action_vec: List[float]) -> Tuple[List[float], float]:
        self.tick_num += 1
        next_state = [0.0] * self.d_model
        energy_penalty = 0.0
        for idx in range(self.d_model):
            left_neighbor = self.state[(idx - 1) % self.d_model]
            right_neighbor = self.state[(idx + 1) % self.d_model]
            drift = 0.25 * math.sin(left_neighbor - right_neighbor)
            control = -0.35 * math.tanh(action_vec[idx])
            val = 0.85 * self.state[idx] + drift + control
            next_state[idx] = max(-2.0, min(2.0, val))
            energy_penalty += next_state[idx] * next_state[idx]

        self.state = next_state
        mean_energy = energy_penalty / self.d_model
        reward = math.exp(-2.5 * mean_energy)
        return list(self.state), reward


# =============================================================================
# 6. HYPER-AUTOENCODER (WAKE SPAWNING + SLEEP CONSOLIDATION)
# =============================================================================

@dataclass
class HippocampalEpisode:
    x_t: List[float]
    x_next: List[float]
    surprise: float
    reward: float


class BioLatentBrain:
    def __init__(
        self,
        work_dir: str,
        d_model: int = 32,
        rank: int = 4,
        latent_dim: int = 16,
        top_k: int = 2,
        seed_val: int = 42,
    ) -> None:
        self.work_dir = work_dir
        os.makedirs(work_dir, exist_ok=True)
        self.d_model = d_model
        self.rank = rank
        self.latent_dim = latent_dim
        self.top_k = top_k
        self.weight_count = rank * d_model
        self.rng = random.Random(seed_val)

        self.buses: List[List[float]] = [[0.0] * d_model for _ in range(4)]
        self.latent_z: List[float] = [
            self.rng.uniform(-0.4, 0.4) for _ in range(latent_dim)
        ]

        scale_init = 1.0 / math.sqrt(latent_dim)
        self.dec_w_down: List[List[float]] = [
            [self.rng.uniform(-scale_init, scale_init) for _ in range(latent_dim)]
            for _ in range(self.weight_count)
        ]
        self.dec_w_up: List[List[float]] = [
            [self.rng.uniform(-scale_init, scale_init) for _ in range(latent_dim)]
            for _ in range(self.weight_count)
        ]

        self.active_segments: List[WiredSegmentSlot] = []
        self.hippocampus: List[HippocampalEpisode] = []
        self.reward_baseline: float = 0.5
        self.spawn_counter: int = 0
        self.total_ticks: int = 0
        self.sleep_cycles: int = 0
        self.last_winners: List[str] = []

    def _decode_hyper_weights(self) -> Tuple[List[float], List[float]]:
        w_down = [0.0] * self.weight_count
        w_up = [0.0] * self.weight_count
        for w_idx in range(self.weight_count):
            acc_down = 0.0
            acc_up = 0.0
            row_down = self.dec_w_down[w_idx]
            row_up = self.dec_w_up[w_idx]
            for z_idx in range(self.latent_dim):
                z_val = self.latent_z[z_idx]
                acc_down += row_down[z_idx] * z_val
                acc_up += row_up[z_idx] * z_val
            w_down[w_idx] = acc_down
            w_up[w_idx] = acc_up
        return w_down, w_up

    def spawn_gguf_segment(
        self,
        bus_in: int,
        bus_out: int,
        key_pattern: List[float],
        ttl_ticks: int,
        tag_prefix: str,
    ) -> WiredSegmentSlot:
        self.spawn_counter += 1
        w_down, w_up = self._decode_hyper_weights()
        key_norm = rmsnorm(key_pattern)

        digest = hashlib.sha256(
            struct.pack(f"<{self.latent_dim}fI", *self.latent_z, self.spawn_counter)
        ).digest()
        segment_id = struct.unpack_from("<Q", digest, 0)[0]

        header = WiredSegmentHeader(
            segment_id=segment_id,
            bus_in=bus_in,
            bus_out=bus_out,
            gate_alpha=0.18,
            op_topology=1,
            d_model=self.d_model,
            rank=self.rank,
            norm_eps=1e-5,
            ttl_ticks=ttl_ticks,
        )
        gguf_bytes = serialize_wired_segment_gguf(header, w_down, w_up, key_norm)
        file_name = f"{tag_prefix}_{self.spawn_counter:03d}.gguf"
        file_path = os.path.join(self.work_dir, file_name)
        with open(file_path, "wb") as file_handle:
            file_handle.write(gguf_bytes)

        slot = parse_wired_segment_gguf(file_path)
        self.active_segments.append(slot)
        return slot

    def wake_tick(self, env: NonlinearWaveEnvironment) -> Tuple[float, float, int]:
        self.total_ticks += 1
        x_t = env.observe()
        self.buses[BUS_SENSORY] = list(x_t)
        self.buses[BUS_PREDICTION] = list(x_t)
        self.buses[BUS_ACTION] = [0.0] * self.d_model

        for z_idx in range(self.latent_dim):
            self.latent_z[z_idx] = 0.85 * self.latent_z[z_idx] + 0.15 * math.tanh(
                x_t[z_idx % self.d_model]
            )

        x_norm = rmsnorm(x_t)
        scored_slots: List[Tuple[float, WiredSegmentSlot]] = []
        for slot in self.active_segments:
            relevance = cosine_similarity(x_norm, slot.key_vec) - slot.firing_threshold
            scored_slots.append((relevance, slot))
        scored_slots.sort(key=lambda item: item[0], reverse=True)

        winners = [slot for _, slot in scored_slots[: self.top_k]]
        winner_ids = {slot.header.segment_id for slot in winners}
        self.last_winners = [os.path.basename(s.file_path) for s in winners]

        for slot in self.active_segments:
            if slot.header.segment_id not in winner_ids:
                slot.firing_threshold = max(0.0, slot.firing_threshold - 0.01)
                continue

            slot.fire_count += 1
            slot.firing_threshold = min(0.5, slot.firing_threshold + 0.025)

            hdr = slot.header
            bus_in_vec = rmsnorm(self.buses[hdr.bus_in], hdr.norm_eps)
            w_down = dequantize_q4_0_bytes(slot.w_down_q4)
            w_up = dequantize_q4_0_bytes(slot.w_up_q4)

            hidden = [0.0] * hdr.rank
            for r_idx in range(hdr.rank):
                dot_val = 0.0
                row_offset = r_idx * hdr.d_model
                for d_idx in range(hdr.d_model):
                    dot_val += w_down[row_offset + d_idx] * bus_in_vec[d_idx]
                hidden[r_idx] = silu_scalar(dot_val)

            out_vec = [0.0] * hdr.d_model
            for d_idx in range(hdr.d_model):
                acc = 0.0
                row_offset = d_idx * hdr.rank
                for r_idx in range(hdr.rank):
                    acc += w_up[row_offset + r_idx] * hidden[r_idx]
                out_vec[d_idx] = acc
                self.buses[hdr.bus_out][d_idx] += hdr.gate_alpha * acc

            for r_idx in range(hdr.rank):
                h_val = hidden[r_idx]
                row_offset = r_idx * hdr.d_model
                for d_idx in range(hdr.d_model):
                    idx_w = row_offset + d_idx
                    slot.elig_w_down[idx_w] = (
                        0.7 * slot.elig_w_down[idx_w] + bus_in_vec[d_idx] * h_val
                    )
            for d_idx in range(hdr.d_model):
                o_val = out_vec[d_idx]
                row_offset = d_idx * hdr.rank
                for r_idx in range(hdr.rank):
                    idx_w = row_offset + r_idx
                    slot.elig_w_up[idx_w] = (
                        0.7 * slot.elig_w_up[idx_w] + hidden[r_idx] * o_val
                    )

        clamp_bus_energy(self.buses[BUS_PREDICTION], max_rms=1.8)
        clamp_bus_energy(self.buses[BUS_ACTION], max_rms=1.5)

        x_next, env_reward = env.step(self.buses[BUS_ACTION])

        error_sq = 0.0
        for idx in range(self.d_model):
            err_val = x_next[idx] - self.buses[BUS_PREDICTION][idx]
            self.buses[BUS_ERROR][idx] = err_val
            error_sq += err_val * err_val
        surprise = math.sqrt(error_sq / self.d_model)

        combined_signal = env_reward - 0.35 * surprise
        delta_mod = combined_signal - self.reward_baseline
        self.reward_baseline = 0.9 * self.reward_baseline + 0.1 * combined_signal

        local_lr = 0.03
        for slot in winners:
            for idx_w in range(len(slot.shadow_w_down)):
                slot.shadow_w_down[idx_w] += local_lr * delta_mod * slot.elig_w_down[idx_w]
                slot.shadow_w_up[idx_w] += local_lr * delta_mod * slot.elig_w_up[idx_w]
            slot.w_down_q4 = quantize_q4_0_bytes(slot.shadow_w_down)
            slot.w_up_q4 = quantize_q4_0_bytes(slot.shadow_w_up)
            slot.header.gate_alpha = max(0.04, min(0.45, slot.header.gate_alpha * 0.995))

        if surprise > 0.12:
            self.hippocampus.append(
                HippocampalEpisode(
                    x_t=x_t, x_next=x_next, surprise=surprise, reward=env_reward
                )
            )
            if len(self.hippocampus) > 32:
                self.hippocampus.pop(0)
            if len(self.active_segments) < 6:
                self.spawn_gguf_segment(
                    bus_in=BUS_SENSORY,
                    bus_out=BUS_PREDICTION,
                    key_pattern=x_t,
                    ttl_ticks=15,
                    tag_prefix="wake_temp",
                )

        # In-memory TTL retirement (files archived on disk, never deleted)
        surviving: List[WiredSegmentSlot] = []
        evicted = 0
        for slot in self.active_segments:
            if slot.header.ttl_ticks == 0:
                surviving.append(slot)
            else:
                slot.remaining_ttl -= 1
                if slot.remaining_ttl > 0:
                    surviving.append(slot)
                else:
                    evicted += 1
        self.active_segments = surviving
        return surprise, env_reward, evicted

    def sleep_consolidate(self, replay_steps: int = 35) -> WiredSegmentSlot:
        """Offline Sleep Phase: replay high-surprise episodes, distill permanent GGUF skill."""
        self.sleep_cycles += 1
        if not self.hippocampus:
            return self.spawn_gguf_segment(
                BUS_SENSORY, BUS_PREDICTION, [0.1] * self.d_model, 0, "sleep_skill"
            )

        ranked = sorted(self.hippocampus, key=lambda ep: ep.surprise, reverse=True)[:12]
        lr = 0.25

        for _ in range(replay_steps):
            w_down_fp32, w_up_fp32 = self._decode_hyper_weights()
            w_down_q = dequantize_q4_0_bytes(quantize_q4_0_bytes(w_down_fp32))
            w_up_q = dequantize_q4_0_bytes(quantize_q4_0_bytes(w_up_fp32))

            grad_down = [0.0] * self.weight_count
            grad_up = [0.0] * self.weight_count
            batch_n = len(ranked)

            for ep in ranked:
                x_norm = rmsnorm(ep.x_t)
                pre_act = [0.0] * self.rank
                hidden = [0.0] * self.rank
                for r_idx in range(self.rank):
                    dot_val = 0.0
                    row_offset = r_idx * self.d_model
                    for d_idx in range(self.d_model):
                        dot_val += w_down_q[row_offset + d_idx] * x_norm[d_idx]
                    pre_act[r_idx] = dot_val
                    hidden[r_idx] = silu_scalar(dot_val)

                grad_hidden = [0.0] * self.rank
                for d_idx in range(self.d_model):
                    out_val = 0.0
                    row_offset = d_idx * self.rank
                    for r_idx in range(self.rank):
                        out_val += w_up_q[row_offset + r_idx] * hidden[r_idx]
                    y_pred = ep.x_t[d_idx] + 0.18 * out_val
                    d_err = (2.0 / (batch_n * self.d_model)) * (y_pred - ep.x_next[d_idx]) * 0.18
                    for r_idx in range(self.rank):
                        grad_up[row_offset + r_idx] += d_err * hidden[r_idx]
                        grad_hidden[r_idx] += d_err * w_up_q[row_offset + r_idx]

                for r_idx in range(self.rank):
                    d_pre = grad_hidden[r_idx] * silu_derivative(pre_act[r_idx])
                    row_offset = r_idx * self.d_model
                    for d_idx in range(self.d_model):
                        grad_down[row_offset + d_idx] += d_pre * x_norm[d_idx]

            for w_idx in range(self.weight_count):
                g_d = grad_down[w_idx]
                g_u = grad_up[w_idx]
                for z_idx in range(self.latent_dim):
                    z_val = self.latent_z[z_idx]
                    self.dec_w_down[w_idx][z_idx] -= lr * g_d * z_val
                    self.dec_w_up[w_idx][z_idx] -= lr * g_u * z_val

        mean_key = [0.0] * self.d_model
        for ep in ranked:
            for idx in range(self.d_model):
                mean_key[idx] += ep.x_t[idx] / len(ranked)

        permanent_slot = self.spawn_gguf_segment(
            bus_in=BUS_SENSORY,
            bus_out=BUS_PREDICTION,
            key_pattern=mean_key,
            ttl_ticks=0,
            tag_prefix="sleep_skill",
        )
        self.hippocampus.clear()
        return permanent_slot


# =============================================================================
# 7. LIVE SERVER MANAGER SINGLETON (THREAD-SAFE)
# =============================================================================

class BioBrainManager:
    """Thread-safe server runtime wrapping BioLatentBrain + NonlinearWaveEnvironment."""

    def __init__(self, store_dir: Optional[Path] = None) -> None:
        self._lock = threading.Lock()
        self.store_dir = Path(store_dir or DEFAULT_BIO_STORE)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.env = NonlinearWaveEnvironment(d_model=32, seed_val=11)
        self.brain = BioLatentBrain(
            work_dir=str(self.store_dir),
            d_model=32,
            rank=4,
            latent_dim=16,
            top_k=2,
            seed_val=42,
        )
        # Seed initial reflex circuits on boot
        init_obs = self.env.observe()
        self.brain.spawn_gguf_segment(BUS_SENSORY, BUS_PREDICTION, init_obs, ttl_ticks=0, tag_prefix="reflex_pred")
        self.brain.spawn_gguf_segment(BUS_SENSORY, BUS_ACTION, init_obs, ttl_ticks=0, tag_prefix="reflex_motor")
        self.history: List[Dict[str, Any]] = []

    def status(self) -> Dict[str, Any]:
        with self._lock:
            segs = []
            for s in self.brain.active_segments:
                segs.append({
                    "filename": os.path.basename(s.file_path),
                    "segment_id": f"0x{s.header.segment_id:016x}",
                    "bus_in": s.header.bus_in,
                    "bus_out": s.header.bus_out,
                    "gate_alpha": round(s.header.gate_alpha, 4),
                    "ttl_ticks": s.header.ttl_ticks,
                    "remaining_ttl": s.remaining_ttl,
                    "fire_count": s.fire_count,
                    "threshold": round(s.firing_threshold, 4),
                    "size_bytes": os.path.getsize(s.file_path) if os.path.exists(s.file_path) else 0,
                })
            z_rms = math.sqrt(sum(v * v for v in self.brain.latent_z) / max(1, len(self.brain.latent_z)))
            return {
                "ok": True,
                "name": "JINXAI RF-AI COMPUTE SYSTEM · Bio-Latent Brain v1 (GGUF v3 Q4_0)",
                "d_model": self.brain.d_model,
                "rank": self.brain.rank,
                "latent_dim": self.brain.latent_dim,
                "top_k": self.brain.top_k,
                "total_ticks": self.brain.total_ticks,
                "sleep_cycles": self.brain.sleep_cycles,
                "reward_baseline": round(self.brain.reward_baseline, 4),
                "latent_z_rms": round(z_rms, 4),
                "hippocampus_episodes": len(self.brain.hippocampus),
                "active_gguf_count": len(segs),
                "permanent_skills": sum(1 for s in segs if s["ttl_ticks"] == 0),
                "last_winners": list(self.brain.last_winners),
                "store_dir": str(self.store_dir),
                "segments": segs,
                "recent_history": self.history[-12:],
            }

    def run_wake(self, steps: int = 15, rf_state: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        t0 = time.perf_counter()
        steps = max(1, min(200, int(steps or 15)))
        with self._lock:
            if rf_state:
                stim = encode_text_and_rf_to_sensory("rf-live-stream", self.brain.d_model, rf_state=rf_state)
                self.env.inject_stimulus(stim, blend=0.35)
            surprises: List[float] = []
            rewards: List[float] = []
            total_evicted = 0
            for _ in range(steps):
                s, r, ev = self.brain.wake_tick(self.env)
                surprises.append(s)
                rewards.append(r)
                total_evicted += ev
            rec = {
                "ts": int(time.time()),
                "phase": "wake",
                "steps": steps,
                "start_surprise": round(surprises[0], 4),
                "end_surprise": round(surprises[-1], 4),
                "avg_surprise": round(sum(surprises) / len(surprises), 4),
                "avg_reward": round(sum(rewards) / len(rewards), 4),
                "evicted": total_evicted,
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
            }
            self.history.append(rec)
            self.history = self.history[-40:]
        st = self.status()
        st["run"] = rec
        return st

    def run_sleep(self, replay_steps: int = 35) -> Dict[str, Any]:
        t0 = time.perf_counter()
        replay_steps = max(5, min(150, int(replay_steps or 35)))
        with self._lock:
            ep_count = len(self.brain.hippocampus)
            slot = self.brain.sleep_consolidate(replay_steps=replay_steps)
            skill_info = {
                "filename": os.path.basename(slot.file_path),
                "file_path": slot.file_path,
                "size_bytes": os.path.getsize(slot.file_path) if os.path.exists(slot.file_path) else 0,
                "segment_id": f"0x{slot.header.segment_id:016x}",
                "ttl_ticks": slot.header.ttl_ticks,
                "replayed_episodes": ep_count,
                "replay_steps": replay_steps,
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
            }
            self.history.append({"ts": int(time.time()), "phase": "sleep", **skill_info})
            self.history = self.history[-40:]
        st = self.status()
        st["consolidated_skill"] = skill_info
        return st

    def think(self, prompt: str, rf_state: Optional[Dict[str, Any]] = None, ticks: int = 5) -> Dict[str, Any]:
        t0 = time.perf_counter()
        ticks = max(1, min(30, int(ticks or 5)))
        with self._lock:
            stim = encode_text_and_rf_to_sensory(prompt, self.brain.d_model, rf_state=rf_state)
            self.env.inject_stimulus(stim, blend=0.65)
            surprises: List[float] = []
            rewards: List[float] = []
            for _ in range(ticks):
                s, r, _ = self.brain.wake_tick(self.env)
                surprises.append(s)
                rewards.append(r)
            action_rms = math.sqrt(sum(v * v for v in self.brain.buses[BUS_ACTION]) / self.brain.d_model)
            result = {
                "prompt": prompt,
                "rf_coupled": bool(rf_state),
                "ticks": ticks,
                "final_surprise": round(surprises[-1], 4),
                "avg_reward": round(sum(rewards) / len(rewards), 4),
                "action_bus_rms": round(action_rms, 4),
                "winning_gguf_segments": list(self.brain.last_winners),
                "latent_z_preview": [round(v, 3) for v in self.brain.latent_z[:8]],
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
            }
        st = self.status()
        st["thought"] = result
        return st


_BIO_MANAGER: Optional[BioBrainManager] = None


def get_bio_brain() -> BioBrainManager:
    global _BIO_MANAGER
    if _BIO_MANAGER is None:
        _BIO_MANAGER = BioBrainManager()
    return _BIO_MANAGER


# =============================================================================
# 8. END-TO-END BIOLOGICAL CYCLE PROOF
# =============================================================================

def main() -> None:
    work_dir = str(DEFAULT_BIO_STORE / "cli_proof")
    env = NonlinearWaveEnvironment(d_model=32, seed_val=11)
    brain = BioLatentBrain(work_dir=work_dir, d_model=32, rank=4, latent_dim=16, top_k=2)

    init_obs = env.observe()
    brain.spawn_gguf_segment(BUS_SENSORY, BUS_PREDICTION, init_obs, ttl_ticks=0, tag_prefix="reflex_pred")
    brain.spawn_gguf_segment(BUS_SENSORY, BUS_ACTION, init_obs, ttl_ticks=0, tag_prefix="reflex_motor")

    print("=== PHASE 1: WAKE CYCLE (ONLINE PREDICTIVE CODING + 3-FACTOR PLASTICITY) ===")
    for tick in range(1, 31):
        surprise, reward, evicted = brain.wake_tick(env)
        if tick in (1, 10, 20, 30):
            print(
                f"  tick {tick:02d} | surprise={surprise:.4f} | env_reward={reward:.4f} | "
                f"active_gguf={len(brain.active_segments)} | hippocampus={len(brain.hippocampus)} | evicted={evicted}"
            )

    print("\n=== PHASE 2: SLEEP CONSOLIDATION (HIPPOCAMPUS -> PERMANENT GGUF SKILL) ===")
    consolidated = brain.sleep_consolidate(replay_steps=35)
    skill_size = os.path.getsize(consolidated.file_path)
    print(f"  distilled  : {consolidated.file_path} ({skill_size} bytes, ttl=0 permanent)")
    print(f"  segment_id : 0x{consolidated.header.segment_id:016x}")

    print("\n=== PHASE 3: POST-SLEEP WAKE VERIFICATION ===")
    post_surprises: List[float] = []
    for tick in range(31, 46):
        surprise, reward, _ = brain.wake_tick(env)
        post_surprises.append(surprise)
    avg_post = sum(post_surprises) / len(post_surprises)
    print(
        f"  post-sleep avg_surprise={avg_post:.4f} | active_gguf={len(brain.active_segments)} | "
        f"consolidated_fires={consolidated.fire_count}"
    )


if __name__ == "__main__":
    main()
