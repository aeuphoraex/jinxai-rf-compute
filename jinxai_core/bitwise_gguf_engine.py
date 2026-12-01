"""
bitwise_gguf_engine.py
Multiplication-Free Bitwise Associative GGUF Prototype Engine
=============================================================
Implements the closest viable prototype of the 4-mechanism architecture:
  1. Single Fused Pass over static GGUF v3 weights (paired with Vulkan compute
     shader `shaders/bitwise_megakernel.comp` using GL_KHR_shader_subgroup_arithmetic).
  2. Power-of-Two (PoT) Bit-Shifting + 2-bit Ternary ({-1, 0, +1}) XNOR-Popcount
     + 4-bit T-MAC Lookup Table (LUT) — ZERO floating-point multiplications in the
     inner inference kernel.
  3. Fixed-Size State-Space / Fast-Weight Recurrent Hidden State (Q12 fixed-point,
     bit-shift decay, O(d) constant memory, no growing KV cache).
  4. LSH-Constrained Sparse Distributed Memory (SDM) Associative Reflection:
     probes only K LSH-matched slots (O(K*d) instead of the O(P^2) global bitfield trap).

Stdlib-only Python 3.10+.
"""
from __future__ import annotations

import hashlib
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
SHADER_PATH = BASE_DIR / "shaders" / "bitwise_megakernel.comp"
BIO_STORE_DIR = BASE_DIR / "jinxai_data" / "bio_brain_gguf_store"


def _popcount(x: int) -> int:
    return int(x).bit_count()


def _pack_1bit_words(vec: List[float]) -> List[int]:
    """Pack sign bits (> 0 => 1, else 0) into 32-bit unsigned integers."""
    words: List[int] = []
    for i in range(0, len(vec), 32):
        w = 0
        for b in range(min(32, len(vec) - i)):
            if vec[i + b] >= 0.0:
                w |= (1 << b)
        words.append(w)
    return words


def _quantize_ternary_pot_row(row_fp32: List[float]) -> Tuple[List[int], List[int], int]:
    """
    Re-quantize a static FP32/dequantized GGUF row into:
      - sign_words : 1-bit sign plane (+1 => 1, -1 => 0)
      - mask_words : 1-bit ternary active mask (|w| >= tau => 1, else 0)
      - pot_shift  : nearest Power-of-Two exponent shift (DeepShift / ShiftAddNet)
    """
    n = len(row_fp32)
    mean_abs = sum(abs(v) for v in row_fp32) / max(1, n)
    tau = 0.55 * mean_abs
    active_vals = [abs(v) for v in row_fp32 if abs(v) >= tau]
    scale = (sum(active_vals) / len(active_vals)) if active_vals else 0.0
    # Convert scale to nearest Power-of-Two shift in Q12 fixed-point (scale * 4096 ~= 2^shift)
    if scale < 1e-6:
        pot_shift = -8
    else:
        pot_shift = max(-8, min(10, int(round(math.log2(scale * 256.0)))))

    sign_words: List[int] = []
    mask_words: List[int] = []
    for i in range(0, n, 32):
        sw = 0
        mw = 0
        for b in range(min(32, n - i)):
            v = row_fp32[i + b]
            if abs(v) >= tau:
                mw |= (1 << b)
                if v >= 0.0:
                    sw |= (1 << b)
        sign_words.append(sw)
        mask_words.append(mw)
    return sign_words, mask_words, pot_shift


def _build_tmac_lut_4bit(x_q8: List[int]) -> List[List[int]]:
    """
    T-MAC / BitNet-style 4-weight Lookup Table:
    Precomputes all 16 signed-bit combinations of each 4-element input group
    so matmul becomes pure table lookups + integer additions (0 multiplications).
    """
    luts: List[List[int]] = []
    for i in range(0, len(x_q8), 4):
        g = x_q8[i : i + 4]
        while len(g) < 4:
            g.append(0)
        table = [0] * 16
        for pat in range(16):
            s = 0
            for bit in range(4):
                s += g[bit] if ((pat >> bit) & 1) else -g[bit]
            table[pat] = s
        luts.append(table)
    return luts


def _encode_prompt_bits(text: str, d_model: int = 64) -> Tuple[List[float], List[int], List[int]]:
    """Project input text into a d_model vector + packed 1-bit words + Q8 ints."""
    digest = hashlib.sha512((text or "jinxai-bitwise").encode("utf-8")).digest()
    vec = [((digest[i % len(digest)] / 127.5) - 1.0) for i in range(d_model)]
    bits = _pack_1bit_words(vec)
    q8 = [max(-127, min(127, int(round(v * 127.0)))) for v in vec]
    return vec, bits, q8


class BitwiseAssociativeGGUFEngine:
    """
    Multiplication-Free Bitwise Associative Prototype:
      - Re-quantizes static GGUF v3 weights into Ternary + Power-of-Two bitplanes
      - Executes fused XNOR-Popcount + PoT bit-shift + T-MAC LUT pass (0 float muls)
      - Maintains fixed-size Q12 recurrent hidden state (no KV cache growth)
      - Reflects through LSH-indexed Sparse Distributed Memory (O(K*d))
    """

    def __init__(self, d_model: int = 64, d_out: int = 64, lsh_buckets: int = 16) -> None:
        self._lock = threading.Lock()
        self.d_model = d_model
        self.d_out = d_out
        self.d_words = d_model // 32
        self.lsh_buckets = lsh_buckets

        # FP32 reference weights (used ONLY to measure fidelity vs 0-mul bitwise path)
        self.w_fp32: List[List[float]] = []
        self.w_sign: List[List[int]] = []
        self.w_mask: List[List[int]] = []
        self.w_pot_shift: List[int] = []
        self.source_gguf: str = "synthetic-ternary-pot"

        # Fixed-size Q12 recurrent state (Mechanism 3)
        self.state_q12: List[int] = [0] * d_out
        self.step_count: int = 0

        # LSH-indexed Sparse Distributed Memory (Mechanism 4: O(K*d) not O(P^2))
        self.sdm_buckets: Dict[int, List[Dict[str, Any]]] = {}
        self.sdm_total_entries: int = 0

        self._load_or_init_weights()

    def _load_or_init_weights(self) -> None:
        """Load real GGUF v3 weights from bio_brain_gguf_store if present, else deterministic init."""
        raw_vals: List[float] = []
        if BIO_STORE_DIR.exists():
            ggufs = sorted(BIO_STORE_DIR.glob("*.gguf"), key=lambda p: p.stat().st_mtime, reverse=True)
            if ggufs:
                try:
                    from jinxai_core.bio_latent_brain import parse_wired_segment_gguf
                    slot = parse_wired_segment_gguf(str(ggufs[0]))
                    raw_vals = list(slot.shadow_w_down) + list(slot.shadow_w_up)
                    self.source_gguf = ggufs[0].name
                except Exception:
                    raw_vals = []

        self.w_fp32 = []
        self.w_sign = []
        self.w_mask = []
        self.w_pot_shift = []
        for r in range(self.d_out):
            row: List[float] = []
            for c in range(self.d_model):
                if raw_vals:
                    val = raw_vals[(r * self.d_model + c) % len(raw_vals)]
                else:
                    # Deterministic structured wave matrix
                    val = math.sin((r + 1) * 0.37 + (c + 1) * 0.23) * math.cos((r - c) * 0.19)
                row.append(val)
            sw, mw, shift = _quantize_ternary_pot_row(row)
            self.w_fp32.append(row)
            self.w_sign.append(sw)
            self.w_mask.append(mw)
            self.w_pot_shift.append(shift)

    def _lsh_hash(self, x_bits: List[int]) -> int:
        """4-bit SimHash bucket index derived directly from packed bitfield via XOR folding."""
        folded = 0
        for w in x_bits:
            folded ^= w
        folded ^= (folded >> 16)
        folded ^= (folded >> 8)
        folded ^= (folded >> 4)
        return folded & (self.lsh_buckets - 1)

    def step(self, prompt: str, store_in_sdm: bool = True, state_decay_shift: int = 2) -> Dict[str, Any]:
        """Execute one fused multiplication-free bitwise associative step."""
        t0 = time.perf_counter()
        prompt = (prompt or "bitwise reflection pulse").strip()
        x_fp32, x_bits, x_q8 = _encode_prompt_bits(prompt, self.d_model)
        luts = _build_tmac_lut_4bit(x_q8)

        with self._lock:
            self.step_count += 1
            bucket_id = self._lsh_hash(x_bits)
            candidates = self.sdm_buckets.get(bucket_id, [])

            # --- MECHANISM 2: Multiplication-Free Ternary XNOR-Popcount + PoT Shift ---
            y_bitwise: List[int] = [0] * self.d_out
            y_lut: List[int] = [0] * self.d_out
            xnor_ops = 0
            shift_ops = 0
            lut_ops = 0

            for r in range(self.d_out):
                acc = 0
                sw_row = self.w_sign[r]
                mw_row = self.w_mask[r]
                for w_idx in range(self.d_words):
                    xb = x_bits[w_idx]
                    wb = sw_row[w_idx]
                    wm = mw_row[w_idx]
                    xnor_match = (~(xb ^ wb)) & wm & 0xFFFFFFFF
                    pos_cnt = _popcount(xnor_match)
                    act_cnt = _popcount(wm)
                    acc += (pos_cnt << 1) - act_cnt
                    xnor_ops += 1
                    # Also run 4-bit T-MAC LUT lookup across 8 nibbles of this 32-bit word
                    for nib in range(8):
                        pat = (wb >> (nib * 4)) & 0xF
                        y_lut[r] += luts[w_idx * 8 + nib][pat]
                        lut_ops += 1

                shift = self.w_pot_shift[r]
                if shift >= 0:
                    scaled_q12 = acc << min(shift, 10)
                else:
                    scaled_q12 = acc >> min(-shift, 10)
                shift_ops += 1
                y_bitwise[r] = scaled_q12

            # --- MECHANISM 4: LSH-Constrained SDM Associative Reflection (O(K*d)) ---
            sdm_vec = [0] * self.d_out
            best_hamming = 0
            recalled_label = None
            probed = 0
            for entry in candidates[-4:]:  # K <= 4 probes (strictly O(K*d))
                probed += 1
                ham = 0
                for w_idx in range(self.d_words):
                    ham += _popcount((~(x_bits[w_idx] ^ entry["key_bits"][w_idx])) & 0xFFFFFFFF)
                if ham > best_hamming:
                    best_hamming = ham
                    recalled_label = entry["label"]
                gate = max(0, ham - (self.d_model // 2))
                if gate > 0:
                    vals = entry["val_q12"]
                    for r in range(self.d_out):
                        # Pure bit-shift gating approximation (no float mul)
                        sdm_vec[r] += (vals[r] >> max(0, 6 - (gate >> 2)))

            # --- MECHANISM 3: Recurrent State-Space Update (Pure Bit-Shift Decay) ---
            decay = max(1, min(6, int(state_decay_shift)))
            for r in range(self.d_out):
                prev_s = self.state_q12[r]
                decayed = prev_s - (prev_s >> decay)
                next_s = decayed + (y_bitwise[r] >> 2) + (sdm_vec[r] >> 3)
                # Clamp Q12 range
                self.state_q12[r] = max(-32768, min(32767, next_s))

            if store_in_sdm:
                bucket = self.sdm_buckets.setdefault(bucket_id, [])
                bucket.append({
                    "label": prompt[:64],
                    "key_bits": list(x_bits),
                    "val_q12": list(self.state_q12),
                })
                if len(bucket) > 8:
                    bucket.pop(0)
                self.sdm_total_entries = sum(len(v) for v in self.sdm_buckets.values())

            # Measure honest cosine fidelity vs FP32 reference GEMM (diagnostic only)
            y_ref = [sum(self.w_fp32[r][c] * x_fp32[c] for c in range(self.d_model)) for r in range(self.d_out)]
            dot = sum(y_ref[r] * float(y_bitwise[r]) for r in range(self.d_out))
            n_ref = math.sqrt(sum(v * v for v in y_ref)) + 1e-8
            n_bit = math.sqrt(sum(float(v * v) for v in y_bitwise)) + 1e-8
            cosine_vs_fp32 = dot / (n_ref * n_bit)

            state_rms = math.sqrt(sum((v / 4096.0) ** 2 for v in self.state_q12) / self.d_out)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            return {
                "ok": True,
                "engine": "JINXAI RF-AI COMPUTE SYSTEM · Bitwise Associative GGUF v1",
                "source_gguf": self.source_gguf,
                "vulkan_shader": str(SHADER_PATH.relative_to(BASE_DIR)).replace("\\", "/") if SHADER_PATH.exists() else "",
                "step": self.step_count,
                "float_multiplies_in_kernel": 0,
                "ops": {
                    "xnor_popcount_words": xnor_ops,
                    "pot_bit_shifts": shift_ops,
                    "tmac_lut_lookups": lut_ops,
                    "lsh_bucket_id": bucket_id,
                    "sdm_probed_k": probed,
                    "sdm_total_stored": self.sdm_total_entries,
                },
                "metrics": {
                    "cosine_fidelity_vs_fp32": round(cosine_vs_fp32, 4),
                    "state_rms_q12": round(state_rms, 4),
                    "best_sdm_hamming_bits": best_hamming,
                    "best_sdm_recall_label": recalled_label,
                    "elapsed_ms": round(elapsed_ms, 2),
                },
                "state_preview_q12": self.state_q12[:8],
            }

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "ok": True,
                "engine": "JINXAI RF-AI COMPUTE SYSTEM · Bitwise Associative GGUF v1",
                "source_gguf": self.source_gguf,
                "d_model": self.d_model,
                "d_out": self.d_out,
                "float_multiplies_in_kernel": 0,
                "steps_run": self.step_count,
                "lsh_buckets": self.lsh_buckets,
                "sdm_total_stored": self.sdm_total_entries,
                "shader_exists": SHADER_PATH.exists(),
                "shader_path": str(SHADER_PATH),
            }


_BITWISE_ENGINE: Optional[BitwiseAssociativeGGUFEngine] = None


def get_bitwise_engine() -> BitwiseAssociativeGGUFEngine:
    global _BITWISE_ENGINE
    if _BITWISE_ENGINE is None:
        _BITWISE_ENGINE = BitwiseAssociativeGGUFEngine()
    return _BITWISE_ENGINE
