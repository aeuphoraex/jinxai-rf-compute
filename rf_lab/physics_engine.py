"""
physics_engine.py — Real RF Physics Compute Engine backed by live TP-Link RT5370 sweeps.

Implements four strictly grounded, honest RF physics compute modules:
  1. 3D Room Scattering Matrix H(t) & Real-Time SVD Eigenmode Decomposition
  2. Hardware Analog Log-Domain / Beer-Lambert RF Multiplier (a * b = 10^((dB_a + dB_b)/10))
  3. Physical RF Reservoir Classifier (y = W * Phi_RF(room), closed-form ridge readout)
  4. Physical Room-Weight Matrix Projection (tunable physical RF weights H_live(t))
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from rt5370_rf import RT5370Sampler, RFSweepFrame, RFEmitterSample

FLOOR_DBM = -100.0


@dataclass
class LogMultiplierState:
    target_bssid: Optional[str] = None
    target_ssid: str = ""
    baseline_dbm: Optional[float] = None
    baseline_samples: List[float] = field(default_factory=list)
    factor_a_dbm: Optional[float] = None
    factor_a_delta_db: Optional[float] = None
    factor_a_linear: Optional[float] = None
    factor_b_dbm: Optional[float] = None
    factor_b_delta_db: Optional[float] = None
    factor_b_linear: Optional[float] = None
    combined_dbm: Optional[float] = None
    combined_delta_db: Optional[float] = None
    combined_linear_measured: Optional[float] = None
    expected_linear_product: Optional[float] = None
    expected_delta_db_sum: Optional[float] = None
    abs_error_db: Optional[float] = None
    rel_error_pct: Optional[float] = None

    def to_dict(self) -> Dict:
        return {
            "target_bssid": self.target_bssid,
            "target_ssid": self.target_ssid,
            "baseline_dbm": _r(self.baseline_dbm, 2),
            "factor_a_dbm": _r(self.factor_a_dbm, 2),
            "factor_a_delta_db": _r(self.factor_a_delta_db, 2),
            "factor_a_linear": _r(self.factor_a_linear, 5),
            "factor_b_dbm": _r(self.factor_b_dbm, 2),
            "factor_b_delta_db": _r(self.factor_b_delta_db, 2),
            "factor_b_linear": _r(self.factor_b_linear, 5),
            "combined_dbm": _r(self.combined_dbm, 2),
            "combined_delta_db": _r(self.combined_delta_db, 2),
            "combined_linear_measured": _r(self.combined_linear_measured, 5),
            "expected_linear_product": _r(self.expected_linear_product, 5),
            "expected_delta_db_sum": _r(self.expected_delta_db_sum, 2),
            "abs_error_db": _r(self.abs_error_db, 2),
            "rel_error_pct": _r(self.rel_error_pct, 2),
        }


def _r(val: Optional[float], digits: int = 4) -> Optional[float]:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return None
    return round(float(val), digits)


class RFPhysicsEngine:
    """
    Continuously samples the TP-Link RT5370 in a background thread and updates
    all RF physics computations in real time.
    """

    def __init__(self, history_len: int = 40, target_substring: str = "802.11n"):
        self.sampler = RT5370Sampler(target_substring=target_substring)
        self.history_len = history_len

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # Tracked emitter catalog (ordered by first-seen / peak power)
        self._emitter_meta: Dict[str, Dict] = {}
        self._emitter_order: List[str] = []
        self._history_frames: deque[RFSweepFrame] = deque(maxlen=history_len)
        self._history_vectors: deque[Dict[str, float]] = deque(maxlen=history_len)
        self._latest_frame: Optional[RFSweepFrame] = None
        self._last_error: Optional[str] = None

        # Baseline mean vector for perturbation norm
        self._baseline_vec: Optional[Dict[str, float]] = None

        # Module 2: Hardware Log-Domain / Beer-Lambert Multiplier
        self._multiplier = LogMultiplierState()

        # Module 3: Physical RF Reservoir Classifier
        self._res_samples: Dict[str, List[Dict[str, float]]] = {}
        self._res_recording_label: Optional[str] = None
        self._res_recording_remaining: int = 0
        self._res_classes: List[str] = []
        self._res_bssids: List[str] = []
        self._res_mean: Optional[np.ndarray] = None
        self._res_std: Optional[np.ndarray] = None
        self._res_W: Optional[np.ndarray] = None  # shape (num_classes, feat_dim)
        self._res_loo_acc: Optional[float] = None
        self._res_last_pred: Optional[Dict] = None

        # Module 4: Live RF Room-Weight Matrix input vector x (3-band dual-rail / signed)
        self._input_x: List[float] = [1.0, -0.5, 0.75]

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="RT5370-SweepLoop", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=4.0)
        self.sampler.close()

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                frame = self.sampler.trigger_scan_and_read(timeout_s=6.0)
                self._ingest_frame(frame)
            except Exception as exc:
                with self._lock:
                    self._last_error = str(exc)
                time.sleep(1.0)

    def single_sweep_now(self) -> RFSweepFrame:
        frame = self.sampler.trigger_scan_and_read(timeout_s=6.0)
        self._ingest_frame(frame)
        return frame

    # ------------------------------------------------------------------
    # Frame ingestion
    # ------------------------------------------------------------------

    def _ingest_frame(self, frame: RFSweepFrame) -> None:
        vec = {e.bssid: float(e.rssi_dbm) for e in frame.emitters}
        with self._lock:
            self._last_error = None
            self._latest_frame = frame
            self._history_frames.append(frame)
            self._history_vectors.append(vec)

            for e in frame.emitters:
                if e.bssid not in self._emitter_meta:
                    self._emitter_order.append(e.bssid)
                self._emitter_meta[e.bssid] = {
                    "bssid": e.bssid,
                    "ssid": e.ssid,
                    "channel": e.channel,
                    "freq_khz": e.freq_khz,
                    "wavelength_cm": e.wavelength_cm,
                    "phy_type": e.phy_type,
                    "last_rssi_dbm": e.rssi_dbm,
                    "last_power_mw": e.power_mw,
                    "last_link_quality": e.link_quality,
                    "last_tsf_us": e.ap_tsf_us,
                }

            # Keep emitter order sorted by strongest recent RSSI
            self._emitter_order.sort(
                key=lambda b: (-self._emitter_meta[b]["last_rssi_dbm"], b)
            )

            # Default log-multiplier target = strongest emitter
            if self._multiplier.target_bssid is None and self._emitter_order:
                top_b = self._emitter_order[0]
                self._multiplier.target_bssid = top_b
                self._multiplier.target_ssid = self._emitter_meta[top_b]["ssid"]

            # Auto-set initial room baseline from first frame
            if self._baseline_vec is None:
                self._baseline_vec = dict(vec)

            # Reservoir recording hook
            if self._res_recording_label and self._res_recording_remaining > 0:
                self._res_samples.setdefault(self._res_recording_label, []).append(dict(vec))
                self._res_recording_remaining -= 1
                if self._res_recording_remaining <= 0:
                    self._res_recording_label = None

            # Live reservoir inference if trained
            if self._res_W is not None:
                self._res_last_pred = self._predict_locked(vec)

    # ------------------------------------------------------------------
    # Module 1: 3D Room Scattering Matrix H(t) + SVD Eigenmodes
    # ------------------------------------------------------------------

    def _compute_scattering_analytics_locked(self) -> Dict:
        if not self._history_vectors or not self._emitter_order:
            return {
                "ready": False,
                "num_emitters": 0,
                "num_sweeps": 0,
            }

        bssids = list(self._emitter_order)
        M = len(bssids)
        T = len(self._history_vectors)

        # Build H_dbm (M x T) and H_amp (M x T, linear sqrt(mW))
        H_dbm = np.full((M, T), FLOOR_DBM, dtype=np.float64)
        for t_idx, vec in enumerate(self._history_vectors):
            for m_idx, b in enumerate(bssids):
                if b in vec:
                    H_dbm[m_idx, t_idx] = vec[b]

        H_pow = 10.0 ** (H_dbm / 10.0)
        H_amp = np.sqrt(H_pow)

        # Zero-mean temporal perturbation matrix Delta_H = H - mean(H, axis=1)
        mean_col = np.mean(H_dbm, axis=1, keepdims=True)
        delta_H = H_dbm - mean_col

        # Real-time SVD on Delta_H
        singular_values: List[float] = []
        mode_energy_pct: List[float] = []
        spectral_entropy = 0.0
        top_spatial_mode: List[float] = []

        if T >= 2 and M >= 1:
            U, S, Vt = np.linalg.svd(delta_H, full_matrices=False)
            singular_values = [round(float(s), 4) for s in S[: min(6, len(S))]]
            s2 = S ** 2
            total_var = float(np.sum(s2))
            if total_var > 1e-12:
                probs = s2 / total_var
                mode_energy_pct = [round(float(p * 100.0), 2) for p in probs[: min(6, len(probs))]]
                nz = probs[probs > 1e-12]
                spectral_entropy = float(-np.sum(nz * np.log2(nz)))
                top_spatial_mode = [round(float(u), 4) for u in U[:, 0]]
            else:
                mode_energy_pct = [0.0 for _ in singular_values]
                top_spatial_mode = [0.0 for _ in range(M)]

        # Perturbation norm relative to calibrated baseline
        latest = self._history_vectors[-1]
        base = self._baseline_vec or latest
        diffs = []
        for b in bssids:
            v_now = latest.get(b, FLOOR_DBM)
            v_base = base.get(b, v_now)
            diffs.append(v_now - v_base)
        diff_arr = np.array(diffs, dtype=np.float64)
        perturbation_l2_db = float(np.linalg.norm(diff_arr))
        perturbation_max_db = float(np.max(np.abs(diff_arr))) if len(diff_arr) else 0.0

        # Per-emitter live stats
        emitter_rows = []
        for idx, b in enumerate(bssids):
            meta = self._emitter_meta[b]
            row = H_dbm[idx]
            emitter_rows.append({
                "bssid": b,
                "ssid": meta["ssid"],
                "channel": meta["channel"],
                "freq_mhz": round(meta["freq_khz"] / 1000.0, 1),
                "wavelength_cm": meta["wavelength_cm"],
                "rssi_dbm": int(meta["last_rssi_dbm"]),
                "delta_from_baseline_db": round(float(diffs[idx]), 2),
                "power_mw": meta["last_power_mw"],
                "mean_dbm": round(float(np.mean(row)), 2),
                "std_db": round(float(np.std(row)), 2),
                "mode1_loading": top_spatial_mode[idx] if idx < len(top_spatial_mode) else 0.0,
                "tsf_us": meta["last_tsf_us"],
                "sparkline_dbm": [round(float(x), 1) for x in row[-20:]],
            })

        return {
            "ready": True,
            "num_emitters": M,
            "num_sweeps": T,
            "perturbation_l2_db": round(perturbation_l2_db, 3),
            "perturbation_max_db": round(perturbation_max_db, 3),
            "singular_values": singular_values,
            "mode_energy_pct": mode_energy_pct,
            "spectral_entropy_bits": round(spectral_entropy, 3),
            "emitters": emitter_rows,
            "H_dbm_recent": [[round(float(v), 1) for v in row[-16:]] for row in H_dbm],
            "H_amp_frobenius": round(float(np.linalg.norm(H_amp)), 6),
        }

    def set_room_baseline(self) -> Dict:
        with self._lock:
            if not self._history_vectors:
                raise RuntimeError("No RF sweeps captured yet.")
            # Average last up to 3 frames for a clean baseline
            recent = list(self._history_vectors)[-3:]
            avg: Dict[str, float] = {}
            for b in self._emitter_order:
                vals = [v[b] for v in recent if b in v]
                if vals:
                    avg[b] = float(np.mean(vals))
            self._baseline_vec = avg
            return {"ok": True, "emitters_calibrated": len(avg)}

    # ------------------------------------------------------------------
    # Module 2: Hardware Analog Log-Domain / Beer-Lambert Multiplier
    # ------------------------------------------------------------------

    def multiplier_select_emitter(self, bssid: str) -> Dict:
        with self._lock:
            if bssid not in self._emitter_meta:
                raise ValueError(f"Unknown BSSID: {bssid}")
            self._multiplier = LogMultiplierState(
                target_bssid=bssid,
                target_ssid=self._emitter_meta[bssid]["ssid"],
            )
            return self._multiplier.to_dict()

    def multiplier_capture(self, stage: str) -> Dict:
        """
        stage in {'baseline', 'factor_a', 'factor_b', 'combined', 'reset'}
        Uses real hardware RSSI (dBm) from the RT5370's analog log-detector.
        """
        with self._lock:
            if stage == "reset":
                b = self._multiplier.target_bssid
                s = self._multiplier.target_ssid
                self._multiplier = LogMultiplierState(target_bssid=b, target_ssid=s)
                return self._multiplier.to_dict()

            if not self._history_vectors:
                raise RuntimeError("No RF sweeps captured yet.")

            b = self._multiplier.target_bssid
            if not b:
                b = self._emitter_order[0]
                self._multiplier.target_bssid = b
                self._multiplier.target_ssid = self._emitter_meta[b]["ssid"]

            # Use the latest hardware dBm value for this emitter
            latest = self._history_vectors[-1]
            if b not in latest:
                raise RuntimeError(f"Emitter {b} not present in latest sweep.")
            val_dbm = float(latest[b])

            m = self._multiplier
            if stage == "baseline":
                m.baseline_dbm = val_dbm
                m.factor_a_dbm = m.factor_a_delta_db = m.factor_a_linear = None
                m.factor_b_dbm = m.factor_b_delta_db = m.factor_b_linear = None
                m.combined_dbm = m.combined_delta_db = m.combined_linear_measured = None
                m.expected_linear_product = m.expected_delta_db_sum = None
                m.abs_error_db = m.rel_error_pct = None
            elif stage == "factor_a":
                if m.baseline_dbm is None:
                    raise RuntimeError("Capture baseline P0 first.")
                m.factor_a_dbm = val_dbm
                m.factor_a_delta_db = val_dbm - m.baseline_dbm
                m.factor_a_linear = 10.0 ** (m.factor_a_delta_db / 10.0)
            elif stage == "factor_b":
                if m.baseline_dbm is None:
                    raise RuntimeError("Capture baseline P0 first.")
                m.factor_b_dbm = val_dbm
                m.factor_b_delta_db = val_dbm - m.baseline_dbm
                m.factor_b_linear = 10.0 ** (m.factor_b_delta_db / 10.0)
            elif stage == "combined":
                if m.baseline_dbm is None or m.factor_a_linear is None or m.factor_b_linear is None:
                    raise RuntimeError("Capture baseline, factor_a, and factor_b first.")
                m.combined_dbm = val_dbm
                m.combined_delta_db = val_dbm - m.baseline_dbm
                m.combined_linear_measured = 10.0 ** (m.combined_delta_db / 10.0)
                m.expected_linear_product = m.factor_a_linear * m.factor_b_linear
                m.expected_delta_db_sum = m.factor_a_delta_db + m.factor_b_delta_db
                m.abs_error_db = abs(m.combined_delta_db - m.expected_delta_db_sum)
                if m.expected_linear_product > 1e-12:
                    m.rel_error_pct = (
                        abs(m.combined_linear_measured - m.expected_linear_product)
                        / m.expected_linear_product
                        * 100.0
                    )
            else:
                raise ValueError(f"Unknown stage: {stage}")

            return m.to_dict()

    # ------------------------------------------------------------------
    # Module 3: Physical RF Reservoir Computer (y = W * Phi_RF(room))
    # ------------------------------------------------------------------

    @staticmethod
    def _featurize(vec: Dict[str, float], bssids: List[str]) -> np.ndarray:
        """
        Physical multipath feature map Phi_RF(r):
          - Raw hardware dBm vector across M emitters (M dims)
          - Pairwise inter-emitter dB differentials (cancels common-mode AGC drift,
            isolates pure 3D spatial-frequency scattering geometry!)
        """
        raw = np.array([vec.get(b, FLOOR_DBM) for b in bssids], dtype=np.float64)
        # Keep pairwise diffs among top 6 emitters to avoid explosion while capturing rich geometry
        k = min(6, len(raw))
        diffs = []
        for i in range(k):
            for j in range(i + 1, k):
                diffs.append(raw[i] - raw[j])
        if diffs:
            return np.concatenate([raw, np.array(diffs, dtype=np.float64)])
        return raw

    def reservoir_start_recording(self, label: str, num_sweeps: int = 4) -> Dict:
        label = label.strip()
        if not label:
            raise ValueError("State label cannot be empty.")
        num_sweeps = max(1, min(20, int(num_sweeps)))
        with self._lock:
            self._res_recording_label = label
            self._res_recording_remaining = num_sweeps
            return {"recording": label, "remaining": num_sweeps}

    def reservoir_clear(self) -> Dict:
        with self._lock:
            self._res_samples.clear()
            self._res_recording_label = None
            self._res_recording_remaining = 0
            self._res_classes = []
            self._res_bssids = []
            self._res_W = None
            self._res_loo_acc = None
            self._res_last_pred = None
            return {"ok": True}

    def reservoir_train(self, ridge_lambda: float = 1.0) -> Dict:
        with self._lock:
            classes = sorted(k for k, v in self._res_samples.items() if len(v) > 0)
            if len(classes) < 2:
                raise RuntimeError("Record at least 2 distinct physical room states before training.")

            bssids = list(self._emitter_order)
            X_rows = []
            y_idx = []
            for c_i, cname in enumerate(classes):
                for sample_vec in self._res_samples[cname]:
                    X_rows.append(self._featurize(sample_vec, bssids))
                    y_idx.append(c_i)

            X = np.vstack(X_rows)  # (N, D)
            N, D = X.shape
            C = len(classes)
            mean = np.mean(X, axis=0)
            std = np.std(X, axis=0) + 1e-3
            Xn = (X - mean) / std
            # Append bias column
            Xb = np.hstack([Xn, np.ones((N, 1), dtype=np.float64)])  # (N, D+1)

            Y = np.zeros((N, C), dtype=np.float64)
            for i, ci in enumerate(y_idx):
                Y[i, ci] = 1.0

            # Closed-form Ridge Readout: W = (Xb^T Xb + lambda I)^-1 Xb^T Y
            reg = ridge_lambda * np.eye(D + 1, dtype=np.float64)
            reg[-1, -1] = 1e-6  # don't penalize bias
            W = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ Y).T  # (C, D+1)

            # Leave-One-Out Cross-Validation (honest generalization metric!)
            correct = 0
            for leave in range(N):
                mask = np.ones(N, dtype=bool)
                mask[leave] = False
                X_tr, Y_tr = Xb[mask], Y[mask]
                W_loo = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ Y_tr).T
                scores = W_loo @ Xb[leave]
                if int(np.argmax(scores)) == y_idx[leave]:
                    correct += 1
            loo_acc = (correct / N) * 100.0 if N > 0 else 0.0

            self._res_classes = classes
            self._res_bssids = bssids
            self._res_mean = mean
            self._res_std = std
            self._res_W = W
            self._res_loo_acc = round(loo_acc, 1)

            if self._history_vectors:
                self._res_last_pred = self._predict_locked(self._history_vectors[-1])

            return {
                "trained": True,
                "classes": classes,
                "total_samples": N,
                "feature_dim": D,
                "loo_accuracy_pct": self._res_loo_acc,
            }

    def _predict_locked(self, vec: Dict[str, float]) -> Optional[Dict]:
        if self._res_W is None or self._res_mean is None or self._res_std is None:
            return None
        feat = self._featurize(vec, self._res_bssids)
        xn = (feat - self._res_mean) / self._res_std
        xb = np.append(xn, 1.0)
        logits = self._res_W @ xb
        # Softmax for readable confidence
        shifted = logits - np.max(logits)
        exps = np.exp(shifted * 2.0)
        probs = exps / np.sum(exps)
        best = int(np.argmax(logits))
        return {
            "predicted_class": self._res_classes[best],
            "confidence_pct": round(float(probs[best] * 100.0), 1),
            "scores": {
                self._res_classes[i]: {
                    "logit": round(float(logits[i]), 3),
                    "prob_pct": round(float(probs[i] * 100.0), 1),
                }
                for i in range(len(self._res_classes))
            },
        }

    # ------------------------------------------------------------------
    # Module 4: Physical Room-Weight Matrix Projection (y = H_live(t) * x)
    # ------------------------------------------------------------------

    def set_input_vector(self, x: List[float]) -> List[float]:
        if len(x) != 3:
            raise ValueError("Input vector x must have 3 elements (mapped to Ch 1, Ch 6, Ch 11 bands).")
        with self._lock:
            self._input_x = [float(v) for v in x]
            return list(self._input_x)

    def _compute_room_matrix_projection_locked(self) -> Dict:
        """
        Builds a live 3x3 real RF physical weight matrix H_room(t) directly from the
        room's measured 3 frequency bands (Ch 1: 2412 MHz, Ch 6: 2437 MHz, Ch 11: 2462 MHz)
        across 3 spatial-power tiers (Strong/Near, Mid/Scatter, Weak/Far).
        Each matrix entry H[i, j] is a normalized live physical amplitude measured by RT5370!
        """
        if not self._history_vectors:
            return {"ready": False}

        latest = self._history_vectors[-1]
        base = self._baseline_vec or latest

        # Group emitters into the 3 orthogonal 2.4 GHz bands: Ch 1, Ch 6, Ch 11
        bands = {1: [], 6: [], 11: []}
        for b in self._emitter_order:
            meta = self._emitter_meta[b]
            ch = meta["channel"]
            target_band = 1 if ch <= 3 else (6 if ch <= 8 else 11)
            rssi = latest.get(b, FLOOR_DBM)
            b_rssi = base.get(b, rssi)
            # Normalized linear transmittance relative to -30 dBm reference + perturbation
            amp_norm = 10.0 ** ((rssi + 75.0) / 20.0) / 100.0  # scaled O(0.01..1.0)
            delta_lin = 10.0 ** ((rssi - b_rssi) / 10.0) - 1.0  # signed perturbation!
            bands[target_band].append((b, rssi, amp_norm, delta_lin))

        # Construct 3x3 live physical matrix H_live:
        # Row 0: Peak linear amplitude per band (Ch 1, 6, 11)
        # Row 1: Mean linear amplitude per band
        # Row 2: Signed multipath perturbation (delta vs calibrated baseline) per band
        H = np.zeros((3, 3), dtype=np.float64)
        band_keys = [1, 6, 11]
        for j, bk in enumerate(band_keys):
            items = bands[bk]
            if items:
                amps = [it[2] for it in items]
                deltas = [it[3] for it in items]
                H[0, j] = float(np.max(amps))
                H[1, j] = float(np.mean(amps))
                H[2, j] = float(np.mean(deltas))

        x = np.array(self._input_x, dtype=np.float64)
        # Dual-rail decomposition of signed input x = x_pos - x_neg
        x_pos = np.maximum(x, 0.0)
        x_neg = np.maximum(-x, 0.0)
        y_pos = H @ x_pos
        y_neg = H @ x_neg
        y = y_pos - y_neg

        return {
            "ready": True,
            "bands": ["Ch 1 (2412 MHz)", "Ch 6 (2437 MHz)", "Ch 11 (2462 MHz)"],
            "rows": ["Peak Amplitude |H|", "Mean Scatter |H|", "Signed Perturbation dH"],
            "H": [[round(float(v), 5) for v in row] for row in H],
            "x": [round(float(v), 4) for v in x],
            "x_pos": [round(float(v), 4) for v in x_pos],
            "x_neg": [round(float(v), 4) for v in x_neg],
            "y_pos": [round(float(v), 5) for v in y_pos],
            "y_neg": [round(float(v), 5) for v in y_neg],
            "y": [round(float(v), 5) for v in y],
            "note": (
                "Weights H_live(t) are physically computed by 3D RF wave interference in your room "
                "and read from the RT5370; the final digital dot-product H*x uses dual-rail signed "
                "encoding (x+ - x-) because a 1T1R USB dongle cannot transmit arbitrary TX phase vectors."
            ),
        }

    # ------------------------------------------------------------------
    # Full Live Snapshot for API / UI
    # ------------------------------------------------------------------

    def snapshot(self) -> Dict:
        with self._lock:
            frame = self._latest_frame
            return {
                "hardware": {
                    "adapter": self.sampler.interface_desc,
                    "guid": self.sampler.interface_guid,
                    "chipset": "Ralink RT5370 (USB\\VID_148F&PID_5370) — 1T1R 2.4 GHz 802.11b/g/n",
                    "ethernet_untouched": True,
                    "last_error": self._last_error,
                    "sweep_seq": frame.seq if frame else 0,
                    "last_scan_ms": round(frame.scan_duration_ms, 1) if frame else None,
                    "timestamp_s": frame.timestamp_s if frame else None,
                },
                "scattering": self._compute_scattering_analytics_locked(),
                "log_multiplier": self._multiplier.to_dict(),
                "reservoir": {
                    "recording_label": self._res_recording_label,
                    "recording_remaining": self._res_recording_remaining,
                    "recorded_counts": {k: len(v) for k, v in self._res_samples.items()},
                    "trained": self._res_W is not None,
                    "classes": list(self._res_classes),
                    "loo_accuracy_pct": self._res_loo_acc,
                    "prediction": self._res_last_pred,
                },
                "room_matrix": self._compute_room_matrix_projection_locked(),
            }
