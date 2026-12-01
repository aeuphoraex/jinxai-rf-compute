"""
gguf_swapper.py — Automatic GGUF RAM & VRAM Swapping + Idle Auto-Park Manager
=============================================================================
Keeps host RAM and 4 GB GPU VRAM low on JINXAI RF-AI COMPUTE SYSTEM:
  1. Strict Single-Heavy-GGUF Residency: never holds both LLM GGUF and Visual
     SD GGUF resident simultaneously; parks the competing slot before swap-in.
  2. Automatic Idle Auto-Park Watchdog: unloads idle GGUFs after `idle_timeout_s`
     (default 90s, or accelerated 30s when OS RAM usage >= `high_ram_pct`).
  3. Zero-Dependency Windows Memory Telemetry (`GlobalMemoryStatusEx`) +
     `gc.collect()` + Windows working-set trim on park/swap.
"""
from __future__ import annotations

import ctypes
import gc
import os
import threading
import time
from typing import Any, Callable, Dict, Optional


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def get_system_ram() -> Dict[str, Any]:
    if os.name == "nt":
        try:
            ms = _MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                total_gb = ms.ullTotalPhys / (1024 ** 3)
                avail_gb = ms.ullAvailPhys / (1024 ** 3)
                return {
                    "total_ram_gb": round(total_gb, 2),
                    "avail_ram_gb": round(avail_gb, 2),
                    "used_ram_gb": round(total_gb - avail_gb, 2),
                    "ram_used_pct": int(ms.dwMemoryLoad),
                }
        except Exception:
            pass
    return {"total_ram_gb": 0.0, "avail_ram_gb": 0.0, "used_ram_gb": 0.0, "ram_used_pct": 0}


def trim_process_working_set() -> None:
    gc.collect()
    if os.name == "nt":
        try:
            h = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetProcessWorkingSetSize(h, ctypes.c_size_t(-1), ctypes.c_size_t(-1))
        except Exception:
            pass


class GGUFSwapManager:
    def __init__(
        self,
        idle_timeout_s: float = 90.0,
        high_ram_pct: int = 82,
        high_ram_idle_s: float = 30.0,
    ) -> None:
        self._lock = threading.Lock()
        self.idle_timeout_s = float(os.environ.get("JINXAI_GGUF_IDLE_PARK_S", str(idle_timeout_s)))
        self.high_ram_pct = int(high_ram_pct)
        self.high_ram_idle_s = float(high_ram_idle_s)

        self.active_slot: str = "none"  # "none" | "llm" | "visual"
        self.active_model: str = ""
        self.last_used_ts: float = time.time()
        self.swap_count: int = 0
        self.auto_park_count: int = 0
        self.manual_park_count: int = 0
        self.last_event: str = "initialized (swap-on-demand active)"

        self._park_llm_fn: Optional[Callable[[], None]] = None
        self._park_visual_fn: Optional[Callable[[], None]] = None
        self._is_llm_loaded_fn: Optional[Callable[[], bool]] = None
        self._is_visual_loaded_fn: Optional[Callable[[], bool]] = None

        self._watchdog_started = False

    def register_hooks(
        self,
        park_llm: Callable[[], None],
        park_visual: Callable[[], None],
        is_llm_loaded: Optional[Callable[[], bool]] = None,
        is_visual_loaded: Optional[Callable[[], bool]] = None,
    ) -> None:
        with self._lock:
            self._park_llm_fn = park_llm
            self._park_visual_fn = park_visual
            self._is_llm_loaded_fn = is_llm_loaded
            self._is_visual_loaded_fn = is_visual_loaded
            if not self._watchdog_started:
                self._watchdog_started = True
                t = threading.Thread(target=self._watchdog_loop, name="jinxai-gguf-swapper", daemon=True)
                t.start()

    def acquire(self, slot: str, model_name: str = "") -> None:
        """Ensure only `slot` ('llm' or 'visual') holds GPU VRAM & RAM; park the other."""
        slot = (slot or "llm").strip().lower()
        park_fn = None
        with self._lock:
            prev_slot = self.active_slot
            prev_model = self.active_model
            self.last_used_ts = time.time()
            if prev_slot != slot or (model_name and prev_model and model_name != prev_model):
                if prev_slot != "none":
                    self.swap_count += 1
                    self.last_event = f"swapped {prev_slot}({prev_model or '?'}) -> {slot}({model_name or '?'})"
                else:
                    self.last_event = f"loaded {slot}({model_name or '?'})"
                if slot == "llm":
                    park_fn = self._park_visual_fn
                elif slot == "visual":
                    park_fn = self._park_llm_fn
            self.active_slot = slot
            if model_name:
                self.active_model = model_name
        if park_fn is not None:
            try:
                park_fn()
            except Exception:
                pass
            trim_process_working_set()

    def touch(self, slot: str, model_name: str = "") -> None:
        with self._lock:
            self.last_used_ts = time.time()
            self.active_slot = slot
            if model_name:
                self.active_model = model_name

    def park_all(self, reason: str = "manual") -> Dict[str, Any]:
        """Immediately unload all resident GGUFs (LLM + Visual) to free RAM & VRAM."""
        with self._lock:
            fn_llm = self._park_llm_fn
            fn_vis = self._park_visual_fn
            prev = self.active_slot
        if fn_llm:
            try:
                fn_llm()
            except Exception:
                pass
        if fn_vis:
            try:
                fn_vis()
            except Exception:
                pass
        trim_process_working_set()
        with self._lock:
            self.active_slot = "none"
            self.active_model = ""
            if reason == "idle_auto":
                self.auto_park_count += 1
            else:
                self.manual_park_count += 1
            self.last_event = f"parked all ({reason}; was {prev})"
        return self.status()

    def configure(self, idle_timeout_s: Optional[float] = None, high_ram_pct: Optional[int] = None) -> Dict[str, Any]:
        with self._lock:
            if idle_timeout_s is not None:
                self.idle_timeout_s = max(15.0, min(3600.0, float(idle_timeout_s)))
            if high_ram_pct is not None:
                self.high_ram_pct = max(50, min(98, int(high_ram_pct)))
            self.last_event = f"configured idle_timeout={self.idle_timeout_s}s high_ram={self.high_ram_pct}%"
        return self.status()

    def _watchdog_loop(self) -> None:
        while True:
            time.sleep(10.0)
            try:
                ram = get_system_ram()
                with self._lock:
                    slot = self.active_slot
                    idle_s = time.time() - self.last_used_ts
                    eff_timeout = self.high_ram_idle_s if ram.get("ram_used_pct", 0) >= self.high_ram_pct else self.idle_timeout_s
                if slot != "none" and idle_s >= eff_timeout:
                    self.park_all(reason="idle_auto")
            except Exception:
                pass

    def status(self) -> Dict[str, Any]:
        ram = get_system_ram()
        with self._lock:
            llm_loaded = bool(self._is_llm_loaded_fn()) if self._is_llm_loaded_fn else (self.active_slot == "llm")
            vis_loaded = bool(self._is_visual_loaded_fn()) if self._is_visual_loaded_fn else (self.active_slot == "visual")
            idle_s = round(max(0.0, time.time() - self.last_used_ts), 1)
            eff_timeout = self.high_ram_idle_s if ram.get("ram_used_pct", 0) >= self.high_ram_pct else self.idle_timeout_s
            return {
                "ok": True,
                "policy": "SINGLE_GGUF_SWAP_ON_DEMAND + IDLE_AUTO_PARK",
                "active_slot": self.active_slot,
                "active_model": self.active_model,
                "llm_resident": llm_loaded,
                "visual_resident": vis_loaded,
                "idle_seconds": idle_s,
                "idle_timeout_s": self.idle_timeout_s,
                "effective_timeout_s": eff_timeout,
                "high_ram_pct": self.high_ram_pct,
                "swap_count": self.swap_count,
                "auto_park_count": self.auto_park_count,
                "manual_park_count": self.manual_park_count,
                "last_event": self.last_event,
                "system_ram": ram,
            }


gguf_swapper = GGUFSwapManager()
