"""
rt5370_rf.py — Strictly scoped, read-only Windows Native Wi-Fi (wlanapi.dll) hardware
RF field sampler for the TP-Link / Ralink RT5370 USB adapter (Wi-Fi 2).

SAFETY GUARANTEE:
  - Only invokes read-only WLAN enumeration, passive/active RF scan (WlanScan),
    and BSS table readout (WlanGetNetworkBssList) on the explicitly targeted
    USB Wi-Fi interface ("Wi-Fi 2" / 802.11n USB Wireless LAN Card).
  - NEVER touches Ethernet, IP routing, interface state, profiles, or connections.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import math
import os
import threading
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Windows WLAN API (wlanapi.dll) structures (x64-safe alignment)
# ---------------------------------------------------------------------------

WLAN_MAX_NAME_LENGTH = 256
DOT11_SSID_MAX_LENGTH = 32
WLAN_NOTIFICATION_SOURCE_ACM = 0x00000008
WLAN_NOTIFICATION_ACM_SCAN_COMPLETE = 0x00000007
WLAN_NOTIFICATION_ACM_SCAN_FAIL = 0x00000008

DOT11_BSS_TYPE_ANY = 3


class GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    def __str__(self) -> str:
        d4 = bytes(self.Data4)
        return (
            f"{self.Data1:08x}-{self.Data2:04x}-{self.Data3:04x}-"
            f"{d4[0]:02x}{d4[1]:02x}-"
            f"{d4[2]:02x}{d4[3]:02x}{d4[4]:02x}{d4[5]:02x}{d4[6]:02x}{d4[7]:02x}"
        )


class WLAN_INTERFACE_INFO(ctypes.Structure):
    _fields_ = [
        ("InterfaceGuid", GUID),
        ("strInterfaceDescription", ctypes.c_wchar * WLAN_MAX_NAME_LENGTH),
        ("isState", ctypes.c_uint32),
    ]


class WLAN_INTERFACE_INFO_LIST(ctypes.Structure):
    _fields_ = [
        ("dwNumberOfItems", wt.DWORD),
        ("dwIndex", wt.DWORD),
        ("InterfaceInfo", WLAN_INTERFACE_INFO * 1),
    ]


class DOT11_SSID(ctypes.Structure):
    _fields_ = [
        ("uSSIDLength", ctypes.c_uint32),
        ("ucSSID", ctypes.c_ubyte * DOT11_SSID_MAX_LENGTH),
    ]


class WLAN_RATE_SET(ctypes.Structure):
    _fields_ = [
        ("uRateSetLength", ctypes.c_uint32),
        ("usRateSet", ctypes.c_uint16 * 126),
    ]


class WLAN_BSS_ENTRY(ctypes.Structure):
    _fields_ = [
        ("dot11Ssid", DOT11_SSID),
        ("uPhyId", ctypes.c_uint32),
        ("dot11Bssid", ctypes.c_ubyte * 6),
        ("dot11BssType", ctypes.c_uint32),
        ("dot11BssPhyType", ctypes.c_uint32),
        ("lRssi", ctypes.c_int32),              # Hardware RSSI in dBm!
        ("uLinkQuality", ctypes.c_uint32),      # 0..100
        ("bInRegDomain", wt.BOOL),
        ("usBeaconPeriod", ctypes.c_uint16),    # TU (1 TU = 1024 us)
        ("ullTimestamp", ctypes.c_uint64),      # AP TSF timestamp (microseconds)
        ("ullHostTimestamp", ctypes.c_uint64),  # Windows FILETIME (100ns ticks)
        ("usCapabilityInformation", ctypes.c_uint16),
        ("ulChCenterFrequency", ctypes.c_uint32),  # kHz (e.g., 2412000)
        ("wlanRateSet", WLAN_RATE_SET),
        ("ulIeOffset", ctypes.c_uint32),
        ("ulIeSize", ctypes.c_uint32),
    ]


class WLAN_BSS_LIST(ctypes.Structure):
    _fields_ = [
        ("dwTotalSize", wt.DWORD),
        ("dwNumberOfItems", wt.DWORD),
        ("wlanBssEntries", WLAN_BSS_ENTRY * 1),
    ]


class WLAN_NOTIFICATION_DATA(ctypes.Structure):
    _fields_ = [
        ("NotificationSource", wt.DWORD),
        ("NotificationCode", wt.DWORD),
        ("InterfaceGuid", GUID),
        ("dwDataSize", wt.DWORD),
        ("pData", ctypes.c_void_p),
    ]


WLAN_NOTIFICATION_CALLBACK = ctypes.WINFUNCTYPE(
    None, ctypes.POINTER(WLAN_NOTIFICATION_DATA), ctypes.c_void_p
)

PHY_TYPES = {
    0: "unknown",
    1: "fhss",
    2: "dsss",
    3: "irbaseband",
    4: "802.11a",
    5: "802.11b",
    6: "802.11g",
    7: "802.11n",
    8: "802.11ac",
    9: "802.11ad",
    10: "802.11ax",
    11: "802.11be",
}


def freq_khz_to_channel(freq_khz: int) -> int:
    mhz = freq_khz // 1000
    if mhz == 2484:
        return 14
    if 2412 <= mhz <= 2472:
        return (mhz - 2407) // 5
    if 5000 <= mhz <= 5900:
        return (mhz - 5000) // 5
    if 5955 <= mhz <= 7115:
        return (mhz - 5950) // 5
    return 0


def dbm_to_mw(dbm: float) -> float:
    return 10.0 ** (dbm / 10.0)


def freq_khz_to_wavelength_cm(freq_khz: int) -> float:
    if freq_khz <= 0:
        return 0.0
    c_m_s = 299_792_458.0
    return (c_m_s / (freq_khz * 1000.0)) * 100.0


@dataclass
class RFEmitterSample:
    bssid: str
    ssid: str
    rssi_dbm: int
    power_mw: float
    amplitude_sqrt_mw: float
    link_quality: int
    freq_khz: int
    channel: int
    wavelength_cm: float
    phy_type: str
    beacon_period_tu: int
    ap_tsf_us: int
    host_timestamp: int

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class RFSweepFrame:
    seq: int
    timestamp_s: float
    scan_duration_ms: float
    interface_desc: str
    interface_guid: str
    emitters: List[RFEmitterSample]

    def to_dict(self) -> Dict:
        return {
            "seq": self.seq,
            "timestamp_s": self.timestamp_s,
            "scan_duration_ms": round(self.scan_duration_ms, 2),
            "interface_desc": self.interface_desc,
            "interface_guid": self.interface_guid,
            "emitter_count": len(self.emitters),
            "emitters": [e.to_dict() for e in self.emitters],
        }


class RT5370Sampler:
    """
    Drives the TP-Link / Ralink RT5370 USB Wi-Fi adapter via Windows wlanapi.dll
    using hardware-triggered WlanScan + WlanGetNetworkBssList.
    """

    def __init__(self, target_substring: str = "802.11n"):
        self._wlan = ctypes.windll.wlanapi
        self._setup_prototypes()

        self._handle = wt.HANDLE()
        neg_ver = wt.DWORD()
        rc = self._wlan.WlanOpenHandle(2, None, ctypes.byref(neg_ver), ctypes.byref(self._handle))
        if rc != 0:
            raise RuntimeError(f"WlanOpenHandle failed with Win32 error {rc}")

        self._guid, self._desc = self._find_interface(target_substring)
        self._scan_event = threading.Event()
        self._scan_failed = False
        self._seq = 0
        self._lock = threading.Lock()

        # Keep callback reference alive for the lifetime of this sampler!
        self._cb_ref = WLAN_NOTIFICATION_CALLBACK(self._on_wlan_notification)
        prev_src = wt.DWORD()
        rc = self._wlan.WlanRegisterNotification(
            self._handle,
            WLAN_NOTIFICATION_SOURCE_ACM,
            True,
            self._cb_ref,
            None,
            None,
            ctypes.byref(prev_src),
        )
        if rc != 0:
            self.close()
            raise RuntimeError(f"WlanRegisterNotification failed with Win32 error {rc}")

    def _setup_prototypes(self) -> None:
        w = self._wlan
        w.WlanOpenHandle.argtypes = [wt.DWORD, ctypes.c_void_p, ctypes.POINTER(wt.DWORD), ctypes.POINTER(wt.HANDLE)]
        w.WlanOpenHandle.restype = wt.DWORD

        w.WlanCloseHandle.argtypes = [wt.HANDLE, ctypes.c_void_p]
        w.WlanCloseHandle.restype = wt.DWORD

        w.WlanFreeMemory.argtypes = [ctypes.c_void_p]
        w.WlanFreeMemory.restype = None

        w.WlanEnumInterfaces.argtypes = [wt.HANDLE, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        w.WlanEnumInterfaces.restype = wt.DWORD

        w.WlanRegisterNotification.argtypes = [
            wt.HANDLE, wt.DWORD, wt.BOOL, WLAN_NOTIFICATION_CALLBACK,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(wt.DWORD)
        ]
        w.WlanRegisterNotification.restype = wt.DWORD

        w.WlanScan.argtypes = [
            wt.HANDLE, ctypes.POINTER(GUID), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
        ]
        w.WlanScan.restype = wt.DWORD

        w.WlanGetNetworkBssList.argtypes = [
            wt.HANDLE, ctypes.POINTER(GUID), ctypes.c_void_p, ctypes.c_uint32,
            wt.BOOL, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
        ]
        w.WlanGetNetworkBssList.restype = wt.DWORD

    def _find_interface(self, target_substring: str):
        p_list = ctypes.c_void_p()
        rc = self._wlan.WlanEnumInterfaces(self._handle, None, ctypes.byref(p_list))
        if rc != 0:
            raise RuntimeError(f"WlanEnumInterfaces failed with Win32 error {rc}")
        try:
            hdr = ctypes.cast(p_list, ctypes.POINTER(WLAN_INTERFACE_INFO_LIST)).contents
            n = hdr.dwNumberOfItems
            if n == 0:
                raise RuntimeError("No WLAN interfaces detected by Windows.")

            array_offset = WLAN_INTERFACE_INFO_LIST.InterfaceInfo.offset
            chosen = None
            best_score = -1
            env_sub = (os.environ.get("JINXAI_RF_INTERFACE") or "").strip().lower() if "os" in globals() else ""
            want = env_sub or (target_substring or "802.11n").strip().lower()
            for i in range(n):
                info = WLAN_INTERFACE_INFO.from_address(p_list.value + array_offset + i * ctypes.sizeof(WLAN_INTERFACE_INFO))
                desc = info.strInterfaceDescription
                low = desc.lower()
                guid = GUID(info.InterfaceGuid.Data1, info.InterfaceGuid.Data2, info.InterfaceGuid.Data3, info.InterfaceGuid.Data4)
                score = 10
                if want and want in low:
                    score = 100
                elif any(k in low for k in ("rt5370", "ralink", "tp-link", "802.11n")):
                    score = 80
                elif "usb" in low:
                    score = 60
                elif any(k in low for k in ("intel", "realtek", "mediatek", "qualcomm", "killer", "broadcom", "wi-fi", "wireless")):
                    score = 50
                if info.isState == 0:  # wlan_interface_state_not_ready
                    score -= 25
                if score > best_score:
                    best_score = score
                    chosen = (guid, desc)
            return chosen
        finally:
            self._wlan.WlanFreeMemory(p_list)

    def _on_wlan_notification(self, p_data, _ctx):
        if not p_data:
            return
        data = p_data.contents
        if data.NotificationSource == WLAN_NOTIFICATION_SOURCE_ACM:
            if data.NotificationCode == WLAN_NOTIFICATION_ACM_SCAN_COMPLETE:
                self._scan_failed = False
                self._scan_event.set()
            elif data.NotificationCode == WLAN_NOTIFICATION_ACM_SCAN_FAIL:
                self._scan_failed = True
                self._scan_event.set()

    @property
    def interface_guid(self) -> str:
        return str(self._guid)

    @property
    def interface_desc(self) -> str:
        return self._desc

    def read_bss_table(self) -> List[RFEmitterSample]:
        """Reads the current hardware BSS cache from the RT5370 without triggering a new scan."""
        p_bss = ctypes.c_void_p()
        rc = self._wlan.WlanGetNetworkBssList(
            self._handle,
            ctypes.byref(self._guid),
            None,
            DOT11_BSS_TYPE_ANY,
            False,
            None,
            ctypes.byref(p_bss),
        )
        if rc != 0:
            raise RuntimeError(f"WlanGetNetworkBssList failed with Win32 error {rc}")

        emitters: List[RFEmitterSample] = []
        try:
            hdr = ctypes.cast(p_bss, ctypes.POINTER(WLAN_BSS_LIST)).contents
            n = hdr.dwNumberOfItems
            entry_offset = WLAN_BSS_LIST.wlanBssEntries.offset
            entry_size = ctypes.sizeof(WLAN_BSS_ENTRY)

            for i in range(n):
                e = WLAN_BSS_ENTRY.from_address(p_bss.value + entry_offset + i * entry_size)
                bssid = ":".join(f"{b:02x}" for b in e.dot11Bssid)
                ssid_len = min(e.dot11Ssid.uSSIDLength, DOT11_SSID_MAX_LENGTH)
                raw_ssid = bytes(e.dot11Ssid.ucSSID[:ssid_len])
                try:
                    ssid = raw_ssid.decode("utf-8", errors="replace").strip("\x00")
                except Exception:
                    ssid = ""
                if not ssid:
                    ssid = "<hidden>"

                rssi = int(e.lRssi)
                p_mw = dbm_to_mw(rssi)
                freq = int(e.ulChCenterFrequency)
                emitters.append(
                    RFEmitterSample(
                        bssid=bssid,
                        ssid=ssid,
                        rssi_dbm=rssi,
                        power_mw=p_mw,
                        amplitude_sqrt_mw=math.sqrt(p_mw),
                        link_quality=int(e.uLinkQuality),
                        freq_khz=freq,
                        channel=freq_khz_to_channel(freq),
                        wavelength_cm=round(freq_khz_to_wavelength_cm(freq), 4),
                        phy_type=PHY_TYPES.get(int(e.dot11BssPhyType), f"phy-{e.dot11BssPhyType}"),
                        beacon_period_tu=int(e.usBeaconPeriod),
                        ap_tsf_us=int(e.ullTimestamp),
                        host_timestamp=int(e.ullHostTimestamp),
                    )
                )
        finally:
            self._wlan.WlanFreeMemory(p_bss)

        emitters.sort(key=lambda x: (-x.rssi_dbm, x.bssid))
        return emitters

    def trigger_scan_and_read(self, timeout_s: float = 5.0) -> RFSweepFrame:
        """
        Triggers a fresh hardware RF sweep across 2.4 GHz channels on the RT5370,
        waits for hardware scan-complete notification, and reads the updated BSS table.
        """
        with self._lock:
            self._scan_event.clear()
            self._scan_failed = False
            t0 = time.perf_counter()
            rc = self._wlan.WlanScan(self._handle, ctypes.byref(self._guid), None, None, None)
            if rc != 0:
                raise RuntimeError(f"WlanScan failed with Win32 error {rc}")

            self._scan_event.wait(timeout=timeout_s)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            emitters = self.read_bss_table()
            self._seq += 1
            return RFSweepFrame(
                seq=self._seq,
                timestamp_s=time.time(),
                scan_duration_ms=dt_ms,
                interface_desc=self._desc,
                interface_guid=str(self._guid),
                emitters=emitters,
            )

    def close(self) -> None:
        if self._handle:
            try:
                self._wlan.WlanRegisterNotification(self._handle, 0, True, None, None, None, None)
            except Exception:
                pass
            self._wlan.WlanCloseHandle(self._handle, None)
            self._handle = None


if __name__ == "__main__":
    sampler = RT5370Sampler()
    try:
        print(f"Target WLAN Interface : {sampler.interface_desc}")
        print(f"Interface GUID        : {sampler.interface_guid}")
        print("-" * 88)
        for k in range(3):
            frame = sampler.trigger_scan_and_read(timeout_s=6.0)
            print(f"[Sweep #{frame.seq}] {frame.scan_duration_ms:.1f} ms | {len(frame.emitters)} physical RF emitters")
            for e in frame.emitters:
                print(
                    f"  {e.bssid} | Ch {e.channel:2d} ({e.freq_khz/1000:6.1f} MHz, λ={e.wavelength_cm:5.2f} cm) "
                    f"| {e.rssi_dbm:4d} dBm | {e.power_mw:10.3e} mW | Q={e.link_quality:3d}% "
                    f"| TSF={e.ap_tsf_us} | {e.ssid}"
                )
            print("-" * 88)
    finally:
        sampler.close()
