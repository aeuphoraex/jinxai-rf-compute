#include "ggml-rf.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#    define WIN32_LEAN_AND_MEAN
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#    include <wlanapi.h>
#endif

namespace {

constexpr float kFloorDbm = -100.0f;

inline int32_t freq_khz_to_channel(uint32_t freq_khz) {
    const uint32_t mhz = freq_khz / 1000u;
    if (mhz == 2484u) {
        return 14;
    }
    if (mhz >= 2412u && mhz <= 2472u) {
        return static_cast<int32_t>((mhz - 2407u) / 5u);
    }
    if (mhz >= 5000u && mhz <= 5900u) {
        return static_cast<int32_t>((mhz - 5000u) / 5u);
    }
    // 6 GHz (Wi-Fi 6E / Wi-Fi 7: 5955..7115 MHz)
    if (mhz >= 5955u && mhz <= 7115u) {
        return static_cast<int32_t>((mhz - 5950u) / 5u);
    }
    return 0;
}

inline int freq_channel_to_band3(uint32_t freq_khz, int32_t channel) {
    const uint32_t mhz = freq_khz / 1000u;
    if (mhz >= 5925u) {
        // 6 GHz Wi-Fi 6E/7 tri-band split
        return (mhz < 6325u) ? 0 : (mhz < 6725u ? 1 : 2);
    }
    if (mhz >= 4900u) {
        // 5 GHz UNII-1/2A vs UNII-2C vs UNII-3
        return (mhz < 5350u) ? 0 : (mhz < 5725u ? 1 : 2);
    }
    // 2.4 GHz (RT5370 default): Ch 1-4 / Ch 5-8 / Ch 9-14
    return (channel <= 4) ? 0 : (channel <= 8 ? 1 : 2);
}

inline float freq_khz_to_wavelength_cm(uint32_t freq_khz) {
    if (freq_khz == 0u) {
        return 0.0f;
    }
    constexpr double kSpeedOfLight = 299792458.0;
    return static_cast<float>((kSpeedOfLight / (static_cast<double>(freq_khz) * 1000.0)) * 100.0);
}

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Self-contained symmetric Jacobi eigenvalue solver for small N x N Gram matrices (N <= 32).
// Returns sorted descending non-negative eigenvalues.
static std::vector<double> jacobi_symmetric_eigenvalues(std::vector<double> A, int n) {
    std::vector<double> evals(n, 0.0);
    if (n <= 0) {
        return evals;
    }
    if (n == 1) {
        evals[0] = std::max(0.0, A[0]);
        return evals;
    }

    constexpr int kMaxSweeps = 48;
    for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
        double max_off = 0.0;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const double apq = A[p * n + q];
                const double abs_apq = std::abs(apq);
                if (abs_apq > max_off) {
                    max_off = abs_apq;
                }
                if (abs_apq < 1e-12) {
                    continue;
                }
                const double app = A[p * n + p];
                const double aqq = A[q * n + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t   = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;

                A[p * n + p] = app - t * apq;
                A[q * n + q] = aqq + t * apq;
                A[p * n + q] = 0.0;
                A[q * n + p] = 0.0;

                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) {
                        continue;
                    }
                    const double arp = A[r * n + p];
                    const double arq = A[r * n + q];
                    const double nrp = c * arp - s * arq;
                    const double nrq = s * arp + c * arq;
                    A[r * n + p] = nrp;
                    A[p * n + r] = nrp;
                    A[r * n + q] = nrq;
                    A[q * n + r] = nrq;
                }
            }
        }
        if (max_off < 1e-10) {
            break;
        }
    }

    for (int i = 0; i < n; ++i) {
        evals[i] = std::max(0.0, A[i * n + i]);
    }
    std::sort(evals.begin(), evals.end(), std::greater<double>());
    return evals;
}

class RT5370HardwareEngine {
public:
    RT5370HardwareEngine() {
        std::memset(&published_, 0, sizeof(published_));
        coupling_cfg_.residual_alpha          = 0.0f;
        coupling_cfg_.log_gain_beta           = 0.0f;
        coupling_cfg_.enable_mul_mat_coupling = true;
        coupling_cfg_.dual_rail_signed_split  = true;

        const uint64_t seed = static_cast<uint64_t>(
            std::chrono::high_resolution_clock::now().time_since_epoch().count());
        entropy_state_.store(splitmix64(seed ^ 0x524635333730ULL), std::memory_order_relaxed);
    }

    ~RT5370HardwareEngine() {
        stop();
    }

    bool start(const char * target_substring) {
        std::lock_guard<std::mutex> lk(ctrl_mtx_);
        if (running_.load(std::memory_order_acquire)) {
            return hw_ready_.load(std::memory_order_acquire);
        }
        const char * env_iface = std::getenv("JINXAI_RF_INTERFACE");
        if (target_substring && target_substring[0] != '\0') {
            target_substr_ = target_substring;
        } else if (env_iface && env_iface[0] != '\0') {
            target_substr_ = env_iface;
        } else {
            // Default preferred adapter on this PC (TP-Link / Ralink RT5370 802.11n USB),
            // with automatic universal fallback to any common PC Wi-Fi (Intel/Realtek/MediaTek/Qualcomm/Broadcom).
            target_substr_ = "802.11n";
        }

#ifdef _WIN32
        if (!open_wlan_locked()) {
            return false;
        }
#else
        return false;
#endif
        stop_flag_.store(false, std::memory_order_release);
        running_.store(true, std::memory_order_release);
        worker_ = std::thread(&RT5370HardwareEngine::worker_loop, this);
        return true;
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(ctrl_mtx_);
            if (!running_.load(std::memory_order_acquire)) {
#ifdef _WIN32
                close_wlan_locked();
#endif
                return;
            }
            stop_flag_.store(true, std::memory_order_release);
#ifdef _WIN32
            if (scan_event_) {
                SetEvent(scan_event_);
            }
#endif
        }
        if (worker_.joinable()) {
            worker_.join();
        }
        std::lock_guard<std::mutex> lk(ctrl_mtx_);
        running_.store(false, std::memory_order_release);
#ifdef _WIN32
        close_wlan_locked();
#endif
    }

    bool trigger_sync_sweep(uint32_t timeout_ms) {
#ifdef _WIN32
        std::lock_guard<std::mutex> lk(ctrl_mtx_);
        if (!wlan_handle_) {
            if (!open_wlan_locked()) {
                return false;
            }
        }
        return run_single_sweep_locked(timeout_ms);
#else
        GGML_UNUSED(timeout_ms);
        return false;
#endif
    }

    void calibrate_baseline() {
        std::lock_guard<std::mutex> lk(history_mtx_);
        if (history_vecs_.empty()) {
            return;
        }
        const size_t n_avg = std::min<size_t>(3, history_vecs_.size());
        baseline_dbm_.clear();
        for (const auto & bssid : emitter_order_) {
            double sum = 0.0;
            int cnt = 0;
            for (size_t i = history_vecs_.size() - n_avg; i < history_vecs_.size(); ++i) {
                auto it = history_vecs_[i].find(bssid);
                if (it != history_vecs_[i].end()) {
                    sum += it->second;
                    ++cnt;
                }
            }
            if (cnt > 0) {
                baseline_dbm_[bssid] = static_cast<float>(sum / cnt);
            }
        }
    }

    // Lock-free seqlock snapshot read (~40 ns)
    bool read_snapshot(ggml_rf_snapshot * out) const {
        if (!out) {
            return false;
        }
        for (int attempt = 0; attempt < 16; ++attempt) {
            const uint64_t s1 = seq_lock_.load(std::memory_order_acquire);
            if (s1 & 1ULL) {
                continue;
            }
            std::memcpy(out, &published_, sizeof(ggml_rf_snapshot));
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t s2 = seq_lock_.load(std::memory_order_acquire);
            if (s1 == s2) {
                return out->hardware_ready;
            }
        }
        std::memcpy(out, &published_, sizeof(ggml_rf_snapshot));
        return out->hardware_ready;
    }

    uint64_t draw_entropy_u64() {
        uint64_t prev = entropy_state_.load(std::memory_order_relaxed);
        uint64_t next = 0;
        do {
            next = splitmix64(prev ^ 0xA0761D6478BD642FULL);
        } while (!entropy_state_.compare_exchange_weak(
                     prev, next, std::memory_order_acq_rel, std::memory_order_relaxed));
        return next;
    }

    void set_coupling_config(const ggml_rf_coupling_config & cfg) {
        std::lock_guard<std::mutex> lk(cfg_mtx_);
        coupling_cfg_ = cfg;
    }

    ggml_rf_coupling_config get_coupling_config() const {
        std::lock_guard<std::mutex> lk(cfg_mtx_);
        return coupling_cfg_;
    }

    std::string device_description() const {
        ggml_rf_snapshot snap{};
        if (read_snapshot(&snap) && snap.interface_desc[0] != '\0') {
            char buf[256];
            std::snprintf(
                buf, sizeof(buf),
                "RF0 Physics Engine (%s, %d live emitters, %.1f dBm peak)",
                snap.interface_desc, snap.num_emitters, snap.primary_rssi_dbm);
            return std::string(buf);
        }
        return "RF0 Universal PC Wi-Fi Physics Engine (RT5370 default, read-only wlanapi.dll)";
    }

private:
#ifdef _WIN32
    static void WINAPI wlan_notification_cb(PWLAN_NOTIFICATION_DATA pData, PVOID pContext) {
        auto * self = static_cast<RT5370HardwareEngine *>(pContext);
        if (!self || !pData) {
            return;
        }
        if (pData->NotificationSource == WLAN_NOTIFICATION_SOURCE_ACM) {
            if (pData->NotificationCode == wlan_notification_acm_scan_complete ||
                pData->NotificationCode == wlan_notification_acm_scan_fail) {
                if (self->scan_event_) {
                    SetEvent(self->scan_event_);
                }
            }
        }
    }

    bool open_wlan_locked() {
        if (wlan_handle_) {
            return true;
        }
        DWORD neg_ver = 0;
        if (WlanOpenHandle(2, nullptr, &neg_ver, &wlan_handle_) != ERROR_SUCCESS) {
            wlan_handle_ = nullptr;
            return false;
        }

        PWLAN_INTERFACE_INFO_LIST pList = nullptr;
        if (WlanEnumInterfaces(wlan_handle_, nullptr, &pList) != ERROR_SUCCESS || !pList || pList->dwNumberOfItems == 0) {
            if (pList) {
                WlanFreeMemory(pList);
            }
            WlanCloseHandle(wlan_handle_, nullptr);
            wlan_handle_ = nullptr;
            return false;
        }

        // Ranked universal Windows Wi-Fi selection (strictly read-only wlanapi.dll, never touches Ethernet):
        //   Tier 4: Explicit target_substr_ / JINXAI_RF_INTERFACE match (default: current RT5370 "802.11n")
        //   Tier 3: TP-Link / Ralink / RT5370 USB adapter (keeps current Wi-Fi as default on this system)
        //   Tier 2: Any secondary / USB / common PC Wi-Fi (Intel, Realtek, MediaTek, Qualcomm, Killer, Broadcom, Wi-Fi 6/6E/7)
        //   Tier 1: First available WLAN interface reported by Windows
        DWORD chosen = 0;
        int best_score = -1;
        std::string lower_sub(target_substr_);
        std::transform(lower_sub.begin(), lower_sub.end(), lower_sub.begin(), ::tolower);

        for (DWORD i = 0; i < pList->dwNumberOfItems; ++i) {
            char desc_utf8[256] = {};
            WideCharToMultiByte(
                CP_UTF8, 0,
                pList->InterfaceInfo[i].strInterfaceDescription, -1,
                desc_utf8, sizeof(desc_utf8), nullptr, nullptr);
            std::string lower_desc(desc_utf8);
            std::transform(lower_desc.begin(), lower_desc.end(), lower_desc.begin(), ::tolower);

            int score = 10;
            if (!lower_sub.empty() && lower_desc.find(lower_sub) != std::string::npos) {
                score = 100;
            } else if (lower_desc.find("rt5370") != std::string::npos ||
                       lower_desc.find("ralink") != std::string::npos ||
                       lower_desc.find("tp-link") != std::string::npos ||
                       lower_desc.find("802.11n") != std::string::npos) {
                score = 80;
            } else if (lower_desc.find("usb") != std::string::npos) {
                score = 60;
            } else if (lower_desc.find("intel") != std::string::npos ||
                       lower_desc.find("realtek") != std::string::npos ||
                       lower_desc.find("mediatek") != std::string::npos ||
                       lower_desc.find("qualcomm") != std::string::npos ||
                       lower_desc.find("killer") != std::string::npos ||
                       lower_desc.find("broadcom") != std::string::npos ||
                       lower_desc.find("wi-fi") != std::string::npos ||
                       lower_desc.find("wireless") != std::string::npos) {
                score = 50;
            }
            // Prefer ready/connected or disconnected adapters over not_ready interfaces
            if (pList->InterfaceInfo[i].isState == wlan_interface_state_not_ready) {
                score -= 25;
            }
            if (score > best_score) {
                best_score = score;
                chosen = i;
            }
        }

        iface_guid_ = pList->InterfaceInfo[chosen].InterfaceGuid;
        WideCharToMultiByte(
            CP_UTF8, 0,
            pList->InterfaceInfo[chosen].strInterfaceDescription, -1,
            iface_desc_, sizeof(iface_desc_), nullptr, nullptr);
        std::snprintf(
            iface_guid_str_, sizeof(iface_guid_str_),
            "%08lx-%04x-%04x-%02x%02x-%02x%02x%02x%02x%02x%02x",
            iface_guid_.Data1, iface_guid_.Data2, iface_guid_.Data3,
            iface_guid_.Data4[0], iface_guid_.Data4[1],
            iface_guid_.Data4[2], iface_guid_.Data4[3],
            iface_guid_.Data4[4], iface_guid_.Data4[5],
            iface_guid_.Data4[6], iface_guid_.Data4[7]);

        WlanFreeMemory(pList);

        scan_event_ = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        DWORD prev_src = 0;
        if (WlanRegisterNotification(
                wlan_handle_, WLAN_NOTIFICATION_SOURCE_ACM, TRUE,
                &RT5370HardwareEngine::wlan_notification_cb, this, nullptr, &prev_src) != ERROR_SUCCESS) {
            close_wlan_locked();
            return false;
        }
        hw_ready_.store(true, std::memory_order_release);
        return true;
    }

    void close_wlan_locked() {
        hw_ready_.store(false, std::memory_order_release);
        if (wlan_handle_) {
            WlanRegisterNotification(wlan_handle_, WLAN_NOTIFICATION_SOURCE_NONE, TRUE, nullptr, nullptr, nullptr, nullptr);
            WlanCloseHandle(wlan_handle_, nullptr);
            wlan_handle_ = nullptr;
        }
        if (scan_event_) {
            CloseHandle(scan_event_);
            scan_event_ = nullptr;
        }
    }

    bool run_single_sweep_locked(uint32_t timeout_ms) {
        if (!wlan_handle_ || !scan_event_) {
            return false;
        }
        ResetEvent(scan_event_);
        const auto t0 = std::chrono::steady_clock::now();
        const DWORD rc = WlanScan(wlan_handle_, &iface_guid_, nullptr, nullptr, nullptr);
        if (rc != ERROR_SUCCESS) {
            return false;
        }
        WaitForSingleObject(scan_event_, timeout_ms);
        const auto t1 = std::chrono::steady_clock::now();
        const double scan_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        PWLAN_BSS_LIST pBss = nullptr;
        if (WlanGetNetworkBssList(
                wlan_handle_, &iface_guid_, nullptr, dot11_BSS_type_any, FALSE, nullptr, &pBss) != ERROR_SUCCESS || !pBss) {
            return false;
        }

        std::vector<ggml_rf_emitter> emitters;
        emitters.reserve(std::min<DWORD>(pBss->dwNumberOfItems, GGML_RF_MAX_EMITTERS));

        uint64_t entropy_mix = static_cast<uint64_t>(
            std::chrono::high_resolution_clock::now().time_since_epoch().count());

        for (DWORD i = 0; i < pBss->dwNumberOfItems; ++i) {
            const WLAN_BSS_ENTRY & e = pBss->wlanBssEntries[i];
            ggml_rf_emitter item{};
            std::snprintf(
                item.bssid, sizeof(item.bssid),
                "%02x:%02x:%02x:%02x:%02x:%02x",
                e.dot11Bssid[0], e.dot11Bssid[1], e.dot11Bssid[2],
                e.dot11Bssid[3], e.dot11Bssid[4], e.dot11Bssid[5]);

            const ULONG slen = std::min<ULONG>(e.dot11Ssid.uSSIDLength, 32u);
            if (slen > 0) {
                std::memcpy(item.ssid, e.dot11Ssid.ucSSID, slen);
                item.ssid[slen] = '\0';
            } else {
                std::snprintf(item.ssid, sizeof(item.ssid), "<hidden>");
            }

            item.rssi_dbm      = static_cast<int32_t>(e.lRssi);
            item.power_mw      = std::pow(10.0f, static_cast<float>(item.rssi_dbm) / 10.0f);
            item.amplitude     = std::sqrt(item.power_mw);
            item.freq_khz      = static_cast<uint32_t>(e.ulChCenterFrequency);
            item.channel       = freq_khz_to_channel(item.freq_khz);
            item.wavelength_cm = freq_khz_to_wavelength_cm(item.freq_khz);
            item.link_quality  = static_cast<uint32_t>(e.uLinkQuality);
            item.ap_tsf_us     = static_cast<uint64_t>(e.ullTimestamp);

            // Harvest real physical RF thermal/multipath LSB + AP TSF jitter
            entropy_mix = splitmix64(
                entropy_mix ^
                (static_cast<uint64_t>(static_cast<uint32_t>(item.rssi_dbm)) << 40) ^
                item.ap_tsf_us ^
                static_cast<uint64_t>(e.ullHostTimestamp));

            emitters.push_back(item);
        }

        WlanFreeMemory(pBss);

        // Guard against transient empty BSS flush frames when another WLAN client scans concurrently
        if (emitters.empty() && sweep_counter_ > 0) {
            return true;
        }

        std::sort(emitters.begin(), emitters.end(), [](const ggml_rf_emitter & a, const ggml_rf_emitter & b) {
            if (a.rssi_dbm != b.rssi_dbm) {
                return a.rssi_dbm > b.rssi_dbm;
            }
            return std::strcmp(a.bssid, b.bssid) < 0;
        });
        if (emitters.size() > GGML_RF_MAX_EMITTERS) {
            emitters.resize(GGML_RF_MAX_EMITTERS);
        }

        // Fold fresh hardware entropy into atomic pool
        uint64_t prev_e = entropy_state_.load(std::memory_order_relaxed);
        while (!entropy_state_.compare_exchange_weak(
                   prev_e, splitmix64(prev_e ^ entropy_mix),
                   std::memory_order_acq_rel, std::memory_order_relaxed)) {
        }

        ingest_and_publish(emitters, scan_ms, entropy_mix);
        return true;
    }
#endif

    void worker_loop() {
        while (!stop_flag_.load(std::memory_order_acquire)) {
#ifdef _WIN32
            {
                std::lock_guard<std::mutex> lk(ctrl_mtx_);
                if (!stop_flag_.load(std::memory_order_acquire) && wlan_handle_) {
                    run_single_sweep_locked(5000);
                }
            }
#endif
            // Small breather so we don't starve other WLAN callers while keeping sweeps live
            for (int k = 0; k < 4 && !stop_flag_.load(std::memory_order_acquire); ++k) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        }
    }

    void ingest_and_publish(
            const std::vector<ggml_rf_emitter> & emitters,
            double scan_ms,
            uint64_t entropy_word) {
        ggml_rf_snapshot next{};
        next.sweep_seq        = ++sweep_counter_;
        next.scan_duration_ms = scan_ms;
        next.timestamp_s      = std::chrono::duration<double>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        next.hardware_ready   = true;
        std::snprintf(next.interface_desc, sizeof(next.interface_desc), "%s", iface_desc_);
        std::snprintf(next.interface_guid, sizeof(next.interface_guid), "%s", iface_guid_str_);
        next.num_emitters     = static_cast<int32_t>(emitters.size());
        next.entropy_word     = entropy_word;

        for (size_t i = 0; i < emitters.size(); ++i) {
            next.emitters[i] = emitters[i];
        }

        std::lock_guard<std::mutex> lk(history_mtx_);

        std::unordered_map<std::string, float> cur_vec;
        std::unordered_map<std::string, int32_t> cur_ch;
        for (const auto & e : emitters) {
            const std::string key(e.bssid);
            cur_vec[key] = static_cast<float>(e.rssi_dbm);
            cur_ch[key]  = e.channel;
            if (std::find(emitter_order_.begin(), emitter_order_.end(), key) == emitter_order_.end()) {
                if (emitter_order_.size() < GGML_RF_MAX_EMITTERS) {
                    emitter_order_.push_back(key);
                }
            }
        }

        if (baseline_dbm_.empty() && !cur_vec.empty()) {
            baseline_dbm_ = cur_vec;
        }

        history_vecs_.push_back(cur_vec);
        if (history_vecs_.size() > GGML_RF_HISTORY_LEN) {
            history_vecs_.erase(history_vecs_.begin());
        }
        next.history_count = static_cast<int32_t>(history_vecs_.size());

        // 1. Primary emitter analog log-RSSI gain
        if (!emitters.empty()) {
            next.primary_rssi_dbm = static_cast<float>(emitters[0].rssi_dbm);
            auto bit = baseline_dbm_.find(emitters[0].bssid);
            next.primary_baseline_dbm = (bit != baseline_dbm_.end()) ? bit->second : next.primary_rssi_dbm;
            const float delta_db = next.primary_rssi_dbm - next.primary_baseline_dbm;
            next.analog_log_gain = std::pow(10.0f, delta_db / 10.0f);
        } else {
            next.analog_log_gain = 1.0f;
        }

        // 2. Room perturbation norm ||Delta_h||_2
        double sq_sum = 0.0;
        double max_abs = 0.0;
        for (const auto & kv : cur_vec) {
            auto bit = baseline_dbm_.find(kv.first);
            const double bval = (bit != baseline_dbm_.end()) ? bit->second : kv.second;
            const double d = static_cast<double>(kv.second) - bval;
            sq_sum += d * d;
            max_abs = std::max(max_abs, std::abs(d));
        }
        next.perturbation_l2_db  = static_cast<float>(std::sqrt(sq_sum));
        next.perturbation_max_db = static_cast<float>(max_abs);

        // 3. Build 3x3 orthogonal tri-band matrix H_band(t) (2.4 GHz Ch1/6/11 + 5 GHz + 6 GHz auto-folding)
        std::array<std::vector<float>, 3> band_amps;
        std::array<std::vector<float>, 3> band_deltas;
        for (const auto & e : emitters) {
            const int band_idx = freq_channel_to_band3(e.freq_khz, e.channel);
            const float amp_norm = std::pow(10.0f, (static_cast<float>(e.rssi_dbm) + 75.0f) / 20.0f) / 100.0f;
            auto bit = baseline_dbm_.find(e.bssid);
            const float bval = (bit != baseline_dbm_.end()) ? bit->second : static_cast<float>(e.rssi_dbm);
            const float delta_lin = std::pow(10.0f, (static_cast<float>(e.rssi_dbm) - bval) / 10.0f) - 1.0f;
            band_amps[band_idx].push_back(amp_norm);
            band_deltas[band_idx].push_back(delta_lin);
        }
        double frob_sq = 0.0;
        for (int j = 0; j < 3; ++j) {
            if (!band_amps[j].empty()) {
                float mx = band_amps[j][0];
                float sm = 0.0f;
                for (float v : band_amps[j]) {
                    mx = std::max(mx, v);
                    sm += v;
                }
                float ds = 0.0f;
                for (float d : band_deltas[j]) {
                    ds += d;
                }
                next.H_band[0][j] = mx;
                next.H_band[1][j] = sm / static_cast<float>(band_amps[j].size());
                next.H_band[2][j] = ds / static_cast<float>(band_deltas[j].size());
            }
            for (int i = 0; i < 3; ++i) {
                frob_sq += static_cast<double>(next.H_band[i][j]) * next.H_band[i][j];
            }
        }
        next.H_band_frobenius = static_cast<float>(std::sqrt(frob_sq));

        // 4. Native C++ Jacobi SVD of zero-mean room scattering matrix Delta_H (M x T)
        const int M = static_cast<int>(emitter_order_.size());
        const int T = static_cast<int>(history_vecs_.size());
        if (M >= 1 && T >= 2) {
            std::vector<double> dH(M * T, 0.0);
            for (int m = 0; m < M; ++m) {
                const std::string & b = emitter_order_[m];
                double mean = 0.0;
                for (int t = 0; t < T; ++t) {
                    auto it = history_vecs_[t].find(b);
                    const double v = (it != history_vecs_[t].end()) ? it->second : kFloorDbm;
                    dH[m * T + t] = v;
                    mean += v;
                }
                mean /= static_cast<double>(T);
                for (int t = 0; t < T; ++t) {
                    dH[m * T + t] -= mean;
                }
            }

            // Compute symmetric Gram matrix G = dH^T * dH (T x T)
            std::vector<double> G(T * T, 0.0);
            for (int i = 0; i < T; ++i) {
                for (int j = i; j < T; ++j) {
                    double acc = 0.0;
                    for (int m = 0; m < M; ++m) {
                        acc += dH[m * T + i] * dH[m * T + j];
                    }
                    G[i * T + j] = acc;
                    G[j * T + i] = acc;
                }
            }

            const std::vector<double> evals = jacobi_symmetric_eigenvalues(G, T);
            double total_var = 0.0;
            for (double ev : evals) {
                total_var += ev;
            }
            double entropy = 0.0;
            for (int k = 0; k < T; ++k) {
                if (total_var > 1e-12 && evals[k] > 1e-12) {
                    const double p = evals[k] / total_var;
                    entropy -= p * std::log2(p);
                }
                if (k < 6) {
                    next.singular_values[k] = static_cast<float>(std::sqrt(evals[k]));
                    next.mode_energy_pct[k] = (total_var > 1e-12)
                        ? static_cast<float>((evals[k] / total_var) * 100.0)
                        : 0.0f;
                }
            }
            next.spectral_entropy_bits = static_cast<float>(entropy);
        }

        // Publish lock-free via seqlock
        const uint64_t s = seq_lock_.load(std::memory_order_relaxed);
        seq_lock_.store(s + 1ULL, std::memory_order_release);
        std::memcpy(&published_, &next, sizeof(ggml_rf_snapshot));
        seq_lock_.store(s + 2ULL, std::memory_order_release);
    }

    mutable std::mutex ctrl_mtx_;
    mutable std::mutex history_mtx_;
    mutable std::mutex cfg_mtx_;

    std::atomic<bool>     running_{false};
    std::atomic<bool>     stop_flag_{false};
    std::atomic<bool>     hw_ready_{false};
    std::atomic<uint64_t> seq_lock_{0};
    std::atomic<uint64_t> entropy_state_{0};

    std::thread worker_;
    std::string target_substr_ = "802.11n";
    uint64_t    sweep_counter_ = 0;

    char iface_desc_[128]     = {};
    char iface_guid_str_[64]  = {};

#ifdef _WIN32
    HANDLE wlan_handle_ = nullptr;
    HANDLE scan_event_  = nullptr;
    GUID   iface_guid_  = {};
#endif

    std::vector<std::string>                         emitter_order_;
    std::vector<std::unordered_map<std::string, float>> history_vecs_;
    std::unordered_map<std::string, float>           baseline_dbm_;

    ggml_rf_snapshot        published_{};
    ggml_rf_coupling_config coupling_cfg_{};
};

static RT5370HardwareEngine & get_rf_engine() {
    static RT5370HardwareEngine instance;
    return instance;
}

// ---------------------------------------------------------------------------
// Norm-bounded 3-band orthogonal RF residual projection operator
// ---------------------------------------------------------------------------

static void apply_rf_projection_impl(
        float * data,
        int64_t n_elements,
        float   alpha,
        float   log_gain_beta,
        const ggml_rf_snapshot & snap) {
    if (!data || n_elements <= 0) {
        return;
    }
    if (alpha == 0.0f && log_gain_beta == 0.0f) {
        return; // Bit-exact reference pass-through
    }

    // Smooth bounded analog log-RSSI gain factor around 1.0
    float g_log = 1.0f;
    if (log_gain_beta != 0.0f && snap.hardware_ready) {
        const float delta_db = snap.primary_rssi_dbm - snap.primary_baseline_dbm;
        const float raw_gain = std::pow(10.0f, (delta_db * log_gain_beta) / 10.0f);
        g_log = std::clamp(raw_gain, 0.85f, 1.15f);
    }

    if (alpha == 0.0f || !snap.hardware_ready || snap.H_band_frobenius < 1e-8f) {
        if (g_log != 1.0f) {
            for (int64_t i = 0; i < n_elements; ++i) {
                data[i] *= g_log;
            }
        }
        return;
    }

    // Orthonormal 3-channel folded basis P (columns p_0, p_1, p_2 with stride 3)
    const double n0 = static_cast<double>((n_elements + 2) / 3);
    const double n1 = static_cast<double>((n_elements + 1) / 3);
    const double n2 = static_cast<double>(n_elements / 3);
    const double inv_sqrt[3] = {
        n0 > 0.0 ? 1.0 / std::sqrt(n0) : 0.0,
        n1 > 0.0 ? 1.0 / std::sqrt(n1) : 0.0,
        n2 > 0.0 ? 1.0 / std::sqrt(n2) : 0.0,
    };

    // z = P^T * h
    double z[3] = { 0.0, 0.0, 0.0 };
    for (int64_t i = 0; i < n_elements; ++i) {
        z[i % 3] += static_cast<double>(data[i]);
    }
    for (int c = 0; c < 3; ++c) {
        z[c] *= inv_sqrt[c];
    }

    // u = H_band_norm * z (unit-Frobenius normalized live physical room matrix)
    const double inv_frob = 1.0 / (static_cast<double>(snap.H_band_frobenius) + 1e-8);
    double u[3] = { 0.0, 0.0, 0.0 };
    for (int r = 0; r < 3; ++r) {
        double acc = 0.0;
        for (int c = 0; c < 3; ++c) {
            acc += (static_cast<double>(snap.H_band[r][c]) * inv_frob) * z[c];
        }
        u[r] = acc;
    }

    // h' = g_log * h + alpha * P * u
    const float delta_ch[3] = {
        static_cast<float>(static_cast<double>(alpha) * u[0] * inv_sqrt[0]),
        static_cast<float>(static_cast<double>(alpha) * u[1] * inv_sqrt[1]),
        static_cast<float>(static_cast<double>(alpha) * u[2] * inv_sqrt[2]),
    };

    for (int64_t i = 0; i < n_elements; ++i) {
        data[i] = g_log * data[i] + delta_ch[i % 3];
    }
}

// ---------------------------------------------------------------------------
// ggml Backend Implementation (GGML_OP_MUL_MAT, SCALE, ADD with live RF physics)
// ---------------------------------------------------------------------------

struct ggml_backend_rf_context {
    int n_threads = 4;
};

static void ggml_backend_rf_mul_mat_f32(const struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    const int64_t ne00 = src0->ne[0]; // K
    const int64_t ne01 = src0->ne[1]; // M
    const int64_t ne02 = src0->ne[2];
    const int64_t ne03 = src0->ne[3];

    const int64_t ne11 = src1->ne[1]; // N
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];

    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    const auto cfg = get_rf_engine().get_coupling_config();
    ggml_rf_snapshot snap{};
    get_rf_engine().read_snapshot(&snap);

    for (int64_t i3 = 0; i3 < ne13; ++i3) {
        for (int64_t i2 = 0; i2 < ne12; ++i2) {
            const float * A = reinterpret_cast<const float *>(
                static_cast<const char *>(src0->data) + (i2 / r2) * src0->nb[2] + (i3 / r3) * src0->nb[3]);
            const float * B = reinterpret_cast<const float *>(
                static_cast<const char *>(src1->data) + i2 * src1->nb[2] + i3 * src1->nb[3]);
            float * C = reinterpret_cast<float *>(
                static_cast<char *>(dst->data) + i2 * dst->nb[2] + i3 * dst->nb[3]);

            const int64_t lda = src0->nb[1] / sizeof(float);
            const int64_t ldb = src1->nb[1] / sizeof(float);
            const int64_t ldc = dst->nb[1]  / sizeof(float);

            for (int64_t n = 0; n < ne11; ++n) {
                const float * b_col = B + n * ldb;
                float * c_col       = C + n * ldc;

                for (int64_t m = 0; m < ne01; ++m) {
                    const float * a_row = A + m * lda;
                    if (cfg.dual_rail_signed_split) {
                        // Dual-rail decomposition (x = x+ - x-), matching non-negative physical channels
                        double acc_pos = 0.0;
                        double acc_neg = 0.0;
                        for (int64_t k = 0; k < ne00; ++k) {
                            const double bk = b_col[k];
                            if (bk >= 0.0) {
                                acc_pos += static_cast<double>(a_row[k]) * bk;
                            } else {
                                acc_neg += static_cast<double>(a_row[k]) * (-bk);
                            }
                        }
                        c_col[m] = static_cast<float>(acc_pos - acc_neg);
                    } else {
                        double acc = 0.0;
                        for (int64_t k = 0; k < ne00; ++k) {
                            acc += static_cast<double>(a_row[k]) * static_cast<double>(b_col[k]);
                        }
                        c_col[m] = static_cast<float>(acc);
                    }
                }

                if (cfg.enable_mul_mat_coupling && (cfg.residual_alpha != 0.0f || cfg.log_gain_beta != 0.0f)) {
                    apply_rf_projection_impl(c_col, ne01, cfg.residual_alpha, cfg.log_gain_beta, snap);
                }
            }
        }
    }
}

static void ggml_backend_rf_scale_f32(const struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    float s = 1.0f;
    std::memcpy(&s, dst->op_params, sizeof(float));
    const int64_t n = ggml_nelements(dst);
    const float * src = static_cast<const float *>(src0->data);
    float * out       = static_cast<float *>(dst->data);
    for (int64_t i = 0; i < n; ++i) {
        out[i] = src[i] * s;
    }
}

static void ggml_backend_rf_add_f32(const struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const int64_t n0 = ggml_nelements(dst);
    const int64_t n1 = ggml_nelements(src1);
    const float * a  = static_cast<const float *>(src0->data);
    const float * b  = static_cast<const float *>(src1->data);
    float * out      = static_cast<float *>(dst->data);
    for (int64_t i = 0; i < n0; ++i) {
        out[i] = a[i] + b[i % n1];
    }
}

static const char * ggml_backend_rf_get_name(ggml_backend_t backend) {
    GGML_UNUSED(backend);
    return "RF-RT5370";
}

static void ggml_backend_rf_free(ggml_backend_t backend) {
    auto * ctx = static_cast<ggml_backend_rf_context *>(backend->context);
    delete ctx;
    delete backend;
}

static enum ggml_status ggml_backend_rf_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_UNUSED(backend);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        struct ggml_tensor * node = cgraph->nodes[i];
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        switch (node->op) {
            case GGML_OP_MUL_MAT:
                ggml_backend_rf_mul_mat_f32(node);
                break;
            case GGML_OP_SCALE:
                ggml_backend_rf_scale_f32(node);
                break;
            case GGML_OP_ADD:
                ggml_backend_rf_add_f32(node);
                break;
            case GGML_OP_NONE:
            case GGML_OP_RESHAPE:
            case GGML_OP_VIEW:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
                break;
            default:
                GGML_ABORT("%s: unsupported op %s\n", __func__, ggml_op_desc(node));
        }
    }
    return GGML_STATUS_SUCCESS;
}

static struct ggml_backend_i rf_backend_i = {
    /* .get_name                = */ ggml_backend_rf_get_name,
    /* .free                    = */ ggml_backend_rf_free,
    /* .set_tensor_async        = */ nullptr,
    /* .get_tensor_async        = */ nullptr,
    /* .set_tensor_2d_async     = */ nullptr,
    /* .get_tensor_2d_async     = */ nullptr,
    /* .cpy_tensor_async        = */ nullptr,
    /* .synchronize             = */ nullptr,
    /* .graph_plan_create       = */ nullptr,
    /* .graph_plan_free         = */ nullptr,
    /* .graph_plan_update       = */ nullptr,
    /* .graph_plan_compute      = */ nullptr,
    /* .graph_compute           = */ ggml_backend_rf_graph_compute,
    /* .event_record            = */ nullptr,
    /* .event_wait              = */ nullptr,
    /* .graph_optimize          = */ nullptr,
};

static ggml_guid_t ggml_backend_rf_guid(void) {
    static ggml_guid guid = {
        0x52, 0x46, 0x53, 0x70, 0x24, 0x12, 0x24, 0x62,
        0x91, 0x7e, 0x4b, 0x11, 0x14, 0x8f, 0x53, 0x70
    };
    return &guid;
}

// Device interface
static const char * ggml_backend_rf_device_get_name(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return "RF0";
}

static const char * ggml_backend_rf_device_get_description(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    static std::string desc;
    desc = get_rf_engine().device_description();
    return desc.c_str();
}

static void ggml_backend_rf_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    GGML_UNUSED(dev);
    *free  = 0;
    *total = 0;
}

static enum ggml_backend_dev_type ggml_backend_rf_device_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

static void ggml_backend_rf_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_rf_device_get_name(dev);
    props->description = ggml_backend_rf_device_get_description(dev);
    props->type        = ggml_backend_rf_device_get_type(dev);
    ggml_backend_rf_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ true,
        /* .events                = */ false,
        /* .mmap_support          = */ true,
    };
}

static ggml_backend_t ggml_backend_rf_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(dev);
    GGML_UNUSED(params);
    return ggml_backend_rf_init();
}

static ggml_backend_buffer_type_t ggml_backend_rf_device_get_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cpu_buffer_type();
}

static ggml_backend_buffer_t ggml_backend_rf_device_buffer_from_host_ptr(
        ggml_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    GGML_UNUSED(dev);
    GGML_UNUSED(max_tensor_size);
    return ggml_backend_cpu_buffer_from_ptr(ptr, size);
}

static bool ggml_backend_rf_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    GGML_UNUSED(dev);
    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;

        case GGML_OP_MUL_MAT: {
            // Only claim explicit F32 contiguous matmuls when tagged for RF ("rf_*") or when
            // running directly on ggml_backend_rf_init() (never steals quantized LLM weights from AVX2/GPU)
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];
            const bool is_rf_tagged = (op->name[0] == 'r' && op->name[1] == 'f' && op->name[2] == '_');
            return is_rf_tagged &&
                   src0 && src1 &&
                   src0->type == GGML_TYPE_F32 &&
                   src1->type == GGML_TYPE_F32 &&
                   op->type   == GGML_TYPE_F32 &&
                   ggml_is_contiguous(src0) &&
                   ggml_is_contiguous(src1);
        }

        case GGML_OP_SCALE:
        case GGML_OP_ADD: {
            const bool is_rf_tagged = (op->name[0] == 'r' && op->name[1] == 'f' && op->name[2] == '_');
            return is_rf_tagged && op->type == GGML_TYPE_F32;
        }

        default:
            return false;
    }
}

static bool ggml_backend_rf_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(dev);
    return ggml_backend_buft_is_host(buft);
}

static const struct ggml_backend_device_i ggml_backend_rf_device_i = {
    /* .get_name             = */ ggml_backend_rf_device_get_name,
    /* .get_description      = */ ggml_backend_rf_device_get_description,
    /* .get_memory           = */ ggml_backend_rf_device_get_memory,
    /* .get_type             = */ ggml_backend_rf_device_get_type,
    /* .get_props            = */ ggml_backend_rf_device_get_props,
    /* .init_backend         = */ ggml_backend_rf_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_rf_device_get_buffer_type,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ ggml_backend_rf_device_buffer_from_host_ptr,
    /* .supports_op          = */ ggml_backend_rf_device_supports_op,
    /* .supports_buft        = */ ggml_backend_rf_device_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

// Registry interface
static const char * ggml_backend_rf_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return "RF-RT5370";
}

static size_t ggml_backend_rf_reg_get_device_count(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return 1;
}

static ggml_backend_dev_t ggml_backend_rf_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index == 0);
    static ggml_backend_device dev = {
        /* .iface   = */ ggml_backend_rf_device_i,
        /* .reg     = */ reg,
        /* .context = */ nullptr,
    };
    return &dev;
}

static void * ggml_backend_rf_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (std::strcmp(name, "ggml_rf_get_snapshot") == 0) {
        return reinterpret_cast<void *>(&ggml_rf_get_snapshot);
    }
    if (std::strcmp(name, "ggml_rf_start_hardware") == 0) {
        return reinterpret_cast<void *>(&ggml_rf_start_hardware);
    }
    return nullptr;
}

static const struct ggml_backend_reg_i ggml_backend_rf_reg_i = {
    /* .get_name         = */ ggml_backend_rf_reg_get_name,
    /* .get_device_count = */ ggml_backend_rf_reg_get_device_count,
    /* .get_device       = */ ggml_backend_rf_reg_get_device,
    /* .get_proc_address = */ ggml_backend_rf_get_proc_address,
};

} // anonymous namespace

// ---------------------------------------------------------------------------
// Exported C API
// ---------------------------------------------------------------------------

extern "C" {

ggml_backend_t ggml_backend_rf_init(void) {
    auto * ctx = new ggml_backend_rf_context();
    auto * backend = new ggml_backend{
        /* .guid    = */ ggml_backend_rf_guid(),
        /* .iface   = */ rf_backend_i,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_rf_reg(), 0),
        /* .context = */ ctx,
    };
    return backend;
}

bool ggml_backend_is_rf(ggml_backend_t backend) {
    return backend != nullptr && ggml_guid_matches(backend->guid, ggml_backend_rf_guid());
}

ggml_backend_reg_t ggml_backend_rf_reg(void) {
    static struct ggml_backend_reg reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_rf_reg_i,
        /* .context     = */ nullptr,
    };
    return &reg;
}

bool ggml_rf_start_hardware(const char * target_substring) {
    return get_rf_engine().start(target_substring);
}

void ggml_rf_stop_hardware(void) {
    get_rf_engine().stop();
}

bool ggml_rf_trigger_sync_sweep(uint32_t timeout_ms) {
    return get_rf_engine().trigger_sync_sweep(timeout_ms);
}

void ggml_rf_calibrate_baseline(void) {
    get_rf_engine().calibrate_baseline();
}

bool ggml_rf_get_snapshot(struct ggml_rf_snapshot * out) {
    return get_rf_engine().read_snapshot(out);
}

uint64_t ggml_rf_draw_entropy_u64(void) {
    return get_rf_engine().draw_entropy_u64();
}

void ggml_rf_set_coupling_config(const struct ggml_rf_coupling_config * cfg) {
    if (cfg) {
        get_rf_engine().set_coupling_config(*cfg);
    }
}

void ggml_rf_get_coupling_config(struct ggml_rf_coupling_config * out) {
    if (out) {
        *out = get_rf_engine().get_coupling_config();
    }
}

void ggml_rf_apply_residual_projection_f32(
        float * data,
        int64_t n_elements,
        float   alpha,
        float   log_gain_beta) {
    ggml_rf_snapshot snap{};
    get_rf_engine().read_snapshot(&snap);
    apply_rf_projection_impl(data, n_elements, alpha, log_gain_beta, snap);
}

} // extern "C"

GGML_BACKEND_DL_IMPL(ggml_backend_rf_reg)
