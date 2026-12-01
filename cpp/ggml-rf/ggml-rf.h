#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_RF_MAX_EMITTERS 32
#define GGML_RF_HISTORY_LEN  32

struct ggml_rf_emitter {
    char     bssid[18];
    char     ssid[33];
    int32_t  rssi_dbm;
    float    power_mw;
    float    amplitude;
    uint32_t freq_khz;
    int32_t  channel;
    float    wavelength_cm;
    uint32_t link_quality;
    uint64_t ap_tsf_us;
};

struct ggml_rf_snapshot {
    uint64_t sweep_seq;
    double   scan_duration_ms;
    double   timestamp_s;
    int32_t  num_emitters;
    int32_t  history_count;
    bool     hardware_ready;
    char     interface_desc[128];
    char     interface_guid[64];

    struct ggml_rf_emitter emitters[GGML_RF_MAX_EMITTERS];

    // Live 3x3 orthogonal 2.4 GHz band matrix (Ch 1, Ch 6, Ch 11):
    //   Row 0: Peak normalized linear amplitude |H|
    //   Row 1: Mean scatter linear amplitude |H|
    //   Row 2: Signed perturbation dH relative to calibrated baseline
    float    H_band[3][3];
    float    H_band_frobenius;

    // Live Jacobi SVD of zero-mean room scattering perturbations Delta_H
    float    singular_values[6];
    float    mode_energy_pct[6];
    float    spectral_entropy_bits;

    // Room perturbation metrics relative to baseline
    float    perturbation_l2_db;
    float    perturbation_max_db;

    // Primary emitter analog log-RSSI front-end measurements
    float    primary_rssi_dbm;
    float    primary_baseline_dbm;
    float    analog_log_gain;      // 10^((P - P0) / 10)

    // Latest whitened RF multipath + TSF hardware entropy word
    uint64_t entropy_word;
};

struct ggml_rf_coupling_config {
    float residual_alpha;          // Strength of P * H_band_norm * P^T residual projection (0.0 = exact pass-through)
    float log_gain_beta;           // Analog log-RSSI gain coupling strength (0.0 = unity gain 1.0)
    bool  enable_mul_mat_coupling; // Apply live RF coupling inside ggml-rf MUL_MAT kernel
    bool  dual_rail_signed_split;  // Decompose MUL_MAT RHS into x = x+ - x- dual-rail passes
};

// Standard ggml backend registration API
GGML_BACKEND_API ggml_backend_t     ggml_backend_rf_init(void);
GGML_BACKEND_API bool               ggml_backend_is_rf(ggml_backend_t backend);
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_rf_reg(void);

// RT5370 hardware lifecycle (strictly read-only wlanapi.dll on targeted Wi-Fi interface; never touches Ethernet)
GGML_BACKEND_API bool     ggml_rf_start_hardware(const char * target_substring);
GGML_BACKEND_API void     ggml_rf_stop_hardware(void);
GGML_BACKEND_API bool     ggml_rf_trigger_sync_sweep(uint32_t timeout_ms);
GGML_BACKEND_API void     ggml_rf_calibrate_baseline(void);

// Lock-free telemetry and hardware entropy readout (~40 ns, safe on LLM token hot-path)
GGML_BACKEND_API bool     ggml_rf_get_snapshot(struct ggml_rf_snapshot * out);
GGML_BACKEND_API uint64_t ggml_rf_draw_entropy_u64(void);

// Runtime coupling configuration
GGML_BACKEND_API void     ggml_rf_set_coupling_config(const struct ggml_rf_coupling_config * cfg);
GGML_BACKEND_API void     ggml_rf_get_coupling_config(struct ggml_rf_coupling_config * out);

// Norm-bounded orthogonal 3-band RF room-scattering residual operator:
//   h' = g_log * h + alpha * P * H_band_norm(t) * P^T * h
// Bit-exact no-op when alpha == 0.0f && log_gain_beta == 0.0f.
GGML_BACKEND_API void     ggml_rf_apply_residual_projection_f32(
        float * data,
        int64_t n_elements,
        float   alpha,
        float   log_gain_beta);

#ifdef __cplusplus
}
#endif
