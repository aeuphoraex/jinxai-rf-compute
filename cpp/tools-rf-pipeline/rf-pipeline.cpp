// llama-rf-pipeline: Native C++ llama.cpp + TP-Link RT5370 RF Physics Pipeline
//
// Integrates real 2.4 GHz RF room-scattering physics directly into llama.cpp:
//   1. Registers & executes on the native ggml-rf backend (RF0: TP-Link RT5370)
//   2. Hooks llama_context_params.cb_eval inside llama_decode() to apply a norm-bounded
//      3-band orthogonal RT5370 room-scattering residual projection to transformer activations
//   3. Chains native llama_sampler_init_rf_physics() for analog log-domain temperature coupling
//      and hardware-whitened RF multipath entropy sampling
//   4. Optionally grounds the prompt with live RT5370 physical RF room telemetry
//
// SAFETY: Strictly read-only wlanapi.dll sweeps on Wi-Fi 2 (RT5370); never touches Ethernet.

#include "llama.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-rf.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct RFHookState {
    std::string target_tensor = "result_norm";
    float       residual_alpha = 0.015f;
    float       log_gain_beta  = 0.02f;
    bool        enabled        = true;

    uint64_t    hooks_fired    = 0;
    double      rel_delta_sum  = 0.0;
    double      rel_delta_max  = 0.0;
    std::vector<float> scratch_before;
    std::vector<float> scratch_after;
};

static bool rf_eval_callback(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<RFHookState *>(user_data);
    if (!st || !st->enabled || !t) {
        return false;
    }

    const char * name = ggml_get_name(t);
    const bool match = (name && st->target_tensor.size() > 0 && std::strstr(name, st->target_tensor.c_str()) != nullptr);

    if (ask) {
        return match;
    }

    if (!match || t->type != GGML_TYPE_F32) {
        return true;
    }

    const int64_t ne = ggml_nelements(t);
    // Keep bulk prefill batches (ne > 16384) zero-copy on Vulkan GPU; inject live RT5370
    // RF physics on every single decode step (ne = n_embd ~ 1536-2048 floats = ~6-8 KB)!
    if (ne <= 0 || ne > 16384) {
        return true;
    }

    const size_t nbytes = static_cast<size_t>(ne) * sizeof(float);
    st->scratch_before.resize(static_cast<size_t>(ne));
    st->scratch_after.resize(static_cast<size_t>(ne));

    ggml_backend_tensor_get(t, st->scratch_before.data(), 0, nbytes);
    std::memcpy(st->scratch_after.data(), st->scratch_before.data(), nbytes);

    // Apply live RT5370 norm-bounded 3-band room-scattering residual projection
    ggml_rf_apply_residual_projection_f32(
        st->scratch_after.data(), ne, st->residual_alpha, st->log_gain_beta);

    double norm_orig = 0.0;
    double norm_diff = 0.0;
    for (int64_t i = 0; i < ne; ++i) {
        const double a = st->scratch_before[static_cast<size_t>(i)];
        const double b = st->scratch_after[static_cast<size_t>(i)];
        norm_orig += a * a;
        norm_diff += (b - a) * (b - a);
    }
    const double rel = (norm_orig > 1e-12) ? std::sqrt(norm_diff / norm_orig) : 0.0;
    st->hooks_fired++;
    st->rel_delta_sum += rel;
    if (rel > st->rel_delta_max) {
        st->rel_delta_max = rel;
    }

    if (st->residual_alpha != 0.0f || st->log_gain_beta != 0.0f) {
        ggml_backend_tensor_set(t, st->scratch_after.data(), 0, nbytes);
    }
    return true;
}

static void print_rf_snapshot(const ggml_rf_snapshot & snap) {
    std::printf("\n=== LIVE TP-LINK RT5370 RF PHYSICS SNAPSHOT (Sweep #%llu, %.1f ms) ===\n",
        static_cast<unsigned long long>(snap.sweep_seq), snap.scan_duration_ms);
    std::printf("  Adapter         : %s (GUID %s)\n", snap.interface_desc, snap.interface_guid);
    std::printf("  Emitters        : %d live 2.4 GHz transmitters | history=%d sweeps\n",
        snap.num_emitters, snap.history_count);
    std::printf("  Primary Log-Amp : %.1f dBm (baseline %.1f dBm) => analog_log_gain = %.5f\n",
        snap.primary_rssi_dbm, snap.primary_baseline_dbm, snap.analog_log_gain);
    std::printf("  Room SVD Modes  : sigma=[%.3f, %.3f, %.3f] | energy=[%.1f%%, %.1f%%, %.1f%%] | H_spec=%.3f bits\n",
        snap.singular_values[0], snap.singular_values[1], snap.singular_values[2],
        snap.mode_energy_pct[0], snap.mode_energy_pct[1], snap.mode_energy_pct[2],
        snap.spectral_entropy_bits);
    std::printf("  Perturbation    : ||dH||_2 = %.3f dB (max %.1f dB) | entropy_word = 0x%016llx\n",
        snap.perturbation_l2_db, snap.perturbation_max_db,
        static_cast<unsigned long long>(snap.entropy_word));
    std::printf("  Live 3x3 H_band (Ch 1 / Ch 6 / Ch 11, ||H||_F = %.5f):\n", snap.H_band_frobenius);
    const char * row_names[3] = { "Peak |H|", "Mean |H|", "Signed dH" };
    for (int r = 0; r < 3; ++r) {
        std::printf("    %-10s: [ %9.5f, %9.5f, %9.5f ]\n",
            row_names[r], snap.H_band[r][0], snap.H_band[r][1], snap.H_band[r][2]);
    }
}

static std::string build_rf_telemetry_prefix(const ggml_rf_snapshot & snap) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    oss << "[LIVE RF SENSOR TELEMETRY — TP-Link RT5370 (Wi-Fi 2, 2.4 GHz)]\n"
        << "- Active ambient RF transmitters: " << snap.num_emitters << " across Ch 1/6/11 (lambda 12.18-12.43 cm)\n"
        << "- Strongest emitter: " << (snap.num_emitters > 0 ? snap.emitters[0].ssid : "none")
        << " at " << std::setprecision(1) << snap.primary_rssi_dbm << " dBm (analog log-gain "
        << std::setprecision(4) << snap.analog_log_gain << ")\n"
        << "- 3D Room Scattering SVD: sigma1=" << std::setprecision(3) << snap.singular_values[0]
        << ", spectral_entropy=" << snap.spectral_entropy_bits << " bits, room_perturbation="
        << snap.perturbation_l2_db << " dB\n"
        << "- 3-Band H_band Frobenius norm: " << std::setprecision(5) << snap.H_band_frobenius << "\n\n";
    return oss.str();
}

// Self-test & benchmark of the native ggml-rf backend compute graph (GGML_OP_MUL_MAT)
static bool run_rf_backend_benchmark() {
    std::printf("\n=== GGML-RF BACKEND COMPUTE GRAPH VERIFICATION & BENCHMARK ===\n");

    // 1. Lock-free seqlock snapshot latency test (100,000 reads)
    ggml_rf_snapshot snap{};
    const auto t0 = std::chrono::steady_clock::now();
    constexpr int kReads = 100000;
    volatile uint64_t sink = 0;
    for (int i = 0; i < kReads; ++i) {
        ggml_rf_get_snapshot(&snap);
        sink ^= snap.entropy_word;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ns_per_read = std::chrono::duration<double, std::nano>(t1 - t0).count() / kReads;
    std::printf("  Lock-free seqlock snapshot read : %.1f ns/read (%d reads, zero mutex contention)\n",
        ns_per_read, kReads);

    // 2. Build a real ggml_cgraph executing GGML_OP_MUL_MAT on ggml_backend_rf_init()
    ggml_backend_t rf_backend = ggml_backend_rf_init();
    if (!rf_backend) {
        std::fprintf(stderr, "ERROR: ggml_backend_rf_init() returned null!\n");
        return false;
    }

    constexpr int64_t M = 64, K = 64, N = 8;
    struct ggml_init_params gparams = {
        /* .mem_size   = */ ggml_tensor_overhead() * 16 + ggml_graph_overhead(),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    struct ggml_context * ctx = ggml_init(gparams);
    struct ggml_tensor * A = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    struct ggml_tensor * B = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    struct ggml_tensor * C = ggml_mul_mat(ctx, A, B);
    ggml_set_name(C, "rf_mul_mat_bench");

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, C);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, rf_backend);

    std::vector<float> hA(M * K), hB(N * K), hC_ref(M * N, 0.0f), hC_exact(M * N, 0.0f), hC_rf(M * N, 0.0f);
    for (int64_t i = 0; i < M * K; ++i) hA[static_cast<size_t>(i)] = std::sin(static_cast<float>(i) * 0.13f);
    for (int64_t i = 0; i < N * K; ++i) hB[static_cast<size_t>(i)] = std::cos(static_cast<float>(i) * 0.21f);

    // Reference CPU product C[m, n] = sum_k A[m, k] * B[n, k]
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t m = 0; m < M; ++m) {
            double acc = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                acc += static_cast<double>(hA[static_cast<size_t>(m * K + k)]) *
                       static_cast<double>(hB[static_cast<size_t>(n * K + k)]);
            }
            hC_ref[static_cast<size_t>(n * M + m)] = static_cast<float>(acc);
        }
    }

    ggml_backend_tensor_set(A, hA.data(), 0, hA.size() * sizeof(float));
    ggml_backend_tensor_set(B, hB.data(), 0, hB.size() * sizeof(float));

    // Pass 1: alpha=0, beta=0, dual-rail signed split ON -> verify exactness vs IEEE-754 reference
    ggml_rf_coupling_config cfg_exact = { 0.0f, 0.0f, true, true };
    ggml_rf_set_coupling_config(&cfg_exact);
    ggml_backend_graph_compute(rf_backend, gf);
    ggml_backend_tensor_get(C, hC_exact.data(), 0, hC_exact.size() * sizeof(float));

    double max_err = 0.0;
    for (size_t i = 0; i < hC_ref.size(); ++i) {
        max_err = std::max(max_err, std::abs(static_cast<double>(hC_exact[i]) - static_cast<double>(hC_ref[i])));
    }

    // Pass 2: alpha=0.05 with live RT5370 H_band(t) active -> measure live physical RF residual coupling
    ggml_rf_coupling_config cfg_live = { 0.05f, 0.05f, true, true };
    ggml_rf_set_coupling_config(&cfg_live);
    const auto g0 = std::chrono::steady_clock::now();
    constexpr int kIters = 200;
    for (int it = 0; it < kIters; ++it) {
        ggml_backend_graph_compute(rf_backend, gf);
    }
    const auto g1 = std::chrono::steady_clock::now();
    ggml_backend_tensor_get(C, hC_rf.data(), 0, hC_rf.size() * sizeof(float));

    double norm_ref = 0.0, norm_delta = 0.0;
    for (size_t i = 0; i < hC_ref.size(); ++i) {
        norm_ref   += static_cast<double>(hC_ref[i]) * hC_ref[i];
        norm_delta += static_cast<double>(hC_rf[i] - hC_ref[i]) * (hC_rf[i] - hC_ref[i]);
    }
    const double rel_rf_shift = (norm_ref > 1e-12) ? std::sqrt(norm_delta / norm_ref) : 0.0;
    const double us_per_graph = std::chrono::duration<double, std::micro>(g1 - g0).count() / kIters;

    std::printf("  Dual-rail MUL_MAT (alpha=0)     : max_abs_err = %.3e (PASS: %s)\n",
        max_err, max_err < 1e-4 ? "YES" : "NO");
    std::printf("  Live RF-coupled MUL_MAT (a=0.05): ||dY||/||Y|| = %.5f | %.2f us/graph (%lldx%lldx%lld)\n",
        rel_rf_shift, us_per_graph, (long long)M, (long long)K, (long long)N);

    // Reset coupling config to clean default
    ggml_rf_coupling_config cfg_zero = { 0.0f, 0.0f, false, true };
    ggml_rf_set_coupling_config(&cfg_zero);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(rf_backend);

    return max_err < 1e-4;
}

static void print_usage(const char * prog) {
    std::printf(
        "Usage: %s [options]\n"
        "  -m, --model <path>         Path to GGUF model (e.g. F:\\models\\Qwen2-VL-2B-Instruct-Q4_K_M.gguf)\n"
        "  --mmproj <path>            Path to multimodal projector GGUF for VL image input\n"
        "  -p, --prompt <text>        Prompt text\n"
        "  -n, --n-predict <int>      Max tokens to generate (default: 64)\n"
        "  -c, --ctx-size <int>       Context size (default: 2048)\n"
        "  -t, --threads <int>        CPU threads (default: 4)\n"
        "  -ngl, --gpu-layers <int>   GPU layers (default: 0; e.g. 28 for full Qwen2-VL-2B Vulkan offload)\n"
        "  --flash-attn               Enable Flash Attention (default: ON when -ngl > 0)\n"
        "  --no-flash-attn            Disable Flash Attention\n"
        "  --kv-q8                    Use Q8_0 quantized KV cache (halves KV VRAM & bandwidth)\n"
        "  --temp <float>             Base temperature (default: 0.7)\n"
        "  --rf-alpha <float>         cb_eval 3-band RF residual projection strength (default: 0.015)\n"
        "  --rf-log-beta <float>      cb_eval analog log-RSSI gain coupling (default: 0.02)\n"
        "  --rf-tensor <substr>       Transformer tensor name filter for cb_eval (default: result_norm)\n"
        "  --rf-ent-couple <float>    Sampler spectral entropy temperature coupling (default: 0.15)\n"
        "  --rf-pert-couple <float>   Sampler room perturbation temperature coupling (default: 0.10)\n"
        "  --rf-band-bias <float>     Sampler 3-band spectral logit bias strength (default: 0.0)\n"
        "  --rf-context               Inject live RT5370 telemetry header into prompt\n"
        "  --rf-bench                 Run ggml-rf compute graph self-test & benchmark\n"
        "  --no-rf-hook               Disable cb_eval activation hook\n"
        "  --daemon                   Keep model warm in RAM; serve NDJSON chat/state commands on stdin/stdout\n"
        "  --list-devices             Print all registered ggml devices (including RF0)\n",
        prog);
}

static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

static std::string rf_snapshot_to_json(const ggml_rf_snapshot & snap) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << "{"
        << "\"hardware_ready\":" << (snap.hardware_ready ? "true" : "false") << ","
        << "\"sweep_seq\":" << snap.sweep_seq << ","
        << "\"scan_duration_ms\":" << std::setprecision(1) << snap.scan_duration_ms << ","
        << "\"num_emitters\":" << snap.num_emitters << ","
        << "\"history_count\":" << snap.history_count << ","
        << "\"interface_desc\":\"" << json_escape(snap.interface_desc) << "\","
        << "\"interface_guid\":\"" << json_escape(snap.interface_guid) << "\","
        << "\"primary_rssi_dbm\":" << std::setprecision(1) << snap.primary_rssi_dbm << ","
        << "\"primary_baseline_dbm\":" << snap.primary_baseline_dbm << ","
        << "\"analog_log_gain\":" << std::setprecision(5) << snap.analog_log_gain << ","
        << "\"spectral_entropy_bits\":" << std::setprecision(3) << snap.spectral_entropy_bits << ","
        << "\"perturbation_l2_db\":" << snap.perturbation_l2_db << ","
        << "\"perturbation_max_db\":" << snap.perturbation_max_db << ","
        << "\"H_band_frobenius\":" << std::setprecision(5) << snap.H_band_frobenius << ","
        << "\"entropy_hex\":\"" << std::hex << std::setw(16) << std::setfill('0') << snap.entropy_word << std::dec << "\","
        << "\"singular_values\":[";
    for (int i = 0; i < 6; ++i) {
        if (i) oss << ",";
        oss << std::setprecision(3) << snap.singular_values[i];
    }
    oss << "],\"mode_energy_pct\":[";
    for (int i = 0; i < 6; ++i) {
        if (i) oss << ",";
        oss << std::setprecision(2) << snap.mode_energy_pct[i];
    }
    oss << "],\"H_band\":[";
    for (int r = 0; r < 3; ++r) {
        if (r) oss << ",";
        oss << "[" << std::setprecision(5) << snap.H_band[r][0] << "," << snap.H_band[r][1] << "," << snap.H_band[r][2] << "]";
    }
    oss << "],\"emitters\":[";
    for (int i = 0; i < snap.num_emitters; ++i) {
        if (i) oss << ",";
        const auto & e = snap.emitters[i];
        oss << "{"
            << "\"bssid\":\"" << json_escape(e.bssid) << "\","
            << "\"ssid\":\"" << json_escape(e.ssid) << "\","
            << "\"rssi_dbm\":" << e.rssi_dbm << ","
            << "\"channel\":" << e.channel << ","
            << "\"freq_khz\":" << e.freq_khz << ","
            << "\"wavelength_cm\":" << std::setprecision(2) << e.wavelength_cm << ","
            << "\"ap_tsf_us\":" << e.ap_tsf_us
            << "}";
    }
    oss << "]}";
    return oss.str();
}

// Minimal tab-delimited command parser for --daemon mode (zero external JSON parser deps!):
//   STATE
//   CALIBRATE
//   CHAT\t<n_predict>\t<temp>\t<rf_alpha>\t<rf_log_beta>\t<ent_c>\t<pert_c>\t<band_b>\t<rf_rng:0|1>\t<prompt_escaped_newlines>
static std::string unescape_prompt(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            char nxt = s[i + 1];
            if (nxt == 'n')      { out.push_back('\n'); ++i; continue; }
            else if (nxt == 'r') { out.push_back('\r'); ++i; continue; }
            else if (nxt == 't') { out.push_back('\t'); ++i; continue; }
            else if (nxt == '\\'){ out.push_back('\\'); ++i; continue; }
        }
        out.push_back(s[i]);
    }
    return out;
}

static std::vector<std::string> split_semicolon(const std::string & s) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start < s.size()) {
        size_t pos = s.find(';', start);
        std::string item = (pos == std::string::npos) ? s.substr(start) : s.substr(start, pos - start);
        if (!item.empty()) {
            out.push_back(item);
        }
        if (pos == std::string::npos) break;
        start = pos + 1;
    }
    return out;
}

// Load a llama-cvector-generator GGUF control vector ("direction.<layer>" F32 tensors)
// and apply it directly to llama_context via llama_set_adapter_cvec().
static bool load_and_apply_cvec_gguf(
        llama_context * ctx,
        const llama_model * model,
        const std::string & path,
        float scale,
        int32_t il_start,
        int32_t il_end,
        std::string & err_out,
        int32_t & layers_loaded_out) {
    layers_loaded_out = 0;
    if (path.empty() || std::fabs(scale) < 1e-6f) {
        llama_set_adapter_cvec(ctx, nullptr, 0, 0, 0, 0);
        return true;
    }

    struct ggml_context * gctx = nullptr;
    struct gguf_init_params gparams = {
        /*.no_alloc =*/ false,
        /*.ctx      =*/ &gctx,
    };
    struct gguf_context * fctx = gguf_init_from_file(path.c_str(), gparams);
    if (!fctx || !gctx) {
        if (fctx) gguf_free(fctx);
        if (gctx) ggml_free(gctx);
        err_out = "Failed to open control vector GGUF: " + path;
        return false;
    }

    const int32_t n_embd   = llama_model_n_embd(model);
    const int32_t n_layers = llama_model_n_layer(model);
    if (n_embd <= 0 || n_layers <= 0) {
        gguf_free(fctx);
        ggml_free(gctx);
        err_out = "Invalid model dimensions for cvec";
        return false;
    }

    std::vector<float> buf(static_cast<size_t>(n_embd) * static_cast<size_t>(n_layers), 0.0f);
    for (int32_t il = 1; il <= n_layers; ++il) {
        std::string tname = "direction." + std::to_string(il);
        struct ggml_tensor * t = ggml_get_tensor(gctx, tname.c_str());
        if (!t) continue;
        if (t->type != GGML_TYPE_F32 || t->ne[0] != n_embd) {
            gguf_free(fctx);
            ggml_free(gctx);
            err_out = "Control vector dimension/type mismatch on " + tname +
                      " (expected F32[" + std::to_string(n_embd) + "])";
            return false;
        }
        const float * src = static_cast<const float *>(t->data);
        float * dst = buf.data() + static_cast<size_t>(il - 1) * static_cast<size_t>(n_embd);
        for (int32_t j = 0; j < n_embd; ++j) {
            dst[j] = src[j] * scale;
        }
        ++layers_loaded_out;
    }

    gguf_free(fctx);
    ggml_free(gctx);

    if (layers_loaded_out == 0) {
        err_out = "No direction.<layer> tensors found in control vector GGUF";
        return false;
    }

    const int32_t s_layer = (il_start > 0) ? std::min(il_start, n_layers) : 1;
    const int32_t e_layer = (il_end > 0) ? std::min(il_end, n_layers) : n_layers;
    const int32_t rc = llama_set_adapter_cvec(ctx, buf.data(), buf.size(), n_embd, s_layer, e_layer);
    if (rc != 0) {
        err_out = "llama_set_adapter_cvec returned error code " + std::to_string(rc);
        return false;
    }
    return true;
}

static void run_daemon_loop(
        llama_context * ctx,
        const llama_model * model,
        const llama_vocab * vocab,
        mtmd_context * mtmd_ctx,
        RFHookState & hook_state) {
    std::printf("{\"type\":\"ready\",\"vision_ready\":%s,\"lora_cvec_ready\":true}\n", mtmd_ctx ? "true" : "false");
    std::fflush(stdout);

    // P-THR-02: Longest-Common-Prefix KV-cache reuse across consecutive text turns
    std::vector<llama_token> cached_tokens;

    // Hot-swappable GGUF LoRA cache (loaded once into RAM, scales updated live with zero restart!)
    std::unordered_map<std::string, llama_adapter_lora *> lora_cache;
    std::string active_cvec_path;
    float       active_cvec_scale = 0.0f;
    int32_t     active_cvec_start = 1;
    int32_t     active_cvec_end   = -1;

    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        if (line == "QUIT") {
            break;
        }
        if (line.rfind("LORA_SET\t", 0) == 0 || line == "LORA_CLEAR") {
            // LORA_SET\t<path1|scale1;path2|scale2>  (or empty spec / LORA_CLEAR to unload)
            std::string spec = (line == "LORA_CLEAR") ? "" : unescape_prompt(line.substr(9));
            std::vector<llama_adapter_lora *> active_ptrs;
            std::vector<float> active_scales;
            bool ok = true;
            std::string err_msg;

            for (const auto & item : split_semicolon(spec)) {
                size_t sep = item.rfind('|');
                std::string lpath = (sep == std::string::npos) ? item : item.substr(0, sep);
                float lscale = (sep == std::string::npos) ? 1.0f : std::stof(item.substr(sep + 1));
                if (lpath.empty() || std::fabs(lscale) < 1e-5f) continue;

                auto it = lora_cache.find(lpath);
                llama_adapter_lora * ad = nullptr;
                if (it != lora_cache.end()) {
                    ad = it->second;
                } else {
                    ad = llama_adapter_lora_init(const_cast<llama_model *>(model), lpath.c_str());
                    if (!ad) {
                        ok = false;
                        err_msg = "Failed to load GGUF LoRA: " + lpath;
                        break;
                    }
                    lora_cache[lpath] = ad;
                }
                active_ptrs.push_back(ad);
                active_scales.push_back(lscale);
            }

            if (!ok) {
                std::printf("{\"type\":\"error\",\"message\":\"%s\"}\n", json_escape(err_msg).c_str());
                std::fflush(stdout);
                continue;
            }

            const int32_t rc = llama_set_adapters_lora(
                ctx,
                active_ptrs.empty() ? nullptr : active_ptrs.data(),
                active_ptrs.size(),
                active_scales.empty() ? nullptr : active_scales.data());
            cached_tokens.clear();
            llama_memory_clear(llama_get_memory(ctx), true);

            if (rc != 0) {
                std::printf("{\"type\":\"error\",\"message\":\"llama_set_adapters_lora failed (code %d)\"}\n", rc);
            } else {
                std::printf("{\"type\":\"lora_set\",\"ok\":true,\"active_count\":%zu}\n", active_ptrs.size());
            }
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("CVEC_SET\t", 0) == 0 || line == "CVEC_CLEAR") {
            // CVEC_SET\t<scale>\t<il_start>\t<il_end>\t<path>
            std::string cpath;
            float cscale = 0.0f;
            int32_t cstart = 1;
            int32_t cend = -1;
            if (line != "CVEC_CLEAR") {
                std::vector<std::string> parts;
                size_t pos = 0;
                for (int f = 0; f < 4; ++f) {
                    size_t tab = line.find('\t', pos);
                    if (tab == std::string::npos) break;
                    parts.push_back(line.substr(pos, tab - pos));
                    pos = tab + 1;
                }
                parts.push_back(line.substr(pos));
                if (parts.size() >= 5) {
                    cscale = std::stof(parts[1]);
                    cstart = std::stoi(parts[2]);
                    cend   = std::stoi(parts[3]);
                    cpath  = unescape_prompt(parts[4]);
                }
            }
            std::string cerr;
            int32_t loaded_layers = 0;
            if (!load_and_apply_cvec_gguf(ctx, model, cpath, cscale, cstart, cend, cerr, loaded_layers)) {
                std::printf("{\"type\":\"error\",\"message\":\"%s\"}\n", json_escape(cerr).c_str());
            } else {
                active_cvec_path  = cpath;
                active_cvec_scale = cscale;
                active_cvec_start = cstart;
                active_cvec_end   = cend;
                cached_tokens.clear();
                llama_memory_clear(llama_get_memory(ctx), true);
                std::printf(
                    "{\"type\":\"cvec_set\",\"ok\":true,\"layers\":%d,\"scale\":%.3f,\"il_start\":%d,\"il_end\":%d,\"path\":\"%s\"}\n",
                    loaded_layers, cscale, cstart, cend, json_escape(cpath).c_str());
            }
            std::fflush(stdout);
            continue;
        }
        if (line == "STATE") {
            ggml_rf_snapshot snap{};
            ggml_rf_get_snapshot(&snap);
            std::printf("{\"type\":\"state\",\"vision_ready\":%s,\"rf\":%s}\n",
                mtmd_ctx ? "true" : "false",
                rf_snapshot_to_json(snap).c_str());
            std::fflush(stdout);
            continue;
        }
        if (line == "CALIBRATE") {
            ggml_rf_calibrate_baseline();
            ggml_rf_snapshot snap{};
            ggml_rf_get_snapshot(&snap);
            std::printf("{\"type\":\"calibrated\",\"vision_ready\":%s,\"rf\":%s}\n",
                mtmd_ctx ? "true" : "false",
                rf_snapshot_to_json(snap).c_str());
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("CHAT\t", 0) == 0) {
            // CHAT\t<n_predict>\t<temp>\t<rf_alpha>\t<rf_log_beta>\t<ent_c>\t<pert_c>\t<band_b>\t<rf_rng>\t<img_paths>\t<prompt>
            std::vector<std::string> parts;
            size_t pos = 0;
            for (int f = 0; f < 10; ++f) {
                size_t tab = line.find('\t', pos);
                if (tab == std::string::npos) break;
                parts.push_back(line.substr(pos, tab - pos));
                pos = tab + 1;
            }
            parts.push_back(line.substr(pos));
            if (parts.size() < 11) {
                std::printf("{\"type\":\"error\",\"message\":\"Malformed CHAT command\"}\n");
                std::fflush(stdout);
                continue;
            }

            const int32_t n_predict  = std::max(1, std::min(1024, std::stoi(parts[1])));
            const float   base_temp  = std::stof(parts[2]);
            const float   rf_alpha   = std::stof(parts[3]);
            const float   rf_log_b   = std::stof(parts[4]);
            const float   ent_c      = std::stof(parts[5]);
            const float   pert_c     = std::stof(parts[6]);
            const float   band_b     = std::stof(parts[7]);
            const bool    use_rf_rng = (parts[8] != "0");
            const std::vector<std::string> img_paths = split_semicolon(unescape_prompt(parts[9]));
            const std::string prompt = unescape_prompt(parts[10]);

            hook_state.residual_alpha = rf_alpha;
            hook_state.log_gain_beta  = rf_log_b;
            hook_state.enabled        = (rf_alpha != 0.0f || rf_log_b != 0.0f);
            hook_state.hooks_fired    = 0;
            hook_state.rel_delta_sum  = 0.0;
            hook_state.rel_delta_max  = 0.0;

            int32_t   n_prompt   = 0;
            int32_t   kv_reused  = 0;
            llama_pos n_past     = 0;
            bool      ok         = true;
            const auto t_p0 = std::chrono::steady_clock::now();

            if (!img_paths.empty()) {
                llama_memory_clear(llama_get_memory(ctx), true);
                cached_tokens.clear();

                if (!mtmd_ctx) {
                    std::printf("{\"type\":\"error\",\"message\":\"Vision projector (--mmproj) is not loaded for this model\"}\n");
                    std::fflush(stdout);
                    continue;
                }

                std::vector<mtmd_bitmap *> bitmaps;
                std::vector<const mtmd_bitmap *> bitmap_ptrs;
                const mtmd_helper_init_opt hopt = mtmd_helper_init_opt_default();
                for (const auto & ipath : img_paths) {
                    mtmd_helper_bitmap_wrapper bw = mtmd_helper_bitmap_init_from_file(mtmd_ctx, ipath.c_str(), false, hopt);
                    if (!bw.bitmap) {
                        ok = false;
                        break;
                    }
                    bitmaps.push_back(bw.bitmap);
                    bitmap_ptrs.push_back(bw.bitmap);
                }

                if (!ok) {
                    for (auto * b : bitmaps) mtmd_bitmap_free(b);
                    std::printf("{\"type\":\"error\",\"message\":\"Failed to decode attached image file\"}\n");
                    std::fflush(stdout);
                    continue;
                }

                mtmd_input_chunks * chunks = mtmd_input_chunks_init();
                mtmd_input_text inp_text = {
                    /* .text          = */ prompt.c_str(),
                    /* .text_len      = */ prompt.size(),
                    /* .add_special   = */ true,
                    /* .parse_special = */ true,
                };
                const int32_t tok_rc = mtmd_tokenize(mtmd_ctx, chunks, &inp_text, bitmap_ptrs.data(), bitmap_ptrs.size());
                if (tok_rc != 0) {
                    mtmd_input_chunks_free(chunks);
                    for (auto * b : bitmaps) mtmd_bitmap_free(b);
                    std::printf("{\"type\":\"error\",\"message\":\"mtmd_tokenize failed (code %d)\"}\n", tok_rc);
                    std::fflush(stdout);
                    continue;
                }

                n_prompt = static_cast<int32_t>(mtmd_helper_get_n_tokens(chunks));
                llama_pos new_n_past = 0;
                const int32_t eval_rc = mtmd_helper_eval_chunks(
                    mtmd_ctx, ctx, chunks, /*n_past=*/0, /*seq_id=*/0, /*n_batch=*/512, /*logits_last=*/true, &new_n_past);
                n_past = new_n_past;

                mtmd_input_chunks_free(chunks);
                for (auto * b : bitmaps) mtmd_bitmap_free(b);

                if (eval_rc != 0) {
                    std::printf("{\"type\":\"error\",\"message\":\"mtmd_helper_eval_chunks failed (code %d)\"}\n", eval_rc);
                    std::fflush(stdout);
                    continue;
                }
            } else {
                const int n_est = -llama_tokenize(vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()), nullptr, 0, true, true);
                std::vector<llama_token> tokens(static_cast<size_t>(std::max(1, n_est)));
                n_prompt = llama_tokenize(
                    vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()),
                    tokens.data(), static_cast<int32_t>(tokens.size()), true, true);
                if (n_prompt <= 0) {
                    std::printf("{\"type\":\"error\",\"message\":\"Tokenization failed\"}\n");
                    std::fflush(stdout);
                    continue;
                }
                tokens.resize(static_cast<size_t>(n_prompt));

                // Compute Longest Common Prefix (LCP) with resident KV cache (keep at least 1 token to decode)
                int32_t lcp = 0;
                const int32_t max_lcp = std::min<int32_t>(static_cast<int32_t>(cached_tokens.size()), n_prompt - 1);
                while (lcp < max_lcp && cached_tokens[static_cast<size_t>(lcp)] == tokens[static_cast<size_t>(lcp)]) {
                    ++lcp;
                }

                if (lcp > 0) {
                    if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, lcp, -1)) {
                        llama_memory_clear(llama_get_memory(ctx), true);
                        lcp = 0;
                    }
                } else {
                    llama_memory_clear(llama_get_memory(ctx), true);
                }
                kv_reused = lcp;

                llama_batch pbatch = llama_batch_init(512, 0, 1);
                for (int32_t offset = lcp; offset < n_prompt; offset += 512) {
                    const int32_t chunk = std::min<int32_t>(512, n_prompt - offset);
                    pbatch.n_tokens = chunk;
                    for (int32_t j = 0; j < chunk; ++j) {
                        pbatch.token[j]     = tokens[static_cast<size_t>(offset + j)];
                        pbatch.pos[j]       = offset + j;
                        pbatch.n_seq_id[j]  = 1;
                        pbatch.seq_id[j][0] = 0;
                        pbatch.logits[j]    = (offset + j == n_prompt - 1) ? 1 : 0;
                    }
                    if (llama_decode(ctx, pbatch) != 0) {
                        ok = false;
                        break;
                    }
                }
                llama_batch_free(pbatch);
                n_past = n_prompt;
                if (!ok) {
                    llama_memory_clear(llama_get_memory(ctx), true);
                    cached_tokens.clear();
                    std::printf("{\"type\":\"error\",\"message\":\"Prompt decode failed\"}\n");
                    std::fflush(stdout);
                    continue;
                }
                cached_tokens = tokens;
            }

            const auto t_p1 = std::chrono::steady_clock::now();

            auto sparams = llama_sampler_chain_default_params();
            llama_sampler * smpl = llama_sampler_chain_init(sparams);
            llama_sampler_chain_add(smpl, llama_sampler_init_top_k(40));
            llama_sampler_chain_add(smpl, llama_sampler_init_top_p(0.95f, 1));
            llama_sampler_chain_add(smpl, llama_sampler_init_rf_physics(
                base_temp, ent_c, pert_c, band_b, use_rf_rng));
            if (!use_rf_rng) {
                llama_sampler_chain_add(smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
            }

            // Explicit M-RoPE-safe single-token batch using tracked n_past!
            llama_batch gen_batch = llama_batch_init(1, 0, 1);

            const auto t_g0 = std::chrono::steady_clock::now();
            int32_t n_gen = 0;
            for (int32_t i = 0; i < n_predict; ++i) {
                const llama_token tok = llama_sampler_sample(smpl, ctx, -1);
                if (llama_vocab_is_eog(vocab, tok)) {
                    break;
                }
                llama_sampler_accept(smpl, tok);

                char piece[256];
                const int n_ch = llama_token_to_piece(vocab, tok, piece, sizeof(piece), 0, false);
                if (n_ch > 0) {
                    std::string text(piece, static_cast<size_t>(n_ch));
                    std::printf("{\"type\":\"token\",\"text\":\"%s\"}\n", json_escape(text).c_str());
                    std::fflush(stdout);
                }

                gen_batch.n_tokens     = 1;
                gen_batch.token[0]     = tok;
                gen_batch.pos[0]       = n_past++;
                gen_batch.n_seq_id[0]  = 1;
                gen_batch.seq_id[0][0] = 0;
                gen_batch.logits[0]    = 1;

                if (llama_decode(ctx, gen_batch) != 0) {
                    break;
                }
                if (img_paths.empty()) {
                    cached_tokens.push_back(tok);
                }
                ++n_gen;
            }
            const auto t_g1 = std::chrono::steady_clock::now();

            llama_batch_free(gen_batch);
            llama_sampler_free(smpl);

            const double prompt_ms = std::chrono::duration<double, std::milli>(t_p1 - t_p0).count();
            const double gen_ms    = std::chrono::duration<double, std::milli>(t_g1 - t_g0).count();
            const double tok_s     = gen_ms > 0.0 ? (n_gen * 1000.0 / gen_ms) : 0.0;
            const double mean_dh   = hook_state.hooks_fired > 0 ? (hook_state.rel_delta_sum / hook_state.hooks_fired) : 0.0;

            ggml_rf_snapshot snap{};
            ggml_rf_get_snapshot(&snap);

            std::printf(
                "{\"type\":\"done\",\"n_prompt\":%d,\"kv_reused\":%d,\"n_gen\":%d,\"n_images\":%zu,\"prompt_ms\":%.1f,\"gen_ms\":%.1f,"
                "\"tok_s\":%.2f,\"hooks_fired\":%llu,\"mean_rel_delta\":%.5f,\"max_rel_delta\":%.5f,\"rf\":%s}\n",
                n_prompt, kv_reused, n_gen, img_paths.size(), prompt_ms, gen_ms, tok_s,
                static_cast<unsigned long long>(hook_state.hooks_fired),
                mean_dh, hook_state.rel_delta_max,
                rf_snapshot_to_json(snap).c_str());
            std::fflush(stdout);
        }
    }
    for (auto & kv : lora_cache) {
        if (kv.second) llama_adapter_lora_free(kv.second);
    }
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::string mmproj_path;
    std::string prompt = "Explain in two concise sentences how ambient 2.4 GHz Wi-Fi multipath reflections act as a physical scattering matrix H in a 3D room.";
    int32_t n_predict  = 64;
    int32_t n_ctx      = 2048;
    int32_t n_threads  = 4;
    int32_t n_gpu_layers = 0;
    int     flash_attn_opt = -1; // -1 = auto (enabled when ngl > 0)
    bool    kv_q8      = true;
    float   base_temp  = 0.7f;
    float   rf_ent_c   = 0.15f;
    float   rf_pert_c  = 0.10f;
    float   rf_band_b  = 0.0f;
    bool    rf_context = false;
    bool    rf_bench   = false;
    bool    daemon_mode = false;
    bool    list_devs  = false;

    RFHookState hook_state;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_val = [&](const char * flag) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(1);
            }
            return argv[++i];
        };

        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "-m" || arg == "--model") {
            model_path = next_val(arg.c_str());
        } else if (arg == "--mmproj") {
            mmproj_path = next_val(arg.c_str());
        } else if (arg == "-p" || arg == "--prompt") {
            prompt = next_val(arg.c_str());
        } else if (arg == "-n" || arg == "--n-predict") {
            n_predict = std::stoi(next_val(arg.c_str()));
        } else if (arg == "-c" || arg == "--ctx-size") {
            n_ctx = std::stoi(next_val(arg.c_str()));
        } else if (arg == "-t" || arg == "--threads") {
            n_threads = std::stoi(next_val(arg.c_str()));
        } else if (arg == "-ngl" || arg == "--gpu-layers") {
            n_gpu_layers = std::stoi(next_val(arg.c_str()));
        } else if (arg == "--flash-attn") {
            flash_attn_opt = 1;
        } else if (arg == "--no-flash-attn") {
            flash_attn_opt = 0;
        } else if (arg == "--kv-q8") {
            kv_q8 = true;
        } else if (arg == "--no-kv-q8") {
            kv_q8 = false;
        } else if (arg == "--temp") {
            base_temp = std::stof(next_val(arg.c_str()));
        } else if (arg == "--rf-alpha") {
            hook_state.residual_alpha = std::stof(next_val(arg.c_str()));
        } else if (arg == "--rf-log-beta") {
            hook_state.log_gain_beta = std::stof(next_val(arg.c_str()));
        } else if (arg == "--rf-tensor") {
            hook_state.target_tensor = next_val(arg.c_str());
        } else if (arg == "--rf-ent-couple") {
            rf_ent_c = std::stof(next_val(arg.c_str()));
        } else if (arg == "--rf-pert-couple") {
            rf_pert_c = std::stof(next_val(arg.c_str()));
        } else if (arg == "--rf-band-bias") {
            rf_band_b = std::stof(next_val(arg.c_str()));
        } else if (arg == "--rf-context") {
            rf_context = true;
        } else if (arg == "--rf-bench") {
            rf_bench = true;
        } else if (arg == "--no-rf-hook") {
            hook_state.enabled = false;
        } else if (arg == "--daemon") {
            daemon_mode = true;
        } else if (arg == "--list-devices") {
            list_devs = true;
        }
    }

    if (daemon_mode) {
        llama_log_set([](enum ggml_log_level /*level*/, const char * text, void * /*user_data*/) {
            if (text) {
                std::fputs(text, stderr);
            }
        }, nullptr);
    }

    // Initialize ggml & llama backends
    ggml_backend_load_all();
    llama_backend_init();

    // Bring up the RT5370 hardware engine (read-only wlanapi.dll on Wi-Fi 2; Ethernet untouched)
    if (!daemon_mode) {
        std::printf("[RF-PIPELINE] Initializing TP-Link RT5370 hardware backend (Wi-Fi 2, read-only)...\n");
    } else {
        std::fprintf(stderr, "[RF-PIPELINE] Initializing TP-Link RT5370 hardware backend (Wi-Fi 2, read-only)...\n");
    }
    const bool sw1 = ggml_rf_trigger_sync_sweep(5000);
    const bool sw2 = ggml_rf_trigger_sync_sweep(5000);
    if (!sw1 || !sw2) {
        std::fprintf(stderr, "[RF-PIPELINE] Warning: RT5370 sync sweep failed; continuing with fallback state.\n");
    } else {
        ggml_rf_calibrate_baseline();
    }
    ggml_rf_start_hardware("802.11n");

    // Enumerate registered ggml devices
    if (!daemon_mode) {
        std::printf("\n=== REGISTERED GGML BACKEND DEVICES ===\n");
        const size_t n_dev = ggml_backend_dev_count();
        for (size_t i = 0; i < n_dev; ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            std::printf("  [%zu] %-10s | %s\n", i, ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
        }

        ggml_rf_snapshot snap{};
        if (ggml_rf_get_snapshot(&snap)) {
            print_rf_snapshot(snap);
        }
    }

    if (rf_bench) {
        const bool ok = run_rf_backend_benchmark();
        if (!ok) {
            ggml_rf_stop_hardware();
            llama_backend_free();
            return 2;
        }
    }

    if (list_devs || model_path.empty()) {
        if (!rf_bench && !list_devs) {
            print_usage(argv[0]);
        }
        ggml_rf_stop_hardware();
        llama_backend_free();
        return 0;
    }

    // Load GGUF model
    if (!daemon_mode) {
        std::printf("\n=== LOADING GGUF MODEL INTO LLAMA.CPP + RF PHYSICS PIPELINE ===\n");
        std::printf("  Model          : %s\n", model_path.c_str());
        std::printf("  cb_eval hook   : %s (tensor~='%s', alpha=%.4f, log_beta=%.4f)\n",
            hook_state.enabled ? "ACTIVE" : "DISABLED",
            hook_state.target_tensor.c_str(), hook_state.residual_alpha, hook_state.log_gain_beta);
        std::printf("  RF Sampler     : base_temp=%.2f, ent_couple=%.2f, pert_couple=%.2f, band_bias=%.3f, rf_rng=ON\n",
            base_temp, rf_ent_c, rf_pert_c, rf_band_b);
    }

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "ERROR: Failed to load GGUF model: %s\n", model_path.c_str());
        ggml_rf_stop_hardware();
        llama_backend_free();
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = static_cast<uint32_t>(n_ctx);
    cparams.n_batch         = 512;
    cparams.n_ubatch        = 512;
    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.offload_kqv     = (n_gpu_layers > 0);
    const bool use_fa = (flash_attn_opt == 1) || (flash_attn_opt < 0 && (n_gpu_layers > 0 || kv_q8));
    cparams.flash_attn_type = use_fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (kv_q8 && use_fa) {
        cparams.type_k = GGML_TYPE_Q8_0;
        cparams.type_v = GGML_TYPE_Q8_0;
    }
    if (hook_state.enabled || daemon_mode) {
        cparams.cb_eval           = rf_eval_callback;
        cparams.cb_eval_user_data = &hook_state;
    }

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "ERROR: Failed to initialize llama_context.\n");
        llama_model_free(model);
        ggml_rf_stop_hardware();
        llama_backend_free();
        return 1;
    }

    if (daemon_mode) {
        mtmd_context * mtmd_ctx = nullptr;
        if (!mmproj_path.empty()) {
            mtmd_helper_log_set([](enum ggml_log_level /*level*/, const char * text, void * /*user_data*/) {
                if (text) std::fputs(text, stderr);
            }, nullptr);
            mtmd_context_params mctx_params = mtmd_context_params_default();
            mctx_params.use_gpu          = false;
            mctx_params.n_threads        = n_threads;
            mctx_params.print_timings    = false;
            mctx_params.warmup           = false;
            mctx_params.image_max_tokens = 256;
            mtmd_ctx = mtmd_init_from_file(mmproj_path.c_str(), model, mctx_params);
            if (!mtmd_ctx) {
                std::fprintf(stderr, "[RF-PIPELINE] Warning: failed to load mmproj %s; running text-only.\n", mmproj_path.c_str());
            }
        }
        run_daemon_loop(ctx, model, vocab, mtmd_ctx, hook_state);
        if (mtmd_ctx) {
            mtmd_free(mtmd_ctx);
        }
        llama_free(ctx);
        llama_model_free(model);
        ggml_rf_stop_hardware();
        llama_backend_free();
        return 0;
    }

    // Build full prompt with optional live RT5370 telemetry grounding
    ggml_rf_snapshot snap{};
    std::string full_prompt;
    if (rf_context && ggml_rf_get_snapshot(&snap)) {
        full_prompt = build_rf_telemetry_prefix(snap) + "User: " + prompt + "\nAssistant:";
    } else {
        full_prompt = "User: " + prompt + "\nAssistant:";
    }

    // Tokenize
    const int n_prompt_est = -llama_tokenize(vocab, full_prompt.c_str(), static_cast<int32_t>(full_prompt.size()), nullptr, 0, true, true);
    std::vector<llama_token> prompt_tokens(static_cast<size_t>(std::max(1, n_prompt_est)));
    const int n_prompt = llama_tokenize(
        vocab, full_prompt.c_str(), static_cast<int32_t>(full_prompt.size()),
        prompt_tokens.data(), static_cast<int32_t>(prompt_tokens.size()), true, true);
    if (n_prompt < 0) {
        std::fprintf(stderr, "ERROR: llama_tokenize failed.\n");
        llama_free(ctx);
        llama_model_free(model);
        ggml_rf_stop_hardware();
        llama_backend_free();
        return 1;
    }
    prompt_tokens.resize(static_cast<size_t>(n_prompt));

    // Build official llama_sampler_chain with our native llama_sampler_init_rf_physics!
    auto sparams = llama_sampler_chain_default_params();
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(40));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(0.95f, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_rf_physics(
        base_temp, rf_ent_c, rf_pert_c, rf_band_b, /*sample_with_rf_entropy=*/true));

    std::printf("\n=== LIVE RF-COUPLED GENERATION (%d prompt tokens -> up to %d generated) ===\n",
        n_prompt, n_predict);
    std::printf("Prompt: %s\n\nOutput:\n", prompt.c_str());
    std::fflush(stdout);

    const auto t_prompt_start = std::chrono::steady_clock::now();
    llama_batch batch = llama_batch_get_one(prompt_tokens.data(), n_prompt);
    if (llama_decode(ctx, batch) != 0) {
        std::fprintf(stderr, "\nERROR: llama_decode failed on prompt.\n");
        llama_sampler_free(smpl);
        llama_free(ctx);
        llama_model_free(model);
        ggml_rf_stop_hardware();
        llama_backend_free();
        return 1;
    }
    const auto t_prompt_end = std::chrono::steady_clock::now();

    int32_t n_generated = 0;
    const auto t_gen_start = std::chrono::steady_clock::now();

    for (int32_t i = 0; i < n_predict; ++i) {
        const llama_token tok = llama_sampler_sample(smpl, ctx, -1);
        if (llama_vocab_is_eog(vocab, tok)) {
            break;
        }
        llama_sampler_accept(smpl, tok);

        char piece[256];
        const int n_chars = llama_token_to_piece(vocab, tok, piece, sizeof(piece), 0, true);
        if (n_chars > 0) {
            std::fwrite(piece, 1, static_cast<size_t>(n_chars), stdout);
            std::fflush(stdout);
        }

        llama_token next_tok = tok;
        llama_batch next_batch = llama_batch_get_one(&next_tok, 1);
        if (llama_decode(ctx, next_batch) != 0) {
            std::fprintf(stderr, "\nERROR: llama_decode failed during generation.\n");
            break;
        }
        ++n_generated;
    }

    const auto t_gen_end = std::chrono::steady_clock::now();
    const double prompt_ms = std::chrono::duration<double, std::milli>(t_prompt_end - t_prompt_start).count();
    const double gen_ms    = std::chrono::duration<double, std::milli>(t_gen_end - t_gen_start).count();

    ggml_rf_snapshot end_snap{};
    ggml_rf_get_snapshot(&end_snap);

    std::printf("\n\n=== PIPELINE TELEMETRY SUMMARY ===\n");
    std::printf("  Prompt eval        : %d tokens in %.1f ms (%.2f tok/s)\n",
        n_prompt, prompt_ms, prompt_ms > 0 ? (n_prompt * 1000.0 / prompt_ms) : 0.0);
    std::printf("  Token generation   : %d tokens in %.1f ms (%.2f tok/s)\n",
        n_generated, gen_ms, gen_ms > 0 ? (n_generated * 1000.0 / gen_ms) : 0.0);
    std::printf("  cb_eval RF hooks   : %llu tensor injections | mean ||dh||/||h|| = %.5f | max = %.5f\n",
        static_cast<unsigned long long>(hook_state.hooks_fired),
        hook_state.hooks_fired > 0 ? (hook_state.rel_delta_sum / hook_state.hooks_fired) : 0.0,
        hook_state.rel_delta_max);
    std::printf("  RT5370 live sweeps : #%llu completed during run | peak %.1f dBm | H_spec %.3f bits\n",
        static_cast<unsigned long long>(end_snap.sweep_seq),
        end_snap.primary_rssi_dbm, end_snap.spectral_entropy_bits);

    llama_sampler_free(smpl);
    llama_free(ctx);
    llama_model_free(model);
    ggml_rf_stop_hardware();
    llama_backend_free();
    return 0;
}
