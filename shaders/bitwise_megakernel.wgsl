/*
 * JINXAI RF-AI COMPUTE SYSTEM — WebGPU (WGSL) Fused Bitwise Associative Megakernel
 * ================================================================================
 * Browser-runnable zero-float-multiply compute shader mirroring shaders/bitwise_megakernel.comp:
 *   1. Fused workgroup shared-memory load of packed 1-bit input bitfield
 *   2. Ternary ({-1, 0, +1}) XNOR + countOneBits (popcount) + Power-of-Two bit-shift
 *   3. Q12 fixed-point Recurrent State-Space (SSM) transition (no KV cache growth)
 *   4. LSH-constrained Sparse Distributed Memory (SDM) reflection (O(K*d) vs O(P^2))
 */

struct Params {
    d_words     : u32,
    d_out       : u32,
    sdm_k       : u32,
    state_decay : u32,
};

@group(0) @binding(0) var<storage, read>       x_bits      : array<u32>;
@group(0) @binding(1) var<storage, read>       w_bits      : array<u32>;
@group(0) @binding(2) var<storage, read>       w_mask      : array<u32>;
@group(0) @binding(3) var<storage, read>       w_pot_shift : array<i32>;
@group(0) @binding(4) var<storage, read>       sdm_keys    : array<u32>;
@group(0) @binding(5) var<storage, read>       sdm_vals    : array<i32>;
@group(0) @binding(6) var<storage, read_write> state_q12   : array<i32>;
@group(0) @binding(7) var<storage, read_write> y_q12       : array<i32>;
@group(0) @binding(8) var<uniform>             pc          : Params;

var<workgroup> s_x_bits : array<u32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id : vec3<u32>,
    @builtin(local_invocation_id) lid_v : vec3<u32>,
) {
    let row = wg_id.x;
    let lid = lid_v.x;
    if (row >= pc.d_out) { return; }

    if (lid < pc.d_words) {
        s_x_bits[lid] = x_bits[lid];
    }
    workgroupBarrier();

    if (lid == 0u) {
        var acc : i32 = 0;
        let row_base = row * pc.d_words;
        for (var w : u32 = 0u; w < pc.d_words; w = w + 1u) {
            let xb = s_x_bits[w];
            let wb = w_bits[row_base + w];
            let wm = w_mask[row_base + w];
            let xnor_match = (~(xb ^ wb)) & wm;
            let pos_cnt = i32(countOneBits(xnor_match));
            let act_cnt = i32(countOneBits(wm));
            acc = acc + ((pos_cnt << 1u) - act_cnt);
        }

        let shift = w_pot_shift[row];
        var scaled_q12 : i32 = 0;
        if (shift >= 0) {
            scaled_q12 = acc << u32(min(shift, 10));
        } else {
            scaled_q12 = acc >> u32(min(-shift, 10));
        }

        var sdm_acc : i32 = 0;
        for (var k : u32 = 0u; k < pc.sdm_k; k = k + 1u) {
            let k_base = k * pc.d_words;
            var ham : i32 = 0;
            for (var w : u32 = 0u; w < pc.d_words; w = w + 1u) {
                ham = ham + i32(countOneBits(~(s_x_bits[w] ^ sdm_keys[k_base + w])));
            }
            let gate = max(0, ham - i32(pc.d_words * 16u));
            if (gate > 0) {
                sdm_acc = sdm_acc + ((sdm_vals[k * pc.d_out + row] * gate) >> 6u);
            }
        }

        let prev_s = state_q12[row];
        let decayed = prev_s - (prev_s >> max(1u, pc.state_decay));
        let next_s = decayed + (scaled_q12 >> 2u) + (sdm_acc >> 3u);
        state_q12[row] = next_s;
        y_q12[row] = next_s;
    }
}
