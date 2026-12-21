// LMTL_SLOTS: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9
// LMTL_PUSH: 30
// Native Apple Silicon port of `ink_kv_prep.comp` (fused K/V short conv + K L2-clip + V unit-RMSNorm + f16 KV-cache append).
// Replaces 5 dispatches + 2 full pipeline barriers per layer (240 dispatches + 96 barriers -> 48!).
// Dispatch: (2 * n_kv, 1, 1) = (16, 1, 1), local_size_x = 128 (1 WG per K/V head, hd = 128).
#include <metal_stdlib>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 1u
#endif
constexpr constant uint BATCH_M = SPEC_0;

struct Pc {
    uint k_st_off;    // float offset into conv_state for K
    uint v_st_off;    // float offset into conv_state for V
    uint has_dyn;     // 0 = static (SWA), 1 = dynamic (full)
    uint ring_mask;   // ring_len - 1
    uint slot_base;   // u32 offset into K/V cache
    uint n_kv;        // 8
    float conv_sc;    // 1/sqrt(5) or 1/sqrt(9)
    float qk_clip;    // 22.627417
    float eps;        // 1e-6
    uint snap_stride; // when BATCH_M > 1, float stride per conv_snap slot inside st[]
};

struct Fr {
    uint pos;
    float tau;
};

// Exact IEEE-754 f32 -> f16 Round-to-Nearest-Even.
inline uint f32_to_f16_rne(float x) {
    uint b = as_type<uint>(x);
    uint sign = (b >> 16u) & 0x8000u;
    uint mag = b & 0x7FFFFFFFu;
    if (mag >= 0x47800000u) {
        return sign | ((mag > 0x7F800000u) ? 0x7E00u : 0x7C00u);
    }
    if (mag < 0x38800000u) {
        int shift = 126 - int(mag >> 23u);
        if (shift > 24) { return sign; }
        uint mant = (mag & 0x007FFFFFu) | 0x00800000u;
        uint half_ulp = 1u << (shift - 1);
        uint rem = mant & ((1u << shift) - 1u);
        uint res = mant >> shift;
        if (rem > half_ulp || (rem == half_ulp && (res & 1u) != 0u)) { res += 1u; }
        return sign | res;
    }
    return sign | (((mag - 0x38000000u) + 0x0FFFu + ((mag >> 13u) & 1u)) >> 13u);
}

inline uint pack_f16x2_rne(float a, float b) {
    return f32_to_f16_rne(a) | (f32_to_f16_rne(b) << 16u);
}

inline float warp_sum(float v) {
    v += simd_shuffle_xor(v, 16u);
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

kernel void main0(
    device const float* k_raw [[buffer(0)]],
    device const float* v_raw [[buffer(1)]],
    device const float* k_cw [[buffer(2)]],
    device const float* v_cw [[buffer(3)]],
    device const float* k_dyn [[buffer(4)]],
    device const float* v_dyn [[buffer(5)]],
    device float* st [[buffer(6)]],
    device uint* k_cache [[buffer(7)]],
    device uint* v_cache [[buffer(8)]],
    device const uint* fu [[buffer(9)]],
    constant Pc& pc [[buffer(30)]],
    uint wg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]
) {
    device const Fr* frame = reinterpret_cast<device const Fr*>(fu);

    threadgroup float sm[4]; // 4 warps of 32 = 128 threads

    uint lane = t & 31u;
    uint warp = t >> 5u;
    uint n_kv = pc.n_kv & 0xFFu;
    uint seq_kv_u32 = (pc.n_kv >> 8u) << 16u;
    bool has_dyn = (pc.has_dyn & 1u) != 0u;
    bool multi_seq = (pc.has_dyn & 2u) != 0u;
    bool is_seg = (pc.has_dyn & 4u) != 0u;

    bool is_v = wg >= n_kv;
    uint h = is_v ? (wg - n_kv) : wg;
    uint c = h * 128u + t;

    uint so = (is_v ? pc.v_st_off : pc.k_st_off) + c * 3u;
    float p0 = multi_seq ? 0.0 : st[so];
    float p1 = multi_seq ? 0.0 : st[so + 1u];
    float p2 = multi_seq ? 0.0 : st[so + 2u];
    float x0 = p0;
    float x1 = p1;
    float x2 = p2;
    uint kv_dim = n_kv * 128u;
    uint wo = c * 4u;
    uint kvw2 = n_kv * 64u;

    uint n_tok = (BATCH_M == 0u) ? (pc.snap_stride & 0xFFFFu) : BATCH_M;
    uint dyn_snap = (BATCH_M == 0u) ? ((pc.snap_stride >> 16u) * 64u) : pc.snap_stride;
    for (uint m = 0u; m < n_tok; ++m) {
        uint seq_id = 0u;
        uint st_m = 0u;
        if (multi_seq) {
            seq_id = fu[4096u + m];
            st_m = (1u + seq_id) * dyn_snap + so;
            x0 = st[st_m];
            x1 = st[st_m + 1u];
            x2 = st[st_m + 2u];
        } else if (is_seg && fu[2048u + m] == 0u) {
            x0 = p0;
            x1 = p1;
            x2 = p2;
        }
        uint cm = m * kv_dim + c;
        float x3 = is_v ? v_raw[cm] : k_raw[cm];
        float y;
        if (is_v) {
            y = x0 * v_cw[wo] + x1 * v_cw[wo + 1u] + x2 * v_cw[wo + 2u] + x3 * v_cw[wo + 3u];
            if (has_dyn) {
                uint d0 = (m * n_kv + h) * 4u;
                y += x3 * v_dyn[d0] + x2 * v_dyn[d0 + 1u] + x1 * v_dyn[d0 + 2u] + x0 * v_dyn[d0 + 3u];
            }
        } else {
            y = x0 * k_cw[wo] + x1 * k_cw[wo + 1u] + x2 * k_cw[wo + 2u] + x3 * k_cw[wo + 3u];
            if (has_dyn) {
                uint d0 = (m * n_kv + h) * 4u;
                y += x3 * k_dyn[d0] + x2 * k_dyn[d0 + 1u] + x1 * k_dyn[d0 + 2u] + x0 * k_dyn[d0 + 3u];
            }
        }
        x0 = x1;
        x1 = x2;
        x2 = x3;
        if (multi_seq) {
            st[st_m]      = x0;
            st[st_m + 1u] = x1;
            st[st_m + 2u] = x2;
        } else if (!is_seg && dyn_snap != 0u) {
            uint dst_so = (m + 1u) * dyn_snap + so;
            st[dst_so]      = x0;
            st[dst_so + 1u] = x1;
            st[dst_so + 2u] = x2;
        }

        float v = (x3 + y) * pc.conv_sc;
        float ss = warp_sum(v * v);
        if (lane == 0u) { sm[warp] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = sm[0] + sm[1] + sm[2] + sm[3];

        float scale = is_v
            ? rsqrt(tot * (1.0 / 128.0) + pc.eps)
            : (pc.qk_clip / max(sqrt(tot), pc.qk_clip));
        float out_v = v * scale;

        float pair_hi = simd_shuffle_xor(out_v, 1u);
        if ((t & 1u) == 0u) {
            uint pos_m = multi_seq ? fu[2048u + m] : (frame->pos + m);
            uint sbase = multi_seq ? (pc.slot_base + seq_id * seq_kv_u32) : pc.slot_base;
            uint row = pos_m & pc.ring_mask;
            uint dst = sbase + row * kvw2 + h * 64u + (t >> 1u);
            uint packed = pack_f16x2_rne(out_v, pair_hi);
            if (is_v) {
                v_cache[dst] = packed;
            } else {
                k_cache[dst] = packed;
            }
        }
        if (BATCH_M != 1u) { threadgroup_barrier(mem_flags::mem_threadgroup); }
    }
    if (!multi_seq && !is_seg && dyn_snap == 0u) {
        st[so]      = x0;
        st[so + 1u] = x1;
        st[so + 2u] = x2;
    }
}
