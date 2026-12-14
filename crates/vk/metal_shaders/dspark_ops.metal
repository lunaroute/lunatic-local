// LMTL_SLOTS: 0, 1, 2, 3, 4, 5, 6, 7, 8
// LMTL_PUSH: 30
// Native Apple Silicon port of `dspark_ops.comp` (DSpark 3-layer block-diffusion drafter + Markov RNN head GPU ops).
// SPEC_0 (id=0): DS_* op selector, dead-code-eliminates the other ops.
#include <metal_stdlib>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 0u
#endif
constexpr constant uint SPEC_OP = SPEC_0;

struct Pc {
    uint a0;
    uint a1;
    uint a2;
    uint a3;
    uint a4;
    uint a5;
    float f0;
    float f1;
};

constant uint DS_CTX_MIX_NORM_Q   = 0u;
constant uint DS_KV_INJECT_ROPE   = 1u;
constant uint DS_RMS_NORM_Q       = 2u;
constant uint DS_QK_NORM_ROPE     = 3u;
constant uint DS_BLOCK_ATTN_Q     = 4u;
constant uint DS_RES_ADD_NORM_Q   = 5u;
constant uint DS_SWIGLU_Q         = 6u;
constant uint DS_RES_ADD          = 7u;
constant uint DS_MARKOV_JOINT     = 8u;
constant uint DS_MARKOV_STATE_UPD = 9u;
constant uint DS_MARKOV_W2_ARGMAX = 10u;
constant uint DS_ARGMAX_REDUCE256 = 11u;

inline float warp_sum(float v) {
    v += simd_shuffle_xor(v, 16u);
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

inline float warp_max(float v) {
    v = max(v, simd_shuffle_xor(v, 16u));
    v = max(v, simd_shuffle_xor(v, 8u));
    v = max(v, simd_shuffle_xor(v, 4u));
    v = max(v, simd_shuffle_xor(v, 2u));
    v = max(v, simd_shuffle_xor(v, 1u));
    return v;
}

// Exact IEEE-754 f32 -> f16 Round-to-Nearest-Even.
inline uint f32_to_f16_rne(float val) {
    uint f = as_type<uint>(val);
    uint sign = (f >> 16u) & 0x8000u;
    int exp = int((f >> 23u) & 0xFFu) - 127 + 15;
    uint mant = f & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) { return sign; }
        mant |= 0x800000u;
        uint shift = uint(14 - exp);
        uint half_bit = 1u << (shift - 1u);
        uint mask = (1u << shift) - 1u;
        uint h = mant >> shift;
        uint rem = mant & mask;
        if (rem > half_bit || (rem == half_bit && (h & 1u) != 0u)) { h += 1u; }
        return sign | h;
    } else if (exp == 0xFF - 127 + 15) {
        return sign | 0x7C00u | ((mant != 0u) ? 0x0200u : 0u);
    } else {
        uint rem = mant & 0x1FFFu;
        uint h = (uint(exp) << 10u) | (mant >> 13u);
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0u)) { h += 1u; }
        if (h >= 0x7C00u) { return sign | 0x7C00u; }
        return sign | h;
    }
}

inline uint pack_f16x2_rne(float a, float b) {
    return f32_to_f16_rne(a) | (f32_to_f16_rne(b) << 16u);
}

inline float2 unpack_bf16x2(uint w) {
    return float2(as_type<float>((w & 0xFFFFu) << 16u), as_type<float>(w & 0xFFFF0000u));
}

// Q8 quantize one warp's 32 values and store to b3i (packed int8x4) + b4f (scale).
inline void warp_quant_store_b3_b4(float val, uint q8_blk_idx, uint sa_idx, uint lane,
                                    device int* b3i, device float* b4f) {
    float amax = warp_max(abs(val));
    float d = amax / 127.0;
    float inv = (amax > 0.0) ? (127.0 / amax) : 0.0;
    int q = clamp(int(round(val * inv)), -127, 127);
    int q1 = simd_shuffle_xor(q, 1u);
    int q2 = simd_shuffle_xor(q, 2u);
    int q3 = simd_shuffle_xor(q1, 2u);
    if ((lane & 3u) == 0u) {
        uint packed = (uint(q) & 0xFFu)
                    | ((uint(q1) & 0xFFu) << 8u)
                    | ((uint(q2) & 0xFFu) << 16u)
                    | ((uint(q3) & 0xFFu) << 24u);
        b3i[q8_blk_idx * 8u + (lane >> 2u)] = int(packed);
    }
    if (lane == 0u) {
        b4f[sa_idx] = d;
    }
}

// Q8 quantize one warp's 32 values and store to b6i (packed int8x4) + b7f (scale).
inline void warp_quant_store_b6_b7(float val, uint q8_blk_idx, uint sa_idx, uint lane,
                                    device int* b6i, device float* b7f) {
    float amax = warp_max(abs(val));
    float d = amax / 127.0;
    float inv = (amax > 0.0) ? (127.0 / amax) : 0.0;
    int q = clamp(int(round(val * inv)), -127, 127);
    int q1 = simd_shuffle_xor(q, 1u);
    int q2 = simd_shuffle_xor(q, 2u);
    int q3 = simd_shuffle_xor(q1, 2u);
    if ((lane & 3u) == 0u) {
        uint packed = (uint(q) & 0xFFu)
                    | ((uint(q1) & 0xFFu) << 8u)
                    | ((uint(q2) & 0xFFu) << 16u)
                    | ((uint(q3) & 0xFFu) << 24u);
        b6i[q8_blk_idx * 8u + (lane >> 2u)] = int(packed);
    }
    if (lane == 0u) {
        b7f[sa_idx] = d;
    }
}

kernel void main0(
    device float* b0f [[buffer(0)]],
    device float* b1f [[buffer(1)]],
    device float* b2f [[buffer(2)]],
    device float* b3f [[buffer(3)]],
    device float* b4f [[buffer(4)]],
    device float* b5f [[buffer(5)]],
    device float* b6f [[buffer(6)]],
    device float* b7f [[buffer(7)]],
    device uint* b8u [[buffer(8)]],
    constant Pc& pc [[buffer(30)]],
    uint3 wg_id [[threadgroup_position_in_grid]],
    uint3 tg_per_grid [[threadgroups_per_grid]],
    uint3 gid [[thread_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]
) {
    device uint* b0u = reinterpret_cast<device uint*>(b0f);
    device uint4* b0u4 = reinterpret_cast<device uint4*>(b0f);
    device uint* b1u = reinterpret_cast<device uint*>(b1f);
    device uint* b2u = reinterpret_cast<device uint*>(b2f);
    device uint2* b2u2 = reinterpret_cast<device uint2*>(b2f);
    device uint* b3u = reinterpret_cast<device uint*>(b3f);
    device uint2* b3u2 = reinterpret_cast<device uint2*>(b3f);
    device int* b3i = reinterpret_cast<device int*>(b3f);
    device uint* b4u = reinterpret_cast<device uint*>(b4f);
    device uint* b5u = reinterpret_cast<device uint*>(b5f);
    device int* b6i = reinterpret_cast<device int*>(b6f);
    device uint* b6u = reinterpret_cast<device uint*>(b6f);
    device uint* b7u = reinterpret_cast<device uint*>(b7f);

    threadgroup float sm[8];
    threadgroup uint  sm_idx[8];
    threadgroup float sm_cap[8];
    threadgroup float sm_lsum[8];
    threadgroup float sh_q[128];
    threadgroup float sh_m[8];
    threadgroup float sh_l[8];
    threadgroup float sh_o[8][128];

    uint lane = t & 31u;
    uint warp = t >> 5u;


    if (SPEC_OP == DS_CTX_MIX_NORM_Q) {
        uint tok_m = wg_id.y;
        uint e = pc.a0;
        uint t_idx = (pc.a2 != 0u) ? (pc.a2 + tok_m) : tok_m;
        float w0 = b1f[0], w1 = b1f[1], w2 = b1f[2], w3 = b1f[3];
        uint tbase = t_idx * 4u * e;
        float ss = 0.0;
        for (uint i = t; i < e; i += 256u) {
            float v = w0 * b0f[tbase + i]
                    + w1 * b0f[tbase + e + i]
                    + w2 * b0f[tbase + 2u * e + i]
                    + w3 * b0f[tbase + 3u * e + i];
            ss += v * v;
        }
        ss = warp_sum(ss);
        if (lane == 0u) { sm[warp] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
        float sc = rsqrt(tot / float(e) + pc.f0);
        if (pc.a1 == 0u) {
            uint ring_slot = (b8u[0] + t_idx) & 15u;
            uint dst = ring_slot * e;
            for (uint i = t; i < e; i += 256u) {
                float v = w0 * b0f[tbase + i]
                        + w1 * b0f[tbase + e + i]
                        + w2 * b0f[tbase + 2u * e + i]
                        + w3 * b0f[tbase + 3u * e + i];
                b5f[dst + i] = v * sc * b2f[i];
            }
        } else {
            uint n_grp = e >> 5u;
            uint g_base = tok_m * n_grp;
            for (uint g = warp; g < n_grp; g += 8u) {
                uint i = g * 32u + lane;
                float v = w0 * b0f[tbase + i]
                        + w1 * b0f[tbase + e + i]
                        + w2 * b0f[tbase + 2u * e + i]
                        + w3 * b0f[tbase + 3u * e + i];
                warp_quant_store_b3_b4(v * sc * b2f[i], g_base + g, g_base + g, lane, b3i, b4f);
            }
        }
        return;
    }

    if (SPEC_OP == DS_KV_INJECT_ROPE) {
        uint h = wg_id.x;
        uint tok_m = wg_id.y;
        uint n_kv = pc.a2;
        uint base = (tok_m * n_kv + h) * 128u;
        uint pos = b8u[0] + tok_m;
        float kv = (t < 128u) ? b0f[base + t] : 0.0;
        float ss = warp_sum(kv * kv);
        if (lane == 0u) { sm[warp] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = sm[0] + sm[1] + sm[2] + sm[3];
        float sc = rsqrt(tot * (1.0 / 128.0) + pc.f0);
        if (t < 128u) { sh_q[t] = kv * sc * b2f[t]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < 64u) {
            float theta = float(pos) * pow(pc.f1, -(2.0 * float(t)) / 128.0);
            float s = sin(theta), c = cos(theta);
            float x0 = sh_q[t], x1 = sh_q[t + 64u];
            sh_q[t]       = x0 * c - x1 * s;
            sh_q[t + 64u] = x0 * s + x1 * c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint row = pos & pc.a0;
        uint kvw2 = n_kv * 64u;
        uint dst = pc.a1 + row * kvw2 + h * 64u;
        if (t < 64u) {
            b3u[dst + t] = pack_f16x2_rne(sh_q[2u * t], sh_q[2u * t + 1u]);
        } else if (t >= 128u && t < 192u) {
            uint j = t - 128u;
            b4u[dst + j] = pack_f16x2_rne(b1f[base + 2u * j], b1f[base + 2u * j + 1u]);
        }
        return;
    }

    if (SPEC_OP == DS_RMS_NORM_Q) {
        uint tok_m = wg_id.y;
        uint src_tok = tok_m + pc.a2;
        uint e = pc.a0;
        uint x_off = src_tok * e;
        float ss = 0.0;
        for (uint i = t; i < e; i += 256u) {
            float v = b0f[x_off + i];
            ss += v * v;
        }
        ss = warp_sum(ss);
        if (lane == 0u) { sm[warp] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
        float sc = rsqrt(tot / float(e) + pc.f0);
        uint n_grp = e >> 5u;
        uint g_base = (tok_m + pc.a3) * n_grp;
        for (uint g = warp; g < n_grp; g += 8u) {
            uint i = g * 32u + lane;
            float y = b0f[x_off + i] * sc * b1f[i];
            if (pc.a1 != 0u) { b2f[x_off + i] = y; }
            warp_quant_store_b3_b4(y, g_base + g, g_base + g, lane, b3i, b4f);
        }
        return;
    }

    if (SPEC_OP == DS_QK_NORM_ROPE) {
        uint wg = wg_id.x;
        uint tok_m = wg_id.y;
        bool is_k = wg >= pc.a0;
        uint h = is_k ? (wg - pc.a0) : wg;
        uint n_h = is_k ? pc.a1 : pc.a0;
        uint base = (tok_m * n_h + h) * 128u;
        uint pos = b8u[0] + tok_m;
        float v = 0.0;
        if (t < 128u) { v = is_k ? b1f[base + t] : b0f[base + t]; }
        float ss = warp_sum(v * v);
        if (lane == 0u) { sm[warp] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = sm[0] + sm[1] + sm[2] + sm[3];
        float sc = rsqrt(tot * (1.0 / 128.0) + pc.f0);
        if (t < 128u) {
            float nw = is_k ? b3f[t] : b2f[t];
            sh_q[t] = v * sc * nw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < 64u) {
            float theta = float(pos) * pow(pc.f1, -(2.0 * float(t)) / 128.0);
            float s = sin(theta), c = cos(theta);
            float x0 = sh_q[t], x1 = sh_q[t + 64u];
            float y0 = x0 * c - x1 * s;
            float y1 = x0 * s + x1 * c;
            if (is_k) {
                b1f[base + t]       = y0;
                b1f[base + t + 64u] = y1;
            } else {
                b0f[base + t]       = y0;
                b0f[base + t + 64u] = y1;
            }
        }
        return;
    }

    if (SPEC_OP == DS_BLOCK_ATTN_Q) {
        uint h = wg_id.x;
        uint tok_m = wg_id.y;
        uint nh = tg_per_grid.x;
        uint gh = tok_m * nh + h;
        uint kvh = h / pc.a4;
        uint n_kv = pc.a3;
        uint kvw4 = n_kv * 32u;
        uint slot_base4 = pc.a2 >> 1u;
        uint kvh4 = kvh * 32u;

        if (t < 128u) { sh_q[t] = b0f[gh * 128u + t] * pc.f0; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float q0 = sh_q[lane * 4u];
        float q1 = sh_q[lane * 4u + 1u];
        float q2 = sh_q[lane * 4u + 2u];
        float q3 = sh_q[lane * 4u + 3u];

        uint anchor_pos = b8u[0];
        uint ctx_start = (anchor_pos + 1u > pc.a1) ? (anchor_pos + 1u - pc.a1) : 0u;
        uint n_ctx = (anchor_pos > ctx_start) ? (anchor_pos - ctx_start) : 0u;
        uint total_k = n_ctx + pc.a5;

        float wm = -3.4e38;
        float wl = 0.0;
        float wo0 = 0.0, wo1 = 0.0, wo2 = 0.0, wo3 = 0.0;

        for (uint idx = warp; idx < total_k; idx += 8u) {
            float k0, k1, k2, k3;
            float v0, v1, v2, v3;
            if (idx < n_ctx) {
                uint row = (ctx_start + idx) & pc.a0;
                uint kv_off = slot_base4 + row * kvw4 + kvh4 + lane;
                uint2 kp2 = b2u2[kv_off];
                float2 k01 = float2(as_type<half2>(kp2.x));
                float2 k23 = float2(as_type<half2>(kp2.y));
                k0 = k01.x; k1 = k01.y; k2 = k23.x; k3 = k23.y;
                uint2 vp2 = b3u2[kv_off];
                float2 v01 = float2(as_type<half2>(vp2.x));
                float2 v23 = float2(as_type<half2>(vp2.y));
                v0 = v01.x; v1 = v01.y; v2 = v23.x; v3 = v23.y;
            } else {
                uint kb = idx - n_ctx;
                uint boff = (kb * n_kv + kvh) * 128u + lane * 4u;
                k0 = b1f[boff]; k1 = b1f[boff + 1u]; k2 = b1f[boff + 2u]; k3 = b1f[boff + 3u];
                v0 = b4f[boff]; v1 = b4f[boff + 1u]; v2 = b4f[boff + 2u]; v3 = b4f[boff + 3u];
            }
            float s = warp_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);
            float m_new = max(wm, s);
            float alpha = (wl > 0.0) ? exp(wm - m_new) : 0.0;
            float beta = exp(s - m_new);
            wl = wl * alpha + beta;
            wm = m_new;
            wo0 = wo0 * alpha + beta * v0;
            wo1 = wo1 * alpha + beta * v1;
            wo2 = wo2 * alpha + beta * v2;
            wo3 = wo3 * alpha + beta * v3;
        }

        if (lane == 0u) { sh_m[warp] = wm; sh_l[warp] = wl; }
        sh_o[warp][lane * 4u]      = wo0;
        sh_o[warp][lane * 4u + 1u] = wo1;
        sh_o[warp][lane * 4u + 2u] = wo2;
        sh_o[warp][lane * 4u + 3u] = wo3;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (t >= 128u) { return; }

        float mx = -3.4e38;
        for (uint w = 0u; w < 8u; ++w) {
            if (sh_l[w] > 0.0) { mx = max(mx, sh_m[w]); }
        }
        float denom = 0.0;
        float gw0 = (sh_l[0] > 0.0) ? exp(sh_m[0] - mx) : 0.0; denom += sh_l[0] * gw0;
        float gw1 = (sh_l[1] > 0.0) ? exp(sh_m[1] - mx) : 0.0; denom += sh_l[1] * gw1;
        float gw2 = (sh_l[2] > 0.0) ? exp(sh_m[2] - mx) : 0.0; denom += sh_l[2] * gw2;
        float gw3 = (sh_l[3] > 0.0) ? exp(sh_m[3] - mx) : 0.0; denom += sh_l[3] * gw3;
        float gw4 = (sh_l[4] > 0.0) ? exp(sh_m[4] - mx) : 0.0; denom += sh_l[4] * gw4;
        float gw5 = (sh_l[5] > 0.0) ? exp(sh_m[5] - mx) : 0.0; denom += sh_l[5] * gw5;
        float gw6 = (sh_l[6] > 0.0) ? exp(sh_m[6] - mx) : 0.0; denom += sh_l[6] * gw6;
        float gw7 = (sh_l[7] > 0.0) ? exp(sh_m[7] - mx) : 0.0; denom += sh_l[7] * gw7;
        float acc = sh_o[0][t] * gw0 + sh_o[1][t] * gw1 + sh_o[2][t] * gw2 + sh_o[3][t] * gw3
                  + sh_o[4][t] * gw4 + sh_o[5][t] * gw5 + sh_o[6][t] * gw6 + sh_o[7][t] * gw7;
        float val = acc / denom;
        uint g = gh * 4u + warp;
        warp_quant_store_b6_b7(val, g, g, lane, b6i, b7f);
        return;
    }

    if (SPEC_OP == DS_RES_ADD_NORM_Q) {
        uint tok_m = wg_id.y;
        uint e = pc.a0;
        uint off = tok_m * e;
        float ss = 0.0;
        for (uint i = t; i < e; i += 256u) {
            float v = b0f[off + i] + b1f[off + i];
            b0f[off + i] = v;
            ss += v * v;
        }
        ss = warp_sum(ss);
        if (lane == 0u) { sm[warp] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
        float sc = rsqrt(tot / float(e) + pc.f0);
        uint n_grp = e >> 5u;
        uint g_base = tok_m * n_grp;
        for (uint g = warp; g < n_grp; g += 8u) {
            uint i = g * 32u + lane;
            float y = b0f[off + i] * sc * b2f[i];
            warp_quant_store_b3_b4(y, g_base + g, g_base + g, lane, b3i, b4f);
        }
        return;
    }

    if (SPEC_OP == DS_SWIGLU_Q) {
        uint g = wg_id.x * 8u + warp;
        uint n_grp = pc.a1;
        if (g >= n_grp) { return; }
        uint tok_m = wg_id.y;
        uint i = tok_m * pc.a0 + g * 32u + lane;
        float gv = b0f[i];
        float uv = b1f[i];
        float val = (gv / (1.0 + exp(-gv))) * uv;
        uint qb = tok_m * n_grp + g;
        warp_quant_store_b3_b4(val, qb, qb, lane, b3i, b4f);
        return;
    }

    if (SPEC_OP == DS_RES_ADD) {
        uint i = gid.x;
        uint e = pc.a0;
        if (i < e) {
            uint idx = wg_id.y * e + i;
            b0f[idx] += b1f[idx];
        }
        return;
    }

    if (SPEC_OP == DS_MARKOV_JOINT) {
        uint row = wg_id.x * 8u + warp;
        if (row >= pc.a0) { return; }
        uint e = pc.a2;
        uint r = pc.a3;
        uint k_pairs = (2u * r + 2u * e) >> 1u;
        uint rbase = row * k_pairs;
        uint h_off = pc.a1 * e;
        uint f_slot = (b8u[0] - 1u) & 15u;
        uint f_off = f_slot * e;
        float acc = 0.0;
        uint p_sw = r;
        if (pc.a4 != 0u) {
            uint half_r = r >> 1u;
            if (pc.a1 > 1u) {
                for (uint p = lane; p < half_r; p += 32u) {
                    float2 w = unpack_bf16x2(b0u[rbase + p]);
                    acc += w.x * b2f[2u * p] + w.y * b2f[2u * p + 1u];
                }
            }
            uint prev_tok = (pc.a1 == 1u) ? b8u[1] : b7u[0];
            if (prev_tok < pc.a5) {
                uint w1_off = prev_tok * half_r;
                for (uint p = lane; p < half_r; p += 32u) {
                    float2 w = unpack_bf16x2(b0u[rbase + half_r + p]);
                    float2 x = unpack_bf16x2(b6u[w1_off + p]);
                    acc += w.x * x.x + w.y * x.y;
                }
            }
        } else {
            for (uint p = lane; p < p_sw; p += 32u) {
                float2 w = unpack_bf16x2(b0u[rbase + p]);
                acc += w.x * b2f[2u * p] + w.y * b2f[2u * p + 1u];
            }
        }
        uint p_e = e >> 1u;
        for (uint p = lane; p < p_e; p += 32u) {
            float2 w = unpack_bf16x2(b0u[rbase + p_sw + p]);
            acc += w.x * b3f[h_off + 2u * p] + w.y * b3f[h_off + 2u * p + 1u];
        }
        for (uint p = lane; p < p_e; p += 32u) {
            float2 w = unpack_bf16x2(b0u[rbase + p_sw + p_e + p]);
            acc += w.x * b4f[f_off + 2u * p] + w.y * b4f[f_off + 2u * p + 1u];
        }
        acc = warp_sum(acc);
        if (lane == 0u) { b5f[row] = acc + b1f[row]; }
        return;
    }

    if (SPEC_OP == DS_MARKOV_STATE_UPD) {
        uint r = pc.a0;
        if (t < r) {
            float gate = 1.0 / (1.0 + exp(-b0f[t]));
            float cand = tanh(b0f[r + t]);
            float st = (pc.a1 == 1u) ? 0.0 : b2f[t];
            b2f[t] = cand + gate * (st - cand);
            b5f[t] = tanh(b0f[2u * r + t]);
        }
        return;
    }

    if (SPEC_OP == DS_MARKOV_W2_ARGMAX) {
        uint n_vocab = pc.a0;
        uint base_off = pc.a1;
        float cap = pc.f0;
        float inv_cap = (cap > 0.0) ? (1.0 / cap) : 0.0;
        uint m_off = lane * 8u;
        float m0 = b2f[m_off],      m1 = b2f[m_off + 1u], m2 = b2f[m_off + 2u], m3 = b2f[m_off + 3u];
        float m4 = b2f[m_off + 4u], m5 = b2f[m_off + 5u], m6 = b2f[m_off + 6u], m7 = b2f[m_off + 7u];

        float best = -3.4e38;
        float best_cap = -3.4e38;
        float lsum = 0.0;
        uint bi = 0u;
        uint stride = tg_per_grid.x * 8u;
        for (uint row = wg_id.x * 8u + warp; row < n_vocab; row += stride) {
            uint4 w4 = b0u4[row * 32u + lane];
            float2 w01 = unpack_bf16x2(w4.x);
            float2 w23 = unpack_bf16x2(w4.y);
            float2 w45 = unpack_bf16x2(w4.z);
            float2 w67 = unpack_bf16x2(w4.w);
            float dot = w01.x * m0 + w01.y * m1 + w23.x * m2 + w23.y * m3
                      + w45.x * m4 + w45.y * m5 + w67.x * m6 + w67.y * m7;
            dot = warp_sum(dot);
            if (lane == 0u) {
                float v = b3f[base_off + row] + dot + b1f[row];
                if (v > best) {
                    float vc = (cap > 0.0) ? (cap * tanh(v * inv_cap)) : v;
                    lsum = (lsum > 0.0) ? (lsum * exp(best_cap - vc) + 1.0) : 1.0;
                    best = v;
                    best_cap = vc;
                    bi = row;
                } else if (v > best - 30.0) {
                    float vc = (cap > 0.0) ? (cap * tanh(v * inv_cap)) : v;
                    if (vc > best_cap - 14.0) {
                        lsum += exp(vc - best_cap);
                    }
                }
            }
        }
        if (lane == 0u) {
            sm[warp] = best;
            sm_idx[warp] = bi;
            sm_cap[warp] = best_cap;
            sm_lsum[warp] = lsum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0u) {
            float gb = sm[0]; uint gi = sm_idx[0]; float gcap = sm_cap[0];
            for (uint w = 1u; w < 8u; ++w) {
                if (sm[w] > gb || (sm[w] == gb && sm_idx[w] < gi)) {
                    gb = sm[w]; gi = sm_idx[w]; gcap = sm_cap[w];
                }
            }
            float glsum = 0.0;
            for (uint w = 0u; w < 8u; ++w) {
                if (sm_lsum[w] > 0.0 && sm_cap[w] > gcap - 14.0) {
                    glsum += sm_lsum[w] * exp(sm_cap[w] - gcap);
                }
            }
            b4f[wg_id.x] = gb;
            b5u[wg_id.x] = gi;
            b6f[wg_id.x] = gcap;
            b7f[wg_id.x] = glsum;
        }
        return;
    }

    if (SPEC_OP == DS_ARGMAX_REDUCE256) {
        float v = (t < pc.a0) ? b4f[t] : -3.4e38;
        uint idx = (t < pc.a0) ? b5u[t] : 0xFFFFFFFFu;
        float vc = (t < pc.a0) ? b6f[t] : -3.4e38;
        float vl = (t < pc.a0) ? b7f[t] : 0.0;
        float wb = warp_max(v);
        uint win = (v == wb) ? idx : 0xFFFFFFFFu;
        win = min(win, simd_shuffle_xor(win, 16u));
        win = min(win, simd_shuffle_xor(win, 8u));
        win = min(win, simd_shuffle_xor(win, 4u));
        win = min(win, simd_shuffle_xor(win, 2u));
        win = min(win, simd_shuffle_xor(win, 1u));
        float wcap = warp_max(vc);
        if (lane == 0u) { sm[warp] = wb; sm_idx[warp] = win; sm_cap[warp] = wcap; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gb = sm[0]; uint gi = sm_idx[0]; float gcap = sm_cap[0];
        for (uint w = 1u; w < 8u; ++w) {
            if (sm[w] > gb || (sm[w] == gb && sm_idx[w] < gi)) { gb = sm[w]; gi = sm_idx[w]; }
            gcap = max(gcap, sm_cap[w]);
        }
        float contrib = (vl > 0.0 && vc > gcap - 14.0) ? (vl * exp(vc - gcap)) : 0.0;
        float wsum = warp_sum(contrib);
        if (lane == 0u) { sm_lsum[warp] = wsum; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0u) {
            float tot = sm_lsum[0] + sm_lsum[1] + sm_lsum[2] + sm_lsum[3]
                      + sm_lsum[4] + sm_lsum[5] + sm_lsum[6] + sm_lsum[7];
            float p_top1 = (tot > 0.0) ? (1.0 / tot) : 0.0;
            uint pb = as_type<uint>(p_top1);
            b0u[0] = gi;
            b0u[1] = pb;
            b0u[2u + pc.a1] = gi;
            b0u[10u + pc.a1] = pb;
        }
        return;
    }
}
