// LMTL_SLOTS: 0, 1, 2, 3, 4, 5
// LMTL_PUSH: 30
// Native Apple Silicon port of `ink_ops.comp` (Inkling 2 Mini fused ops).
// SPEC_0 (id=0): when < 255, dead-code-eliminates all other ops.
// SPEC_1 (id=1): BATCH_M — 1 = single-token fast path; >1 = batched verify/prefill.
#include <metal_stdlib>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 255u
#endif
#ifndef SPEC_1
#define SPEC_1 1u
#endif
#ifndef SPEC_2
#define SPEC_2 0u
#endif
constexpr constant uint SPEC_OP = SPEC_0;
constexpr constant uint BATCH_M = SPEC_1;

struct Pc {
    uint op;
    uint a0;
    uint a1;
    uint a2;
    uint a3;
    uint a4;
    float f0;
    float f1;
};

constant uint OP_RMS_NORM_W_QUANT  = 0u;
constant uint OP_DEPTH_MIX         = 1u;
constant uint OP_LOOP_PRE          = 2u;
constant uint OP_GEMV_F32          = 3u;
constant uint OP_LOOP_CTRL_UP      = 4u;
constant uint OP_SHORT_CONV        = 5u;
constant uint OP_L2_CLIP           = 6u;
constant uint OP_HEAD_RMS_UNIT     = 7u;
constant uint OP_SIGMOID_MUL_QUANT = 8u;
constant uint OP_ROUTER_TOP8       = 9u;
constant uint OP_SITU_QUANT        = 10u;
constant uint OP_PUSH_NORM         = 11u;
constant uint OP_SOFTCAP_ARGMAX    = 12u;
constant uint OP_COPY_F32          = 13u;
constant uint OP_ARGMAX_REDUCE     = 14u;
constant uint OP_DEPTH_MIX_NORM_Q  = 15u;
constant uint OP_ROUTER_DEDUP      = 16u;
constant uint OP_MOE_GROUP         = 17u;

inline float warp_sum(float v) {
    v += simd_shuffle_xor(v, 16u);
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

inline float ink_tanh(float x) {
    float a = abs(x), e = exp(-2.0f * a);
    return (x >= 0.0f) ? ((1.0f - e) / (1.0f + e)) : ((e - 1.0f) / (1.0f + e));
}
inline float ink_sigmoid(float x) {
    float a = abs(x), e = exp(-a);
    float r = e / (1.0f + e);
    return (x >= 0.0f) ? (1.0f - r) : r;
}
inline float warp_max(float v) {
    v = max(v, simd_shuffle_xor(v, 16u));
    v = max(v, simd_shuffle_xor(v, 8u));
    v = max(v, simd_shuffle_xor(v, 4u));
    v = max(v, simd_shuffle_xor(v, 2u));
    v = max(v, simd_shuffle_xor(v, 1u));
    return v;
}

// Q8 quantize one warp's 32 values and store to b3i (packed int8x4) + b4f (scale).
// Mirrors `warp_quant_store_b3_b4` in the GLSL source.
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

kernel void main0(
    device float* b0f [[buffer(0)]],
    device float* b1f [[buffer(1)]],
    device float* b2f [[buffer(2)]],
    device float* b3f [[buffer(3)]],
    device float* b4f [[buffer(4)]],
    device float* b5f [[buffer(5)]],
    constant Pc& pc [[buffer(30)]],
    uint3 wg_id [[threadgroup_position_in_grid]],
    uint3 tg_per_grid [[threadgroups_per_grid]],
    uint3 gid [[thread_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]
) {
    device const float4* b0v4 = reinterpret_cast<device const float4*>(b0f);
    device const float4* b1v4 = reinterpret_cast<device const float4*>(b1f);
    device const float4* b2v4 = reinterpret_cast<device const float4*>(b2f);
    device uint* b0u = reinterpret_cast<device uint*>(b0f);
    device uint* b1u = reinterpret_cast<device uint*>(b1f);
    device uint* b2u = reinterpret_cast<device uint*>(b2f);
    device uint* b3u = reinterpret_cast<device uint*>(b3f);
    device uint* b4u = reinterpret_cast<device uint*>(b4f);
    device int* b3i = reinterpret_cast<device int*>(b3f);

    threadgroup float sm[8];
    threadgroup float sm_mix[8][6];
    threadgroup uint  sm_idx[8];
    threadgroup int   sm_eid[128];
    threadgroup atomic_uint sm_cnt[128];
    threadgroup atomic_uint sm_off[128];
    threadgroup float sh_f32_w[1088];
    threadgroup float sh_f32_u[1088];
    threadgroup float sh_f32_x[1088];

    uint lane = t & 31u;
    uint warp = t >> 5u;
    uint op = (SPEC_OP < 255u) ? SPEC_OP : pc.op;

    if (op == OP_RMS_NORM_W_QUANT) {
        uint tok_m = wg_id.y;
        uint n = pc.a1;
        uint x_stride = (pc.a3 != 0u) ? pc.a3 : n;
        uint x_off = tok_m * x_stride + pc.a0;
        float ss = 0.0;
        for (uint i = t; i < n; i += 256u) {
            float v = b0f[x_off + i];
            ss += v * v;
        }
        ss = warp_sum(ss);
        if (lane == 0u) { sm[warp] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
        float sc = rsqrt(tot / float(n) + pc.f0);
        uint n_grp = n >> 5u;
        uint y_base = tok_m * n;
        uint g_base = tok_m * n_grp;
        for (uint g = warp; g < n_grp; g += 8u) {
            uint i = g * 32u + lane;
            float y = b0f[x_off + i] * sc * b1f[i];
            if (pc.a2 != 0u) { b2f[y_base + i] = y; }
            warp_quant_store_b3_b4(y, g_base + g, g_base + g, lane, b3i, b4f);
        }
        return;
    }

    if (op == OP_DEPTH_MIX || op == OP_DEPTH_MIX_NORM_Q) {
        uint q = wg_id.x;
        uint tok_m = wg_id.y;
        uint nq_wg = tg_per_grid.x;
        uint nb = pc.a1;
        uint bstart = pc.a2;
        uint qbase = q * 2304u;
        uint blk_tok_base = tok_m * 6u * 2304u;
        uint cur_tok_base = tok_m * 2304u;
        uint i0 = t,         i1 = t + 256u,  i2 = t + 512u,
             i3 = t + 768u,  i4 = t + 1024u, i5 = t + 1280u,
             i6 = t + 1536u, i7 = t + 1792u, i8 = t + 2048u;
        float r0 = b1f[cur_tok_base+i0], r1 = b1f[cur_tok_base+i1], r2 = b1f[cur_tok_base+i2],
              r3 = b1f[cur_tok_base+i3], r4 = b1f[cur_tok_base+i4], r5 = b1f[cur_tok_base+i5],
              r6 = b1f[cur_tok_base+i6], r7 = b1f[cur_tok_base+i7], r8 = b1f[cur_tok_base+i8];
        float q0 = b2f[qbase + i0], q1 = b2f[qbase + i1], q2 = b2f[qbase + i2],
              q3 = b2f[qbase + i3], q4 = b2f[qbase + i4], q5 = b2f[qbase + i5],
              q6 = b2f[qbase + i6], q7 = b2f[qbase + i7], q8 = b2f[qbase + i8];
        float cur_ss = r0*r0 + r1*r1 + r2*r2 + r3*r3 + r4*r4 + r5*r5 + r6*r6 + r7*r7 + r8*r8;
        float cur_dot = r0*q0 + r1*q1 + r2*q2 + r3*q3 + r4*q4 + r5*q5 + r6*q6 + r7*q7 + r8*q8;
        float d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
        float k0_0 = 0.0, k0_1 = 0.0, k0_2 = 0.0, k0_3 = 0.0, k0_4 = 0.0, k0_5 = 0.0, k0_6 = 0.0, k0_7 = 0.0, k0_8 = 0.0;
        float k1_0 = 0.0, k1_1 = 0.0, k1_2 = 0.0, k1_3 = 0.0, k1_4 = 0.0, k1_5 = 0.0, k1_6 = 0.0, k1_7 = 0.0, k1_8 = 0.0;
        float k2_0 = 0.0, k2_1 = 0.0, k2_2 = 0.0, k2_3 = 0.0, k2_4 = 0.0, k2_5 = 0.0, k2_6 = 0.0, k2_7 = 0.0, k2_8 = 0.0;
        float k3_0 = 0.0, k3_1 = 0.0, k3_2 = 0.0, k3_3 = 0.0, k3_4 = 0.0, k3_5 = 0.0, k3_6 = 0.0, k3_7 = 0.0, k3_8 = 0.0;
        if (nb >= 1u) {
            uint b = blk_tok_base + bstart * 2304u;
            k0_0 = b0f[b+i0]; k0_1 = b0f[b+i1]; k0_2 = b0f[b+i2];
            k0_3 = b0f[b+i3]; k0_4 = b0f[b+i4]; k0_5 = b0f[b+i5];
            k0_6 = b0f[b+i6]; k0_7 = b0f[b+i7]; k0_8 = b0f[b+i8];
            d0 = k0_0*q0 + k0_1*q1 + k0_2*q2 + k0_3*q3 + k0_4*q4 + k0_5*q5 + k0_6*q6 + k0_7*q7 + k0_8*q8;
        }
        if (nb >= 2u) {
            uint b = blk_tok_base + (bstart + 1u) * 2304u;
            k1_0 = b0f[b+i0]; k1_1 = b0f[b+i1]; k1_2 = b0f[b+i2];
            k1_3 = b0f[b+i3]; k1_4 = b0f[b+i4]; k1_5 = b0f[b+i5];
            k1_6 = b0f[b+i6]; k1_7 = b0f[b+i7]; k1_8 = b0f[b+i8];
            d1 = k1_0*q0 + k1_1*q1 + k1_2*q2 + k1_3*q3 + k1_4*q4 + k1_5*q5 + k1_6*q6 + k1_7*q7 + k1_8*q8;
        }
        if (nb >= 3u) {
            uint b = blk_tok_base + (bstart + 2u) * 2304u;
            k2_0 = b0f[b+i0]; k2_1 = b0f[b+i1]; k2_2 = b0f[b+i2];
            k2_3 = b0f[b+i3]; k2_4 = b0f[b+i4]; k2_5 = b0f[b+i5];
            k2_6 = b0f[b+i6]; k2_7 = b0f[b+i7]; k2_8 = b0f[b+i8];
            d2 = k2_0*q0 + k2_1*q1 + k2_2*q2 + k2_3*q3 + k2_4*q4 + k2_5*q5 + k2_6*q6 + k2_7*q7 + k2_8*q8;
        }
        if (nb >= 4u) {
            uint b = blk_tok_base + (bstart + 3u) * 2304u;
            k3_0 = b0f[b+i0]; k3_1 = b0f[b+i1]; k3_2 = b0f[b+i2];
            k3_3 = b0f[b+i3]; k3_4 = b0f[b+i4]; k3_5 = b0f[b+i5];
            k3_6 = b0f[b+i6]; k3_7 = b0f[b+i7]; k3_8 = b0f[b+i8];
            d3 = k3_0*q0 + k3_1*q1 + k3_2*q2 + k3_3*q3 + k3_4*q4 + k3_5*q5 + k3_6*q6 + k3_7*q7 + k3_8*q8;
        }
        d0 = warp_sum(d0); d1 = warp_sum(d1); d2 = warp_sum(d2); d3 = warp_sum(d3);
        cur_dot = warp_sum(cur_dot); cur_ss = warp_sum(cur_ss);
        if (lane == 0u) {
            sm_mix[warp][0] = d0; sm_mix[warp][1] = d1; sm_mix[warp][2] = d2; sm_mix[warp][3] = d3;
            sm_mix[warp][4] = cur_dot; sm_mix[warp][5] = cur_ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gd0 = 0.0, gd1 = 0.0, gd2 = 0.0, gd3 = 0.0, gcd = 0.0, gcs = 0.0;
        for (uint w = 0u; w < 8u; ++w) {
            gd0 += sm_mix[w][0]; gd1 += sm_mix[w][1]; gd2 += sm_mix[w][2]; gd3 += sm_mix[w][3];
            gcd += sm_mix[w][4]; gcs += sm_mix[w][5];
        }
        float sc = rsqrt(gcs * (1.0 / 2304.0) + pc.f0);
        float s_cur = gcd * sc * pc.f1;
        gd0 *= pc.f1; gd1 *= pc.f1; gd2 *= pc.f1; gd3 *= pc.f1;
        float mx = s_cur;
        if (nb >= 1u) { mx = max(mx, gd0); }
        if (nb >= 2u) { mx = max(mx, gd1); }
        if (nb >= 3u) { mx = max(mx, gd2); }
        if (nb >= 4u) { mx = max(mx, gd3); }
        float p_cur = exp(s_cur - mx);
        float p0 = (nb >= 1u) ? exp(gd0 - mx) : 0.0;
        float p1 = (nb >= 2u) ? exp(gd1 - mx) : 0.0;
        float p2 = (nb >= 3u) ? exp(gd2 - mx) : 0.0;
        float p3 = (nb >= 4u) ? exp(gd3 - mx) : 0.0;
        float inv_sum = 1.0 / (p_cur + p0 + p1 + p2 + p3);
        p0 *= inv_sum; p1 *= inv_sum; p2 *= inv_sum; p3 *= inv_sum;
        float pc_sc = p_cur * inv_sum * sc;

        if (q == 0u && pc.a3 < 16u) {
            uint dst = blk_tok_base + pc.a3 * 2304u;
            if (op == OP_DEPTH_MIX) {
                b4f[dst+i0] = r0*sc; b4f[dst+i1] = r1*sc; b4f[dst+i2] = r2*sc;
                b4f[dst+i3] = r3*sc; b4f[dst+i4] = r4*sc; b4f[dst+i5] = r5*sc;
                b4f[dst+i6] = r6*sc; b4f[dst+i7] = r7*sc; b4f[dst+i8] = r8*sc;
            } else {
                b0f[dst+i0] = r0*sc; b0f[dst+i1] = r1*sc; b0f[dst+i2] = r2*sc;
                b0f[dst+i3] = r3*sc; b0f[dst+i4] = r4*sc; b0f[dst+i5] = r5*sc;
                b0f[dst+i6] = r6*sc; b0f[dst+i7] = r7*sc; b0f[dst+i8] = r8*sc;
            }
        }
        float o0 = pc_sc*r0, o1 = pc_sc*r1, o2 = pc_sc*r2,
              o3 = pc_sc*r3, o4 = pc_sc*r4, o5 = pc_sc*r5,
              o6 = pc_sc*r6, o7 = pc_sc*r7, o8 = pc_sc*r8;
        if (nb >= 1u) {
            o0 += p0*k0_0; o1 += p0*k0_1; o2 += p0*k0_2;
            o3 += p0*k0_3; o4 += p0*k0_4; o5 += p0*k0_5;
            o6 += p0*k0_6; o7 += p0*k0_7; o8 += p0*k0_8;
        }
        if (nb >= 2u) {
            o0 += p1*k1_0; o1 += p1*k1_1; o2 += p1*k1_2;
            o3 += p1*k1_3; o4 += p1*k1_4; o5 += p1*k1_5;
            o6 += p1*k1_6; o7 += p1*k1_7; o8 += p1*k1_8;
        }
        if (nb >= 3u) {
            o0 += p2*k2_0; o1 += p2*k2_1; o2 += p2*k2_2;
            o3 += p2*k2_3; o4 += p2*k2_4; o5 += p2*k2_5;
            o6 += p2*k2_6; o7 += p2*k2_7; o8 += p2*k2_8;
        }
        if (nb >= 4u) {
            o0 += p3*k3_0; o1 += p3*k3_1; o2 += p3*k3_2;
            o3 += p3*k3_3; o4 += p3*k3_4; o5 += p3*k3_5;
            o6 += p3*k3_6; o7 += p3*k3_7; o8 += p3*k3_8;
        }
        uint out_q = tok_m * nq_wg + q;
        uint out_base = out_q * 2304u;
        if (op == OP_DEPTH_MIX) {
            b3f[out_base+i0] = o0; b3f[out_base+i1] = o1; b3f[out_base+i2] = o2;
            b3f[out_base+i3] = o3; b3f[out_base+i4] = o4; b3f[out_base+i5] = o5;
            b3f[out_base+i6] = o6; b3f[out_base+i7] = o7; b3f[out_base+i8] = o8;
            if (pc.a4 != 0u) {
                float oss = o0*o0 + o1*o1 + o2*o2 + o3*o3 + o4*o4 + o5*o5 + o6*o6 + o7*o7 + o8*o8;
                oss = warp_sum(oss);
                if (lane == 0u) { sm[warp] = oss; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float otot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
                float osc = rsqrt(otot * (1.0 / 2304.0) + pc.f0);
                float n0 = o0*osc, n1 = o1*osc, n2 = o2*osc, n3 = o3*osc, n4 = o4*osc,
                      n5 = o5*osc, n6 = o6*osc, n7 = o7*osc, n8 = o8*osc;
                uint cin_tok = tok_m * 8u * 2304u;
                if (pc.a4 == 2u) {
                    for (uint s = 0u; s < 3u; ++s) {
                        uint db = cin_tok + (s * 2u) * 2304u;
                        b5f[db+i0] = n0; b5f[db+i1] = n1; b5f[db+i2] = n2;
                        b5f[db+i3] = n3; b5f[db+i4] = n4; b5f[db+i5] = n5;
                        b5f[db+i6] = n6; b5f[db+i7] = n7; b5f[db+i8] = n8;
                    }
                } else {
                    uint slot = (pc.a4 == 1u) ? (q * 2u + 1u) : ((pc.a4 == 3u) ? (q * 2u) : 6u);
                    uint db = cin_tok + slot * 2304u;
                    b5f[db+i0] = n0; b5f[db+i1] = n1; b5f[db+i2] = n2;
                    b5f[db+i3] = n3; b5f[db+i4] = n4; b5f[db+i5] = n5;
                    b5f[db+i6] = n6; b5f[db+i7] = n7; b5f[db+i8] = n8;
                }
            }
        } else {
            float oss = o0*o0 + o1*o1 + o2*o2 + o3*o3 + o4*o4 + o5*o5 + o6*o6 + o7*o7 + o8*o8;
            oss = warp_sum(oss);
            if (lane == 0u) { sm[warp] = oss; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float otot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
            float osc = rsqrt(otot * (1.0 / 2304.0) + pc.f0);
            uint nw = pc.a4 + qbase;
            uint gb = out_q * 72u + warp;
            float y0 = o0 * osc * b2f[nw + i0]; b5f[out_base + i0] = y0; warp_quant_store_b3_b4(y0, gb,       gb, lane, b3i, b4f);
            float y1 = o1 * osc * b2f[nw + i1]; b5f[out_base + i1] = y1; warp_quant_store_b3_b4(y1, gb +  8u, gb +  8u, lane, b3i, b4f);
            float y2 = o2 * osc * b2f[nw + i2]; b5f[out_base + i2] = y2; warp_quant_store_b3_b4(y2, gb + 16u, gb + 16u, lane, b3i, b4f);
            float y3 = o3 * osc * b2f[nw + i3]; b5f[out_base + i3] = y3; warp_quant_store_b3_b4(y3, gb + 24u, gb + 24u, lane, b3i, b4f);
            float y4 = o4 * osc * b2f[nw + i4]; b5f[out_base + i4] = y4; warp_quant_store_b3_b4(y4, gb + 32u, gb + 32u, lane, b3i, b4f);
            float y5 = o5 * osc * b2f[nw + i5]; b5f[out_base + i5] = y5; warp_quant_store_b3_b4(y5, gb + 40u, gb + 40u, lane, b3i, b4f);
            float y6 = o6 * osc * b2f[nw + i6]; b5f[out_base + i6] = y6; warp_quant_store_b3_b4(y6, gb + 48u, gb + 48u, lane, b3i, b4f);
            float y7 = o7 * osc * b2f[nw + i7]; b5f[out_base + i7] = y7; warp_quant_store_b3_b4(y7, gb + 56u, gb + 56u, lane, b3i, b4f);
            float y8 = o8 * osc * b2f[nw + i8]; b5f[out_base + i8] = y8; warp_quant_store_b3_b4(y8, gb + 64u, gb + 64u, lane, b3i, b4f);
        }
        return;
    }

    if (op == OP_LOOP_PRE) {
        uint wg = wg_id.x;
        uint n = pc.a2;
        uint off = (wg == 0u) ? pc.a0 : pc.a1;
        float ss = 0.0;
        for (uint i = t; i < n; i += 256u) {
            float v = (wg == 0u) ? b0f[off + i] : b1f[off + i];
            ss += v * v;
        }
        ss = warp_sum(ss);
        if (lane == 0u) { sm[warp] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
        float sc = rsqrt(tot / float(n) + pc.f0);
        uint dst_off = pc.a3 + wg * n;
        for (uint i = t; i < n; i += 256u) {
            float v = (wg == 0u) ? b0f[off + i] : b1f[off + i];
            b2f[dst_off + i] = v * sc;
        }
        return;
    }

    if (op == OP_GEMV_F32) {
        uint k4 = pc.a1 >> 2u;
        uint x_stride4 = ((pc.a4 != 0u) ? pc.a4 : pc.a1) >> 2u;
        uint xbase0 = pc.a2 >> 2u;
        if (BATCH_M == 0u) {
            // Tiled 64x64x16 F32 GEMM (16x16 threads, 4x4 outputs/thread, 64x weight reuse + L2 swizzle!)
            uint n_rows = pc.a0;
            uint n_tok = pc.a3 >> 1u;
            uint gx = tg_per_grid.x;
            uint gy = tg_per_grid.y;
            uint lin = wg_id.y * gx + wg_id.x;
            const uint GRP = 4u;
            uint tpg = GRP * gy;
            uint gid = lin / tpg;
            uint first_r = gid * GRP;
            uint gsz = min(gx - first_r, GRP);
            uint in_g = lin - gid * tpg;
            uint row0 = (first_r + (in_g % gsz)) * 64u;
            uint tok0 = (in_g / gsz) * 64u;

            uint tx = t & 15u;
            uint ty = t >> 4u;
            uint lr = t >> 2u;   // 0..63
            uint lc4 = t & 3u;   // 0..3 (4 consecutive floats = 1 vec4)
            uint r_load = row0 + lr;
            uint m_load = tok0 + lr;
            bool r_ok = (r_load < n_rows);
            bool m_ok = (m_load < n_tok);

            float c00 = 0.0, c01 = 0.0, c02 = 0.0, c03 = 0.0;
            float c10 = 0.0, c11 = 0.0, c12 = 0.0, c13 = 0.0;
            float c20 = 0.0, c21 = 0.0, c22 = 0.0, c23 = 0.0;
            float c30 = 0.0, c31 = 0.0, c32 = 0.0, c33 = 0.0;

            for (uint kb4 = 0u; kb4 < k4; kb4 += 4u) {
                bool k_ok = (kb4 + lc4 < k4);
                float4 wv = (r_ok && k_ok) ? b0v4[r_load * k4 + kb4 + lc4] : float4(0.0);
                float4 xv = (m_ok && k_ok) ? b1v4[m_load * x_stride4 + xbase0 + kb4 + lc4] : float4(0.0);
                uint cbase = lr * 17u + lc4 * 4u;
                sh_f32_w[cbase]      = wv.x; sh_f32_w[cbase + 1u] = wv.y;
                sh_f32_w[cbase + 2u] = wv.z; sh_f32_w[cbase + 3u] = wv.w;
                sh_f32_x[cbase]      = xv.x; sh_f32_x[cbase + 1u] = xv.y;
                sh_f32_x[cbase + 2u] = xv.z; sh_f32_x[cbase + 3u] = xv.w;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint kk = 0u; kk < 16u; ++kk) {
                    float w0 = sh_f32_w[tx * 17u + kk],         w1 = sh_f32_w[(tx + 16u) * 17u + kk];
                    float w2 = sh_f32_w[(tx + 32u) * 17u + kk], w3 = sh_f32_w[(tx + 48u) * 17u + kk];
                    float x0 = sh_f32_x[ty * 17u + kk],         x1 = sh_f32_x[(ty + 16u) * 17u + kk];
                    float x2 = sh_f32_x[(ty + 32u) * 17u + kk], x3 = sh_f32_x[(ty + 48u) * 17u + kk];
                    c00 = fma(w0, x0, c00); c01 = fma(w0, x1, c01); c02 = fma(w0, x2, c02); c03 = fma(w0, x3, c03);
                    c10 = fma(w1, x0, c10); c11 = fma(w1, x1, c11); c12 = fma(w1, x2, c12); c13 = fma(w1, x3, c13);
                    c20 = fma(w2, x0, c20); c21 = fma(w2, x1, c21); c22 = fma(w2, x2, c22); c23 = fma(w2, x3, c23);
                    c30 = fma(w3, x0, c30); c31 = fma(w3, x1, c31); c32 = fma(w3, x2, c32); c33 = fma(w3, x3, c33);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            uint r0 = row0 + tx, r1 = r0 + 16u, r2 = r0 + 32u, r3 = r0 + 48u;
            uint m0 = tok0 + ty, m1 = m0 + 16u, m2 = m0 + 32u, m3 = m0 + 48u;
            if (r0 < n_rows) {
                if (m0 < n_tok) { b2f[m0 * n_rows + r0] = c00; }
                if (m1 < n_tok) { b2f[m1 * n_rows + r0] = c01; }
                if (m2 < n_tok) { b2f[m2 * n_rows + r0] = c02; }
                if (m3 < n_tok) { b2f[m3 * n_rows + r0] = c03; }
            }
            if (r1 < n_rows) {
                if (m0 < n_tok) { b2f[m0 * n_rows + r1] = c10; }
                if (m1 < n_tok) { b2f[m1 * n_rows + r1] = c11; }
                if (m2 < n_tok) { b2f[m2 * n_rows + r1] = c12; }
                if (m3 < n_tok) { b2f[m3 * n_rows + r1] = c13; }
            }
            if (r2 < n_rows) {
                if (m0 < n_tok) { b2f[m0 * n_rows + r2] = c20; }
                if (m1 < n_tok) { b2f[m1 * n_rows + r2] = c21; }
                if (m2 < n_tok) { b2f[m2 * n_rows + r2] = c22; }
                if (m3 < n_tok) { b2f[m3 * n_rows + r2] = c23; }
            }
            if (r3 < n_rows) {
                if (m0 < n_tok) { b2f[m0 * n_rows + r3] = c30; }
                if (m1 < n_tok) { b2f[m1 * n_rows + r3] = c31; }
                if (m2 < n_tok) { b2f[m2 * n_rows + r3] = c32; }
                if (m3 < n_tok) { b2f[m3 * n_rows + r3] = c33; }
            }
            return;
        }
        if (pc.a3 != 0u) {
            uint row = wg_id.x;
            if (row >= pc.a0) { return; }
            uint rbase = row * k4;
            float acc[(BATCH_M == 0u) ? 1u : BATCH_M];
            for (uint m = 0u; m < BATCH_M; ++m) { acc[m] = 0.0; }
            for (uint i = t; i < k4; i += 256u) {
                float4 wv = b0v4[rbase + i];
                for (uint m = 0u; m < BATCH_M; ++m) {
                    acc[m] += dot(wv, b1v4[m * x_stride4 + xbase0 + i]);
                }
            }
            for (uint m = 0u; m < BATCH_M; ++m) {
                float s = warp_sum(acc[m]);
                if (lane == 0u) { sm[warp] = s; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (t == 0u) {
                    b2f[m * pc.a0 + row] = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
                }
                if (BATCH_M > 1u) { threadgroup_barrier(mem_flags::mem_threadgroup); }
            }
            return;
        }
        uint row = wg_id.x * 8u + warp;
        if (row >= pc.a0) { return; }
        uint rbase = row * k4;
        float acc[(BATCH_M == 0u) ? 1u : BATCH_M];
        for (uint m = 0u; m < BATCH_M; ++m) { acc[m] = 0.0; }
        for (uint i = lane; i < k4; i += 32u) {
            float4 wv = b0v4[rbase + i];
            for (uint m = 0u; m < BATCH_M; ++m) {
                acc[m] += dot(wv, b1v4[m * x_stride4 + xbase0 + i]);
            }
        }
        for (uint m = 0u; m < BATCH_M; ++m) {
            float s = warp_sum(acc[m]);
            if (lane == 0u) { b2f[m * pc.a0 + row] = s; }
        }
        return;
    }

    if (op == OP_LOOP_CTRL_UP) {
        uint cur_slots = pc.a4 & 0xFFFFu;
        uint dst_slots = pc.a4 >> 16u;
        uint cur_stride = ((cur_slots != 0u) ? cur_slots : 1u) * pc.a0;
        uint dst_stride = ((dst_slots != 0u) ? dst_slots : 1u) * pc.a0;
        uint msg_stride = 4u * pc.a0;
        if (BATCH_M == 0u) {
            // Tiled 64 rows x 64 tokens dual-GEMM (K=64 = 4x16) + coalesced 256B threadgroup transpose epilogue!
            uint n_rows = pc.a0;
            uint n_tok = uint(pc.f0);
            uint row0 = wg_id.x * 64u;
            uint tok0 = wg_id.y * 64u;
            uint lr = t >> 2u;   // 0..63
            uint lc4 = t & 3u;   // 0..3
            uint r_load = row0 + lr;
            uint m_load = tok0 + lr;
            bool r_ok = (r_load < n_rows);
            bool m_ok = (m_load < n_tok);

            uint tx = t & 15u;
            uint ty = t >> 4u;
            float g[4][4], f[4][4];
            for (uint i = 0u; i < 4u; ++i) {
                for (uint j = 0u; j < 4u; ++j) { g[i][j] = 0.0; f[i][j] = 0.0; }
            }

            for (uint kb4 = 0u; kb4 < 16u; kb4 += 4u) {
                float4 wgv = r_ok ? b0v4[r_load * 16u + kb4 + lc4] : float4(0.0);
                float4 wfv = r_ok ? b1v4[r_load * 16u + kb4 + lc4] : float4(0.0);
                float4 hv  = m_ok ? b2v4[m_load * 16u + kb4 + lc4] : float4(0.0);
                uint cb = lr * 17u + lc4 * 4u;
                sh_f32_w[cb] = wgv.x; sh_f32_w[cb + 1u] = wgv.y; sh_f32_w[cb + 2u] = wgv.z; sh_f32_w[cb + 3u] = wgv.w;
                sh_f32_u[cb] = wfv.x; sh_f32_u[cb + 1u] = wfv.y; sh_f32_u[cb + 2u] = wfv.z; sh_f32_u[cb + 3u] = wfv.w;
                sh_f32_x[cb] = hv.x;  sh_f32_x[cb + 1u] = hv.y;  sh_f32_x[cb + 2u] = hv.z;  sh_f32_x[cb + 3u] = hv.w;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint kk = 0u; kk < 16u; ++kk) {
                    float x0 = sh_f32_x[ty * 17u + kk],         x1 = sh_f32_x[(ty + 16u) * 17u + kk];
                    float x2 = sh_f32_x[(ty + 32u) * 17u + kk], x3 = sh_f32_x[(ty + 48u) * 17u + kk];
                    for (uint i = 0u; i < 4u; ++i) {
                        uint wi = (tx + i * 16u) * 17u + kk;
                        float gw = sh_f32_w[wi];
                        float fw = sh_f32_u[wi];
                        g[i][0] = fma(gw, x0, g[i][0]); g[i][1] = fma(gw, x1, g[i][1]);
                        g[i][2] = fma(gw, x2, g[i][2]); g[i][3] = fma(gw, x3, g[i][3]);
                        f[i][0] = fma(fw, x0, f[i][0]); f[i][1] = fma(fw, x1, f[i][1]);
                        f[i][2] = fma(fw, x2, f[i][2]); f[i][3] = fma(fw, x3, f[i][3]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Coalesced 16-token x 64-row threadgroup transpose epilogue (16 * 65 = 1040 <= 1088!)
            uint r_out = t & 63u;
            uint m_lane = t >> 6u; // 0..3
            bool r_out_ok = (row0 + r_out < n_rows);
            for (uint sp = 0u; sp < 4u; ++sp) {
                uint m_base = tok0 + sp * 16u;
                if (m_base >= n_tok) { break; }
                for (uint i = 0u; i < 4u; ++i) {
                    uint idx = ty * 65u + tx + i * 16u;
                    sh_f32_w[idx] = ink_tanh(g[i][sp]);
                    sh_f32_u[idx] = ink_tanh(f[i][sp]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint m_lim = min(16u, n_tok - m_base);
                if (r_out_ok) {
                    for (uint mi = m_lane; mi < m_lim; mi += 4u) {
                        uint m = m_base + mi;
                        float cv = b3f[m * cur_stride + pc.a1 + row0 + r_out];
                        float mv = b4f[m * msg_stride + pc.a2 + row0 + r_out];
                        float tg = sh_f32_w[mi * 65u + r_out];
                        float tf = sh_f32_u[mi * 65u + r_out];
                        b5f[m * dst_stride + pc.a3 + row0 + r_out] = (cv - tf * cv) + tg * mv;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            return;
        }
        uint sub_row = lane >> 4u;
        uint sub_lane = lane & 15u;
        uint row = wg_id.x * 16u + warp * 2u + sub_row;
        if (row >= pc.a0) { return; }
        uint rbase4 = row * 16u + sub_lane;
        float4 wgv = b0v4[rbase4];
        float4 wfv = b1v4[rbase4];
        for (uint m = 0u; m < BATCH_M; ++m) {
            float4 hv = b2v4[m * 16u + sub_lane];
            float g_acc = dot(wgv, hv);
            float f_acc = dot(wfv, hv);
            g_acc += simd_shuffle_xor(g_acc, 8u);
            g_acc += simd_shuffle_xor(g_acc, 4u);
            g_acc += simd_shuffle_xor(g_acc, 2u);
            g_acc += simd_shuffle_xor(g_acc, 1u);
            f_acc += simd_shuffle_xor(f_acc, 8u);
            f_acc += simd_shuffle_xor(f_acc, 4u);
            f_acc += simd_shuffle_xor(f_acc, 2u);
            f_acc += simd_shuffle_xor(f_acc, 1u);
            if (sub_lane == 0u) {
                float cv = b3f[m * cur_stride + pc.a1 + row];
                float mv = b4f[m * msg_stride + pc.a2 + row];
                b5f[m * dst_stride + pc.a3 + row] = (cv - ink_tanh(f_acc) * cv) + ink_tanh(g_acc) * mv;
            }
        }
        return;
    }

    if (op == OP_SHORT_CONV) {
        uint c = gid.x;
        if (c >= pc.a0) { return; }
        uint ch = pc.a0;
        uint so = pc.a1 + c * 3u;
        uint n_tok = (BATCH_M == 0u) ? pc.a4 : BATCH_M;
        bool sum8 = ((pc.a3 & 4u) != 0u);

        if ((pc.a3 & 16u) != 0u) {
            // Multi-sequence ragged/batched conv: each token m updates its own sequence's conv_state!
            // pc.f1 packs: low16 = sstride / 64, high16 = meta_slot_idx (meta_off = meta_slot_idx * sstride).
            uint pk = as_type<uint>(pc.f1);
            uint sstride = (pk & 0xFFFFu) * 64u;
            uint meta_off = (pk >> 16u) * sstride;
            uint wo = c * 4u;
            float w0 = b1f[wo], w1 = b1f[wo + 1u], w2 = b1f[wo + 2u], w3 = b1f[wo + 3u];
            for (uint m = 0u; m < n_tok; ++m) {
                uint seq_id = b3u[meta_off + m];
                uint st_m = (1u + seq_id) * sstride + so;
                float x0 = b3f[st_m], x1 = b3f[st_m + 1u], x2 = b3f[st_m + 2u];
                float x3;
                if (sum8) {
                    uint base = m * 8u * ch + c;
                    x3 = b0f[base] + b0f[base + ch] + b0f[base + 2u * ch] + b0f[base + 3u * ch]
                       + b0f[base + 4u * ch] + b0f[base + 5u * ch] + b0f[base + 6u * ch] + b0f[base + 7u * ch];
                } else {
                    x3 = b0f[m * ch + c];
                }
                float y = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
                if ((pc.a3 & 1u) != 0u) {
                    uint h = c >> pc.a2;
                    uint d0 = (m * (ch >> pc.a2) + h) * 4u;
                    y += x3 * b2f[d0] + x2 * b2f[d0 + 1u] + x1 * b2f[d0 + 2u] + x0 * b2f[d0 + 3u];
                }
                float o = (x3 + y) * pc.f0;
                if ((pc.a3 & 2u) != 0u) { o += b4f[m * ch + c]; }
                b5f[m * ch + c] = o;
                b3f[st_m] = x1; b3f[st_m + 1u] = x2; b3f[st_m + 2u] = x3;
            }
            return;
        }

#if SPEC_2 != 0u
        bool is_seg = ((pc.a3 & 32u) != 0u);
        if (BATCH_M == 0u && !is_seg && (pc.a3 & 8u) != 0u) {
#else
        if (BATCH_M == 0u && (pc.a3 & 8u) != 0u) {
#endif
            // Fast state-commit pass for parallel prefill conv (gy=1).
            // When pc.a2 == 0: updates live conv_state[so..so+2] from last 3 tokens.
            // When pc.a2 != 0: writes rollback snapshots (m+1)*pc.a2 + so for m=0..n_tok without touching live state!
            float s0 = b3f[so], s1 = b3f[so + 1u], s2 = b3f[so + 2u];
            uint m_start = (pc.a2 == 0u && n_tok > 3u) ? (n_tok - 3u) : 0u;
            for (uint m = m_start; m < n_tok; ++m) {
                float xm;
                if (sum8) {
                    uint base = m * 8u * ch + c;
                    xm = b0f[base] + b0f[base + ch] + b0f[base + 2u * ch] + b0f[base + 3u * ch]
                       + b0f[base + 4u * ch] + b0f[base + 5u * ch] + b0f[base + 6u * ch] + b0f[base + 7u * ch];
                } else {
                    xm = b0f[m * ch + c];
                }
                s0 = s1; s1 = s2; s2 = xm;
                if (pc.a2 != 0u) {
                    uint dst_so = (m + 1u) * pc.a2 + so;
                    b3f[dst_so] = s0; b3f[dst_so + 1u] = s1; b3f[dst_so + 2u] = s2;
                }
            }
            if (pc.a2 == 0u) {
                b3f[so] = s0; b3f[so + 1u] = s1; b3f[so + 2u] = s2;
            }
            return;
        }

#if SPEC_2 != 0u
        uint m_begin = (BATCH_M == 0u && !is_seg) ? (wg_id.y * 32u) : 0u;
        uint m_end = (BATCH_M == 0u) ? (is_seg ? n_tok : min(m_begin + 32u, n_tok)) : BATCH_M;
        if (m_begin >= n_tok) { return; }

        float p0 = 0.0, p1 = 0.0, p2 = 0.0;
        float x0, x1, x2;
        if (m_begin == 0u) {
            p0 = b3f[so];
            p1 = b3f[so + 1u];
            p2 = b3f[so + 2u];
            x0 = p0;
            x1 = p1;
            x2 = p2;
        } else {
#else
        uint m_begin = (BATCH_M == 0u) ? (wg_id.y * 32u) : 0u;
        uint m_end = (BATCH_M == 0u) ? min(m_begin + 32u, n_tok) : BATCH_M;
        if (m_begin >= n_tok) { return; }

        float x0, x1, x2;
        if (m_begin == 0u) {
            x0 = b3f[so];
            x1 = b3f[so + 1u];
            x2 = b3f[so + 2u];
        } else {
#endif
            uint ma = m_begin - 3u, mb = m_begin - 2u, mc = m_begin - 1u;
            if (sum8) {
                uint ba = ma * 8u * ch + c, bb = mb * 8u * ch + c, bc = mc * 8u * ch + c;
                x0 = b0f[ba] + b0f[ba + ch] + b0f[ba + 2u*ch] + b0f[ba + 3u*ch]
                   + b0f[ba + 4u*ch] + b0f[ba + 5u*ch] + b0f[ba + 6u*ch] + b0f[ba + 7u*ch];
                x1 = b0f[bb] + b0f[bb + ch] + b0f[bb + 2u*ch] + b0f[bb + 3u*ch]
                   + b0f[bb + 4u*ch] + b0f[bb + 5u*ch] + b0f[bb + 6u*ch] + b0f[bb + 7u*ch];
                x2 = b0f[bc] + b0f[bc + ch] + b0f[bc + 2u*ch] + b0f[bc + 3u*ch]
                   + b0f[bc + 4u*ch] + b0f[bc + 5u*ch] + b0f[bc + 6u*ch] + b0f[bc + 7u*ch];
            } else {
                x0 = b0f[ma * ch + c];
                x1 = b0f[mb * ch + c];
                x2 = b0f[mc * ch + c];
            }
        }
        uint wo = c * 4u;
        float w0 = b1f[wo], w1 = b1f[wo + 1u], w2 = b1f[wo + 2u], w3 = b1f[wo + 3u];
        for (uint m = m_begin; m < m_end; ++m) {
#if SPEC_2 != 0u
            if (is_seg && b3u[pc.a2 + m] == 0u) {
                x0 = p0; x1 = p1; x2 = p2;
            }
#endif
            float x3;
            if (sum8) {
                uint base = m * 8u * ch + c;
                x3 = b0f[base] + b0f[base + ch] + b0f[base + 2u * ch] + b0f[base + 3u * ch]
                   + b0f[base + 4u * ch] + b0f[base + 5u * ch] + b0f[base + 6u * ch] + b0f[base + 7u * ch];
            } else {
                x3 = b0f[m * ch + c];
            }
            float y = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
#if SPEC_2 != 0u
            if (!is_seg && (pc.a3 & 1u) != 0u) {
#else
            if ((pc.a3 & 1u) != 0u) {
#endif
                uint h = c >> pc.a2;
                uint d0 = (m * (ch >> pc.a2) + h) * 4u;
                y += x3 * b2f[d0] + x2 * b2f[d0 + 1u] + x1 * b2f[d0 + 2u] + x0 * b2f[d0 + 3u];
            }
            float o = (x3 + y) * pc.f0;
            if ((pc.a3 & 2u) != 0u) { o += b4f[m * ch + c]; }
            b5f[m * ch + c] = o;
            x0 = x1; x1 = x2; x2 = x3;
            if (BATCH_M > 1u) {
                uint dst_so = (m + 1u) * pc.a4 + so;
                b3f[dst_so] = x0; b3f[dst_so + 1u] = x1; b3f[dst_so + 2u] = x2;
            }
        }
        if (BATCH_M == 1u) {
            b3f[so] = x0; b3f[so + 1u] = x1; b3f[so + 2u] = x2;
        }
        return;
    }

    if (op == OP_L2_CLIP) {
        uint h = wg_id.x;
        uint tok_m = wg_id.y;
        uint gh = tok_m * tg_per_grid.x + h;
        uint hd = pc.a0;
        uint base = gh * hd;
        uint wbase = h * hd;
        float v = 0.0;
        if (t < hd) {
            v = b0f[base + t];
            if (pc.a1 != 0u) { v *= b1f[wbase + t]; }
        }
        float ss = warp_sum(v * v);
        if (lane == 0u) { sm[warp] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
        float tau_v = (pc.a2 != 0u) ? b5f[1u + tok_m] : pc.f1;
        float f = (pc.f0 / max(sqrt(tot), pc.f0)) * tau_v;
        if (t < hd) { b2f[base + t] = v * f; }
        return;
    }

    if (op == OP_HEAD_RMS_UNIT) {
        uint h = wg_id.x;
        uint hd = pc.a0;
        uint base = h * hd;
        float v = (t < hd) ? b0f[base + t] : 0.0;
        float ss = warp_sum(v * v);
        if (lane == 0u) { sm[warp] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
        float sc = rsqrt(tot / float(hd) + pc.f0);
        if (t < hd) { b2f[base + t] = v * sc; }
        return;
    }

    if (op == OP_SIGMOID_MUL_QUANT) {
        uint g = wg_id.x * 8u + warp;
        if (g >= pc.a0) { return; }
        uint i = g * 32u + lane;
        float val = b0f[i] * ink_sigmoid(b1f[i]);
        warp_quant_store_b3_b4(val, g, g, lane, b3i, b4f);
        return;
    }

    if (op == OP_ROUTER_TOP8) {
        if (warp != 0u) { return; }
        uint tok_m = wg_id.y;
        uint n_exp = pc.a0;
        uint r_base = tok_m * n_exp;
        uint o_base = tok_m * pc.a2;
        uint i0 = lane, i1 = lane + 32u, i2 = lane + 64u, i3 = lane + 96u;
        bool hb = pc.a1 != 0u;
        float p0 = (i0 < n_exp) ? ink_sigmoid(b0f[r_base + i0]) : 0.0;
        float p1 = (i1 < n_exp) ? ink_sigmoid(b0f[r_base + i1]) : 0.0;
        float p2 = (i2 < n_exp) ? ink_sigmoid(b0f[r_base + i2]) : 0.0;
        float p3 = (i3 < n_exp) ? ink_sigmoid(b0f[r_base + i3]) : 0.0;
        float s0 = (i0 < n_exp) ? (p0 + (hb ? b1f[i0] : 0.0)) : -3.4e38;
        float s1 = (i1 < n_exp) ? (p1 + (hb ? b1f[i1] : 0.0)) : -3.4e38;
        float s2 = (i2 < n_exp) ? (p2 + (hb ? b1f[i2] : 0.0)) : -3.4e38;
        float s3 = (i3 < n_exp) ? (p3 + (hb ? b1f[i3] : 0.0)) : -3.4e38;
        float w0 = 0.0, w1 = 0.0, w2 = 0.0, w3 = 0.0, w4 = 0.0, w5 = 0.0, w6 = 0.0, w7 = 0.0;
        float w_sum = 0.0;
        for (uint k = 0u; k < pc.a2; ++k) {
            float lm = s0; uint li = i0; float lp = p0;
            if (s1 > lm) { lm = s1; li = i1; lp = p1; }
            if (s2 > lm) { lm = s2; li = i2; lp = p2; }
            if (s3 > lm) { lm = s3; li = i3; lp = p3; }
            float gm = warp_max(lm);
            uint cand = (lm == gm) ? li : 0xFFFFFFFFu;
            cand = min(cand, simd_shuffle_xor(cand, 16u));
            cand = min(cand, simd_shuffle_xor(cand, 8u));
            cand = min(cand, simd_shuffle_xor(cand, 4u));
            cand = min(cand, simd_shuffle_xor(cand, 2u));
            cand = min(cand, simd_shuffle_xor(cand, 1u));
            float wp = warp_sum((li == cand) ? lp : 0.0);
            if (i0 == cand) { s0 = -3.4e38; }
            if (i1 == cand) { s1 = -3.4e38; }
            if (i2 == cand) { s2 = -3.4e38; }
            if (i3 == cand) { s3 = -3.4e38; }
            if (lane == 0u) {
                b3u[o_base + k] = cand;
                w_sum += wp;
                if (k == 0u) w0 = wp; else if (k == 1u) w1 = wp; else if (k == 2u) w2 = wp; else if (k == 3u) w3 = wp;
                else if (k == 4u) w4 = wp; else if (k == 5u) w5 = wp; else if (k == 6u) w6 = wp; else w7 = wp;
            }
        }
        if (lane == 0u) {
            float inv = pc.f0 / (w_sum + 1e-20);
            if (pc.a2 > 0u) b4f[o_base + 0u] = w0 * inv;
            if (pc.a2 > 1u) b4f[o_base + 1u] = w1 * inv;
            if (pc.a2 > 2u) b4f[o_base + 2u] = w2 * inv;
            if (pc.a2 > 3u) b4f[o_base + 3u] = w3 * inv;
            if (pc.a2 > 4u) b4f[o_base + 4u] = w4 * inv;
            if (pc.a2 > 5u) b4f[o_base + 5u] = w5 * inv;
            if (pc.a2 > 6u) b4f[o_base + 6u] = w6 * inv;
            if (pc.a2 > 7u) b4f[o_base + 7u] = w7 * inv;
        }
        return;
    }

    if (op == OP_ROUTER_DEDUP) {
        // Compact exp_ids[0..a0] (a0 = BATCH_M * 8) -> b1u = [uniq_cnt, (eid, cnt, sl[0..BATCH_M])*]
        if (t < 128u) { sm_eid[t] = -1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0u) {
            uint uniq = 0u;
            uint stride = 2u + BATCH_M;
            for (uint s = 0u; s < pc.a0; ++s) {
                uint eid = b0u[s];
                int idx = sm_eid[eid];
                if (idx < 0) {
                    uint u = uniq++;
                    sm_eid[eid] = int(u);
                    uint ub = 1u + u * stride;
                    b1u[ub] = eid;
                    b1u[ub + 1u] = 1u;
                    b1u[ub + 2u] = s;
                } else {
                    uint ub = 1u + uint(idx) * stride;
                    uint c = b1u[ub + 1u];
                    b1u[ub + 2u + c] = s;
                    b1u[ub + 1u] = c + 1u;
                }
            }
            b1u[0] = uniq;
        }
        return;
    }

    if (op == OP_MOE_GROUP) {
        // Build CSR sorted_slots (b3u) + flat tile worklist (b1u: [n_tiles, (eid, start, len)*])
        // from b0u = exp_ids[0..a0]. a1 = tile_m (32).
        if (t < 128u) { atomic_store_explicit(&sm_cnt[t], 0u, memory_order_relaxed); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = t; s < pc.a0; s += 256u) {
            atomic_fetch_add_explicit(&sm_cnt[b0u[s]], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0u) {
            uint off = 0u;
            uint n_tiles = 0u;
            uint tm = pc.a1;
            for (uint e = 0u; e < 128u; ++e) {
                uint cnt = atomic_load_explicit(&sm_cnt[e], memory_order_relaxed);
                atomic_store_explicit(&sm_off[e], off, memory_order_relaxed);
                for (uint p = 0u; p < cnt; p += tm) {
                    uint tb = 1u + n_tiles * 3u;
                    b1u[tb]      = e;
                    b1u[tb + 1u] = off + p;
                    b1u[tb + 2u] = min(tm, cnt - p);
                    n_tiles++;
                }
                off += cnt;
            }
            b1u[0] = n_tiles;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = t; s < pc.a0; s += 256u) {
            uint e = b0u[s];
            uint dst = atomic_fetch_add_explicit(&sm_off[e], 1u, memory_order_relaxed);
            b3u[dst] = s;
        }
        return;
    }

    if (op == OP_SITU_QUANT) {
        uint g = wg_id.x * 8u + warp;
        if (g >= pc.a1) { return; }
        uint slot = wg_id.y;
        uint n_ff = pc.a0;
        uint i = g * 32u + lane;
        uint base = slot * (2u * n_ff);
        float expert_scale = (pc.a2 != 0u) ? b1f[b2u[slot]] : 1.0f;
        float gv = b0f[base + i] * expert_scale;
        float uv = b0f[base + n_ff + i] * expert_scale;
        float act = pc.f0 * ink_tanh(gv / pc.f0) * ink_sigmoid(gv);
        float lin = (pc.f1 > 0.0) ? (pc.f1 * ink_tanh(uv / pc.f1)) : uv;
        uint q8_blk = slot * pc.a1 + g;
        warp_quant_store_b3_b4(act * lin, q8_blk, q8_blk, lane, b3i, b4f);
        return;
    }

    if (op == OP_PUSH_NORM) {
        uint tok_m = wg_id.y;
        uint n = pc.a0;
        uint src = tok_m * n;
        float ss = 0.0;
        for (uint i = t; i < n; i += 256u) {
            float v = b0f[src + i];
            ss += v * v;
        }
        ss = warp_sum(ss);
        if (lane == 0u) { sm[warp] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
        float sc = rsqrt(tot / float(n) + pc.f0);
        uint dst = (tok_m * 6u + pc.a1) * n;
        for (uint i = t; i < n; i += 256u) { b1f[dst + i] = b0f[src + i] * sc; }
        return;
    }

    if (op == OP_SOFTCAP_ARGMAX) {
        uint tok_m = wg_id.y;
        uint n = pc.a0;
        uint v_stride = (pc.a2 != 0u) ? pc.a2 : n;
        uint lbase = tok_m * v_stride;
        uint stride = tg_per_grid.x * 256u;
        float best = -3.4e38;
        uint bi = 0u;
        for (uint i = wg_id.x * 256u + t; i < n; i += stride) {
            float v = b0f[lbase + i];
            if (pc.a1 != 0u && pc.f0 > 0.0) {
                v = pc.f0 * ink_tanh(v / pc.f0);
                b0f[lbase + i] = v;
            }
            if (v > best) { best = v; bi = i; }
        }
        float wb = warp_max(best);
        uint win = (best == wb) ? bi : 0xFFFFFFFFu;
        win = min(win, simd_shuffle_xor(win, 16u));
        win = min(win, simd_shuffle_xor(win, 8u));
        win = min(win, simd_shuffle_xor(win, 4u));
        win = min(win, simd_shuffle_xor(win, 2u));
        win = min(win, simd_shuffle_xor(win, 1u));
        if (lane == 0u) { sm[warp] = wb; sm_idx[warp] = win; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0u) {
            float gb = sm[0]; uint gi = sm_idx[0];
            for (uint w = 1u; w < 8u; ++w) {
                if (sm[w] > gb || (sm[w] == gb && sm_idx[w] < gi)) { gb = sm[w]; gi = sm_idx[w]; }
            }
            if (tg_per_grid.x == 1u) { b3u[tok_m] = gi; }
            else {
                uint ob = tok_m * tg_per_grid.x + wg_id.x;
                b1f[ob] = gb; b3u[ob] = gi;
            }
        }
        return;
    }

    if (op == OP_ARGMAX_REDUCE) {
        if (warp != 0u) { return; }
        uint tok_m = wg_id.y;
        uint n = pc.a0;
        uint idx_off = pc.a1;
        uint base = tok_m * n;
        float best = -3.4e38;
        uint bi = 0xFFFFFFFFu;
        for (uint i = lane; i < n; i += 32u) {
            float v = b0f[base + i];
            uint idx = b3u[idx_off + base + i];
            if (v > best || (v == best && idx < bi)) { best = v; bi = idx; }
        }
        float gm = warp_max(best);
        uint win = (best == gm) ? bi : 0xFFFFFFFFu;
        win = min(win, simd_shuffle_xor(win, 16u));
        win = min(win, simd_shuffle_xor(win, 8u));
        win = min(win, simd_shuffle_xor(win, 4u));
        win = min(win, simd_shuffle_xor(win, 2u));
        win = min(win, simd_shuffle_xor(win, 1u));
        if (lane == 0u) { b4u[tok_m] = win; }
        return;
    }

    if (op == OP_COPY_F32) {
        uint i = gid.x;
        uint tok_m = wg_id.y;
        if (i < pc.a0) {
            uint src_stride = (pc.a3 != 0u) ? pc.a3 : pc.a0;
            uint dst_stride = (pc.a4 != 0u) ? pc.a4 : pc.a0;
            b1f[tok_m * dst_stride + pc.a2 + i] = b0f[tok_m * src_stride + pc.a1 + i];
        }
        return;
    }
}
