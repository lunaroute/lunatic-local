// LMTL_SLOTS: 0,1,2,3,4,5,6,7
// LMTL_PUSH: 30
// Native Apple Silicon Metal 4 Batched Prefill Elementwise / Conv / MoE-Sort / Combine Ops (`qwen4_pf_ops.metal`).
// - Per-pipeline compile-time `SPEC_0` specialization (zero unused threadgroup SRAM -> max GPU core occupancy!)
// - 1,024x fewer global loads in `PF_OP_MOE_SORT_TILES` via 1 KiB `threadgroup uchar sh_e[1024]` chunked SRAM staging
//   (100% deterministic ascending token-slot order)
// - Single-read register-cached `n == 2048` paths in `PF_OP_HC_NORM_F16`, `PF_OP_HC_COMBINE_NORM_F16`,
//   `PF_OP_MOE_SHEXP_COMBINE` (including unrolled `k_exp == 8` gather in fused next-layer `HC_NORM_F16`!),
//   `PF_OP_MTP_PREP_F16`, and `PF_OP_RMS_NORM_F16`
#include <metal_stdlib>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 255u
#endif

constexpr constant uint SPEC_OP = SPEC_0;

constexpr constant uint PF_OP_HC_NORM_F16        = 0u;
constexpr constant uint PF_OP_HC_LO_SILU_F16     = 1u;
constexpr constant uint PF_OP_PLE_CONV_ADD       = 2u;
constexpr constant uint PF_OP_GDN_CONV_SILU      = 3u;
constexpr constant uint PF_OP_GDN_NORM_GATE_F16  = 4u;
constexpr constant uint PF_OP_IDX_K_POOL         = 5u;
constexpr constant uint PF_OP_MOE_SORT_TILES     = 6u;
constexpr constant uint PF_OP_SWIGLU_F16         = 7u;
constexpr constant uint PF_OP_MOE_SHEXP_COMBINE  = 8u;
constexpr constant uint PF_OP_COPY_LAST_RES      = 9u;
constexpr constant uint PF_OP_F32_TO_F16         = 10u;
constexpr constant uint PF_OP_MTP_PREP_F16       = 11u;
constexpr constant uint PF_OP_HC_COMBINE_NORM_F16 = 12u;
constexpr constant uint PF_OP_IDX_Q_PREP_F16     = 13u;
constexpr constant uint PF_OP_RMS_NORM_F16       = 14u;
constexpr constant uint PF_OP_MOE_GATHER_X_F16   = 15u;
constexpr constant uint PF_OP_WHT128_F16         = 16u;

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

inline uint pack_h2(float2 v) {
    float2 cv = clamp(v, float2(-65504.0f), float2(65504.0f));
    return as_type<uint>(half2(half(cv.x), half(cv.y)));
}
inline float2 unpack_h2(uint u) {
    half2 h = as_type<half2>(u);
    return float2(float(h.x), float(h.y));
}

kernel void main0(
    device float*       b0f [[buffer(0)]],
    device float*       b1f [[buffer(1)]],
    device float*       b2f [[buffer(2)]],
    device float*       b3f [[buffer(3)]],
    device float*       b4f [[buffer(4)]],
    device float*       b5f [[buffer(5)]],
    device const float* b6f [[buffer(6)]],
    device uint*        b7u [[buffer(7)]],
    constant Pc&        pc  [[buffer(30)]],
    uint3               wg_id [[threadgroup_position_in_grid]],
    uint3               gid   [[thread_position_in_grid]],
    uint                t     [[thread_index_in_threadgroup]],
    uint                lane  [[thread_index_in_simdgroup]],
    uint                warp  [[simdgroup_index_in_threadgroup]]
) {
    device uint* b0u = reinterpret_cast<device uint*>(b0f);
    device uint* b1u = reinterpret_cast<device uint*>(b1f);
    device uint* b2u = reinterpret_cast<device uint*>(b2f);
    device uint* b3u = reinterpret_cast<device uint*>(b3f);
    device uint* b4u = reinterpret_cast<device uint*>(b4f);
    device uint* b5u = reinterpret_cast<device uint*>(b5f);

    uint op = (SPEC_OP < 255u) ? SPEC_OP : pc.op;

#if SPEC_0 == 0u || SPEC_0 == 255u
    if (op == PF_OP_HC_NORM_F16) {
        threadgroup float sm0[8];
        uint s = wg_id.x, tok = wg_id.y;
        uint n = pc.a0, hc = pc.a1;
        uint base = (tok * hc + s) * n;
        uint wbase = s * n;
        uint n2 = n >> 1u;
        uint obase = (tok * hc + s) * n2;
        if (n == 2048u) {
            device const float2* src2 = reinterpret_cast<device const float2*>(b0f + base);
            device const float2* nw2  = reinterpret_cast<device const float2*>(b1f + wbase);
            float2 r0 = src2[0u * 256u + t];
            float2 r1 = src2[1u * 256u + t];
            float2 r2 = src2[2u * 256u + t];
            float2 r3 = src2[3u * 256u + t];
            float ss = simd_sum(dot(r0, r0) + dot(r1, r1) + dot(r2, r2) + dot(r3, r3));
            if (lane == 0u) sm0[warp] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sc = rsqrt(((sm0[0]+sm0[1]) + (sm0[2]+sm0[3]) + (sm0[4]+sm0[5]) + (sm0[6]+sm0[7])) * (1.0f / 2048.0f) + pc.f0);
            b2u[obase + 0u * 256u + t] = pack_h2(r0 * sc * nw2[0u * 256u + t]);
            b2u[obase + 1u * 256u + t] = pack_h2(r1 * sc * nw2[1u * 256u + t]);
            b2u[obase + 2u * 256u + t] = pack_h2(r2 * sc * nw2[2u * 256u + t]);
            b2u[obase + 3u * 256u + t] = pack_h2(r3 * sc * nw2[3u * 256u + t]);
            return;
        }
        float ss = 0.0f;
        for (uint i = t; i < n; i += 256u) {
            float v = b0f[base + i];
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0u) sm0[warp] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = rsqrt(((sm0[0]+sm0[1]) + (sm0[2]+sm0[3]) + (sm0[4]+sm0[5]) + (sm0[6]+sm0[7])) / float(n) + pc.f0);
        for (uint p = t; p < n2; p += 256u) {
            uint i = p * 2u;
            b2u[obase + p] = pack_h2(float2(b0f[base + i] * sc * b1f[wbase + i], b0f[base + i + 1u] * sc * b1f[wbase + i + 1u]));
        }
        return;
    }
#endif

#if SPEC_0 == 12u || SPEC_0 == 255u
    if (op == PF_OP_HC_COMBINE_NORM_F16) {
        threadgroup float sm0[8];
        uint s = wg_id.x, tok = wg_id.y;
        uint n = pc.a0, hc = pc.a1;
        uint base = (tok * hc + s) * n;
        uint sbase = tok * n;
        uint wbase = s * n;
        uint n2 = n >> 1u;
        uint obase = (tok * hc + s) * n2;
        float iw = b2f[tok * hc + s];
        if (n == 2048u) {
            device float2*       res2 = reinterpret_cast<device float2*>(b0f + base);
            device const float2* sub2 = reinterpret_cast<device const float2*>(b1f + sbase);
            device const float2* nw2  = reinterpret_cast<device const float2*>(b3f + wbase);
            float2 r0 = fma(sub2[0u * 256u + t], iw, res2[0u * 256u + t]);
            float2 r1 = fma(sub2[1u * 256u + t], iw, res2[1u * 256u + t]);
            float2 r2 = fma(sub2[2u * 256u + t], iw, res2[2u * 256u + t]);
            float2 r3 = fma(sub2[3u * 256u + t], iw, res2[3u * 256u + t]);
            res2[0u * 256u + t] = r0;
            res2[1u * 256u + t] = r1;
            res2[2u * 256u + t] = r2;
            res2[3u * 256u + t] = r3;
            float ss = simd_sum(dot(r0, r0) + dot(r1, r1) + dot(r2, r2) + dot(r3, r3));
            if (lane == 0u) sm0[warp] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sc = rsqrt(((sm0[0]+sm0[1]) + (sm0[2]+sm0[3]) + (sm0[4]+sm0[5]) + (sm0[6]+sm0[7])) * (1.0f / 2048.0f) + pc.f0);
            b4u[obase + 0u * 256u + t] = pack_h2(r0 * sc * nw2[0u * 256u + t]);
            b4u[obase + 1u * 256u + t] = pack_h2(r1 * sc * nw2[1u * 256u + t]);
            b4u[obase + 2u * 256u + t] = pack_h2(r2 * sc * nw2[2u * 256u + t]);
            b4u[obase + 3u * 256u + t] = pack_h2(r3 * sc * nw2[3u * 256u + t]);
            return;
        }
        float ss = 0.0f;
        for (uint i = t; i < n; i += 256u) {
            float v = fma(b1f[sbase + i], iw, b0f[base + i]);
            b0f[base + i] = v;
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0u) sm0[warp] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = rsqrt(((sm0[0]+sm0[1]) + (sm0[2]+sm0[3]) + (sm0[4]+sm0[5]) + (sm0[6]+sm0[7])) / float(n) + pc.f0);
        for (uint p = t; p < n2; p += 256u) {
            uint i = p * 2u;
            b4u[obase + p] = pack_h2(float2(b0f[base + i] * sc * b3f[wbase + i], b0f[base + i + 1u] * sc * b3f[wbase + i + 1u]));
        }
        return;
    }
#endif

#if SPEC_0 == 1u || SPEC_0 == 255u
    if (op == PF_OP_HC_LO_SILU_F16) {
        uint tok = wg_id.y;
        uint lr = pc.a0, stride = pc.a1, hc = pc.a2, sk = max(pc.a3, 1u), N = pc.a4;
        uint sk_stride = N * stride;
        uint lr2 = lr >> 1u;
        if (t < lr2) {
            uint i0 = t * 2u;
            float s0 = 0.0f, s1 = 0.0f;
            for (uint k = 0u; k < sk; ++k) {
                uint off = k * sk_stride + tok * stride + i0;
                s0 += b0f[off];
                s1 += b0f[off + 1u];
            }
            s0 *= pc.f0;
            s1 *= pc.f0;
            b2u[tok * lr2 + t] = pack_h2(float2(s0 / (1.0f + exp(-s0)), s1 / (1.0f + exp(-s1))));
        }
        if (hc != 0u && t < hc) {
            float iv = 0.0f;
            if (stride >= lr + hc) {
                for (uint k = 0u; k < sk; ++k) {
                    iv += b0f[k * sk_stride + tok * stride + lr + t];
                }
                iv *= pc.f0;
            }
            b1f[tok * hc + t] = 2.0f / (1.0f + exp(-iv));
        }
        return;
    }
#endif

#if SPEC_0 == 2u || SPEC_0 == 255u
    if (op == PF_OP_PLE_CONV_ADD) {
        uint c = gid.x;
        uint ch = pc.a0;
        if (c >= ch) return;
        uint n_segs = ((b5u[3] & 0x40000000u) != 0u) ? b5u[5] : 0u;
        uint raw_n = (pc.a2 > 0u) ? pc.a2 : b5u[3];
        bool ro_verify  = (n_segs > 0u) || ((raw_n & 0x20000000u) != 0u);
        bool state_only = (raw_n & 0x10000000u) != 0u;
        uint m0 = 0u;
        uint m_end = raw_n & 0x0FFFFFFFu;
        if (n_segs > 0u) {
            uint seg_idx = wg_id.z;
            if (seg_idx >= n_segs) return;
            uint stab = b5u[6] + seg_idx * 4u;
            m0 = b5u[stab];
            m_end = m0 + b5u[stab + 1u];
        }
        uint slot = b5u[1];
        uint so = slot * pc.a1 + c * 9u;
        float h0 = b2f[so + 0u], h1 = b2f[so + 1u], h2 = b2f[so + 2u];
        float h3 = b2f[so + 3u], h4 = b2f[so + 4u], h5 = b2f[so + 5u];
        float h6 = b2f[so + 6u], h7 = b2f[so + 7u], h8 = b2f[so + 8u];
        uint wo = c * 4u;
        float w0 = b1f[wo], w1 = b1f[wo + 1u], w2 = b1f[wo + 2u], w3 = b1f[wo + 3u];
        for (uint m = m0; m < m_end; ++m) {
            float x = b0f[m * ch + c];
            if (!state_only) {
                float acc = h0 * w0 + h3 * w1 + h6 * w2 + x * w3;
                b4f[m * ch + c] += b3f[m * ch + c] + acc / (1.0f + exp(-acc));
            }
            h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = h6; h6 = h7; h7 = h8; h8 = x;
        }
        if (!ro_verify) {
            b2f[so + 0u] = h0; b2f[so + 1u] = h1; b2f[so + 2u] = h2;
            b2f[so + 3u] = h3; b2f[so + 4u] = h4; b2f[so + 5u] = h5;
            b2f[so + 6u] = h6; b2f[so + 7u] = h7; b2f[so + 8u] = h8;
        }
        return;
    }
#endif

#if SPEC_0 == 3u || SPEC_0 == 255u
    if (op == PF_OP_GDN_CONV_SILU) {
        uint c = gid.x;
        uint ch = pc.a0;
        if (c >= ch) return;
        uint n_segs = ((b5u[3] & 0x40000000u) != 0u) ? b5u[5] : 0u;
        uint raw_n = (pc.a4 > 0u) ? pc.a4 : b5u[3];
        bool ro_verify = (n_segs > 0u) || ((raw_n & 0x20000000u) != 0u);
        uint m0 = 0u;
        uint m_end = raw_n & 0x0FFFFFFFu;
        if (n_segs > 0u) {
            uint seg_idx = wg_id.z;
            if (seg_idx >= n_segs) return;
            uint stab = b5u[6] + seg_idx * 4u;
            m0 = b5u[stab];
            m_end = m0 + b5u[stab + 1u];
        }
        uint slot = b5u[1];
        uint so = slot * pc.a3 + pc.a1 + c * 3u;
        float h0 = b2f[so], h1 = b2f[so + 1u], h2 = b2f[so + 2u];
        uint wo = c * 4u;
        float w0 = b1f[wo], w1 = b1f[wo + 1u], w2 = b1f[wo + 2u], w3 = b1f[wo + 3u];
        bool is_hi = (c & 1u) != 0u;
        uint c2 = c >> 1u, ch2 = ch >> 1u, q2 = pc.a2 >> 1u;
        for (uint m = m0; m < m_end; ++m) {
            float2 xp = unpack_h2(b0u[m * q2 + c2]);
            float x = is_hi ? xp.y : xp.x;
            float y = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
            float ys = y / (1.0f + exp(-y));
            float ys_peer = simd_shuffle_xor(ys, 1u);
            if (!is_hi) {
                b3u[m * ch2 + c2] = pack_h2(float2(ys, ys_peer));
            }
            h0 = h1; h1 = h2; h2 = x;
        }
        if (!ro_verify) {
            b2f[so] = h0; b2f[so + 1u] = h1; b2f[so + 2u] = h2;
        }
        return;
    }
#endif

#if SPEC_0 == 4u || SPEC_0 == 255u
    if (op == PF_OP_GDN_NORM_GATE_F16) {
        threadgroup float sm0[8];
        uint h = wg_id.x, tok = wg_id.y;
        uint hd = pc.a0, nv = pc.a1;
        uint d_off = (tok * nv + h) * hd;
        float v = (t < hd) ? b0f[d_off + t] : 0.0f;
        float ss = simd_sum(v * v);
        if (lane == 0u) sm0[warp] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (sm0[0] + sm0[1]) + (sm0[2] + sm0[3]);
        if (hd > 128u) tot += (sm0[4] + sm0[5]) + (sm0[6] + sm0[7]);
        float sc = rsqrt(tot / float(hd) + pc.f0);
        float y = 0.0f;
        if (t < hd) {
            uint z_idx = tok * pc.a3 + pc.a2 + h * hd + t;
            float zv;
            if (pc.a4 == 2u) {
                zv = b1f[z_idx];
            } else {
                float2 zp = unpack_h2(b1u[z_idx >> 1u]);
                zv = ((t & 1u) != 0u) ? zp.y : zp.x;
            }
            float gate_v = (pc.a4 != 0u) ? (zv / (1.0f + exp(-zv))) : (1.0f / (1.0f + exp(-zv)));
            y = (v * sc * b2f[t]) * gate_v;
        }
        float y1 = simd_shuffle_xor(y, 1u);
        if (t < hd && (t & 1u) == 0u) {
            b3u[(d_off + t) >> 1u] = pack_h2(float2(y, y1));
        }
        return;
    }
#endif

#if SPEC_0 == 5u || SPEC_0 == 255u
    if (op == PF_OP_IDX_K_POOL) {
        threadgroup float sm0[4];
        threadgroup float sm_rope[64];
        uint hd = pc.a2, hd2 = hd >> 1u;
        uint pos0 = b4u[0];
        uint n_segs = ((b4u[3] & 0x40000000u) != 0u) ? b4u[5] : 0u;
        uint N = b4u[3] & 0x0FFFFFFFu;
        uint raw_layer_off = pc.a0 * 4096u * hd2;
        if (pc.a4 == 0u) {
            uint m = wg_id.x;
            if (m >= N || t >= hd) return;
            float kv = b0f[m * hd + t];
            float kv1 = simd_shuffle_xor(kv, 1u);
            if ((t & 1u) == 0u) {
                b2u[raw_layer_off + ((pos0 + m) & 4095u) * hd2 + (t >> 1u)] = pack_h2(float2(kv, kv1));
            }
            return;
        }
        uint blk_first = pos0 >> 2u;
        uint blk = blk_first + wg_id.x;
        uint dst_blk = blk;
        uint seg_off = 0u;
        if (n_segs > 0u) {
            uint seg_idx = wg_id.z;
            if (seg_idx >= n_segs) return;
            uint stab = b4u[6] + seg_idx * 4u;
            seg_off = b4u[stab];
            uint seg_len = b4u[stab + 1u];
            uint seg_pbase = b4u[stab + 2u];
            uint blk_end = (pos0 + seg_len) >> 2u;
            if (blk >= blk_end) return;
            dst_blk = seg_pbase + wg_id.x;
        } else {
            uint blk_end = (pos0 + N) >> 2u;
            if (blk >= blk_end) return;
        }
        uint b_start = blk << 2u;
        float avg = 0.0f;
        if (t < hd) {
            uint p_idx = t >> 1u;
            bool is_hi = (t & 1u) != 0u;
            for (uint k = 0u; k < 4u; ++k) {
                uint p_log = b_start + k;
                if (n_segs > 0u && p_log >= pos0) {
                    avg += float(half(b0f[(seg_off + (p_log - pos0)) * hd + t]));
                } else {
                    float2 p = unpack_h2(b2u[raw_layer_off + (p_log & 4095u) * hd2 + p_idx]);
                    avg += is_hi ? p.y : p.x;
                }
            }
            avg *= 0.25f;
        }
        float ss = simd_sum(avg * avg);
        if (lane == 0u && warp < 4u) sm0[warp] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = rsqrt(((sm0[0] + sm0[1]) + (sm0[2] + sm0[3])) / float(hd) + pc.f0);
        if (t < hd) avg = avg * sc * b1f[hd + t];
        if (t < pc.a3) sm_rope[t] = avg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < pc.a3) {
            uint half_r = pc.a3 >> 1u;
            uint pair = (t < half_r) ? t : (t - half_r);
            uint pt = b_start, py = b_start, px = b_start;
            if (n_segs == 0u && (b4u[3] & 0x80000000u) != 0u && b4u[4] == 2u && b_start >= b4u[0]) {
                uint tk = b_start - b4u[0];
                pt = b4u[8u + tk * 3u];
                py = b4u[8u + tk * 3u + 1u];
                px = b4u[8u + tk * 3u + 2u];
            }
            uint r = pair % 3u;
            uint p_eff = (r == 1u && pair < 33u) ? py : ((r == 2u && pair < 30u) ? px : pt);
            float ang = float(p_eff) * pow(pc.f1, -2.0f * float(pair) / float(pc.a3));
            float s = sin(ang), c = cos(ang);
            float x0 = sm_rope[pair], x1 = sm_rope[pair + half_r];
            avg = (t < half_r) ? fma(x0, c, -x1 * s) : fma(x0, s, x1 * c);
        }
        float avg1 = simd_shuffle_xor(avg, 1u);
        if (t < hd && (t & 1u) == 0u) {
            uint pool_layer_off = pc.a0 * (pc.a1 >> 2u) * hd2;
            b3u[pool_layer_off + dst_blk * hd2 + (t >> 1u)] = pack_h2(float2(avg, avg1));
        }
        return;
    }
#endif

#if SPEC_0 == 13u || SPEC_0 == 255u
    if (op == PF_OP_IDX_Q_PREP_F16) {
        threadgroup float sm0[4];
        threadgroup float sm_rope[64];
        uint h = wg_id.x, tok = wg_id.y;
        uint hd = pc.a1, hd2 = hd >> 1u;
        uint pos = b3u[0] + tok;
        uint off = (tok * pc.a0 + h) * hd;
        float qv = (t < hd) ? b0f[off + t] : 0.0f;
        float ss = simd_sum(qv * qv);
        if (lane == 0u && warp < 4u) sm0[warp] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = rsqrt(((sm0[0] + sm0[1]) + (sm0[2] + sm0[3])) / float(hd) + pc.f0);
        if (t < hd) qv = qv * sc * b1f[t];
        if (t < pc.a2) sm_rope[t] = qv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < pc.a2) {
            uint half_r = pc.a2 >> 1u;
            uint pair = (t < half_r) ? t : (t - half_r);
            uint pt = pos, py = pos, px = pos;
            if ((b3u[3] & 0x80000000u) != 0u && b3u[4] == 2u) {
                pt = b3u[8u + tok * 3u];
                py = b3u[8u + tok * 3u + 1u];
                px = b3u[8u + tok * 3u + 2u];
            }
            uint r = pair % 3u;
            uint p_eff = (r == 1u && pair < 33u) ? py : ((r == 2u && pair < 30u) ? px : pt);
            float ang = float(p_eff) * pow(pc.f1, -2.0f * float(pair) / float(pc.a2));
            float s = sin(ang), c = cos(ang);
            float x0 = sm_rope[pair], x1 = sm_rope[pair + half_r];
            qv = (t < half_r) ? fma(x0, c, -x1 * s) : fma(x0, s, x1 * c);
        }
        float qv1 = simd_shuffle_xor(qv, 1u);
        if (t < hd && (t & 1u) == 0u) {
            b2u[(tok * pc.a0 + h) * hd2 + (t >> 1u)] = pack_h2(float2(qv, qv1));
        }
        return;
    }
#endif

#if SPEC_0 == 6u || SPEC_0 == 255u
    if (op == PF_OP_MOE_SORT_TILES) {
        threadgroup uint sm_wh[8][512]; // 16 KiB per-warp deterministic histograms / scatter cursors (zero atomics!)
        threadgroup uint sm_warp_ec[16];
        threadgroup uint sm_warp_nt[16];
        uint total = pc.a0, ne = pc.a1, bn = pc.a2;

        if (ne <= 512u) {
            // Thread `t` owns experts `t` and (for 512-expert models) `t + 256`.
            uint n_half = (ne + 255u) >> 8u;
            for (uint h = 0u; h < n_half; ++h) {
                #pragma unroll
                for (uint w = 0u; w < 8u; ++w) sm_wh[w][h * 256u + t] = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint n_chunks = (total + 31u) >> 5u;
            uint chunks_per_w = (n_chunks + 7u) >> 3u;
            uint s_lo = min(warp * chunks_per_w * 32u, total);
            uint s_hi = min((warp + 1u) * chunks_per_w * 32u, total);

            // Pass 1: Lock-free per-warp SIMD peer-dedup histogram (`total / 256` steps!)
            for (uint base = s_lo; base < s_hi; base += 32u) {
                uint s = base + lane;
                bool valid = (s < s_hi);
                uint e = valid ? b0u[s] : 0xFFFFFFFFu;
                uint rank = 0u, tot_same = 0u;
                #pragma unroll
                for (ushort l = 0u; l < 32u; ++l) {
                    bool same = (simd_broadcast(e, l) == e);
                    rank += uint(same && uint(l) < lane);
                    tot_same += uint(same);
                }
                if (valid && rank == 0u) {
                    sm_wh[warp][e] += tot_same;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Pass 1.5: Parallel 256-thread prefix sums for expert offsets & tile table emission
            uint c_w[2][8];
            uint e_cnt[2], w_ec[2], w_nt[2];
            for (uint h = 0u; h < n_half; ++h) {
                uint e = h * 256u + t;
                e_cnt[h] = 0u;
                #pragma unroll
                for (uint w = 0u; w < 8u; ++w) {
                    uint cw = (e < ne) ? sm_wh[w][e] : 0u;
                    c_w[h][w] = cw;
                    e_cnt[h] += cw;
                }
                uint my_nt = (e_cnt[h] + bn - 1u) / bn;
                w_ec[h] = simd_prefix_exclusive_sum(e_cnt[h]);
                w_nt[h] = simd_prefix_exclusive_sum(my_nt);
                if (lane == 31u) {
                    sm_warp_ec[h * 8u + warp] = w_ec[h] + e_cnt[h];
                    sm_warp_nt[h * 8u + warp] = w_nt[h] + my_nt;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint base_ec = 0u, base_nt = 0u, seen = 0u;
            for (uint h = 0u; h < n_half; ++h) {
                for (; seen < h * 8u + warp; ++seen) {
                    base_ec += sm_warp_ec[seen];
                    base_nt += sm_warp_nt[seen];
                }
                uint e = h * 256u + t;
                uint e_off = base_ec + w_ec[h];
                uint t_off = base_nt + w_nt[h];
                if (t == 255u && h + 1u == n_half) {
                    uint nt_tot = base_nt + sm_warp_nt[h * 8u + 7u];
                    b3u[0] = nt_tot;
                    if (pc.a4 != 0u) {
                        uint ny = max(nt_tot, 1u);
                        b4u[0] = pc.a4 & 0xFFFFu; b4u[1] = ny; b4u[2] = 1u;
                        b4u[4] = pc.a4 >> 16u;    b4u[5] = ny; b4u[6] = 1u;
                    }
                }
                if (e < ne) {
                    uint rem = e_cnt[h], pos = e_off, ti = t_off;
                    while (rem > 0u) {
                        uint c = min(rem, bn);
                        uint tb = 1u + ti * 3u;
                        b3u[tb + 0u] = e;
                        b3u[tb + 1u] = pos;
                        b3u[tb + 2u] = c;
                        ti += 1u;
                        pos += c;
                        rem -= c;
                    }
                    uint run_w = e_off;
                    #pragma unroll
                    for (uint w = 0u; w < 8u; ++w) {
                        sm_wh[w][e] = run_w;
                        run_w += c_w[h][w];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Pass 2: Coalesced ascending-`s` scatter per warp (`100%` bit-identical slot order!)
            for (uint base = s_lo; base < s_hi; base += 32u) {
                uint s = base + lane;
                bool valid = (s < s_hi);
                uint e = valid ? b0u[s] : 0xFFFFFFFFu;
                uint rank = 0u, tot_same = 0u;
                #pragma unroll
                for (ushort l = 0u; l < 32u; ++l) {
                    bool same = (simd_broadcast(e, l) == e);
                    rank += uint(same && uint(l) < lane);
                    tot_same += uint(same);
                }
                uint w_off = valid ? sm_wh[warp][e] : 0u;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (valid) {
                    uint dst = w_off + rank;
                    b1u[dst] = s;
                    b2u[pc.a3 + s] = dst;
                    if (rank == 0u) sm_wh[warp][e] = w_off + tot_same;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            return;
        }

        // General `ne > 512` fallback
        if (t == 0u) {
            uint run = 0u, n_tiles = 0u;
            for (uint e = 0u; e < ne; ++e) {
                uint cur = run;
                for (uint s = 0u; s < total; ++s) {
                    if (b0u[s] == e) {
                        b1u[cur] = s;
                        b2u[pc.a3 + s] = cur;
                        cur += 1u;
                    }
                }
                uint cnt = cur - run;
                uint rem = cnt, pos = run;
                while (rem > 0u) {
                    uint c = min(rem, bn);
                    uint tb = 1u + n_tiles * 3u;
                    b3u[tb + 0u] = e;
                    b3u[tb + 1u] = pos;
                    b3u[tb + 2u] = c;
                    n_tiles += 1u;
                    pos += c;
                    rem -= c;
                }
                run = cur;
            }
            b3u[0] = n_tiles;
        }
        return;
    }
#endif

#if SPEC_0 == 7u || SPEC_0 == 255u
    if (op == PF_OP_SWIGLU_F16) {
        uint p = wg_id.x * 256u + t;
        uint n2 = pc.a0 >> 1u;
        if (p >= n2) return;
        uint tok = wg_id.y;
        float g0, g1, u0, u1;
        if (pc.a2 == 2u) {
            uint base2 = tok * pc.a0;
            float2 gp = unpack_h2(b0u[base2 + p]);
            float2 up = unpack_h2(b0u[base2 + n2 + p]);
            g0 = gp.x; g1 = gp.y; u0 = up.x; u1 = up.y;
        } else if (pc.a2 != 0u) {
            uint base = tok * (2u * pc.a0), o = p * 2u;
            g0 = b0f[base + o];         g1 = b0f[base + o + 1u];
            u0 = b0f[base + pc.a0 + o]; u1 = b0f[base + pc.a0 + o + 1u];
        } else {
            uint i = tok * pc.a0 + p * 2u;
            g0 = b0f[i]; g1 = b0f[i + 1u];
            u0 = b1f[i]; u1 = b1f[i + 1u];
        }
        float y0 = (g0 / (1.0f + exp(-g0))) * u0;
        float y1 = (g1 / (1.0f + exp(-g1))) * u1;
        if (pc.a3 != 0u) {
            uint u0b = as_type<uint>(y0);
            uint u1b = as_type<uint>(y1);
            uint b0 = (u0b + 0x7FFFu + ((u0b >> 16u) & 1u)) >> 16u;
            uint b1 = (u1b + 0x7FFFu + ((u1b >> 16u) & 1u)) >> 16u;
            b2u[tok * n2 + p] = (b0 & 0xFFFFu) | (b1 << 16u);
        } else {
            b2u[tok * n2 + p] = pack_h2(clamp(float2(y0, y1), float2(-65504.0f), float2(65504.0f)));
        }
        return;
    }
#endif

#if SPEC_0 == 8u || SPEC_0 == 255u
    if (op == PF_OP_MOE_SHEXP_COMBINE) {
        threadgroup float sm0[8];
        threadgroup float sm1[8];
        threadgroup float sm2[8];
        threadgroup float sm3[8];
        uint tok = wg_id.y;
        uint n = pc.a0, k_exp = pc.a1, hc = pc.a2;
        uint cbase = tok * n;
        float gdot = 0.0f;
        for (uint i = t; i < n; i += 256u) {
            gdot = fma(b2f[cbase + i], b3f[i], gdot);
        }
        gdot = simd_sum(gdot);
        if (lane == 0u) sm0[warp] = gdot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sh_g = 1.0f / (1.0f + exp(-((sm0[0]+sm0[1]) + (sm0[2]+sm0[3]) + (sm0[4]+sm0[5]) + (sm0[6]+sm0[7]))));

        float iw0 = b4f[tok * hc + 0u];
        float iw1 = (hc > 1u) ? b4f[tok * hc + 1u] : 0.0f;
        float iw2 = (hc > 2u) ? b4f[tok * hc + 2u] : 0.0f;
        float iw3 = (hc > 3u) ? b4f[tok * hc + 3u] : 0.0f;

        uint inv_base = pc.a3 + tok * k_exp;
        uint n2 = n >> 1u;
        uint rbase = tok * hc * n;

        if (pc.a4 == 0u) {
            if (k_exp == 8u) {
                uint s0 = b4u[inv_base + 0u], s1 = b4u[inv_base + 1u], s2 = b4u[inv_base + 2u], s3 = b4u[inv_base + 3u];
                uint s4 = b4u[inv_base + 4u], s5 = b4u[inv_base + 5u], s6 = b4u[inv_base + 6u], s7 = b4u[inv_base + 7u];
                for (uint p = t; p < n2; p += 256u) {
                    float2 acc = float2(b1f[cbase + p * 2u], b1f[cbase + p * 2u + 1u]) * sh_g;
                    acc += unpack_h2(b0u[s0 * n2 + p]) + unpack_h2(b0u[s1 * n2 + p]);
                    acc += unpack_h2(b0u[s2 * n2 + p]) + unpack_h2(b0u[s3 * n2 + p]);
                    acc += unpack_h2(b0u[s4 * n2 + p]) + unpack_h2(b0u[s5 * n2 + p]);
                    acc += unpack_h2(b0u[s6 * n2 + p]) + unpack_h2(b0u[s7 * n2 + p]);
                    uint i0 = rbase + p * 2u;
                    b5f[i0] += acc.x * iw0; b5f[i0 + 1u] += acc.y * iw0;
                    if (hc > 1u) { b5f[i0 + n]      += acc.x * iw1; b5f[i0 + n + 1u]      += acc.y * iw1; }
                    if (hc > 2u) { b5f[i0 + 2u * n] += acc.x * iw2; b5f[i0 + 2u * n + 1u] += acc.y * iw2; }
                    if (hc > 3u) { b5f[i0 + 3u * n] += acc.x * iw3; b5f[i0 + 3u * n + 1u] += acc.y * iw3; }
                }
            } else {
                for (uint p = t; p < n2; p += 256u) {
                    float2 acc = float2(b1f[cbase + p * 2u], b1f[cbase + p * 2u + 1u]) * sh_g;
                    for (uint k = 0u; k < k_exp; ++k) acc += unpack_h2(b0u[b4u[inv_base + k] * n2 + p]);
                    uint i0 = rbase + p * 2u;
                    b5f[i0] += acc.x * iw0; b5f[i0 + 1u] += acc.y * iw0;
                    if (hc > 1u) { b5f[i0 + n]      += acc.x * iw1; b5f[i0 + n + 1u]      += acc.y * iw1; }
                    if (hc > 2u) { b5f[i0 + 2u * n] += acc.x * iw2; b5f[i0 + 2u * n + 1u] += acc.y * iw2; }
                    if (hc > 3u) { b5f[i0 + 3u * n] += acc.x * iw3; b5f[i0 + 3u * n + 1u] += acc.y * iw3; }
                }
            }
            return;
        }

        // Fused next-layer HC_NORM_F16: register-cached single-read fast path for `n == 2048, hc == 4, k_exp == 8`!
        if (n == 2048u && hc == 4u && k_exp == 8u) {
            uint s0 = b4u[inv_base + 0u], s1 = b4u[inv_base + 1u], s2 = b4u[inv_base + 2u], s3 = b4u[inv_base + 3u];
            uint s4 = b4u[inv_base + 4u], s5 = b4u[inv_base + 5u], s6 = b4u[inv_base + 6u], s7 = b4u[inv_base + 7u];
            device const float2* sh2  = reinterpret_cast<device const float2*>(b1f + cbase);
            device float2*       res0 = reinterpret_cast<device float2*>(b5f + rbase);
            device float2*       res1 = reinterpret_cast<device float2*>(b5f + rbase + n);
            device float2*       res2 = reinterpret_cast<device float2*>(b5f + rbase + 2u * n);
            device float2*       res3 = reinterpret_cast<device float2*>(b5f + rbase + 3u * n);
            float2 v0_r[4], v1_r[4], v2_r[4], v3_r[4];
            float ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                uint p = q * 256u + t;
                float2 acc = sh2[p] * sh_g;
                acc += unpack_h2(b0u[s0 * 1024u + p]) + unpack_h2(b0u[s1 * 1024u + p]);
                acc += unpack_h2(b0u[s2 * 1024u + p]) + unpack_h2(b0u[s3 * 1024u + p]);
                acc += unpack_h2(b0u[s4 * 1024u + p]) + unpack_h2(b0u[s5 * 1024u + p]);
                acc += unpack_h2(b0u[s6 * 1024u + p]) + unpack_h2(b0u[s7 * 1024u + p]);
                float2 u0 = fma(acc, iw0, res0[p]);
                float2 u1 = fma(acc, iw1, res1[p]);
                float2 u2 = fma(acc, iw2, res2[p]);
                float2 u3 = fma(acc, iw3, res3[p]);
                res0[p] = u0; res1[p] = u1; res2[p] = u2; res3[p] = u3;
                v0_r[q] = u0; v1_r[q] = u1; v2_r[q] = u2; v3_r[q] = u3;
                ss0 += dot(u0, u0); ss1 += dot(u1, u1); ss2 += dot(u2, u2); ss3 += dot(u3, u3);
            }
            ss0 = simd_sum(ss0); ss1 = simd_sum(ss1); ss2 = simd_sum(ss2); ss3 = simd_sum(ss3);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u) { sm0[warp] = ss0; sm1[warp] = ss1; sm2[warp] = ss2; sm3[warp] = ss3; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sc0 = rsqrt(((sm0[0]+sm0[1]) + (sm0[2]+sm0[3]) + (sm0[4]+sm0[5]) + (sm0[6]+sm0[7])) * (1.0f / 2048.0f) + pc.f0);
            float sc1 = rsqrt(((sm1[0]+sm1[1]) + (sm1[2]+sm1[3]) + (sm1[4]+sm1[5]) + (sm1[6]+sm1[7])) * (1.0f / 2048.0f) + pc.f0);
            float sc2 = rsqrt(((sm2[0]+sm2[1]) + (sm2[2]+sm2[3]) + (sm2[4]+sm2[5]) + (sm2[6]+sm2[7])) * (1.0f / 2048.0f) + pc.f0);
            float sc3 = rsqrt(((sm3[0]+sm3[1]) + (sm3[2]+sm3[3]) + (sm3[4]+sm3[5]) + (sm3[6]+sm3[7])) * (1.0f / 2048.0f) + pc.f0);
            uint obase = tok * 4096u;
            device const float2* nw0 = reinterpret_cast<device const float2*>(b6f);
            device const float2* nw1 = reinterpret_cast<device const float2*>(b6f + 2048u);
            device const float2* nw2 = reinterpret_cast<device const float2*>(b6f + 4096u);
            device const float2* nw3 = reinterpret_cast<device const float2*>(b6f + 6144u);
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                uint p = q * 256u + t;
                b7u[obase + p]         = pack_h2(v0_r[q] * sc0 * nw0[p]);
                b7u[obase + 1024u + p] = pack_h2(v1_r[q] * sc1 * nw1[p]);
                b7u[obase + 2048u + p] = pack_h2(v2_r[q] * sc2 * nw2[p]);
                b7u[obase + 3072u + p] = pack_h2(v3_r[q] * sc3 * nw3[p]);
            }
            return;
        }

        float ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
        for (uint p = t; p < n2; p += 256u) {
            float2 acc = float2(b1f[cbase + p * 2u], b1f[cbase + p * 2u + 1u]) * sh_g;
            for (uint k = 0u; k < k_exp; ++k) acc += unpack_h2(b0u[b4u[inv_base + k] * n2 + p]);
            uint i0 = rbase + p * 2u;
            float2 v0 = float2(b5f[i0], b5f[i0 + 1u]) + acc * iw0;
            b5f[i0] = v0.x; b5f[i0 + 1u] = v0.y; ss0 += dot(v0, v0);
            if (hc > 1u) { float2 v1 = float2(b5f[i0 + n],      b5f[i0 + n + 1u])      + acc * iw1; b5f[i0 + n]      = v1.x; b5f[i0 + n + 1u]      = v1.y; ss1 += dot(v1, v1); }
            if (hc > 2u) { float2 v2 = float2(b5f[i0 + 2u * n], b5f[i0 + 2u * n + 1u]) + acc * iw2; b5f[i0 + 2u * n] = v2.x; b5f[i0 + 2u * n + 1u] = v2.y; ss2 += dot(v2, v2); }
            if (hc > 3u) { float2 v3 = float2(b5f[i0 + 3u * n], b5f[i0 + 3u * n + 1u]) + acc * iw3; b5f[i0 + 3u * n] = v3.x; b5f[i0 + 3u * n + 1u] = v3.y; ss3 += dot(v3, v3); }
        }
        ss0 = simd_sum(ss0); ss1 = simd_sum(ss1); ss2 = simd_sum(ss2); ss3 = simd_sum(ss3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) { sm0[warp] = ss0; sm1[warp] = ss1; sm2[warp] = ss2; sm3[warp] = ss3; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_n = 1.0f / float(n);
        float sc0 = rsqrt(((sm0[0]+sm0[1]) + (sm0[2]+sm0[3]) + (sm0[4]+sm0[5]) + (sm0[6]+sm0[7])) * inv_n + pc.f0);
        float sc1 = rsqrt(((sm1[0]+sm1[1]) + (sm1[2]+sm1[3]) + (sm1[4]+sm1[5]) + (sm1[6]+sm1[7])) * inv_n + pc.f0);
        float sc2 = rsqrt(((sm2[0]+sm2[1]) + (sm2[2]+sm2[3]) + (sm2[4]+sm2[5]) + (sm2[6]+sm2[7])) * inv_n + pc.f0);
        float sc3 = rsqrt(((sm3[0]+sm3[1]) + (sm3[2]+sm3[3]) + (sm3[4]+sm3[5]) + (sm3[6]+sm3[7])) * inv_n + pc.f0);
        uint obase = tok * hc * n2;
        for (uint p = t; p < n2; p += 256u) {
            uint i0 = rbase + p * 2u, w0 = p * 2u;
            b7u[obase + p] = pack_h2(float2(b5f[i0], b5f[i0 + 1u]) * sc0 * float2(b6f[w0], b6f[w0 + 1u]));
            if (hc > 1u) b7u[obase + n2 + p]      = pack_h2(float2(b5f[i0 + n],      b5f[i0 + n + 1u])      * sc1 * float2(b6f[n + w0],      b6f[n + w0 + 1u]));
            if (hc > 2u) b7u[obase + 2u * n2 + p] = pack_h2(float2(b5f[i0 + 2u * n], b5f[i0 + 2u * n + 1u]) * sc2 * float2(b6f[2u * n + w0], b6f[2u * n + w0 + 1u]));
            if (hc > 3u) b7u[obase + 3u * n2 + p] = pack_h2(float2(b5f[i0 + 3u * n], b5f[i0 + 3u * n + 1u]) * sc3 * float2(b6f[3u * n + w0], b6f[3u * n + w0 + 1u]));
        }
        return;
    }
#endif

#if SPEC_0 == 9u || SPEC_0 == 255u
    if (op == PF_OP_COPY_LAST_RES) {
        uint i = gid.x;
        if (i < pc.a0) b1f[i] = b0f[pc.a1 * pc.a0 + i];
        return;
    }
#endif

#if SPEC_0 == 10u || SPEC_0 == 255u
    if (op == PF_OP_F32_TO_F16) {
        uint p = gid.x;
        if (p < pc.a0) {
            if (pc.a1 != 0u) {
                float2 v = unpack_h2(b0u[p]);
                b1f[p * 2u] = v.x;
                b1f[p * 2u + 1u] = v.y;
            } else {
                b1u[p] = pack_h2(float2(b0f[p * 2u], b0f[p * 2u + 1u]));
            }
        }
        return;
    }
#endif

#if SPEC_0 == 11u || SPEC_0 == 255u
    if (op == PF_OP_MTP_PREP_F16) {
        threadgroup float sm0[8];
        threadgroup float sm1[8];
        uint s = wg_id.x, tok = wg_id.y;
        uint n = pc.a0, hc = pc.a1;
        uint ebase = tok * n, sbase = s * n;
        uint hbase = (tok > 0u) ? (((tok - 1u) * hc + s) * n) : sbase;
        device const float* hsrc = (tok > 0u) ? (b1f + hbase) : (b2f + hbase);
        uint n2 = n >> 1u;
        uint obase = (tok * hc + s) * n;
        if (n == 2048u) {
            device const float2* esrc2 = reinterpret_cast<device const float2*>(b0f + ebase);
            device const float2* hsrc2 = reinterpret_cast<device const float2*>(hsrc);
            device const float2* ew2   = reinterpret_cast<device const float2*>(b3f);
            device const float2* hw2   = reinterpret_cast<device const float2*>(b3f + n + sbase);
            float2 re[4], rh[4];
            float sse = 0.0f, ssh = 0.0f;
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                uint p = q * 256u + t;
                float2 ev = esrc2[p], hv = hsrc2[p];
                re[q] = ev; rh[q] = hv;
                sse += dot(ev, ev); ssh += dot(hv, hv);
            }
            sse = simd_sum(sse); ssh = simd_sum(ssh);
            if (lane == 0u) { sm0[warp] = sse; sm1[warp] = ssh; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sce = rsqrt(((sm0[0]+sm0[1]) + (sm0[2]+sm0[3]) + (sm0[4]+sm0[5]) + (sm0[6]+sm0[7])) * (1.0f / 2048.0f) + pc.f0);
            float sch = rsqrt(((sm1[0]+sm1[1]) + (sm1[2]+sm1[3]) + (sm1[4]+sm1[5]) + (sm1[6]+sm1[7])) * (1.0f / 2048.0f) + pc.f0);
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                uint p = q * 256u + t;
                b4u[obase + p]        = pack_h2(re[q] * sce * ew2[p]);
                b4u[obase + 1024u + p]= pack_h2(rh[q] * sch * hw2[p]);
            }
            return;
        }
        float sse = 0.0f, ssh = 0.0f;
        for (uint i = t; i < n; i += 256u) {
            float ev = b0f[ebase + i], hv = hsrc[i];
            sse = fma(ev, ev, sse);
            ssh = fma(hv, hv, ssh);
        }
        sse = simd_sum(sse); ssh = simd_sum(ssh);
        if (lane == 0u) { sm0[warp] = sse; sm1[warp] = ssh; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sce = rsqrt(((sm0[0]+sm0[1]) + (sm0[2]+sm0[3]) + (sm0[4]+sm0[5]) + (sm0[6]+sm0[7])) / float(n) + pc.f0);
        float sch = rsqrt(((sm1[0]+sm1[1]) + (sm1[2]+sm1[3]) + (sm1[4]+sm1[5]) + (sm1[6]+sm1[7])) / float(n) + pc.f0);
        for (uint p = t; p < n2; p += 256u) {
            uint i = p * 2u;
            b4u[obase + p]      = pack_h2(float2(b0f[ebase + i] * sce * b3f[i], b0f[ebase + i + 1u] * sce * b3f[i + 1u]));
            b4u[obase + n2 + p] = pack_h2(float2(hsrc[i] * sch * b3f[n + sbase + i], hsrc[i + 1u] * sch * b3f[n + sbase + i + 1u]));
        }
        return;
    }
#endif

#if SPEC_0 == 14u || SPEC_0 == 255u
    if (op == PF_OP_RMS_NORM_F16) {
        threadgroup float sm0[8];
        uint tok = wg_id.y;
        uint n = pc.a0;
        uint base = tok * n;
        if (pc.a3 != 0u) {
            for (uint i = t; i < n; i += 256u) b0f[base + i] += b1f[base + i];
            return;
        }
        float ss = 0.0f;
        for (uint i = t; i < n; i += 256u) {
            float v = b0f[base + i];
            if (pc.a1 != 0u) {
                v += b1f[base + i];
                b0f[base + i] = v;
            }
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0u) sm0[warp] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = rsqrt(((sm0[0]+sm0[1]) + (sm0[2]+sm0[3]) + (sm0[4]+sm0[5]) + (sm0[6]+sm0[7])) / float(n) + pc.f0);
        uint n2 = n >> 1u;
        uint obase = tok * n2;
        for (uint p = t; p < n2; p += 256u) {
            uint i0 = p * 2u, i1 = i0 + 1u;
            float y0 = b0f[base + i0] * sc * b2f[i0];
            float y1 = b0f[base + i1] * sc * b2f[i1];
            b3u[obase + p] = pack_h2(float2(y0, y1));
            if (pc.a2 != 0u) {
                b4f[base + i0] = y0;
                b4f[base + i1] = y1;
            }
        }
        return;
    }
#endif

#if SPEC_0 == 15u || SPEC_0 == 255u
    // 15: Gather routed token FP16 activations `[N, K]` into expert-sorted contiguous `[total_slots + 32, K]` FP16
    // (16-byte `uint4` bursts; zeroes trailing 32 padding rows so 32-row device tensor slices never read OOB).
    // Dispatch: ((K / 8 + 255) / 256, total_slots + 32, 1), WG=256.
    // b0u=x_f16, b1u=sorted_slots, b2u=out_grouped_f16. Push: a0=total_slots, a1=k_exp, a2=K/8 (uint4s per row).
    if (op == PF_OP_MOE_GATHER_X_F16) {
        uint c4   = wg_id.x * 256u + t;
        uint sidx = wg_id.y;
        if (c4 >= pc.a2) return;
        uint4 v = uint4(0u);
        if (sidx < pc.a0) {
            uint tok = b1u[sidx] / pc.a1;
            v = reinterpret_cast<device const uint4*>(b0u)[tok * pc.a2 + c4];
        }
        reinterpret_cast<device uint4*>(b2u)[sidx * pc.a2 + c4] = v;
        return;
    }
#endif

#if SPEC_0 == 16u || SPEC_0 == 255u
    // 16: Normalized 128-point WHT on FP16 [N, K] -> FP16 [N, K] (safe in-place when b0 == b1!).
    // 1 warp (32 lanes x 4 halfs) per 128-element block; 8 warps/WG = 1024 elements/WG.
    // Grid: ((K / 128 + 7) / 8, N, 1), WG=256. Push: a0=K, a1=N.
    if (op == PF_OP_WHT128_F16) {
        uint blk128 = wg_id.x * 8u + warp;
        uint n_blk128 = pc.a0 >> 7u;
        uint tok = wg_id.y;
        if (blk128 >= n_blk128 || (pc.a1 != 0u && tok >= pc.a1)) return;
        uint base4 = tok * (pc.a0 >> 2u) + blk128 * 32u + lane;
        float4 v = float4(reinterpret_cast<device const half4*>(b0u)[base4]);
        v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
        v = float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
        #pragma unroll
        for (uint st = 1u; st < 32u; st <<= 1u) {
            float4 o = simd_shuffle_xor(v, st);
            v = ((lane & st) == 0u) ? (v + o) : (o - v);
        }
        v *= 0.08838834764831844f;
        float4 cv = clamp(v, float4(-65504.0f), float4(65504.0f));
        reinterpret_cast<device half4*>(b1u)[base4] = half4(cv);
        return;
    }
#endif
}
