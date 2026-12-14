// LMTL_SLOTS: 0, 1, 2, 3, 4, 5, 6, 7
// LMTL_PUSH: 30
// Native Apple Silicon port of `qwen4_pf_ops.comp` (batched prefill ops for Qwen4 `qwen4exp`).
// SPEC_0 (id=0): SPEC_OP (dead-code-eliminates all unused ops per pipeline)
#include <metal_stdlib>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 255u
#endif
constexpr constant uint SPEC_OP = SPEC_0;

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

constant uint PF_OP_HC_NORM_F16       = 0u;
constant uint PF_OP_HC_LO_SILU_F16    = 1u;
constant uint PF_OP_PLE_CONV_ADD      = 2u;
constant uint PF_OP_GDN_CONV_SILU     = 3u;
constant uint PF_OP_GDN_NORM_GATE_F16 = 4u;
constant uint PF_OP_IDX_K_POOL        = 5u;
constant uint PF_OP_MOE_SORT_TILES    = 6u;
constant uint PF_OP_SWIGLU_F16        = 7u;
constant uint PF_OP_MOE_SHEXP_COMBINE = 8u;
constant uint PF_OP_COPY_LAST_RES     = 9u;
constant uint PF_OP_F32_TO_F16        = 10u;
constant uint PF_OP_MTP_PREP_F16      = 11u;
constant uint PF_OP_HC_COMBINE_NORM_F16 = 12u;
constant uint PF_OP_IDX_Q_PREP_F16    = 13u;
constant uint PF_OP_RMS_NORM_F16      = 14u;

inline float warp_sum(float v) {
    v += simd_shuffle_xor(v, 16u);
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

inline uint pack_f16x2(float a, float b) {
    return as_type<uint>(half2(a, b));
}

kernel void main0(
    device float* b0f [[buffer(0)]],
    device float* b1f [[buffer(1)]],
    device float* b2f [[buffer(2)]],
    device float* b3f [[buffer(3)]],
    device float* b4f [[buffer(4)]],
    device float* b5f [[buffer(5)]],
    device const float* b6f [[buffer(6)]],
    device uint* b7u [[buffer(7)]],
    constant Pc& pc [[buffer(30)]],
    uint3 wg_id [[threadgroup_position_in_grid]],
    uint3 tg_per_grid [[threadgroups_per_grid]],
    uint3 gid [[thread_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]
) {
    device uint* b0u = reinterpret_cast<device uint*>(b0f);
    device uint* b1u = reinterpret_cast<device uint*>(b1f);
    device uint* b2u = reinterpret_cast<device uint*>(b2f);
    device uint* b3u = reinterpret_cast<device uint*>(b3f);
    device uint* b4u = reinterpret_cast<device uint*>(b4f);
    device uint* b5u = reinterpret_cast<device uint*>(b5f);

    threadgroup float sm0[8];
    threadgroup float sm1[8];
    threadgroup float sm2[8];
    threadgroup float sm3[8];
    threadgroup float sm_rope[64];
    threadgroup atomic_uint sm_hist[256];
    threadgroup atomic_uint sm_off[256];
    threadgroup atomic_uint sm_cur[256];

    uint lane = t & 31u;
    uint warp = t >> 5u;
    uint op = (SPEC_OP < 255u) ? SPEC_OP : pc.op;

    // 0: Grouped RMSNorm over `hc` streams -> packed F16 `xn_f16 [N, hc, n_embd/2 u32]`.
    // Dispatch: (hc, N, 1). b0=res_hc, b1=w_norm, b2u=xn_f16. Push: a0=n_embd, a1=hc, f0=eps.
    if (op == PF_OP_HC_NORM_F16) {
        uint s = wg_id.x;
        uint tok = wg_id.y;
        uint n = pc.a0;
        uint hc = pc.a1;
        uint base = (tok * hc + s) * n;
        uint wbase = s * n;
        uint n2 = n >> 1u;
        uint obase = (tok * hc + s) * n2;
        if (n == 2048u) {
            float2 r0 = float2(b0f[base + (0u * 256u + t) * 2u], b0f[base + (0u * 256u + t) * 2u + 1u]);
            float2 r1 = float2(b0f[base + (1u * 256u + t) * 2u], b0f[base + (1u * 256u + t) * 2u + 1u]);
            float2 r2 = float2(b0f[base + (2u * 256u + t) * 2u], b0f[base + (2u * 256u + t) * 2u + 1u]);
            float2 r3 = float2(b0f[base + (3u * 256u + t) * 2u], b0f[base + (3u * 256u + t) * 2u + 1u]);
            float ss = dot(r0, r0) + dot(r1, r1) + dot(r2, r2) + dot(r3, r3);
            ss = warp_sum(ss);
            if (lane == 0u) { sm0[warp] = ss; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sc = rsqrt((sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) * (1.0 / 2048.0) + pc.f0);
            uint p0 = 0u * 256u + t; b2u[obase + p0] = pack_f16x2(r0.x * sc * b1f[wbase + p0*2u], r0.y * sc * b1f[wbase + p0*2u + 1u]);
            uint p1 = 1u * 256u + t; b2u[obase + p1] = pack_f16x2(r1.x * sc * b1f[wbase + p1*2u], r1.y * sc * b1f[wbase + p1*2u + 1u]);
            uint p2 = 2u * 256u + t; b2u[obase + p2] = pack_f16x2(r2.x * sc * b1f[wbase + p2*2u], r2.y * sc * b1f[wbase + p2*2u + 1u]);
            uint p3 = 3u * 256u + t; b2u[obase + p3] = pack_f16x2(r3.x * sc * b1f[wbase + p3*2u], r3.y * sc * b1f[wbase + p3*2u + 1u]);
            return;
        }
        float ss = 0.0;
        for (uint i = t; i < n; i += 256u) {
            float v = b0f[base + i];
            ss += v * v;
        }
        ss = warp_sum(ss);
        if (lane == 0u) { sm0[warp] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = rsqrt((sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) / float(n) + pc.f0);
        for (uint p = t; p < n2; p += 256u) {
            uint i = p * 2u;
            float y0 = b0f[base + i] * sc * b1f[wbase + i];
            float y1 = b0f[base + i + 1u] * sc * b1f[wbase + i + 1u];
            b2u[obase + p] = pack_f16x2(y0, y1);
        }
        return;
    }

    // 12: Fused HC_COMBINE (res_hc[s] += sub * inject_w[s]) + next HC_NORM_F16 -> xn_f16!
    // Dispatch: (hc, N, 1). b0=res_hc, b1=sub [N, n_embd], b2=inject_w [N, hc], b3=w_norm [hc, n_embd], b4u=xn_f16.
    // Push: a0=n_embd, a1=hc, f0=eps.
    if (op == PF_OP_HC_COMBINE_NORM_F16) {
        uint s = wg_id.x;
        uint tok = wg_id.y;
        uint n = pc.a0;
        uint hc = pc.a1;
        uint base = (tok * hc + s) * n;
        uint sbase = tok * n;
        uint wbase = s * n;
        uint n2 = n >> 1u;
        uint obase = (tok * hc + s) * n2;
        float iw = b2f[tok * hc + s];
        if (n == 2048u) {
            uint p0 = 0u * 256u + t;
            uint p1 = 1u * 256u + t;
            uint p2 = 2u * 256u + t;
            uint p3 = 3u * 256u + t;
            float2 r0 = float2(b0f[base + p0*2u], b0f[base + p0*2u + 1u]) + float2(b1f[sbase + p0*2u], b1f[sbase + p0*2u + 1u]) * iw;
            float2 r1 = float2(b0f[base + p1*2u], b0f[base + p1*2u + 1u]) + float2(b1f[sbase + p1*2u], b1f[sbase + p1*2u + 1u]) * iw;
            float2 r2 = float2(b0f[base + p2*2u], b0f[base + p2*2u + 1u]) + float2(b1f[sbase + p2*2u], b1f[sbase + p2*2u + 1u]) * iw;
            float2 r3 = float2(b0f[base + p3*2u], b0f[base + p3*2u + 1u]) + float2(b1f[sbase + p3*2u], b1f[sbase + p3*2u + 1u]) * iw;
            b0f[base + p0*2u] = r0.x; b0f[base + p0*2u + 1u] = r0.y;
            b0f[base + p1*2u] = r1.x; b0f[base + p1*2u + 1u] = r1.y;
            b0f[base + p2*2u] = r2.x; b0f[base + p2*2u + 1u] = r2.y;
            b0f[base + p3*2u] = r3.x; b0f[base + p3*2u + 1u] = r3.y;
            float ss = dot(r0, r0) + dot(r1, r1) + dot(r2, r2) + dot(r3, r3);
            ss = warp_sum(ss);
            if (lane == 0u) { sm0[warp] = ss; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sc = rsqrt((sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) * (1.0 / 2048.0) + pc.f0);
            b4u[obase + p0] = pack_f16x2(r0.x * sc * b3f[wbase + p0*2u], r0.y * sc * b3f[wbase + p0*2u + 1u]);
            b4u[obase + p1] = pack_f16x2(r1.x * sc * b3f[wbase + p1*2u], r1.y * sc * b3f[wbase + p1*2u + 1u]);
            b4u[obase + p2] = pack_f16x2(r2.x * sc * b3f[wbase + p2*2u], r2.y * sc * b3f[wbase + p2*2u + 1u]);
            b4u[obase + p3] = pack_f16x2(r3.x * sc * b3f[wbase + p3*2u], r3.y * sc * b3f[wbase + p3*2u + 1u]);
            return;
        }
        float ss = 0.0;
        for (uint i = t; i < n; i += 256u) {
            float v = b0f[base + i] + b1f[sbase + i] * iw;
            b0f[base + i] = v;
            ss += v * v;
        }
        ss = warp_sum(ss);
        if (lane == 0u) { sm0[warp] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = rsqrt((sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) / float(n) + pc.f0);
        for (uint p = t; p < n2; p += 256u) {
            uint i = p * 2u;
            float y0 = b0f[base + i] * sc * b3f[wbase + i];
            float y1 = b0f[base + i + 1u] * sc * b3f[wbase + i + 1u];
            b4u[obase + p] = pack_f16x2(y0, y1);
        }
        return;
    }

    // 1: Reduce `split_k` partials of `lo_inject [sk, N, stride]` + scale(1/hc) + SiLU -> packed F16 `lo_f16 [N, lr/2 u32]`
    //    plus `inject_w [N, hc] = 2 * sigmoid(inject / hc)`.
    // Dispatch: (1, N, 1). b0=lo_part, b1=inject_w, b2u=lo_f16.
    // Push: a0=lr(256), a1=stride(260), a2=hc(4), a3=split_k, a4=N, f0=1/hc.
    if (op == PF_OP_HC_LO_SILU_F16) {
        uint tok = wg_id.y;
        uint lr = pc.a0;
        uint stride = pc.a1;
        uint hc = pc.a2;
        uint sk = max(pc.a3, 1u);
        uint N = pc.a4;
        uint sk_stride = N * stride;
        uint lr2 = lr >> 1u;
        if (t < lr2) {
            uint i0 = t * 2u;
            float s0 = 0.0, s1 = 0.0;
            for (uint k = 0u; k < sk; ++k) {
                uint off = k * sk_stride + tok * stride + i0;
                s0 += b0f[off];
                s1 += b0f[off + 1u];
            }
            s0 *= pc.f0; s1 *= pc.f0;
            float y0 = s0 / (1.0 + exp(-s0));
            float y1 = s1 / (1.0 + exp(-s1));
            b2u[tok * lr2 + t] = pack_f16x2(y0, y1);
        }
        if (hc != 0u && t < hc) {
            float iv = 0.0;
            for (uint k = 0u; k < sk; ++k) {
                iv += b0f[k * sk_stride + tok * stride + lr + t];
            }
            iv *= pc.f0;
            b1f[tok * hc + t] = 2.0 / (1.0 + exp(-iv));
        }
        return;
    }

    // 2: Batched PLE dilated causal conv (kern=4, dil=3, hist=9) + SiLU + res_hc += gated + conv_out over N tokens!
    // Dispatch: (hc_dim / 256, 1, 1).
    if (op == PF_OP_PLE_CONV_ADD) {
        uint c = gid.x;
        uint ch = pc.a0;
        if (c >= ch) { return; }
        uint raw_n = (pc.a2 > 0u) ? pc.a2 : b5u[3];
        bool ro_verify = (raw_n & 0x20000000u) != 0u;
        bool state_only = (raw_n & 0x10000000u) != 0u;
        uint N = raw_n & 0x1FFFFFFFu;
        uint slot = b5u[1];
        uint so = slot * pc.a1 + c * 9u;
        float h0 = b2f[so + 0u], h1 = b2f[so + 1u], h2 = b2f[so + 2u];
        float h3 = b2f[so + 3u], h4 = b2f[so + 4u], h5 = b2f[so + 5u];
        float h6 = b2f[so + 6u], h7 = b2f[so + 7u], h8 = b2f[so + 8u];
        uint wo = c * 4u;
        float w0 = b1f[wo], w1 = b1f[wo + 1u], w2 = b1f[wo + 2u], w3 = b1f[wo + 3u];
        for (uint m = 0u; m < N; ++m) {
            float x = b0f[m * ch + c];
            if (!state_only) {
                float acc = h0 * w0 + h3 * w1 + h6 * w2 + x * w3;
                float co = acc / (1.0 + exp(-acc));
                b4f[m * ch + c] += b3f[m * ch + c] + co;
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

    // 3: Batched GDN causal conv1d (k=4) + SiLU over N tokens (packed F16 qkvz -> packed F16 qkv_silu: 2x less DRAM!).
    // Dispatch: (conv_dim / 256, 1, 1).
    if (op == PF_OP_GDN_CONV_SILU) {
        uint c = gid.x;
        uint ch = pc.a0;
        if (c >= ch) { return; }
        uint raw_n = (pc.a4 > 0u) ? pc.a4 : b5u[3];
        bool ro_verify = (raw_n & 0x20000000u) != 0u;
        uint N = raw_n & 0x1FFFFFFFu;
        uint slot = b5u[1];
        uint so = slot * pc.a3 + pc.a1 + c * 3u;
        float h0 = b2f[so], h1 = b2f[so + 1u], h2 = b2f[so + 2u];
        uint wo = c * 4u;
        float w0 = b1f[wo], w1 = b1f[wo + 1u], w2 = b1f[wo + 2u], w3 = b1f[wo + 3u];
        bool is_hi = (c & 1u) != 0u;
        uint c2 = c >> 1u;
        uint ch2 = ch >> 1u;
        uint q2 = pc.a2 >> 1u;
        for (uint m = 0u; m < N; ++m) {
            float2 xp = float2(as_type<half2>(b0u[m * q2 + c2]));
            float x = is_hi ? xp.y : xp.x;
            float y = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
            float ys = y / (1.0 + exp(-y));
            float ys_peer = simd_shuffle_xor(ys, 1u);
            if (!is_hi) {
                b3u[m * ch2 + c2] = pack_f16x2(ys, ys_peer);
            }
            h0 = h1; h1 = h2; h2 = x;
        }
        if (!ro_verify) {
            b2f[so] = h0; b2f[so + 1u] = h1; b2f[so + 2u] = h2;
        }
        return;
    }

    // 4: GDN per-head RMSNorm(delta_out, ssm_norm) * sigmoid(z_f16) -> packed F16 `attn_f16 [N, nv*hd/2 u32]`.
    // Dispatch: (nv=32, N, 1).
    if (op == PF_OP_GDN_NORM_GATE_F16) {
        uint h = wg_id.x;
        uint tok = wg_id.y;
        uint hd = pc.a0;
        uint nv = pc.a1;
        uint d_off = (tok * nv + h) * hd;
        float v = (t < hd) ? b0f[d_off + t] : 0.0;
        float ss = warp_sum(v * v);
        if (lane == 0u) { sm0[warp] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = sm0[0] + sm0[1] + sm0[2] + sm0[3];
        if (hd > 128u) { tot += sm0[4] + sm0[5] + sm0[6] + sm0[7]; }
        float sc = rsqrt(tot / float(hd) + pc.f0);
        float y = 0.0;
        if (t < hd) {
            uint z_idx = tok * pc.a3 + pc.a2 + h * hd + t;
            float zv;
            if (pc.a4 == 2u) {
                zv = b1f[z_idx];
            } else {
                float2 zp = float2(as_type<half2>(b1u[z_idx >> 1u]));
                zv = ((t & 1u) != 0u) ? zp.y : zp.x;
            }
            float gate_v = (pc.a4 != 0u) ? (zv / (1.0 + exp(-zv))) : (1.0 / (1.0 + exp(-zv)));
            y = (v * sc * b2f[t]) * gate_v;
        }
        float y1 = simd_shuffle_xor(y, 1u);
        if (t < hd && (t & 1u) == 0u) {
            b3u[(d_off + t) >> 1u] = pack_f16x2(y, y1);
        }
        return;
    }

    // 5: Batched QSA Indexer raw-K store & 4-token block pooling.
    // Dispatch: (N, 1, 1) for pass 0 (raw store, a4=0) OR (ceil((pos0+N)/4), 1, 1) for pass 1 (pool, a4=1).
    if (op == PF_OP_IDX_K_POOL) {
        uint hd = pc.a2;
        uint hd2 = hd >> 1u;
        uint pos0 = b4u[0];
        uint N = b4u[3] & 0x7FFFFFFFu;
        uint raw_layer_off = pc.a0 * 4096u * hd2;
        if (pc.a4 == 0u) {
            uint m = wg_id.x;
            if (m >= N || t >= hd) { return; }
            float kv = b0f[m * hd + t];
            float kv1 = simd_shuffle_xor(kv, 1u);
            if ((t & 1u) == 0u) {
                b2u[raw_layer_off + ((pos0 + m) & 4095u) * hd2 + (t >> 1u)] = pack_f16x2(kv, kv1);
            }
            return;
        }
        // Pass 1: pool completed 4-token blocks touching [pos0 .. pos0+N)
        uint blk_first = pos0 >> 2u;
        uint blk_end = (pos0 + N) >> 2u; // exclusive (only completed 4-token blocks!)
        uint blk = blk_first + wg_id.x;
        if (blk >= blk_end) { return; }
        uint b_start = blk << 2u;
        float avg = 0.0;
        if (t < hd) {
            uint p_idx = t >> 1u;
            bool is_hi = (t & 1u) != 0u;
            for (uint k = 0u; k < 4u; ++k) {
                float2 p = float2(as_type<half2>(b2u[raw_layer_off + ((b_start + k) & 4095u) * hd2 + p_idx]));
                avg += is_hi ? p.y : p.x;
            }
            avg *= 0.25;
        }
        float ss = warp_sum(avg * avg);
        if (lane == 0u) { sm0[warp] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = rsqrt((sm0[0] + sm0[1] + sm0[2] + sm0[3]) / float(hd) + pc.f0);
        if (t < hd) { avg = avg * sc * b1f[hd + t]; }
        if (t < pc.a3) { sm_rope[t] = avg; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < pc.a3) {
            uint half_r = pc.a3 >> 1u;
            uint pair = (t < half_r) ? t : (t - half_r);
            uint pt = b_start, py = b_start, px = b_start;
            if ((b4u[3] & 0x80000000u) != 0u && b4u[4] == 2u && b_start >= b4u[0]) {
                uint tk = b_start - b4u[0];
                pt = b4u[8u + tk * 3u];
                py = b4u[8u + tk * 3u + 1u];
                px = b4u[8u + tk * 3u + 2u];
            }
            uint r = pair % 3u;
            uint p_eff = (r == 1u && pair < 33u) ? py : ((r == 2u && pair < 30u) ? px : pt);
            float ang = float(p_eff) * pow(pc.f1, -2.0 * float(pair) / float(pc.a3));
            float s = sin(ang), c = cos(ang);
            float x0 = sm_rope[pair], x1 = sm_rope[pair + half_r];
            avg = (t < half_r) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        }
        float avg1 = simd_shuffle_xor(avg, 1u);
        if (t < hd && (t & 1u) == 0u) {
            uint pool_layer_off = pc.a0 * (pc.a1 >> 2u) * hd2;
            b3u[pool_layer_off + blk * hd2 + (t >> 1u)] = pack_f16x2(avg, avg1);
        }
        return;
    }

    // 13: Batched QSA Indexer Q prep: RMSNorm + partial NeoX RoPE -> packed F16 `idx_q_f16 [N, idx_h, hd/2 u32]`.
    // Dispatch: (idx_h=4, N, 1).
    if (op == PF_OP_IDX_Q_PREP_F16) {
        uint h = wg_id.x;
        uint tok = wg_id.y;
        uint hd = pc.a1;
        uint hd2 = hd >> 1u;
        uint pos = b3u[0] + tok;
        uint off = (tok * pc.a0 + h) * hd;
        float qv = (t < hd) ? b0f[off + t] : 0.0;
        float ss = warp_sum(qv * qv);
        if (lane == 0u) { sm0[warp] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = rsqrt((sm0[0] + sm0[1] + sm0[2] + sm0[3]) / float(hd) + pc.f0);
        if (t < hd) { qv = qv * sc * b1f[t]; }
        if (t < pc.a2) { sm_rope[t] = qv; }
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
            float ang = float(p_eff) * pow(pc.f1, -2.0 * float(pair) / float(pc.a2));
            float s = sin(ang), c = cos(ang);
            float x0 = sm_rope[pair], x1 = sm_rope[pair + half_r];
            qv = (t < half_r) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        }
        float qv1 = simd_shuffle_xor(qv, 1u);
        if (t < hd && (t & 1u) == 0u) {
            b2u[(tok * pc.a0 + h) * hd2 + (t >> 1u)] = pack_f16x2(qv, qv1);
        }
        return;
    }

    // 6: 256-expert counting sort + BN-tile builder + inverse slot map!
    // Dispatch: (1, 1, 1).
    if (op == PF_OP_MOE_SORT_TILES) {
        uint total = pc.a0;
        uint ne = pc.a1;
        uint bn = pc.a2;
        atomic_store_explicit(&sm_hist[t], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = t; s < total; s += 256u) {
            uint e = b0u[s];
            if (e < ne) { atomic_fetch_add_explicit(&sm_hist[e], 1u, memory_order_relaxed); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0u) {
            uint run = 0u;
            uint n_tiles = 0u;
            for (uint e = 0u; e < ne; ++e) {
                uint cnt = atomic_load_explicit(&sm_hist[e], memory_order_relaxed);
                atomic_store_explicit(&sm_off[e], run, memory_order_relaxed);
                atomic_store_explicit(&sm_cur[e], run, memory_order_relaxed);
                uint rem = cnt;
                uint pos = run;
                while (rem > 0u) {
                    uint c = min(rem, bn);
                    uint tb = 1u + n_tiles * 3u;
                    b3u[tb] = e;
                    b3u[tb + 1u] = pos;
                    b3u[tb + 2u] = c;
                    n_tiles += 1u;
                    pos += c;
                    rem -= c;
                }
                run += cnt;
            }
            b3u[0] = n_tiles;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = t; s < total; s += 256u) {
            uint e = b0u[s];
            if (e < ne) {
                uint dst = atomic_fetch_add_explicit(&sm_cur[e], 1u, memory_order_relaxed);
                b1u[dst] = s;
                b2u[pc.a3 + s] = dst;
            }
        }
        return;
    }

    // 7: SwiGLU -> packed F16 `mid_f16 [N, n_ff/2 u32]`.
    // Dispatch: (ceil((n_ff/2) / 256), N, 1).
    if (op == PF_OP_SWIGLU_F16) {
        uint p = wg_id.x * 256u + t;
        uint n2 = pc.a0 >> 1u;
        if (p >= n2) { return; }
        uint tok = wg_id.y;
        float g0, g1, u0, u1;
        if (pc.a2 == 2u) {
            uint base2 = tok * pc.a0;
            float2 gp = float2(as_type<half2>(b0u[base2 + p]));
            float2 up = float2(as_type<half2>(b0u[base2 + n2 + p]));
            g0 = gp.x; g1 = gp.y; u0 = up.x; u1 = up.y;
        } else if (pc.a2 != 0u) {
            uint base = tok * (2u * pc.a0);
            uint o = p * 2u;
            g0 = b0f[base + o];            g1 = b0f[base + o + 1u];
            u0 = b0f[base + pc.a0 + o];    u1 = b0f[base + pc.a0 + o + 1u];
        } else {
            uint i = tok * pc.a0 + p * 2u;
            g0 = b0f[i]; g1 = b0f[i + 1u];
            u0 = b1f[i]; u1 = b1f[i + 1u];
        }
        float y0 = (g0 / (1.0 + exp(-g0))) * u0;
        float y1 = (g1 / (1.0 + exp(-g1))) * u1;
        y0 = clamp(y0, -65504.0, 65504.0);
        y1 = clamp(y1, -65504.0, 65504.0);
        b2u[tok * n2 + p] = pack_f16x2(y0, y1);
        return;
    }

    // 8: Fused shared-expert sigmoid gate + gather-sum 8 linear FP16 `exp_down[inv_slots]` + HC scatter combine!
    // Dispatch: (1, N, 1).
    if (op == PF_OP_MOE_SHEXP_COMBINE) {
        uint tok = wg_id.y;
        uint n = pc.a0;
        uint k_exp = pc.a1;
        uint hc = pc.a2;
        uint cbase = tok * n;
        float gdot = 0.0;
        for (uint i = t; i < n; i += 256u) {
            gdot += b2f[cbase + i] * b3f[i];
        }
        gdot = warp_sum(gdot);
        if (lane == 0u) { sm0[warp] = gdot; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sh_g = 1.0 / (1.0 + exp(-(sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7])));

        float iw0 = b4f[tok * hc + 0u];
        float iw1 = (hc > 1u) ? b4f[tok * hc + 1u] : 0.0;
        float iw2 = (hc > 2u) ? b4f[tok * hc + 2u] : 0.0;
        float iw3 = (hc > 3u) ? b4f[tok * hc + 3u] : 0.0;

        uint inv_base = pc.a3 + tok * k_exp;
        uint s0 = b4u[inv_base + 0u];
        uint s1 = b4u[inv_base + 1u];
        uint s2 = b4u[inv_base + 2u];
        uint s3 = b4u[inv_base + 3u];
        uint s4 = b4u[inv_base + 4u];
        uint s5 = b4u[inv_base + 5u];
        uint s6 = b4u[inv_base + 6u];
        uint s7 = b4u[inv_base + 7u];

        uint n2 = n >> 1u;
        uint rbase = tok * hc * n;
        if (pc.a4 == 0u) {
            for (uint p = t; p < n2; p += 256u) {
                float2 acc = float2(b1f[cbase + p * 2u], b1f[cbase + p * 2u + 1u]) * sh_g;
                acc += float2(as_type<half2>(b0u[s0 * n2 + p]));
                acc += float2(as_type<half2>(b0u[s1 * n2 + p]));
                acc += float2(as_type<half2>(b0u[s2 * n2 + p]));
                acc += float2(as_type<half2>(b0u[s3 * n2 + p]));
                acc += float2(as_type<half2>(b0u[s4 * n2 + p]));
                acc += float2(as_type<half2>(b0u[s5 * n2 + p]));
                acc += float2(as_type<half2>(b0u[s6 * n2 + p]));
                acc += float2(as_type<half2>(b0u[s7 * n2 + p]));
                uint i0 = rbase + p * 2u;
                b5f[i0] += acc.x * iw0; b5f[i0 + 1u] += acc.y * iw0;
                if (hc > 1u) { b5f[i0 + n]      += acc.x * iw1; b5f[i0 + n + 1u]      += acc.y * iw1; }
                if (hc > 2u) { b5f[i0 + 2u * n] += acc.x * iw2; b5f[i0 + 2u * n + 1u] += acc.y * iw2; }
                if (hc > 3u) { b5f[i0 + 3u * n] += acc.x * iw3; b5f[i0 + 3u * n + 1u] += acc.y * iw3; }
            }
            return;
        }
        // Fused next-layer HC_NORM_F16: compute updated res_hc[0..hc] + per-stream RMS + write xn_f16 (b7u)!
        float ss0 = 0.0, ss1 = 0.0, ss2 = 0.0, ss3 = 0.0;
        for (uint p = t; p < n2; p += 256u) {
            float2 acc = float2(b1f[cbase + p * 2u], b1f[cbase + p * 2u + 1u]) * sh_g;
            acc += float2(as_type<half2>(b0u[s0 * n2 + p]));
            acc += float2(as_type<half2>(b0u[s1 * n2 + p]));
            acc += float2(as_type<half2>(b0u[s2 * n2 + p]));
            acc += float2(as_type<half2>(b0u[s3 * n2 + p]));
            acc += float2(as_type<half2>(b0u[s4 * n2 + p]));
            acc += float2(as_type<half2>(b0u[s5 * n2 + p]));
            acc += float2(as_type<half2>(b0u[s6 * n2 + p]));
            acc += float2(as_type<half2>(b0u[s7 * n2 + p]));
            uint i0 = rbase + p * 2u;
            float2 v0 = float2(b5f[i0], b5f[i0 + 1u]) + acc * iw0;
            b5f[i0] = v0.x; b5f[i0 + 1u] = v0.y; ss0 += dot(v0, v0);
            if (hc > 1u) { float2 v1 = float2(b5f[i0 + n],      b5f[i0 + n + 1u])      + acc * iw1; b5f[i0 + n]      = v1.x; b5f[i0 + n + 1u]      = v1.y; ss1 += dot(v1, v1); }
            if (hc > 2u) { float2 v2 = float2(b5f[i0 + 2u * n], b5f[i0 + 2u * n + 1u]) + acc * iw2; b5f[i0 + 2u * n] = v2.x; b5f[i0 + 2u * n + 1u] = v2.y; ss2 += dot(v2, v2); }
            if (hc > 3u) { float2 v3 = float2(b5f[i0 + 3u * n], b5f[i0 + 3u * n + 1u]) + acc * iw3; b5f[i0 + 3u * n] = v3.x; b5f[i0 + 3u * n + 1u] = v3.y; ss3 += dot(v3, v3); }
        }
        ss0 = warp_sum(ss0); ss1 = warp_sum(ss1); ss2 = warp_sum(ss2); ss3 = warp_sum(ss3);
        if (lane == 0u) { sm0[warp] = ss0; sm1[warp] = ss1; sm2[warp] = ss2; sm3[warp] = ss3; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_n = 1.0 / float(n);
        float sc0 = rsqrt((sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) * inv_n + pc.f0);
        float sc1 = rsqrt((sm1[0]+sm1[1]+sm1[2]+sm1[3]+sm1[4]+sm1[5]+sm1[6]+sm1[7]) * inv_n + pc.f0);
        float sc2 = rsqrt((sm2[0]+sm2[1]+sm2[2]+sm2[3]+sm2[4]+sm2[5]+sm2[6]+sm2[7]) * inv_n + pc.f0);
        float sc3 = rsqrt((sm3[0]+sm3[1]+sm3[2]+sm3[3]+sm3[4]+sm3[5]+sm3[6]+sm3[7]) * inv_n + pc.f0);
        uint obase = tok * hc * n2;
        for (uint p = t; p < n2; p += 256u) {
            uint i0 = rbase + p * 2u;
            uint w0 = p * 2u;
            b7u[obase + p] = pack_f16x2(b5f[i0] * sc0 * b6f[w0], b5f[i0 + 1u] * sc0 * b6f[w0 + 1u]);
            if (hc > 1u) { b7u[obase + n2 + p]      = pack_f16x2(b5f[i0 + n]      * sc1 * b6f[n + w0],      b5f[i0 + n + 1u]      * sc1 * b6f[n + w0 + 1u]); }
            if (hc > 2u) { b7u[obase + 2u * n2 + p] = pack_f16x2(b5f[i0 + 2u * n] * sc2 * b6f[2u * n + w0], b5f[i0 + 2u * n + 1u] * sc2 * b6f[2u * n + w0 + 1u]); }
            if (hc > 3u) { b7u[obase + 3u * n2 + p] = pack_f16x2(b5f[i0 + 3u * n] * sc3 * b6f[3u * n + w0], b5f[i0 + 3u * n + 1u] * sc3 * b6f[3u * n + w0 + 1u]); }
        }
        return;
    }

    // 9: Copy last token's res_hc (or any token index `a1`) from `pf_res_hc [N, hc_dim]` -> `dst [hc_dim]`.
    // Dispatch: (hc_dim / 256, 1, 1). b0=src, b1=dst. Push: a0=hc_dim, a1=tok_idx.
    if (op == PF_OP_COPY_LAST_RES) {
        uint i = gid.x;
        if (i < pc.a0) {
            b1f[i] = b0f[pc.a1 * pc.a0 + i];
        }
        return;
    }

    // 10: Pack F32 [N, K] -> packed F16 [N, K/2 u32] (a1==0) OR unpack F16 -> F32 (a1!=0).
    // Dispatch: (ceil(total_pairs / 256), 1, 1). b0=src, b1=dst. Push: a0=total_pairs, a1=unpack_f16(0|1).
    if (op == PF_OP_F32_TO_F16) {
        uint p = gid.x;
        if (p < pc.a0) {
            if (pc.a1 != 0u) {
                float2 v = float2(as_type<half2>(b0u[p]));
                b1f[p * 2u] = v.x;
                b1f[p * 2u + 1u] = v.y;
            } else {
                b1u[p] = pack_f16x2(b0f[p * 2u], b0f[p * 2u + 1u]);
            }
        }
        return;
    }

    // 11: Batched MTP prep: for each (tok, s in 0..hc), pairs tok_emb[tok] with
    //     h_in = (tok == 0) ? prev_h : pf_res_hc[tok - 1], RMSNorms both, writes packed F16 [N*hc, 2*n_embd].
    // Dispatch: (hc, N, 1).
    if (op == PF_OP_MTP_PREP_F16) {
        uint s = wg_id.x;
        uint tok = wg_id.y;
        uint n = pc.a0;
        uint hc = pc.a1;
        uint ebase = tok * n;
        uint sbase = s * n;
        uint hbase = (tok > 0u) ? (((tok - 1u) * hc + s) * n) : sbase;
        float sse = 0.0, ssh = 0.0;
        for (uint i = t; i < n; i += 256u) {
            float ev = b0f[ebase + i];
            float hv = (tok > 0u) ? b1f[hbase + i] : b2f[hbase + i];
            sse += ev * ev;
            ssh += hv * hv;
        }
        sse = warp_sum(sse);
        ssh = warp_sum(ssh);
        if (lane == 0u) { sm0[warp] = sse; sm1[warp] = ssh; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sce = rsqrt((sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) / float(n) + pc.f0);
        float sch = rsqrt((sm1[0]+sm1[1]+sm1[2]+sm1[3]+sm1[4]+sm1[5]+sm1[6]+sm1[7]) / float(n) + pc.f0);
        uint n2 = n >> 1u;
        uint obase = (tok * hc + s) * n; // 2*n f16s = n u32s
        for (uint p = t; p < n2; p += 256u) {
            uint i = p * 2u;
            float e0 = b0f[ebase + i]      * sce * b3f[i];
            float e1 = b0f[ebase + i + 1u] * sce * b3f[i + 1u];
            float h0 = ((tok > 0u) ? b1f[hbase + i]      : b2f[hbase + i])      * sch * b3f[n + sbase + i];
            float h1 = ((tok > 0u) ? b1f[hbase + i + 1u] : b2f[hbase + i + 1u]) * sch * b3f[n + sbase + i + 1u];
            b4u[obase + p]      = pack_f16x2(e0, e1);
            b4u[obase + n2 + p] = pack_f16x2(h0, h1);
        }
        return;
    }

    // 14: Plain 1-stream prefill RMSNorm (optional residual add `b0 += b1`) -> packed F16 (b3u) + optional F32 (b4f).
    // Dispatch: (1, N, 1).
    if (op == PF_OP_RMS_NORM_F16) {
        uint tok = wg_id.y;
        uint n = pc.a0;
        uint base = tok * n;
        if (pc.a3 != 0u) {
            for (uint i = t; i < n; i += 256u) {
                b0f[base + i] += b1f[base + i];
            }
            return;
        }
        float ss = 0.0;
        for (uint i = t; i < n; i += 256u) {
            float v = b0f[base + i];
            if (pc.a1 != 0u) {
                v += b1f[base + i];
                b0f[base + i] = v;
            }
            ss += v * v;
        }
        ss = warp_sum(ss);
        if (lane == 0u) { sm0[warp] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = rsqrt((sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) / float(n) + pc.f0);
        uint n2 = n >> 1u;
        uint obase = tok * n2;
        for (uint p = t; p < n2; p += 256u) {
            uint i0 = p * 2u;
            uint i1 = i0 + 1u;
            float y0 = b0f[base + i0] * sc * b2f[i0];
            float y1 = b0f[base + i1] * sc * b2f[i1];
            b3u[obase + p] = pack_f16x2(y0, y1);
            if (pc.a2 != 0u) {
                b4f[base + i0] = y0;
                b4f[base + i1] = y1;
            }
        }
        return;
    }
}
