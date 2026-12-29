// LMTL_SLOTS: 0, 1, 2, 3, 4, 5, 6, 7
// LMTL_PUSH: 30
// Native Apple Silicon port of `vit_ops.comp` (Vision Transformer ops for `qwen3vl` and `inkling2v` mmproj encoders).
// SPEC_0 (id=0): VIT_OP_* selector, dead-code-eliminates the other ops.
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

constant uint VIT_OP_LAYERNORM_F16      = 0u;
constant uint VIT_OP_BIAS_ROPE_QKV      = 1u;
constant uint VIT_OP_ATTN_BIDIR_F16     = 2u;
constant uint VIT_OP_BIAS_LS_RES_LN_F16 = 3u;
constant uint VIT_OP_BIAS_GELU_F16      = 4u;
constant uint VIT_OP_MERGE_F16          = 5u;
constant uint VIT_OP_PIXSHUFFLE_F16     = 6u;
constant uint VIT_OP_RMSNORM_F32        = 7u;

constant uint ATTN_BK = 32u;
constant uint ATTN_SD = 96u;

inline float warp_sum(float v) {
    v += simd_shuffle_xor(v, 16u);
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

// High-accuracy Abramowitz-Stegun erf(x) (max error < 1.5e-7) for exact FFN_GELU_ERF!
inline float erf_approx(float x) {
    float s = (x < 0.0) ? -1.0 : 1.0;
    float ax = abs(x);
    float t = 1.0 / (1.0 + 0.3275911 * ax);
    float poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    return s * (1.0 - poly * exp(-ax * ax));
}

// Fast-math `tanh` evaluates (e^2v - 1)/(e^2v + 1) and overflows to inf/inf = NaN above |v| ~ 44.
// tanh already saturates to +-1 in f32 by |v| = 9.02, so clamping the argument is exact.
inline float safe_tanh(float v) {
    if (v > 15.0) { return 1.0; }
    if (v < -15.0) { return -1.0; }
    return tanh(v);
}

inline float gelu_tanh(float x) {
    const float K = 0.7978845608028654; // sqrt(2 / pi)
    return 0.5 * x * (1.0 + safe_tanh(K * x * (1.0 + 0.044715 * x * x)));
}

inline float gelu_erf(float x) {
    return 0.5 * x * (1.0 + erf_approx(x * 0.7071067811865475));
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
    device float* b6f [[buffer(6)]],
    device float* b7f [[buffer(7)]],
    constant Pc& pc [[buffer(30)]],
    uint3 wg_id [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]
) {
    device uint* b0u = reinterpret_cast<device uint*>(b0f);
    device uint* b1u = reinterpret_cast<device uint*>(b1f);
    device uint* b2u = reinterpret_cast<device uint*>(b2f);
    device uint* b3u = reinterpret_cast<device uint*>(b3f);
    device uint* b4u = reinterpret_cast<device uint*>(b4f);
    device uint* b5u = reinterpret_cast<device uint*>(b5f);
    device uint* b6u = reinterpret_cast<device uint*>(b6f);
    device uint* b7u = reinterpret_cast<device uint*>(b7f);

    threadgroup float sm0[8];
    threadgroup float sm1[8];
    threadgroup uint sm_lo[8];
    threadgroup uint sm_hi[8];
    threadgroup float sh_k[ATTN_BK * ATTN_SD];
    threadgroup float sh_v[ATTN_BK * ATTN_SD];

    uint lane = t & 31u;
    uint warp = t >> 5u;
    uint op = (SPEC_OP < 255u) ? SPEC_OP : pc.op;

    // 0: LayerNorm(x(b0f), w(b1f), b(b2f)) -> packed F16 out(b3u) (and optionally f32 out(b4f) if a1!=0)
    // Dispatch: (1, N, 1). Push: a0=E, a1=write_f32, f0=eps.
    if (op == VIT_OP_LAYERNORM_F16) {
        uint tok = wg_id.y;
        uint E = pc.a0;
        uint base = tok * E;
        float s = 0.0;
        for (uint i = t; i < E; i += 256u) { s += b0f[base + i]; }
        s = warp_sum(s);
        if (lane == 0u) { sm0[warp] = s; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean = (sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) / float(E);
        float vs = 0.0;
        for (uint i = t; i < E; i += 256u) {
            float d = b0f[base + i] - mean;
            vs += d * d;
        }
        vs = warp_sum(vs);
        if (lane == 0u) { sm1[warp] = vs; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt((sm1[0]+sm1[1]+sm1[2]+sm1[3]+sm1[4]+sm1[5]+sm1[6]+sm1[7]) / float(E) + pc.f0);
        uint E2 = E >> 1u;
        uint obase = tok * E2;
        for (uint p = t; p < E2; p += 256u) {
            uint i0 = p * 2u;
            uint i1 = i0 + 1u;
            float y0 = (b0f[base + i0] - mean) * inv * b1f[i0] + b2f[i0];
            float y1 = (b0f[base + i1] - mean) * inv * b1f[i1] + b2f[i1];
            b3u[obase + p] = pack_f16x2(y0, y1);
            if (pc.a1 != 0u) {
                b4f[base + i0] = y0;
                b4f[base + i1] = y1;
            }
        }
        return;
    }

    // 1: Bias + 2D-RoPE + transpose Q/K/V -> [n_head, N, d_head] F32!
    // Mode a4 == 0 (qwen3vl fused QKV):
    //   b0f=qkv_in [N, 3*E], b1f=qkv_bias [3*E], b2u=pos_yx [N*2 u32: (y, x) pairs],
    //   b4f=q_out [H, N, D], b5f=k_out [H, N, D], b6f=v_out [H, N, D].
    // Mode a4 == 1 (inkling2v separate Q, K, V):
    //   b0f=q_in [N, E], b1f=k_in [N, E], b2f=v_in [N, E], b3f=qkv_bias_cat [3*E],
    //   b7u=pos_wh [N*2 u32: (pos_w, pos_h) pairs],
    //   b4f=q_out [H, N, D], b5f=k_out [H, N, D], b6f=v_out [H, N, D].
    // Dispatch: (n_head, N, 1). Push: a0=N, a1=n_head, a2=d_head, a3=E, a4=mode (0=qwen3vl, 1=inkling2v), f0=rope_base.
    if (op == VIT_OP_BIAS_ROPE_QKV) {
        uint h = wg_id.x;
        uint tok = wg_id.y;
        uint N = pc.a0;
        uint D = pc.a2;
        uint E = pc.a3;
        uint dst_base = (h * N + tok) * D;
        if (pc.a4 == 0u) {
            // Qwen3VL fused QKV: [N, 3*E], bias [3*E], pos_yx [N*2] in b2u
            uint qbase = tok * (3u * E) + h * D;
            uint kbase = qbase + E;
            uint vbase = qbase + 2u * E;
            uint qb_off = h * D;
            uint kb_off = E + h * D;
            uint vb_off = 2u * E + h * D;
            // Write V directly
            if (t < D) {
                b6f[dst_base + t] = b0f[vbase + t] + b1f[vb_off + t];
            }
            // Apply Vision M-RoPE on pairs (ic, ic + D/2) for ic in 0..D/2
            uint half_d = D >> 1u;
            uint qtr_d = D >> 2u;
            if (t < half_d) {
                uint ic = t;
                float py = float(b2u[tok * 2u]);
                float px = float(b2u[tok * 2u + 1u]);
                float p = (ic < qtr_d) ? py : px;
                uint j = (ic < qtr_d) ? ic : (ic - qtr_d);
                float ang = p * exp2(-log2(pc.f0) * (2.0 * float(j) / float(half_d)));
                float c = cos(ang), s = sin(ang);
                float q0 = b0f[qbase + ic] + b1f[qb_off + ic];
                float q1 = b0f[qbase + ic + half_d] + b1f[qb_off + ic + half_d];
                b4f[dst_base + ic]          = q0 * c - q1 * s;
                b4f[dst_base + ic + half_d] = q0 * s + q1 * c;
                float k0 = b0f[kbase + ic] + b1f[kb_off + ic];
                float k1 = b0f[kbase + ic + half_d] + b1f[kb_off + ic + half_d];
                b5f[dst_base + ic]          = k0 * c - k1 * s;
                b5f[dst_base + ic + half_d] = k0 * s + k1 * c;
            }
        } else {
            // Inkling2v separate Q(b0), K(b1), V(b2), bias_cat(b3), pos_wh(b7u)
            uint ibase = tok * E + h * D;
            uint qb_off = h * D;
            uint kb_off = E + h * D;
            uint vb_off = 2u * E + h * D;
            if (t < D) {
                b6f[dst_base + t] = b2f[ibase + t] + b3f[vb_off + t];
            }
            uint half_d = D >> 1u;
            uint qtr_d = D >> 2u;
            if (t < half_d) {
                // Adjacent pairs (2*t, 2*t + 1): t < D/4 -> pos_w, t >= D/4 -> pos_h!
                float pw = float(b7u[tok * 2u]);
                float ph = float(b7u[tok * 2u + 1u]);
                float p = (t < qtr_d) ? pw : ph;
                uint j = (t < qtr_d) ? t : (t - qtr_d);
                float ang = p * exp2(-log2(pc.f0) * (2.0 * float(j) / float(half_d)));
                float c = cos(ang), s = sin(ang);
                uint i0 = t * 2u;
                uint i1 = i0 + 1u;
                float q0 = b0f[ibase + i0] + b3f[qb_off + i0];
                float q1 = b0f[ibase + i1] + b3f[qb_off + i1];
                b4f[dst_base + i0] = q0 * c - q1 * s;
                b4f[dst_base + i1] = q0 * s + q1 * c;
                float k0 = b1f[ibase + i0] + b3f[kb_off + i0];
                float k1 = b1f[ibase + i1] + b3f[kb_off + i1];
                b5f[dst_base + i0] = k0 * c - k1 * s;
                b5f[dst_base + i1] = k0 * s + k1 * c;
            }
        }
        return;
    }

    // 2: Tiled bidirectional multi-head self-attention -> packed F16 [N, H*D/2 u32]!
    // 1 WG = 8 warps = 8 Q-tokens x 1 head, tiling K/V in threadgroup memory (BK=32).
    // Works for ANY d_head <= 96 (64 Inkling, 72 Qwen3VL, 96 MuseGlimmer).
    // Dispatch: (ceil(N / 8), n_head, 1).
    // b0f=Q [H, N, D], b1f=K [H, N, D], b2f=V [H, N, D], b3u=out_f16 [N, H*D/2 u32],
    // b4u=opt seg_bounds [N*2 u32: (start, end) per query row].
    // Push: a0=N, a1=n_head, a2=d_head, a3=windowed (seg_bounds in b4u), f0=scale (1/sqrt(D)).
    if (op == VIT_OP_ATTN_BIDIR_F16) {
        uint q0_blk = wg_id.x * 8u;
        uint h = wg_id.y;
        uint N = pc.a0;
        uint H = pc.a1;
        uint D = pc.a2;
        uint q_tok = q0_blk + warp;
        bool q_valid = q_tok < N;
        uint h_base = h * N * D;

        // Hold this warp's pre-scaled Q vector in registers (d = lane, lane+32, lane+64 covers D <= 96!)
        uint qb = h_base + q_tok * D;
        float q0 = (q_valid && lane < D)       ? (b0f[qb + lane]       * pc.f0) : 0.0;
        float q1 = (q_valid && lane + 32u < D) ? (b0f[qb + lane + 32u] * pc.f0) : 0.0;
        float q2 = (q_valid && lane + 64u < D) ? (b0f[qb + lane + 64u] * pc.f0) : 0.0;
        float o0 = 0.0, o1 = 0.0, o2 = 0.0;
        float m_cur = -3.4e38;
        float l_cur = 0.0;
        float sc[ATTN_BK];

        uint row_lo = 0u;
        uint row_hi = N;
        if (pc.a3 != 0u) {
            if (q_valid) {
                row_lo = b4u[q_tok * 2u];
                row_hi = b4u[q_tok * 2u + 1u];
            } else {
                // Neutral identities for the workgroup min/max so a partial tail warp cannot widen it.
                row_lo = N;
                row_hi = 0u;
            }
        }
        // The K/V SLM staging barrier needs a workgroup-uniform tile range, so every warp walks the
        // union of the 8 query rows' windows and masks its scores to its own `[row_lo, row_hi)`.
        uint k_begin = 0u;
        uint k_end = N;
        if (pc.a3 != 0u) {
            if (lane == 0u) { sm_lo[warp] = row_lo; sm_hi[warp] = row_hi; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint lo = sm_lo[0];
            uint hi = sm_hi[0];
            for (uint w = 1u; w < 8u; ++w) {
                lo = min(lo, sm_lo[w]);
                hi = max(hi, sm_hi[w]);
            }
            k_begin = lo & ~(ATTN_BK - 1u);
            k_end = hi;
        }
        for (uint k_start = k_begin; k_start < k_end; k_start += ATTN_BK) {
            uint k_len = min(ATTN_BK, k_end - k_start);
            // Cooperatively load BK x D of K and V into threadgroup memory across all 256 threads!
            uint total_kv = k_len * D;
            for (uint idx = t; idx < total_kv; idx += 256u) {
                uint ki = idx / D;
                uint d = idx - ki * D;
                uint g = h_base + (k_start + ki) * D + d;
                sh_k[ki * ATTN_SD + d] = b1f[g];
                sh_v[ki * ATTN_SD + d] = b2f[g];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (q_valid) {
                // FlashAttention-2 tile pass: compute BK scores & tile max, rescale ONCE per tile!
                float m_blk = -3.4e38;
                for (uint ki = 0u; ki < k_len; ++ki) {
                    uint k_off = ki * ATTN_SD;
                    float dot = 0.0;
                    if (lane < D)       { dot += q0 * sh_k[k_off + lane]; }
                    if (lane + 32u < D) { dot += q1 * sh_k[k_off + lane + 32u]; }
                    if (lane + 64u < D) { dot += q2 * sh_k[k_off + lane + 64u]; }
                    float s = warp_sum(dot);
                    if (pc.a3 != 0u) {
                        uint kr = k_start + ki;
                        if (kr < row_lo || kr >= row_hi) { s = -3.4e38; }
                    }
                    sc[ki] = s;
                    m_blk = max(m_blk, s);
                }
                float m_new = max(m_cur, m_blk);
                float alpha = exp(m_cur - m_new);
                o0 *= alpha; o1 *= alpha; o2 *= alpha;
                l_cur *= alpha;
                m_cur = m_new;
                for (uint ki = 0u; ki < k_len; ++ki) {
                    float w = (sc[ki] <= -1.0e30) ? 0.0 : exp(sc[ki] - m_new);
                    l_cur += w;
                    uint k_off = ki * ATTN_SD;
                    if (lane < D)       { o0 += w * sh_v[k_off + lane]; }
                    if (lane + 32u < D) { o1 += w * sh_v[k_off + lane + 32u]; }
                    if (lane + 64u < D) { o2 += w * sh_v[k_off + lane + 64u]; }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (q_valid) {
            float inv_l = 1.0 / l_cur;
            o0 *= inv_l; o1 *= inv_l; o2 *= inv_l;
            uint d2_stride = (H * D) >> 1u;
            uint op_base = q_tok * d2_stride + ((h * D) >> 1u);
            float o0_p = simd_shuffle_xor(o0, 1u);
            float o1_p = simd_shuffle_xor(o1, 1u);
            float o2_p = simd_shuffle_xor(o2, 1u);
            if ((lane & 1u) == 0u) {
                if (lane < D)       { b3u[op_base + (lane >> 1u)]        = pack_f16x2(o0, o0_p); }
                if (lane + 32u < D) { b3u[op_base + ((lane + 32u) >> 1u)] = pack_f16x2(o1, o1_p); }
                if (lane + 64u < D) { b3u[op_base + ((lane + 64u) >> 1u)] = pack_f16x2(o2, o2_p); }
            }
        }
        return;
    }

    // 3: Fused `sub = sub + bias; if has_ls { sub *= ls }; h += sub; if do_ln { LayerNorm(h, lnw, lnb) -> xn_f16 }`
    // Dispatch: (1, N, 1).
    // b0f=h [N, E] (in-place!), b1f=sub [N, E], b2f=bias [E], b3f=ls [E], b4f=ln_w [E], b5f=ln_b [E], b6u=xn_f16 [N, E/2 u32].
    // Push: a0=E, a1=has_bias(0|1), a2=has_ls(0|1), a3=do_ln(0|1), f0=eps.
    if (op == VIT_OP_BIAS_LS_RES_LN_F16) {
        uint tok = wg_id.y;
        uint E = pc.a0;
        uint base = tok * E;
        float s = 0.0;
        for (uint i = t; i < E; i += 256u) {
            float v = b1f[base + i];
            if (pc.a1 != 0u) { v += b2f[i]; }
            if (pc.a2 != 0u) { v *= b3f[i]; }
            float hv = b0f[base + i] + v;
            b0f[base + i] = hv;
            s += hv;
        }
        if (pc.a3 == 0u) { return; }
        s = warp_sum(s);
        if (lane == 0u) { sm0[warp] = s; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean = (sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) / float(E);
        float vs = 0.0;
        for (uint i = t; i < E; i += 256u) {
            float d = b0f[base + i] - mean;
            vs += d * d;
        }
        vs = warp_sum(vs);
        if (lane == 0u) { sm1[warp] = vs; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt((sm1[0]+sm1[1]+sm1[2]+sm1[3]+sm1[4]+sm1[5]+sm1[6]+sm1[7]) / float(E) + pc.f0);
        uint E2 = E >> 1u;
        uint obase = tok * E2;
        for (uint p = t; p < E2; p += 256u) {
            uint i0 = p * 2u;
            uint i1 = i0 + 1u;
            float y0 = (b0f[base + i0] - mean) * inv * b4f[i0] + b5f[i0];
            float y1 = (b0f[base + i1] - mean) * inv * b4f[i1] + b5f[i1];
            b6u[obase + p] = pack_f16x2(y0, y1);
        }
        return;
    }

    // 4: Optional bias + GELU (a2=0 tanh, a2=1 erf) -> packed F16 [N, M/2 u32] (or F32 bias-only if a3!=0)!
    // Dispatch: (ceil((M/2)/256), N, 1). b0f=x [N, M], b1f=bias [M], b2u=out_f16 [N, M/2 u32].
    // Push: a0=M, a1=has_bias, a2=use_erf, a3=bias_only_f32_inplace.
    if (op == VIT_OP_BIAS_GELU_F16) {
        uint tok = wg_id.y;
        uint M = pc.a0;
        uint p = wg_id.x * 256u + t;
        uint M2 = M >> 1u;
        if (p >= M2) { return; }
        uint i0 = p * 2u;
        uint i1 = i0 + 1u;
        float x0 = b0f[tok * M + i0] + ((pc.a1 != 0u) ? b1f[i0] : 0.0);
        float x1 = b0f[tok * M + i1] + ((pc.a1 != 0u) ? b1f[i1] : 0.0);
        if (pc.a3 != 0u) {
            b0f[tok * M + i0] = x0;
            b0f[tok * M + i1] = x1;
            return;
        }
        float y0 = (pc.a2 != 0u) ? gelu_erf(x0) : gelu_tanh(x0);
        float y1 = (pc.a2 != 0u) ? gelu_erf(x1) : gelu_tanh(x1);
        b2u[tok * M2 + p] = pack_f16x2(y0, y1);
        return;
    }

    // 5: 2x2 spatial patch merge for `inkling2v` (drops CLS at row 0, gathers (2*ty+dy, 2*tx+dx) -> [ph*pw, 4*E] packed F16)!
    // Dispatch: (ceil((4*E/2) / 256), ph * pw, 1).
    // b0f=h [1 + ny*nx, E], b1u=out_f16 [ph*pw, 2*E u32].
    // Push: a0=E, a1=nx_patches, a2=pw (nx/2), a3=skip_cls (1 for inkling2v).
    if (op == VIT_OP_MERGE_F16) {
        uint out_tok = wg_id.y;
        uint E = pc.a0;
        uint nx = pc.a1;
        uint pw = pc.a2;
        uint skip = pc.a3;
        uint p = wg_id.x * 256u + t;
        uint out_E2 = 2u * E; // (4*E)/2 u32s per merged token
        if (p >= out_E2) { return; }
        uint E2 = E >> 1u;
        uint sub_idx = p / E2;     // 0..3 -> (dy=sub>>1, dx=sub&1)
        uint p_in = p - sub_idx * E2;
        uint ty = out_tok / pw;
        uint tx = out_tok - ty * pw;
        uint y = ty * 2u + (sub_idx >> 1u);
        uint x = tx * 2u + (sub_idx & 1u);
        uint src_tok = skip + y * nx + x;
        uint i0 = p_in * 2u;
        b1u[out_tok * out_E2 + p] = pack_f16x2(b0f[src_tok * E + i0], b0f[src_tok * E + i0 + 1u]);
        return;
    }

    // 6: Channel-major 2x2 pixel shuffle for `muse-glimmer`: `b2u` holds the inverse permutation
    // (raster row -> src row); `dst[y, c * 4 + s] = src[inv_perm[p_s], c]`.
    // Dispatch: (ceil(E / 256), n_out, 1). b0u=src_f16 [N, E/2 u32], b1u=dst_f16 [n_out, 2*E u32], b2u=inv_perm [N] u32.
    // Push: a0=E, a1=gw (patch columns), a2=out_w (gw / 2).
    if (op == VIT_OP_PIXSHUFFLE_F16) {
        uint y = wg_id.y;
        uint E = pc.a0, gw = pc.a1, out_w = pc.a2;
        uint c = wg_id.x * 256u + t;
        if (c >= E) { return; }
        uint ty = y / out_w;
        uint tx = y - ty * out_w;
        uint p00 = (2u * ty) * gw + 2u * tx;
        uint p_src[4] = { p00, p00 + 1u, p00 + gw, p00 + gw + 1u };
        uint E2 = E >> 1u;
        float v[4];
        for (uint s = 0u; s < 4u; ++s) {
            uint row = b2u[p_src[s]];
            half2 hp = as_type<half2>(b0u[row * E2 + (c >> 1u)]);
            v[s] = ((c & 1u) == 0u) ? float(hp.x) : float(hp.y);
        }
        uint obase = y * 2u * E + 2u * c;
        b1u[obase] = pack_f16x2(v[0], v[1]);
        b1u[obase + 1u] = pack_f16x2(v[2], v[3]);
        return;
    }

    // 7: Weightless RMSNorm: y = x * inversesqrt(mean(x^2) + eps), F32 in -> F32 out.
    // Dispatch: (1, N, 1). b0f=x [N, D], b1f=y [N, D]. Push: a0=D, f0=eps.
    if (op == VIT_OP_RMSNORM_F32) {
        uint tok = wg_id.y;
        uint D = pc.a0;
        uint base = tok * D;
        float sq = 0.0;
        for (uint i = t; i < D; i += 256u) { sq += b0f[base + i] * b0f[base + i]; }
        sq = warp_sum(sq);
        if (lane == 0u) { sm0[warp] = sq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt((sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) / float(D) + pc.f0);
        for (uint i = t; i < D; i += 256u) { b1f[base + i] = b0f[base + i] * inv; }
        return;
    }
}
