// LMTL_SLOTS: 0, 1, 2, 3, 4, 5, 6, 7
// LMTL_PUSH: 30
// Native Apple Silicon Metal fused ops for Nemotron 3 / 3.5 Hybrid (`nemotron_h`, `nemotron_h_moe`).
// SPEC_0 (id=0): SPEC_OP (dead-code-eliminates unused ops per pipeline)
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

constant uint NH_OP_RMSNORM_Q8          = 0u;
constant uint NH_OP_RES_ADD_RMSNORM_Q8  = 1u;
constant uint NH_OP_RMSNORM_F16         = 2u;
constant uint NH_OP_RES_ADD_RMSNORM_F16 = 3u;
constant uint NH_OP_MAMBA2_CONV_SILU    = 4u;
constant uint NH_OP_MAMBA2_SSM_SCAN     = 5u;
constant uint NH_OP_GROUPED_RMSNORM     = 6u;
constant uint NH_OP_RELU2_ACT           = 7u;
constant uint NH_OP_ROUTER_SIGMOID_TOPK = 8u;
constant uint NH_OP_MOE_DEDUP_M         = 9u;
constant uint NH_OP_MOE_COMBINE_ADD     = 10u;
constant uint NH_OP_KV_WRITE            = 11u;
constant uint NH_OP_MTP_EH_CONCAT       = 12u;
constant uint NH_OP_LAYERNORM           = 13u;
constant uint NH_OP_ARGMAX_ROWS         = 14u;
constant uint NH_OP_MOE_SORT_TILES      = 15u;
constant uint NH_OP_PACK_OR_ADD         = 16u;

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

inline float silu_f(float x) {
    return (x >= -20.0f) ? (x / (1.0f + exp(-x))) : (x * exp(x));
}

inline float softplus_f(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

inline uint pack_f16x2(float a, float b) {
    float2 c = clamp(float2(a, b), float2(-65504.0f), float2(65504.0f));
    return as_type<uint>(half2(half(c.x), half(c.y)));
}

inline void quant_store_q8(
    float val,
    uint qblk,
    uint lane,
    device uint* q8_buf,
    device float* sa_buf
) {
    float amax = warp_max(fabs(val));
    float d = amax / 127.0f;
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = clamp(int(rint(val * inv)), -127, 127);
    int q1 = simd_shuffle_xor(q, 1u);
    int q2 = simd_shuffle_xor(q, 2u);
    int q3 = simd_shuffle_xor(q1, 2u);
    if ((lane & 3u) == 0u) {
        uint packed = (uint(q) & 0xFFu)
                    | ((uint(q1) & 0xFFu) << 8u)
                    | ((uint(q2) & 0xFFu) << 16u)
                    | ((uint(q3) & 0xFFu) << 24u);
        q8_buf[qblk * 8u + (lane >> 2u)] = packed;
    }
    if (lane == 0u) { sa_buf[qblk] = d; }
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

    uint lane = t & 31u;
    uint warp = t >> 5u;
    threadgroup float sm0[8];
    uint op = (SPEC_OP < 255u) ? SPEC_OP : pc.op;

    // 0: RMSNorm(x, w) -> optional xn_f32 (b2) + q8 (b3u) + sa (b4f).
    // Grid: (1, N, 1). Push: a0=d, a1=write_f32, f0=eps.
    if (op == NH_OP_RMSNORM_Q8) {
        uint tok = wg_id.y;
        uint n = pc.a0;
        uint base = tok * n;
        uint n_grp = n >> 5u;
        float ss = 0.0f;
        for (uint i = t; i < n; i += 256u) { float v = b0f[base + i]; ss += v * v; }
        ss = warp_sum(ss);
        if (lane == 0u) { sm0[warp] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = rsqrt((sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) / float(n) + pc.f0);
        for (uint g = warp; g < n_grp; g += 8u) {
            uint i = g * 32u + lane;
            float y = b0f[base + i] * sc * b1f[i];
            if (pc.a1 != 0u) { b2f[base + i] = y; }
            quant_store_q8(y, tok * n_grp + g, lane, b3u, b4f);
        }
        return;
    }

    // 1: Fused `h += sub` + RMSNorm(h, w_norm) -> optional xn_f32 (b3) + q8 (b4u) + sa (b5f).
    // Grid: (1, N, 1). Push: a0=d, a1=write_f32, f0=eps.
    if (op == NH_OP_RES_ADD_RMSNORM_Q8) {
        uint tok = wg_id.y;
        uint n = pc.a0;
        uint base = tok * n;
        uint n_grp = n >> 5u;
        float ss = 0.0f;
        for (uint i = t; i < n; i += 256u) {
            float v = b0f[base + i] + b1f[base + i];
            b0f[base + i] = v;
            ss += v * v;
        }
        ss = warp_sum(ss);
        if (lane == 0u) { sm0[warp] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = rsqrt((sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) / float(n) + pc.f0);
        for (uint g = warp; g < n_grp; g += 8u) {
            uint i = g * 32u + lane;
            float y = b0f[base + i] * sc * b2f[i];
            if (pc.a1 != 0u) { b3f[base + i] = y; }
            quant_store_q8(y, tok * n_grp + g, lane, b4u, b5f);
        }
        return;
    }

    // 2: RMSNorm(x, w) -> packed F16 `xn_f16 [Q, d/2 u32]`.
    // Grid: (1, Q, 1). If a1 != 0, gathers input rows via b3u[wg_id.y]. Push: a0=d, a1=use_gather, f0=eps.
    if (op == NH_OP_RMSNORM_F16) {
        uint out_row = wg_id.y;
        uint tok = (pc.a1 != 0u) ? b3u[out_row] : out_row;
        uint n = pc.a0;
        uint base = tok * n;
        uint n2 = n >> 1u;
        uint obase = out_row * n2;
        float ss = 0.0f;
        for (uint i = t; i < n; i += 256u) { float v = b0f[base + i]; ss += v * v; }
        ss = warp_sum(ss);
        if (lane == 0u) { sm0[warp] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = rsqrt((sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) / float(n) + pc.f0);
        for (uint p = t; p < n2; p += 256u) {
            uint i = p * 2u;
            b2u[obase + p] = pack_f16x2(b0f[base + i] * sc * b1f[i], b0f[base + i + 1u] * sc * b1f[i + 1u]);
        }
        return;
    }

    // 3: Fused `h += sub` + RMSNorm(h, w_norm) -> packed F16 `xn_f16 [N, d/2 u32]`.
    // Grid: (1, N, 1). Push: a0=d, f0=eps.
    if (op == NH_OP_RES_ADD_RMSNORM_F16) {
        uint tok = wg_id.y;
        uint n = pc.a0;
        uint base = tok * n;
        uint n2 = n >> 1u;
        uint obase = tok * n2;
        float ss = 0.0f;
        for (uint i = t; i < n; i += 256u) {
            float v = b0f[base + i] + b1f[base + i];
            b0f[base + i] = v;
            ss += v * v;
        }
        ss = warp_sum(ss);
        if (lane == 0u) { sm0[warp] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = rsqrt((sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) / float(n) + pc.f0);
        for (uint p = t; p < n2; p += 256u) {
            uint i = p * 2u;
            b3u[obase + p] = pack_f16x2(b0f[base + i] * sc * b2f[i], b0f[base + i + 1u] * sc * b2f[i + 1u]);
        }
        return;
    }

    // 4: Causal Conv1D (k=4) + bias + SiLU on xBC slice of `zxBCdt` -> `xbc_out [N, d_xbc]`.
    // Grid: (ceil(d_xbc / 256), n_segs_or_1, max_seg_chunks_32).
    // b0=zxBCdt [N, d_in], b1=conv_w [d_xbc, 4], b2=conv_b [d_xbc],
    // b3=conv_state [n_banks * n_mamba, 3 * d_xbc], b4=xbc_out [N, d_xbc], b5=segs [n_segs, 2].
    // Push: a0=d_inner, a1=d_xbc, a2=d_in, a3=n_tok (0 => read b5[seg*2]),
    //       a4=(m_idx & 0xFF) | (src_bank << 8) | (dst_mode << 10) | (ring_save << 13) | (is_4bank << 14) | (n_mamba << 15).
    //       dst_mode: 0..3=bank, 4=readonly (do not store).
    if (op == NH_OP_MAMBA2_CONV_SILU) {
        uint c = wg_id.x * 256u + t;
        uint d_xbc = pc.a1;
        if (c >= d_xbc) { return; }

        uint d_inner = pc.a0;
        uint d_in = pc.a2;
        uint seg_beg = (pc.a3 != 0u) ? 0u : b5u[wg_id.y * 2u];
        uint seg_end = (pc.a3 != 0u) ? pc.a3 : b5u[wg_id.y * 2u + 1u];
        uint t_beg = seg_beg + wg_id.z * 32u;
        uint t_end = min(seg_end, t_beg + 32u);
        if (t_beg >= seg_end) { return; }

        uint meta = pc.a4;
        uint m_idx = meta & 0xFFu;
        uint src_bank = (meta >> 8u) & 3u;
        uint dst_mode = (meta >> 10u) & 7u;
        uint ring_save = (meta >> 13u) & 1u;
        uint bank_mask = (((meta >> 14u) & 1u) != 0u) ? 3u : 1u;
        uint n_mamba = meta >> 15u;

        uint bank_stride = n_mamba * 3u * d_xbc;
        uint lyr_off = m_idx * 3u * d_xbc;
        uint src_base = src_bank * bank_stride + lyr_off;

        uint rel = t_beg - seg_beg;
        float h0 = (rel >= 3u) ? b0f[(t_beg - 3u) * d_in + d_inner + c] : b3f[src_base + rel * d_xbc + c];
        float h1 = (rel >= 2u) ? b0f[(t_beg - 2u) * d_in + d_inner + c] : b3f[src_base + (rel + 1u) * d_xbc + c];
        float h2 = (rel >= 1u) ? b0f[(t_beg - 1u) * d_in + d_inner + c] : b3f[src_base + (rel + 2u) * d_xbc + c];

        uint woff = c * 4u;
        float w0 = b1f[woff + 0u];
        float w1 = b1f[woff + 1u];
        float w2 = b1f[woff + 2u];
        float w3 = b1f[woff + 3u];
        float bias = b2f[c];

        for (uint tok = t_beg; tok < t_end; ++tok) {
            float cur = b0f[tok * d_in + d_inner + c];
            float conv = bias + h0 * w0 + h1 * w1 + h2 * w2 + cur * w3;
            b4f[tok * d_xbc + c] = silu_f(conv);
            h0 = h1;
            h1 = h2;
            h2 = cur;
            if (ring_save != 0u && dst_mode < 4u) {
                uint d0_base = ((src_bank + (tok - t_beg)) & bank_mask) * bank_stride + lyr_off;
                b3f[d0_base + 0u * d_xbc + c] = h0;
                b3f[d0_base + 1u * d_xbc + c] = h1;
                b3f[d0_base + 2u * d_xbc + c] = h2;
            }
        }
        if (ring_save == 0u && dst_mode < 4u && t_end == seg_end) {
            uint d_base = dst_mode * bank_stride + lyr_off;
            b3f[d_base + 0u * d_xbc + c] = h0;
            b3f[d_base + 1u * d_xbc + c] = h1;
            b3f[d_base + 2u * d_xbc + c] = h2;
        }
        return;
    }

    // 5: Mamba-2 Selective Scan with ring-bank persistent state + read-only segmented mode!
    // Grid: (n_head_ssm, ceil(ssm_head_dim / 8), n_segs_or_1). WG=256 (8 warps own 8 p-channels; d_state <= 128 across 32 lanes).
    // b0=zxBCdt, b1=xbc_out, b2=ssm_params [dt_b(H) | ssm_a(H) | ssm_d(H)], b3=ssm_state [n_banks*n_mamba*H*P*N], b4=y_out [N, d_inner], b5=segs.
    // Push: a0=d_inner, a1=H | (P << 16), a2=N | (G << 16), a3=n_tok (0=>segs), a4=packed bank/layer/n_mamba.
    if (op == NH_OP_MAMBA2_SSM_SCAN) {
        threadgroup float4 sh_B4[32];
        threadgroup float4 sh_C4[32];
        threadgroup float* sh_B = reinterpret_cast<threadgroup float*>(sh_B4);
        threadgroup float* sh_C = reinterpret_cast<threadgroup float*>(sh_C4);
        uint h = wg_id.x;
        uint p = wg_id.y * 8u + warp;
        uint d_inner = pc.a0;
        uint H = pc.a1 & 0xFFFFu;
        uint P = pc.a1 >> 16u;
        uint N = pc.a2 & 0xFFFFu;
        uint G = pc.a2 >> 16u;
        if (h >= H) { return; }

        uint d_xbc = d_inner + 2u * G * N;
        uint d_in = d_inner + d_xbc + H;
        uint t_beg = (pc.a3 != 0u) ? 0u : b5u[wg_id.z * 2u];
        uint t_end = (pc.a3 != 0u) ? pc.a3 : b5u[wg_id.z * 2u + 1u];

        uint meta = pc.a4;
        uint m_idx = meta & 0xFFu;
        uint src_bank = (meta >> 8u) & 3u;
        uint dst_mode = (meta >> 10u) & 7u;
        uint ring_save = (meta >> 13u) & 1u;
        uint bank_mask = (((meta >> 14u) & 1u) != 0u) ? 3u : 1u;
        uint n_mamba = meta >> 15u;

        uint ssm_bank_elems = n_mamba * d_inner * N;
        uint lyr_elems = m_idx * d_inner * N;
        bool p_ok = (p < P);
        uint hp = h * P + p;
        uint g_idx = h / (H / G);

        float dt_b = b2f[h];
        float A = b2f[H + h];
        float D_skip = b2f[2u * H + h];

        if (N == 128u) {
            float4 stv = float4(0.0f);
            if (p_ok) {
                uint s_off = src_bank * ssm_bank_elems + lyr_elems + hp * 128u;
                stv = *reinterpret_cast<device const float4*>(b3f + s_off + lane * 4u);
            }

            for (uint tok = t_beg; tok < t_end; ++tok) {
                uint xbc_base = tok * d_xbc;
                if (t < 128u) {
                    sh_B[t] = b1f[xbc_base + d_inner + g_idx * 128u + t];
                    sh_C[t] = b1f[xbc_base + d_inner + G * 128u + g_idx * 128u + t];
                }
                if (tok + 1u < t_end) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                if (p_ok) {
                    uint z_base = tok * d_in;
                    float dt = softplus_f(b0f[z_base + d_inner + d_xbc + h] + dt_b);
                    float dA = exp(dt * A);
                    float xp = b1f[xbc_base + hp];
                    float zv = b0f[z_base + hp];
                    float4 bv = sh_B4[lane];
                    float4 cv = sh_C4[lane];
                    stv = fma(float4(dA), stv, bv * (dt * xp));
                    float acc = dot(stv, cv);
                    float y_ssm = warp_sum(acc) + D_skip * xp;
                    if (lane == 0u) {
                        b4f[tok * d_inner + hp] = silu_f(zv) * y_ssm;
                    }
                    if (ring_save != 0u && dst_mode < 4u) {
                        uint d0_off = ((src_bank + (tok - t_beg)) & bank_mask) * ssm_bank_elems + lyr_elems + hp * 128u;
                        *reinterpret_cast<device float4*>(b3f + d0_off + lane * 4u) = stv;
                    }
                }
                if (tok + 1u < t_end) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            if (p_ok && ring_save == 0u && dst_mode < 4u) {
                uint d_off = dst_mode * ssm_bank_elems + lyr_elems + hp * 128u;
                *reinterpret_cast<device float4*>(b3f + d_off + lane * 4u) = stv;
            }
            return;
        }

        float st[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        if (p_ok) {
            uint s_off = src_bank * ssm_bank_elems + lyr_elems + hp * N;
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                uint n = lane * 4u + k;
                if (n < N) { st[k] = b3f[s_off + n]; }
            }
        }

        for (uint tok = t_beg; tok < t_end; ++tok) {
            uint xbc_base = tok * d_xbc;
            if (t < N) {
                sh_B[t] = b1f[xbc_base + d_inner + g_idx * N + t];
                sh_C[t] = b1f[xbc_base + d_inner + G * N + g_idx * N + t];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (p_ok) {
                uint z_base = tok * d_in;
                float dt = softplus_f(b0f[z_base + d_inner + d_xbc + h] + dt_b);
                float dA = exp(dt * A);
                float xp = b1f[xbc_base + hp];
                float zv = b0f[z_base + hp];
                float acc = 0.0f;
                #pragma unroll
                for (uint k = 0u; k < 4u; ++k) {
                    uint n = lane * 4u + k;
                    if (n < N) {
                        float ns = fma(dA, st[k], (dt * sh_B[n]) * xp);
                        st[k] = ns;
                        acc = fma(ns, sh_C[n], acc);
                    }
                }
                float y_ssm = warp_sum(acc) + D_skip * xp;
                if (lane == 0u) {
                    b4f[tok * d_inner + hp] = silu_f(zv) * y_ssm;
                }
                if (ring_save != 0u && dst_mode < 4u) {
                    uint d0_off = ((src_bank + (tok - t_beg)) & bank_mask) * ssm_bank_elems + lyr_elems + hp * N;
                    #pragma unroll
                    for (uint k = 0u; k < 4u; ++k) {
                        uint n = lane * 4u + k;
                        if (n < N) { b3f[d0_off + n] = st[k]; }
                    }
                }
            }
            if (tok + 1u < t_end) {
                if (tok + 1u < t_end) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        if (p_ok && ring_save == 0u && dst_mode < 4u) {
            uint d_off = dst_mode * ssm_bank_elems + lyr_elems + hp * N;
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                uint n = lane * 4u + k;
                if (n < N) { b3f[d_off + n] = st[k]; }
            }
        }
        return;
    }

    // 6: Grouped RMSNorm(y [N, d_inner], ssm_norm [d_inner]) -> packed F16 (b2) + Q8 (b3u, b4f).
    // Grid: (n_group, N, 1). Push: a0=d_inner, a1=n_group, a2=write_f16, a3=write_q8, f0=eps.
    if (op == NH_OP_GROUPED_RMSNORM) {
        uint grp = wg_id.x;
        uint tok = wg_id.y;
        uint d_inner = pc.a0;
        uint n_group = pc.a1;
        uint g_dim = d_inner / n_group;
        uint base = tok * d_inner + grp * g_dim;
        uint wbase = grp * g_dim;

        if (g_dim <= 1024u) {
            float vals[4];
            float ss = 0.0f;
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                uint i = t + k * 256u;
                float v = (i < g_dim) ? b0f[base + i] : 0.0f;
                vals[k] = v;
                ss += v * v;
            }
            ss = warp_sum(ss);
            if (lane == 0u) { sm0[warp] = ss; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sc = rsqrt((sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) / float(g_dim) + pc.f0);

            if (pc.a2 != 0u) {
                uint n2 = g_dim >> 1u;
                uint obase = (tok * d_inner + grp * g_dim) >> 1u;
                for (uint p = t; p < n2; p += 256u) {
                    uint i = p * 2u;
                    b2u[obase + p] = pack_f16x2(b0f[base + i] * sc * b1f[wbase + i], b0f[base + i + 1u] * sc * b1f[wbase + i + 1u]);
                }
            }
            if (pc.a3 != 0u) {
                uint n_grp32 = g_dim >> 5u;
                uint qblk0 = base >> 5u;
                #pragma unroll
                for (uint k = 0u; k < 4u; ++k) {
                    uint g = warp + k * 8u;
                    if (g < n_grp32) {
                        uint i = t + k * 256u;
                        float y = vals[k] * sc * b1f[wbase + i];
                        quant_store_q8(y, qblk0 + g, lane, b3u, b4f);
                    }
                }
            }
        } else {
            float ss = 0.0f;
            for (uint i = t; i < g_dim; i += 256u) { float v = b0f[base + i]; ss += v * v; }
            ss = warp_sum(ss);
            if (lane == 0u) { sm0[warp] = ss; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sc = rsqrt((sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) / float(g_dim) + pc.f0);

            if (pc.a2 != 0u) {
                uint n2 = g_dim >> 1u;
                uint obase = (tok * d_inner + grp * g_dim) >> 1u;
                for (uint p = t; p < n2; p += 256u) {
                    uint i = p * 2u;
                    b2u[obase + p] = pack_f16x2(b0f[base + i] * sc * b1f[wbase + i], b0f[base + i + 1u] * sc * b1f[wbase + i + 1u]);
                }
            }
            if (pc.a3 != 0u) {
                uint n_grp32 = g_dim >> 5u;
                uint qblk0 = base >> 5u;
                for (uint g = warp; g < n_grp32; g += 8u) {
                    uint i = g * 32u + lane;
                    float y = b0f[base + i] * sc * b1f[wbase + i];
                    quant_store_q8(y, qblk0 + g, lane, b3u, b4f);
                }
            }
        }
        return;
    }

    // 7: ReLU² activation: relu2(b0 [N, cols]) -> F16 (b1u) and/or Q8 (b2u, b3f).
    // If a2 != 0 (Q8), dispatch (ceil((cols/32)/8), N, 1); else dispatch (ceil((cols/2)/256), N, 1).
    // Push: a0=cols, a1=write_f16, a2=write_q8.
    if (op == NH_OP_RELU2_ACT) {
        uint tok = wg_id.y;
        uint cols = pc.a0;
        if (pc.a2 != 0u) {
            uint g = wg_id.x * 8u + warp;
            uint n_grp = cols >> 5u;
            if (g < n_grp) {
                uint i = g * 32u + lane;
                float r = max(b0f[tok * cols + i], 0.0f);
                float v = r * r;
                quant_store_q8(v, tok * n_grp + g, lane, b2u, b3f);
            }
            if (pc.a1 != 0u && (lane & 1u) == 0u && g < n_grp) {
                uint p = (g * 32u + lane) >> 1u;
                float r0 = max(b0f[tok * cols + p * 2u], 0.0f);
                float r1 = max(b0f[tok * cols + p * 2u + 1u], 0.0f);
                b1u[(tok * cols >> 1u) + p] = pack_f16x2(r0 * r0, r1 * r1);
            }
        } else {
            uint p = wg_id.x * 256u + t;
            uint n2 = cols >> 1u;
            if (p < n2 && pc.a1 != 0u) {
                float r0 = max(b0f[tok * cols + p * 2u], 0.0f);
                float r1 = max(b0f[tok * cols + p * 2u + 1u], 0.0f);
                b1u[tok * n2 + p] = pack_f16x2(r0 * r0, r1 * r1);
            }
        }
        return;
    }

    // 8: MoE Sigmoid Router with optional `exp_probs_b` bias + top-k normalization & scaling (`<= 512` experts).
    // Grid: (1, N, 1). b0=logits [N, ne], b1=bias [ne], b2u=exp_ids [N*k], b3f=exp_rw [N*k].
    // Push: a0=ne, a1=k_exp, a2=has_bias, a3=norm_weights, f0=scale.
    if (op == NH_OP_ROUTER_SIGMOID_TOPK) {
        if (warp != 0u) { return; }
        uint tok = wg_id.y;
        uint ne = pc.a0;
        uint k_sel = pc.a1;
        uint rb = tok * ne;
        uint ob = tok * k_sel;
        uint iters = (ne + 31u) >> 5u;

        float sig[16];
        float sel[16];
        for (uint it = 0u; it < iters; ++it) {
            uint idx = it * 32u + lane;
            if (idx < ne) {
                float sg_v = 1.0f / (1.0f + exp(-b0f[rb + idx]));
                sig[it] = sg_v;
                sel[it] = sg_v + ((pc.a2 != 0u) ? b1f[idx] : 0.0f);
            } else {
                sig[it] = 0.0f;
                sel[it] = -1.0e30f;
            }
        }

        float wsum = 0.0f;
        for (uint r = 0u; r < k_sel; ++r) {
            float lm = -1.0e30f;
            uint li = 0xFFFFFFFFu;
            for (uint it = 0u; it < iters; ++it) {
                uint idx = it * 32u + lane;
                if (sel[it] > lm) { lm = sel[it]; li = idx; }
            }
            float gm = warp_max(lm);
            uint cand = (lm == gm) ? li : 0xFFFFFFFFu;
            cand = min(cand, simd_shuffle_xor(cand, 16u));
            cand = min(cand, simd_shuffle_xor(cand, 8u));
            cand = min(cand, simd_shuffle_xor(cand, 4u));
            cand = min(cand, simd_shuffle_xor(cand, 2u));
            cand = min(cand, simd_shuffle_xor(cand, 1u));

            uint cit = cand >> 5u;
            float cw = 0.0f;
            if (lane == (cand & 31u)) {
                cw = sig[cit];
                sel[cit] = -1.0e30f;
            }
            cw = simd_shuffle(cw, cand & 31u);
            if (lane == 0u) {
                b2u[ob + r] = cand;
                b3f[ob + r] = cw;
                wsum += cw;
            }
        }
        if (lane == 0u) {
            float inv = (pc.a3 != 0u) ? (pc.f0 / max(wsum, 1.0e-12f)) : pc.f0;
            for (uint r = 0u; r < k_sel; ++r) {
                b3f[ob + r] *= inv;
            }
        }
        return;
    }

    // 9: Decode MoE dedup (for M >= 2) + Q8 activation replication per `(tok, slot)`!
    // Grid: (1, 1, 1). b0u=exp_ids [M * k_exp], b1u=dedup_out [1 + M*k_exp*(2+M)],
    // b2u=q8_in [M, k_u32], b3f=sa_in [M, k_sc], b4u=q8_rep [M*k_exp, k_u32], b5f=sa_rep [M*k_exp, k_sc].
    // Push: a0=M, a1=k_exp, a2=k_u32, a3=k_sc.
    if (op == NH_OP_MOE_DEDUP_M) {
        uint M = pc.a0;
        uint k_exp = pc.a1;
        uint tot_slots = M * k_exp;
        if (t == 0u) {
            uint stride = 2u + M;
            uint n_act = 0u;
            for (uint s = 0u; s < tot_slots; ++s) {
                uint eid = b0u[s];
                uint found = 0xFFFFFFFFu;
                for (uint d = 0u; d < n_act; ++d) {
                    if (b1u[1u + d * stride] == eid) { found = d; break; }
                }
                if (found == 0xFFFFFFFFu) {
                    uint base = 1u + n_act * stride;
                    b1u[base + 0u] = eid;
                    b1u[base + 1u] = 1u;
                    for (uint k = 0u; k < M; ++k) { b1u[base + 2u + k] = 0u; }
                    b1u[base + 2u] = s;
                    n_act += 1u;
                } else {
                    uint base = 1u + found * stride;
                    uint cnt = b1u[base + 1u];
                    if (cnt < M) {
                        b1u[base + 2u + cnt] = s;
                        b1u[base + 1u] = cnt + 1u;
                    }
                }
            }
            b1u[0] = n_act;
        }
        uint k_u32 = pc.a2;
        uint k_sc = pc.a3;
        for (uint s = 0u; s < tot_slots; ++s) {
            uint tok = s / k_exp;
            for (uint i = t; i < k_u32; i += 256u) { b4u[s * k_u32 + i] = b2u[tok * k_u32 + i]; }
            for (uint i = t; i < k_sc;  i += 256u) { b5f[s * k_sc + i]  = b3f[tok * k_sc + i]; }
        }
        return;
    }

    // 10: Sum `k_exp` routed outputs [N * k_exp, cols] + optional aux [N, cols] -> out [N, cols].
    // Grid: (ceil(cols / 256), N, 1). b0=moe_down, b1=aux, b2=out, b3u=inv_slots.
    // Push: a0=cols, a1=k_exp, a2=has_aux, a3=use_inv_slots.
    if (op == NH_OP_MOE_COMBINE_ADD) {
        uint col = wg_id.x * 256u + t;
        uint cols = pc.a0;
        if (col >= cols) { return; }
        uint tok = wg_id.y;
        uint k_exp = pc.a1;
        float acc = (pc.a2 != 0u) ? b1f[tok * cols + col] : 0.0f;
        uint sb = tok * k_exp;
        for (uint j = 0u; j < k_exp; ++j) {
            uint sidx = (pc.a3 != 0u) ? b3u[sb + j] : (sb + j);
            acc += b0f[sidx * cols + col];
        }
        b2f[tok * cols + col] = acc;
        return;
    }

    // 11: Write K, V [N, n_kv, hd] into `kv_cache [n_slots, ctx, 2, n_kv, hd/2]` (packed F16).
    // Grid: (n_kv, N, 1). b0=k_in, b1=v_in, b2u=kv_cache, b3u=frame ([pos0] or seg offsets).
    // Push: a0=kv_slot, a1=ctx_len, a2=n_kv, a3=hd, a4=use_seg_pos (0=>frame[0]+tok, 1=>frame[1+tok]).
    if (op == NH_OP_KV_WRITE) {
        uint kvh = wg_id.x;
        uint tok = wg_id.y;
        uint hd = pc.a3;
        uint hd2 = hd >> 1u;
        if (t >= hd2) { return; }
        uint pos = (pc.a4 != 0u) ? b3u[1u + tok] : (b3u[0] + tok);
        uint n_kv = pc.a2;
        uint ctx_len = pc.a1;
        uint slot_u32 = 2u * n_kv * hd2;
        uint kv_base = (pc.a0 * ctx_len + pos) * slot_u32;
        uint in_base = (tok * n_kv + kvh) * hd + t * 2u;
        b2u[kv_base + kvh * hd2 + t] = pack_f16x2(b0f[in_base], b0f[in_base + 1u]);
        b2u[kv_base + (n_kv + kvh) * hd2 + t] = pack_f16x2(b1f[in_base], b1f[in_base + 1u]);
        return;
    }

    // 12: MTP fused `[RMSNorm(e, enorm) | RMSNorm(h, hnorm)]` -> `f16 [N, 2*e/2]` and/or `q8 [N, 2*e/4]`.
    // Grid: (1, N, 1). b0=emb, b1=h_trunk, b2=enorm, b3=hnorm, b4u=out_f16, b5u=q8, b6f=sa.
    // Push: a0=n_embd, a1=write_f16, a2=write_q8, f0=eps.
    if (op == NH_OP_MTP_EH_CONCAT) {
        uint tok = wg_id.y;
        uint n = pc.a0;
        uint base = tok * n;
        float sse = 0.0f;
        float ssh = 0.0f;
        for (uint i = t; i < n; i += 256u) {
            float ve = b0f[base + i]; sse += ve * ve;
            float vh = b1f[base + i]; ssh += vh * vh;
        }
        sse = warp_sum(sse);
        ssh = warp_sum(ssh);
        threadgroup float sm1[8];
        if (lane == 0u) { sm0[warp] = sse; sm1[warp] = ssh; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sce = rsqrt((sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) / float(n) + pc.f0);
        float sch = rsqrt((sm1[0]+sm1[1]+sm1[2]+sm1[3]+sm1[4]+sm1[5]+sm1[6]+sm1[7]) / float(n) + pc.f0);

        if (pc.a1 != 0u) {
            uint n2 = n >> 1u;
            uint ob = tok * n;
            for (uint p = t; p < n2; p += 256u) {
                uint i = p * 2u;
                b4u[ob + p] = pack_f16x2(b0f[base + i] * sce * b2f[i], b0f[base + i + 1u] * sce * b2f[i + 1u]);
                b4u[ob + n2 + p] = pack_f16x2(b1f[base + i] * sch * b3f[i], b1f[base + i + 1u] * sch * b3f[i + 1u]);
            }
        }
        if (pc.a2 != 0u) {
            uint n_grp = n >> 5u;
            uint ob_grp = tok * (2u * n_grp);
            for (uint g = warp; g < n_grp; g += 8u) {
                uint i = g * 32u + lane;
                quant_store_q8(b0f[base + i] * sce * b2f[i], ob_grp + g, lane, b5u, b6f);
                quant_store_q8(b1f[base + i] * sch * b3f[i], ob_grp + n_grp + g, lane, b5u, b6f);
            }
        }
        return;
    }

    // 13: Mean-subtracted LayerNorm(x [N, d], w [d]) -> f16 (b2u) and/or q8 (b3u, b4f) and/or f32 (b5f).
    // Grid: (1, N, 1). Push: a0=d, a1=flags (bit0: f16, bit1: q8, bit2: f32), f0=eps.
    if (op == NH_OP_LAYERNORM) {
        uint tok = wg_id.y;
        uint n = pc.a0;
        uint base = tok * n;
        float s1 = 0.0f;
        for (uint i = t; i < n; i += 256u) { s1 += b0f[base + i]; }
        s1 = warp_sum(s1);
        if (lane == 0u) { sm0[warp] = s1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean = (sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) / float(n);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s2 = 0.0f;
        for (uint i = t; i < n; i += 256u) {
            float d = b0f[base + i] - mean;
            s2 += d * d;
        }
        s2 = warp_sum(s2);
        if (lane == 0u) { sm0[warp] = s2; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt((sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) / float(n) + pc.f0);

        if ((pc.a1 & 1u) != 0u) {
            uint n2 = n >> 1u;
            uint ob = tok * n2;
            for (uint p = t; p < n2; p += 256u) {
                uint i = p * 2u;
                b2u[ob + p] = pack_f16x2((b0f[base + i] - mean) * inv * b1f[i], (b0f[base + i + 1u] - mean) * inv * b1f[i + 1u]);
            }
        }
        if ((pc.a1 & 2u) != 0u) {
            uint n_grp = n >> 5u;
            for (uint g = warp; g < n_grp; g += 8u) {
                uint i = g * 32u + lane;
                float y = (b0f[base + i] - mean) * inv * b1f[i];
                quant_store_q8(y, tok * n_grp + g, lane, b3u, b4f);
            }
        }
        if ((pc.a1 & 4u) != 0u) {
            for (uint i = t; i < n; i += 256u) {
                b5f[base + i] = (b0f[base + i] - mean) * inv * b1f[i];
            }
        }
        return;
    }

    // 14: Row-wise Argmax over [N, vocab] -> [N] u32. Grid: (1, N, 1).
    if (op == NH_OP_ARGMAX_ROWS) {
        threadgroup float sm_v[8];
        threadgroup uint sm_i[8];
        uint tok = wg_id.y;
        uint vocab = pc.a0;
        uint base = tok * vocab;
        float mx = -3.4e38f;
        uint mi = 0u;
        for (uint i = t; i < vocab; i += 256u) {
            float v = b0f[base + i];
            if (v > mx) { mx = v; mi = i; }
        }
        for (uint mask = 16u; mask >= 1u; mask >>= 1u) {
            float om = simd_shuffle_xor(mx, mask);
            uint oi = simd_shuffle_xor(mi, mask);
            if (om > mx || (om == mx && oi < mi)) { mx = om; mi = oi; }
        }
        if (lane == 0u) { sm_v[warp] = mx; sm_i[warp] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0u) {
            float bm = sm_v[0];
            uint bi = sm_i[0];
            for (uint w = 1u; w < 8u; ++w) {
                if (sm_v[w] > bm || (sm_v[w] == bm && sm_i[w] < bi)) { bm = sm_v[w]; bi = sm_i[w]; }
            }
            b1u[tok] = bi;
        }
        return;
    }

    // 15: Deterministic <=512-expert counting sort + BN-tile builder + inverse slot map.
    // Grid: (1, 1, 1). b0u=exp_ids, b1u=sorted_slots, b2u=inv_slots, b3u=tile_table.
    // Push: a0=total_slots, a1=n_expert (<= 512), a2=bn (32).
    if (op == NH_OP_MOE_SORT_TILES) {
        threadgroup uint sm_hist[512];
        threadgroup uint sm_off[512];
        uint total = pc.a0;
        uint ne = pc.a1;
        uint bn = pc.a2;
        for (uint e = t; e < ne; e += 256u) {
            uint cnt = 0u;
            for (uint s = 0u; s < total; ++s) {
                cnt += uint(b0u[s] == e);
            }
            sm_hist[e] = cnt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0u) {
            uint run = 0u;
            uint n_tiles = 0u;
            for (uint e = 0u; e < ne; ++e) {
                uint cnt = sm_hist[e];
                sm_off[e] = run;
                uint rem = cnt;
                uint pos = run;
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
                run += cnt;
            }
            b3u[0] = n_tiles;
            for (uint s = 0u; s < total; ++s) {
                uint e = b0u[s];
                if (e < ne) {
                    uint cur = sm_off[e];
                    sm_off[e] = cur + 1u;
                    b1u[cur] = s;
                    b2u[s] = cur;
                }
            }
        }
        return;
    }

    // 16: Mode a1==0: pack F32 [N, cols] -> F16 (b1u) and/or Q8 (b3u, b4f) [grid (1, N, 1)].
    //     Mode a1==1: add b2f = b0f + b1f [grid (ceil(cols/256), N, 1)].
    if (op == NH_OP_PACK_OR_ADD) {
        uint tok = wg_id.y;
        uint cols = pc.a0;
        if (pc.a1 != 0u) {
            uint col = wg_id.x * 256u + t;
            if (col < cols) {
                uint idx = tok * cols + col;
                b2f[idx] = b0f[idx] + b1f[idx];
            }
            return;
        }
        uint base = tok * cols;
        if (pc.a2 != 0u) {
            uint n2 = cols >> 1u;
            uint ob = tok * n2;
            for (uint p = t; p < n2; p += 256u) {
                uint i = p * 2u;
                b1u[ob + p] = pack_f16x2(b0f[base + i], b0f[base + i + 1u]);
            }
        }
        if (pc.a3 != 0u) {
            uint n_grp = cols >> 5u;
            for (uint g = warp; g < n_grp; g += 8u) {
                uint i = g * 32u + lane;
                quant_store_q8(b0f[base + i], tok * n_grp + g, lane, b3u, b4f);
            }
        }
        return;
    }
}
