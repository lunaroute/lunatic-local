// LMTL_SLOTS: 0,1,2,3,4,5,6
// LMTL_PUSH: 30
// Native Apple Silicon Metal 4 kernels for OpenAI Whisper (Large v3 & Large v3 Turbo).
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 0u
#endif

constexpr constant uint OP = SPEC_0;

constexpr constant uint WHISP_OP_IM2COL_F16         = 0u;
constexpr constant uint WHISP_OP_BIAS_GELU_F16      = 1u;
constexpr constant uint WHISP_OP_CONV2_POS_INIT     = 2u;
constexpr constant uint WHISP_OP_ENC_LAYERNORM_F16  = 3u;
constexpr constant uint WHISP_OP_ENC_QKV_BIAS_SPLIT = 4u;
constexpr constant uint WHISP_OP_ENC_ATTN_D64       = 5u;
constexpr constant uint WHISP_OP_CROSS_KV_SPLIT     = 6u;
constexpr constant uint WHISP_OP_DEC_EMBED          = 7u;
constexpr constant uint WHISP_OP_DEC_LAYERNORM_Q8   = 8u;
constexpr constant uint WHISP_OP_DEC_SELF_ATTN_D64  = 9u;
constexpr constant uint WHISP_OP_DEC_CROSS_ATTN_D64 = 10u;
constexpr constant uint WHISP_OP_DEC_BIAS_GELU_Q8   = 11u;
constexpr constant uint WHISP_OP_DEC_ADD_BIAS       = 12u;
constexpr constant uint WHISP_OP_DEC_QUANT_Q8       = 13u;
constexpr constant uint WHISP_OP_DEC_F16_GEMV_BIAS  = 14u;
constexpr constant uint WHISP_OP_DEC_BF16_GEMV_BIAS = 15u;
constexpr constant uint WHISP_OP_DEC_Q4_0_GEMV_BIAS = 16u;
constexpr constant uint WHISP_OP_DEC_Q4_1_GEMV_BIAS = 17u;
constexpr constant uint WHISP_OP_DEC_Q5_0_GEMV_BIAS = 18u;
constexpr constant uint WHISP_OP_DEC_ARGMAX         = 19u;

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

// Fast-math-safe GELU (clamps tanh argument to [-10, 10] so exp(2c) never overflows to inf/inf=NaN!)
inline float gelu_f(float x) {
    float c = clamp(0.7978845608f * (x + 0.044715f * x * x * x), -10.0f, 10.0f);
    return 0.5f * x * (1.0f + tanh(c));
}

inline void warp_quant_q8(float y, uint lane, uint grp_idx, device int* q8_out, device float* sc_out) {
    float amax = simd_max(fabs(y));
    float d = amax * (1.0f / 127.0f);
    float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = clamp(int(rint(y * inv_d)), -127, 127) & 0xFF;
    uint q0 = simd_shuffle(uint(q), (lane & ~3u) + 0u);
    uint q1 = simd_shuffle(uint(q), (lane & ~3u) + 1u);
    uint q2 = simd_shuffle(uint(q), (lane & ~3u) + 2u);
    uint q3 = simd_shuffle(uint(q), (lane & ~3u) + 3u);
    if ((lane & 3u) == 0u) {
        q8_out[grp_idx * 8u + (lane >> 2u)] = int(q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u));
    }
    if (lane == 0u) {
        sc_out[grp_idx] = d;
    }
}

kernel void main0(
    device float* b0 [[buffer(0)]],
    device float* b1 [[buffer(1)]],
    device float* b2 [[buffer(2)]],
    device float* b3 [[buffer(3)]],
    device float* b4 [[buffer(4)]],
    device float* b5 [[buffer(5)]],
    device float* b6 [[buffer(6)]],
    constant Pc& pc  [[buffer(30)]],
    uint tid         [[thread_index_in_threadgroup]],
    uint lane        [[thread_index_in_simdgroup]],
    uint sg          [[simdgroup_index_in_threadgroup]],
    uint3 tgid       [[threadgroup_position_in_grid]]
) {
    // -------------------------------------------------------------------------
    // 0: 1D im2col (k=3, pad=1, stride=a2) -> [T_out, 3*C] F16 (ordered [c_k0, c_k1, c_k2] matching PyTorch [C_out, C_in, 3] transposed to [C_out, 3*C_in])
    // Grid: (ceil(C / 256), T_out, 1), WG=256.
    // b0=in ([T_in, C] F32 if a3==0 else F16), b1=out [T_out, 3*C] F16.
    // pc: a0=T_in, a1=C, a2=stride(1 or 2), a3=in_is_f16.
    // -------------------------------------------------------------------------
    if (OP == WHISP_OP_IM2COL_F16) {
        uint c = tgid.x * 256u + tid;
        uint to = tgid.y;
        uint Ti = pc.a0, C = pc.a1, stride = pc.a2;
        if (c < C) {
            device half* out_h = reinterpret_cast<device half*>(b1) + to * (3u * C);
            for (int k = 0; k < 3; ++k) {
                int it = int(to * stride) + k - 1;
                half v = half(0.0h);
                if (it >= 0 && it < int(Ti)) {
                    if (pc.a3 == 0u) {
                        v = half(b0[uint(it) * C + c]);
                    } else {
                        v = reinterpret_cast<device const half*>(b0)[uint(it) * C + c];
                    }
                }
                out_h[uint(k) * C + c] = v;
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 1: In-place vectorized half4 bias + GELU: x[t, i] = gelu(x[t, i] + bias[i])
    // Grid: (ceil(D/4 / 256), T, 1), WG=256. b0=x [T, D] F16, b1=bias [D] F32. pc: a0=D.
    // -------------------------------------------------------------------------
    if (OP == WHISP_OP_BIAS_GELU_F16) {
        uint i4 = tgid.x * 256u + tid;
        uint t = tgid.y;
        uint D4 = pc.a0 >> 2u;
        if (i4 < D4) {
            device half4* xh4 = reinterpret_cast<device half4*>(b0) + t * D4;
            device const float4* b4 = reinterpret_cast<device const float4*>(b1);
            float4 v = float4(xh4[i4]) + b4[i4];
            xh4[i4] = half4(gelu_f(v.x), gelu_f(v.y), gelu_f(v.z), gelu_f(v.w));
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 2: Conv2 output (F16) + bias (F32) -> GELU + embed_positions (F16) -> enc_h [T, D] F32
    // Grid: (ceil(D / 256), T, 1), WG=256.
    // b0=conv2_out [T, D] F16, b1=bias [D] F32, b2=pos_emb [T, D] F16, b3=enc_h [T, D] F32. pc: a0=D.
    // -------------------------------------------------------------------------
    if (OP == WHISP_OP_CONV2_POS_INIT) {
        uint i = tgid.x * 256u + tid;
        uint t = tgid.y;
        uint D = pc.a0;
        if (i < D) {
            uint idx = t * D + i;
            float v = gelu_f(float(reinterpret_cast<device const half*>(b0)[idx]) + b1[i]);
            b3[idx] = v + float(reinterpret_cast<device const half*>(b2)[idx]);
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 3: Vectorized float4/half4 Encoder LayerNorm F32 -> F16, with optional fused residual add + bias
    // Grid: (T, 1, 1), WG=256.
    // -------------------------------------------------------------------------
    if (OP == WHISP_OP_ENC_LAYERNORM_F16) {
        threadgroup float sm_s[8];
        threadgroup float sm_sq[8];
        uint t = tgid.x;
        uint D = pc.a0;
        uint D4 = D >> 2u;
        device float4* x4 = reinterpret_cast<device float4*>(b0) + t * D4;
        float s = 0.0f, sq = 0.0f;
        if (pc.a1 != 0u) {
            device const half4* rh4 = reinterpret_cast<device const half4*>(b4) + t * D4;
            device const float4* rb4 = reinterpret_cast<device const float4*>(b5);
            for (uint i = tid; i < D4; i += 256u) {
                float4 v = x4[i] + float4(rh4[i]) + rb4[i];
                x4[i] = v;
                s += (v.x + v.y) + (v.z + v.w);
                sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
            }
        } else {
            for (uint i = tid; i < D4; i += 256u) {
                float4 v = x4[i];
                s += (v.x + v.y) + (v.z + v.w);
                sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
            }
        }
        s = simd_sum(s); sq = simd_sum(sq);
        if (lane == 0u) { sm_s[sg] = s; sm_sq[sg] = sq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean = ((sm_s[0]+sm_s[1]) + (sm_s[2]+sm_s[3]) + (sm_s[4]+sm_s[5]) + (sm_s[6]+sm_s[7])) / float(D);
        float var = ((sm_sq[0]+sm_sq[1]) + (sm_sq[2]+sm_sq[3]) + (sm_sq[4]+sm_sq[5]) + (sm_sq[6]+sm_sq[7])) / float(D) - mean * mean;
        float inv_std = rsqrt(max(var, 0.0f) + pc.f0);
        device half4* out4 = reinterpret_cast<device half4*>(b3) + t * D4;
        device const float4* w4 = reinterpret_cast<device const float4*>(b1);
        device const float4* bb4 = reinterpret_cast<device const float4*>(b2);
        for (uint i = tid; i < D4; i += 256u) {
            float4 v = (x4[i] - mean) * inv_std * w4[i] + bb4[i];
            out4[i] = half4(v);
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 4: Vectorized half4 Encoder QKV add bias + transpose [T, 3*D] F16 -> Q, K, V [H, T, 64] F16
    // Grid: (T, 1, 1), WG=256 (1,500 WGs instead of 30,000, 100% coalesced half4!).
    // -------------------------------------------------------------------------
    if (OP == WHISP_OP_ENC_QKV_BIAS_SPLIT) {
        uint t = tgid.x;
        uint T = pc.a0, H = pc.a1, Dh = pc.a2;
        uint D4 = (H * Dh) >> 2u;
        uint Dh4 = Dh >> 2u;
        device const half4* qkv4 = reinterpret_cast<device const half4*>(b0) + t * (3u * D4);
        device const float4* qb4 = reinterpret_cast<device const float4*>(b1);
        device const float4* vb4 = reinterpret_cast<device const float4*>(b2);
        device half4* qo4 = reinterpret_cast<device half4*>(b3);
        device half4* ko4 = reinterpret_cast<device half4*>(b4);
        device half4* vo4 = reinterpret_cast<device half4*>(b5);
        for (uint i4 = tid; i4 < D4; i4 += 256u) {
            uint h = i4 / Dh4;
            uint d4 = i4 - h * Dh4;
            uint oidx = (h * T + t) * Dh4 + d4;
            qo4[oidx] = half4(float4(qkv4[i4]) + qb4[i4]);
            ko4[oidx] = qkv4[D4 + i4];
            vo4[oidx] = half4(float4(qkv4[2u * D4 + i4]) + vb4[i4]);
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 5: Encoder Bidirectional FlashAttention-2 (`simdgroup_matrix`, Dh = 64, BQ=64, BK=32, WG=256)
    // 8 simdgroups x 8 Q-rows = 64 Q-rows/WG (2x K/V reuse, ZERO register spill!),
    // register-resident Q (`mq[8]`), dual `sh_k`+`sh_v` (2 barriers/tile), aliased `sh_s`/`sh_p`
    // -> 16.0 KiB exact SLM (2 WGs/core = 16 simdgroups/core on M4)!
    // Grid: (ceil(T / 64), H, 1), WG=256.
    // pc: a0=T, a1=H, a3=key count (0 = all T keys; otherwise keys at index >= a3 are excluded,
    // queries are still computed for all T rows), f0=softmax scale. a2 is unused here: on Vulkan this
    // op is COHERE_OP_ENC_ATTN, which reads a2 as the per-head output stride, so a2 stays 0.
    // -------------------------------------------------------------------------
    if (OP == WHISP_OP_ENC_ATTN_D64) {
        constexpr uint BQ = 64u;
        constexpr uint BK = 32u;
        constexpr uint D  = 64u;
        constexpr uint D4 = 16u;
        threadgroup half  sh_k[BK * D];    // 4.0 KiB
        threadgroup half  sh_v[BK * D];    // 4.0 KiB
        threadgroup float sh_s[BQ * BK];   // 8.0 KiB (also reused for initial Q load & aliased with sh_p!)
        // Total SLM = 16.0 KiB exact!

        uint q0 = tgid.x * BQ;
        uint h  = tgid.y;
        uint T  = pc.a0;
        uint H  = pc.a1;
        uint TK = (pc.a3 == 0u) ? T : min(pc.a3, T);
        device const half* q_in = reinterpret_cast<device const half*>(b0) + h * T * D;
        device const half* k_in = reinterpret_cast<device const half*>(b1) + h * T * D;
        device const half* v_in = reinterpret_cast<device const half*>(b2) + h * T * D;
        device half* o_out = reinterpret_cast<device half*>(b3);

        // Load Q[64, 64] pre-scaled by (scale * log2(e)) into sh_s (8 KiB = exact fit for 64*64 halfs!),
        // and lane->row index into sh_k[0..128] simultaneously!
        threadgroup half* sh_q_tmp = reinterpret_cast<threadgroup half*>(sh_s);
        threadgroup float* sh_idx = reinterpret_cast<threadgroup float*>(sh_k);
        if (tid < 64u) sh_idx[tid] = float(tid);
        half hscale_log2 = half(pc.f0 * 1.4426950408889634f);
        for (uint idx4 = tid; idx4 < BQ * D4; idx4 += 256u) {
            uint r = idx4 >> 4u;
            uint d4 = idx4 & 15u;
            uint qt = q0 + r;
            half4 v = (qt < T) ? (reinterpret_cast<device const half4*>(q_in + qt * D)[d4] * hscale_log2) : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sh_q_tmp + r * D + (d4 << 2u)) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 idx_m;
        simdgroup_load(idx_m, sh_idx, 8u, ulong2(0, 0), false);
        uint tr0 = uint(idx_m.thread_elements()[0]) >> 3u;
        uint tr1 = uint(idx_m.thread_elements()[1]) >> 3u;

        uint qr0 = sg * 8u;
        simdgroup_half8x8 mq[8];
        #pragma unroll
        for (uint dt = 0u; dt < 8u; ++dt) {
            simdgroup_load(mq[dt], sh_q_tmp + qr0 * D + dt * 8u, D, ulong2(0, 0), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float m_cur[8];
        float l_cur[8];
        simdgroup_float8x8 o_acc[8];
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) { m_cur[r] = -3.4e38f; l_cur[r] = 0.0f; }
        #pragma unroll
        for (uint dt = 0u; dt < 8u; ++dt) { o_acc[dt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); }

        threadgroup half* sh_p_sg = reinterpret_cast<threadgroup half*>(sh_s + qr0 * BK);

        for (uint k0 = 0u; k0 < TK; k0 += BK) {
            uint k_len = min(BK, TK - k0);
            // 256 threads load 32*16 = 512 half4s -> only 2 iterations per thread!
            for (uint idx4 = tid; idx4 < BK * D4; idx4 += 256u) {
                uint r = idx4 >> 4u;
                uint d4 = idx4 & 15u;
                bool ok = (r < k_len);
                half4 kv = ok ? reinterpret_cast<device const half4*>(k_in + (k0 + r) * D)[d4] : half4(0.0h);
                half4 vv = ok ? reinterpret_cast<device const half4*>(v_in + (k0 + r) * D)[d4] : half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(sh_k + r * D + (d4 << 2u)) = kv;
                *reinterpret_cast<threadgroup half4*>(sh_v + r * D + (d4 << 2u)) = vv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // S[8, 32] = Q_reg[8, 64] @ K[32, 64]^T
            #pragma unroll
            for (uint ct = 0u; ct < 4u; ++ct) {
                simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma unroll
                for (uint dt = 0u; dt < 8u; ++dt) {
                    simdgroup_half8x8 mk;
                    simdgroup_load(mk, sh_k + (ct * 8u) * D + dt * 8u, D, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc, mq[dt], mk, acc);
                }
                simdgroup_store(acc, sh_s + qr0 * BK + ct * 8u, BK, ulong2(0, 0), false);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // Read all 8 rows of S into registers, compute online softmax, then write P aliased into sh_p_sg!
            float s_r[8];
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                s_r[r] = (lane < k_len) ? sh_s[(qr0 + r) * BK + lane] : -3.4e38f;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float alpha[8];
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                float m_blk = simd_max(s_r[r]);
                float m_new = max(m_cur[r], m_blk);
                float a = exp2(m_cur[r] - m_new);
                float p = (lane < k_len) ? exp2(s_r[r] - m_new) : 0.0f;
                float l_blk = simd_sum(p);
                l_cur[r] = l_cur[r] * a + l_blk;
                m_cur[r] = m_new;
                alpha[r] = a;
                sh_p_sg[r * BK + lane] = half(p);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (k0 > 0u) {
                float a0 = alpha[tr0], a1 = alpha[tr1];
                #pragma unroll
                for (uint dt = 0u; dt < 8u; ++dt) {
                    o_acc[dt].thread_elements()[0] *= a0;
                    o_acc[dt].thread_elements()[1] *= a1;
                }
            }

            simdgroup_half8x8 mp[4];
            #pragma unroll
            for (uint kt = 0u; kt < 4u; ++kt) {
                simdgroup_load(mp[kt], sh_p_sg + kt * 8u, BK, ulong2(0, 0), false);
            }
            #pragma unroll
            for (uint dt = 0u; dt < 8u; ++dt) {
                #pragma unroll
                for (uint kt = 0u; kt < 4u; ++kt) {
                    simdgroup_half8x8 mv;
                    simdgroup_load(mv, sh_v + (kt * 8u) * D + dt * 8u, D, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(o_acc[dt], mp[kt], mv, o_acc[dt]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float il0 = (l_cur[tr0] > 0.0f) ? (1.0f / l_cur[tr0]) : 0.0f;
        float il1 = (l_cur[tr1] > 0.0f) ? (1.0f / l_cur[tr1]) : 0.0f;
        #pragma unroll
        for (uint dt = 0u; dt < 8u; ++dt) {
            o_acc[dt].thread_elements()[0] *= il0;
            o_acc[dt].thread_elements()[1] *= il1;
            simdgroup_store(o_acc[dt], sh_s + qr0 * BK, BK, ulong2(0, 0), false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = lane; idx < 64u; idx += 32u) {
                uint r = idx >> 3u;
                uint c = idx & 7u;
                uint qt = q0 + qr0 + r;
                if (qt < T) {
                    o_out[qt * (H * D) + h * D + dt * 8u + c] = half(sh_s[(qr0 + r) * BK + c]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 6: Cross-Attention KV split: [T, 2*D] F16 -> cross_K [H, T, 64] & cross_V [H, T, 64] F16 (+ v_bias)
    // Grid: (T, H, 1), WG=64.
    // b0=kv [T, 2*D] F16, b1=v_bias [D] F32, b2=cross_K [H, T, 64] F16, b3=cross_V [H, T, 64] F16.
    // pc: a0=T, a1=H(20), a2=Dh(64).
    // -------------------------------------------------------------------------
    if (OP == WHISP_OP_CROSS_KV_SPLIT) {
        uint t = tgid.x;
        uint h = tgid.y;
        uint T = pc.a0, H = pc.a1, Dh = pc.a2;
        uint D = H * Dh;
        uint hd = h * Dh + tid;
        device const half* kv = reinterpret_cast<device const half*>(b0) + t * (2u * D);
        uint out_idx = (h * T + t) * Dh + tid;
        reinterpret_cast<device half*>(b2)[out_idx] = kv[hd];
        reinterpret_cast<device half*>(b3)[out_idx] = half(float(kv[D + hd]) + b1[hd]);
        return;
    }

    // -------------------------------------------------------------------------
    // 7: Decoder Embed + Learned Pos Embed: h[i] = embed[tok, i] + pos_emb[pos, i]
    // Grid: (ceil(D / 256), 1, 1), WG=256.
    // b0=embed [V, D] F16, b1=pos_emb [448, D] F16, b2=state [4] u32, b3=h [D] F32, b4=prompt_buf [16] u32.
    // pc: a0=D, a1=prompt_pos, a2=use_prompt_buf.
    // -------------------------------------------------------------------------
    if (OP == WHISP_OP_DEC_EMBED) {
        uint i = tgid.x * 256u + tid;
        uint D = pc.a0;
        if (pc.a2 != 0u && i == 0u) {
            reinterpret_cast<device uint*>(b2)[1] = pc.a1;
        }
        if (i < D) {
            uint pos = (pc.a2 != 0u) ? pc.a1 : reinterpret_cast<device const uint*>(b2)[1];
            uint tok = (pc.a2 != 0u)
                ? reinterpret_cast<device const uint*>(b4)[pc.a1]
                : reinterpret_cast<device const uint*>(b2)[0];
            device const half* emb = reinterpret_cast<device const half*>(b0);
            device const half* pemb = reinterpret_cast<device const half*>(b1);
            b3[i] = float(emb[tok * D + i]) + float(pemb[pos * D + i]);
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 8: Decoder LayerNorm (+ optional fused residual add + optional bias) -> F32 (+ optional Q8_0)
    // Grid: (1, 1, 1), WG=256.
    // b0=h [D] F32, b1=ln_w [D] F32, b2=ln_b [D] F32, b3=out_f32 [D] F32,
    // b4=q8_codes [D] i8, b5=q8_scales [D/32] F32, b6=res [D] F32.
    // pc: a0=D, a1=add_res, a2=want_q8, f0=eps(1e-5).
    // -------------------------------------------------------------------------
    if (OP == WHISP_OP_DEC_LAYERNORM_Q8) {
        threadgroup float sm_s[8];
        threadgroup float sm_sq[8];
        uint D = pc.a0;
        float s = 0.0f, sq = 0.0f;
        if (pc.a1 != 0u) {
            for (uint i = tid; i < D; i += 256u) {
                float v = b0[i] + b6[i];
                b0[i] = v;
                s += v;
                sq = fma(v, v, sq);
            }
        } else {
            for (uint i = tid; i < D; i += 256u) {
                float v = b0[i];
                s += v;
                sq = fma(v, v, sq);
            }
        }
        s = simd_sum(s); sq = simd_sum(sq);
        if (lane == 0u) { sm_s[sg] = s; sm_sq[sg] = sq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean = ((sm_s[0]+sm_s[1]) + (sm_s[2]+sm_s[3]) + (sm_s[4]+sm_s[5]) + (sm_s[6]+sm_s[7])) / float(D);
        float var = ((sm_sq[0]+sm_sq[1]) + (sm_sq[2]+sm_sq[3]) + (sm_sq[4]+sm_sq[5]) + (sm_sq[6]+sm_sq[7])) / float(D) - mean * mean;
        float inv_std = rsqrt(max(var, 0.0f) + pc.f0);
        uint n_grp = D >> 5u;
        device int* q8_out = reinterpret_cast<device int*>(b4);
        for (uint g = sg; g < n_grp; g += 8u) {
            uint i = g * 32u + lane;
            float y = (b0[i] - mean) * inv_std * b1[i] + b2[i];
            b3[i] = y;
            if (pc.a2 != 0u) {
                warp_quant_q8(y, lane, g, q8_out, b5);
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 9: Decoder Causal Self-Attention (H heads, Dh = 64, NO RoPE, NO QK-norm)
    // Grid: (H, 1, 1), WG=32 (1 simdgroup per head, each lane owns half2 = 2 dims -> 64 dims!).
    // b0=qkv [3*D] F32 (bias already added), b1=k_cache [H, max_dec, 64] F16, b2=v_cache [H, max_dec, 64] F16,
    // b3=state [4] u32 (pos = state[1]), b4=out [D] F32.
    // pc: a0=max_dec(448), a1=D(1280), f0=scale(0.125).
    // -------------------------------------------------------------------------
    if (OP == WHISP_OP_DEC_SELF_ATTN_D64) {
        uint h = tgid.x;
        uint pos = reinterpret_cast<device const uint*>(b3)[1];
        uint max_dec = pc.a0;
        uint D = pc.a1;
        uint d0 = lane * 2u;
        uint hb = h * 64u;
        float2 q = float2(b0[hb + d0], b0[hb + d0 + 1u]) * pc.f0;
        float2 k_cur = float2(b0[D + hb + d0], b0[D + hb + d0 + 1u]);
        float2 v_cur = float2(b0[2u * D + hb + d0], b0[2u * D + hb + d0 + 1u]);

        device half2* kc = reinterpret_cast<device half2*>(b1) + h * max_dec * 32u;
        device half2* vc = reinterpret_cast<device half2*>(b2) + h * max_dec * 32u;
        kc[pos * 32u + lane] = half2(k_cur);
        vc[pos * 32u + lane] = half2(v_cur);

        float m_cur = -3.4e38f;
        float l_cur = 0.0f;
        float2 o = float2(0.0f);
        for (uint p = 0u; p <= pos; ++p) {
            float2 kv = (p == pos) ? k_cur : float2(kc[p * 32u + lane]);
            float2 vv = (p == pos) ? v_cur : float2(vc[p * 32u + lane]);
            float score = simd_sum(dot(q, kv));
            float m_new = max(m_cur, score);
            float a = exp(m_cur - m_new);
            float w = exp(score - m_new);
            l_cur = l_cur * a + w;
            m_cur = m_new;
            o = o * a + w * vv;
        }
        float inv_l = 1.0f / l_cur;
        b4[hb + d0]      = o.x * inv_l;
        b4[hb + d0 + 1u] = o.y * inv_l;
        return;
    }

    // -------------------------------------------------------------------------
    // 10: Decoder Cross-Attention (H heads, Dh = 64, T_enc = 1500)
    // Grid: (H, 1, 1), WG=256 (8 simdgroups split T_enc in parallel!).
    // b0=q [D] F32 (bias already added), b1=cross_K [H, T_enc, 64] F16, b2=cross_V [H, T_enc, 64] F16,
    // b3=state [4] u32 (t_enc = state[2]), b4=out [D] F32.
    // pc: a0=D(1280), f0=scale(0.125).
    // -------------------------------------------------------------------------
    if (OP == WHISP_OP_DEC_CROSS_ATTN_D64) {
        threadgroup float sh_m[8];
        threadgroup float sh_l[8];
        threadgroup float2 sh_o[8 * 32];
        uint h = tgid.x;
        uint T_enc = reinterpret_cast<device const uint*>(b3)[2];
        uint hb = h * 64u;
        uint d0 = lane * 2u;
        float2 q = float2(b0[hb + d0], b0[hb + d0 + 1u]) * pc.f0;

        device const half2* kc = reinterpret_cast<device const half2*>(b1) + h * T_enc * 32u;
        device const half2* vc = reinterpret_cast<device const half2*>(b2) + h * T_enc * 32u;
        float m_cur = -3.4e38f;
        float l_cur = 0.0f;
        float2 o = float2(0.0f);
        for (uint p = sg; p < T_enc; p += 8u) {
            float2 kv = float2(kc[p * 32u + lane]);
            float2 vv = float2(vc[p * 32u + lane]);
            float score = simd_sum(dot(q, kv));
            float m_new = max(m_cur, score);
            float a = exp(m_cur - m_new);
            float w = exp(score - m_new);
            l_cur = l_cur * a + w;
            m_cur = m_new;
            o = o * a + w * vv;
        }
        if (lane == 0u) { sh_m[sg] = m_cur; sh_l[sg] = l_cur; }
        sh_o[sg * 32u + lane] = o;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float gm = max(max(max(sh_m[0], sh_m[1]), max(sh_m[2], sh_m[3])),
                           max(max(sh_m[4], sh_m[5]), max(sh_m[6], sh_m[7])));
            float l_tot = 0.0f;
            float2 o_tot = float2(0.0f);
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {
                float w = exp(sh_m[s] - gm);
                l_tot += sh_l[s] * w;
                o_tot += sh_o[s * 32u + lane] * w;
            }
            float inv_l = 1.0f / l_tot;
            b4[hb + d0]      = o_tot.x * inv_l;
            b4[hb + d0 + 1u] = o_tot.y * inv_l;
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 11: Decoder in-place (+ optional bias) + GELU -> F32 (+ optional Q8_0)
    // Grid: (ceil(I / 256), 1, 1), WG=256.
    // b0=x [I] F32, b1=bias [I] F32, b2=q8_codes [I] i8, b3=q8_scales [I/32] F32.
    // pc: a0=I, a1=want_q8, a2=add_bias.
    // -------------------------------------------------------------------------
    if (OP == WHISP_OP_DEC_BIAS_GELU_Q8) {
        uint I = pc.a0;
        uint g = tgid.x * 8u + sg;
        uint i = g * 32u + lane;
        if (i < I) {
            float v = b0[i] + ((pc.a2 != 0u) ? b1[i] : 0.0f);
            float y = gelu_f(v);
            b0[i] = y;
            if (pc.a1 != 0u) {
                warp_quant_q8(y, lane, g, reinterpret_cast<device int*>(b2), b3);
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 12: Decoder in-place add bias: y[i] += bias[i] (used after gemv_q8 which has no bias)
    // Grid: (ceil(N / 256), 1, 1), WG=256. b0=y [N] F32, b1=bias [N] F32. pc: a0=N.
    // -------------------------------------------------------------------------
    if (OP == WHISP_OP_DEC_ADD_BIAS) {
        uint i = tgid.x * 256u + tid;
        if (i < pc.a0) b0[i] += b1[i];
        return;
    }

    // -------------------------------------------------------------------------
    // 13: Decoder Quantize F32 -> Q8_0
    // Grid: (ceil(D / 256), 1, 1), WG=256. b0=x, b1=q8, b2=sa. pc: a0=D.
    // -------------------------------------------------------------------------
    if (OP == WHISP_OP_DEC_QUANT_Q8) {
        uint D = pc.a0;
        uint g = tgid.x * 8u + sg;
        uint i = g * 32u + lane;
        if (i < D) warp_quant_q8(b0[i], lane, g, reinterpret_cast<device int*>(b1), b2);
        return;
    }

    // -------------------------------------------------------------------------
    // 14: Decoder F16 GEMV (+ optional bias when a2!=0)
    // Grid: (ceil(N / 8), 1, 1), WG=256. b0=W F16, b1=x F32, b2=y F32, b3=bias F32. pc: a0=N, a1=K, a2=has_bias.
    // -------------------------------------------------------------------------
    if (OP == WHISP_OP_DEC_F16_GEMV_BIAS) {
        uint row = tgid.x * 8u + sg;
        uint N = pc.a0, K = pc.a1;
        if (row < N) {
            device const half4* w4 = reinterpret_cast<device const half4*>(b0) + row * (K >> 2u);
            device const float4* x4 = reinterpret_cast<device const float4*>(b1);
            uint k4 = K >> 2u;
            float acc = 0.0f;
            for (uint i = lane; i < k4; i += 32u) {
                float4 wv = float4(w4[i]);
                float4 xv = x4[i];
                acc = fma(wv.x, xv.x, acc);
                acc = fma(wv.y, xv.y, acc);
                acc = fma(wv.z, xv.z, acc);
                acc = fma(wv.w, xv.w, acc);
            }
            acc = simd_sum(acc);
            if (lane == 0u) b2[row] = acc + ((pc.a2 != 0u) ? b3[row] : 0.0f);
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 15: Decoder BF16 GEMV (+ optional bias)
    // -------------------------------------------------------------------------
    if (OP == WHISP_OP_DEC_BF16_GEMV_BIAS) {
        uint row = tgid.x * 8u + sg;
        uint N = pc.a0, K = pc.a1;
        if (row < N) {
            device const uint2* w2 = reinterpret_cast<device const uint2*>(b0) + row * (K >> 2u);
            device const float4* x4 = reinterpret_cast<device const float4*>(b1);
            uint k4 = K >> 2u;
            float acc = 0.0f;
            for (uint i = lane; i < k4; i += 32u) {
                uint2 u = w2[i];
                float4 wv = float4(
                    as_type<float>((u.x & 0xFFFFu) << 16u),
                    as_type<float>(u.x & 0xFFFF0000u),
                    as_type<float>((u.y & 0xFFFFu) << 16u),
                    as_type<float>(u.y & 0xFFFF0000u)
                );
                float4 xv = x4[i];
                acc = fma(wv.x, xv.x, acc);
                acc = fma(wv.y, xv.y, acc);
                acc = fma(wv.z, xv.z, acc);
                acc = fma(wv.w, xv.w, acc);
            }
            acc = simd_sum(acc);
            if (lane == 0u) b2[row] = acc + ((pc.a2 != 0u) ? b3[row] : 0.0f);
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 16: Decoder Q4_0 GEMV (+ optional bias, ZERO SLM, WG=128 = 4 sgs x 2 rows = 8 rows/WG!)
    // Grid: (ceil(N / 8), 1, 1), WG=128. b0=codes, b1=scales, b2=x, b3=y, b4=bias. pc: a0=N, a1=nb, a2=has_bias.
    // -------------------------------------------------------------------------
    if (OP == WHISP_OP_DEC_Q4_0_GEMV_BIAS) {
        uint N = pc.a0, nb = pc.a1;
        uint row0 = (tgid.x * 4u + sg) * 2u;
        if (row0 >= N) return;
        bool has1 = (row0 + 1u < N);
        device const float4* xf4 = reinterpret_cast<device const float4*>(b2);
        device const uint4* c0 = reinterpret_cast<device const uint4*>(b0) + row0 * nb;
        device const half*  s0 = reinterpret_cast<device const half*>(b1) + row0 * nb;
        device const uint4* c1 = has1 ? (c0 + nb) : c0;
        device const half*  s1 = has1 ? (s0 + nb) : s0;

        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint b = lane; b < nb; b += 32u) {
            uint xb4 = b * 8u;
            float4 f0 = xf4[xb4+0u], f1 = xf4[xb4+1u], f2 = xf4[xb4+2u], f3 = xf4[xb4+3u];
            float4 f4 = xf4[xb4+4u], f5 = xf4[xb4+5u], f6 = xf4[xb4+6u], f7 = xf4[xb4+7u];
            float4 fsum4 = (f0 + f1) + (f2 + f3) + (f4 + f5) + (f6 + f7);
            float neg8 = -8.0f * ((fsum4.x + fsum4.y) + (fsum4.z + fsum4.w));
            half4 x0 = half4(f0), x1 = half4(f1), x2 = half4(f2), x3 = half4(f3);
            half4 x4 = half4(f4), x5 = half4(f5), x6 = half4(f6), x7 = half4(f7);

            uint4 q0 = c0[b];
            half h0 = dot(half4(as_type<uchar4>(q0.x & 0x0F0F0F0Fu)), x0)
                    + dot(half4(as_type<uchar4>(q0.y & 0x0F0F0F0Fu)), x1)
                    + dot(half4(as_type<uchar4>(q0.z & 0x0F0F0F0Fu)), x2)
                    + dot(half4(as_type<uchar4>(q0.w & 0x0F0F0F0Fu)), x3)
                    + dot(half4(as_type<uchar4>((q0.x >> 4u) & 0x0F0F0F0Fu)), x4)
                    + dot(half4(as_type<uchar4>((q0.y >> 4u) & 0x0F0F0F0Fu)), x5)
                    + dot(half4(as_type<uchar4>((q0.z >> 4u) & 0x0F0F0F0Fu)), x6)
                    + dot(half4(as_type<uchar4>((q0.w >> 4u) & 0x0F0F0F0Fu)), x7);
            acc0 = fma(float(h0) + neg8, float(s0[b]), acc0);
            if (has1) {
                uint4 q1 = c1[b];
                half h1 = dot(half4(as_type<uchar4>(q1.x & 0x0F0F0F0Fu)), x0)
                        + dot(half4(as_type<uchar4>(q1.y & 0x0F0F0F0Fu)), x1)
                        + dot(half4(as_type<uchar4>(q1.z & 0x0F0F0F0Fu)), x2)
                        + dot(half4(as_type<uchar4>(q1.w & 0x0F0F0F0Fu)), x3)
                        + dot(half4(as_type<uchar4>((q1.x >> 4u) & 0x0F0F0F0Fu)), x4)
                        + dot(half4(as_type<uchar4>((q1.y >> 4u) & 0x0F0F0F0Fu)), x5)
                        + dot(half4(as_type<uchar4>((q1.z >> 4u) & 0x0F0F0F0Fu)), x6)
                        + dot(half4(as_type<uchar4>((q1.w >> 4u) & 0x0F0F0F0Fu)), x7);
                acc1 = fma(float(h1) + neg8, float(s1[b]), acc1);
            }
        }
        acc0 = simd_sum(acc0);
        if (lane == 0u) b3[row0] = acc0 + ((pc.a2 != 0u) ? b4[row0] : 0.0f);
        if (has1) {
            acc1 = simd_sum(acc1);
            if (lane == 0u) b3[row0 + 1u] = acc1 + ((pc.a2 != 0u) ? b4[row0 + 1u] : 0.0f);
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 17: Decoder Q4_1 GEMV (+ optional bias, ZERO SLM, WG=128 = 8 rows/WG!)
    // -------------------------------------------------------------------------
    if (OP == WHISP_OP_DEC_Q4_1_GEMV_BIAS) {
        uint N = pc.a0, nb = pc.a1;
        uint row0 = (tgid.x * 4u + sg) * 2u;
        if (row0 >= N) return;
        bool has1 = (row0 + 1u < N);
        device const float4* xf4 = reinterpret_cast<device const float4*>(b2);
        device const uint4* c0 = reinterpret_cast<device const uint4*>(b0) + row0 * nb;
        device const half2* p0 = reinterpret_cast<device const half2*>(b1) + row0 * nb;
        device const uint4* c1 = has1 ? (c0 + nb) : c0;
        device const half2* p1 = has1 ? (p0 + nb) : p0;

        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint b = lane; b < nb; b += 32u) {
            uint xb4 = b * 8u;
            float4 f0 = xf4[xb4+0u], f1 = xf4[xb4+1u], f2 = xf4[xb4+2u], f3 = xf4[xb4+3u];
            float4 f4 = xf4[xb4+4u], f5 = xf4[xb4+5u], f6 = xf4[xb4+6u], f7 = xf4[xb4+7u];
            float4 fsum4 = (f0 + f1) + (f2 + f3) + (f4 + f5) + (f6 + f7);
            float xsum = (fsum4.x + fsum4.y) + (fsum4.z + fsum4.w);
            half4 x0 = half4(f0), x1 = half4(f1), x2 = half4(f2), x3 = half4(f3);
            half4 x4 = half4(f4), x5 = half4(f5), x6 = half4(f6), x7 = half4(f7);

            uint4 q0 = c0[b]; half2 dm0 = p0[b];
            half h0 = dot(half4(as_type<uchar4>(q0.x & 0x0F0F0F0Fu)), x0)
                    + dot(half4(as_type<uchar4>(q0.y & 0x0F0F0F0Fu)), x1)
                    + dot(half4(as_type<uchar4>(q0.z & 0x0F0F0F0Fu)), x2)
                    + dot(half4(as_type<uchar4>(q0.w & 0x0F0F0F0Fu)), x3)
                    + dot(half4(as_type<uchar4>((q0.x >> 4u) & 0x0F0F0F0Fu)), x4)
                    + dot(half4(as_type<uchar4>((q0.y >> 4u) & 0x0F0F0F0Fu)), x5)
                    + dot(half4(as_type<uchar4>((q0.z >> 4u) & 0x0F0F0F0Fu)), x6)
                    + dot(half4(as_type<uchar4>((q0.w >> 4u) & 0x0F0F0F0Fu)), x7);
            acc0 = fma(float(h0), float(dm0.x), fma(xsum, float(dm0.y), acc0));
            if (has1) {
                uint4 q1 = c1[b]; half2 dm1 = p1[b];
                half h1 = dot(half4(as_type<uchar4>(q1.x & 0x0F0F0F0Fu)), x0)
                        + dot(half4(as_type<uchar4>(q1.y & 0x0F0F0F0Fu)), x1)
                        + dot(half4(as_type<uchar4>(q1.z & 0x0F0F0F0Fu)), x2)
                        + dot(half4(as_type<uchar4>(q1.w & 0x0F0F0F0Fu)), x3)
                        + dot(half4(as_type<uchar4>((q1.x >> 4u) & 0x0F0F0F0Fu)), x4)
                        + dot(half4(as_type<uchar4>((q1.y >> 4u) & 0x0F0F0F0Fu)), x5)
                        + dot(half4(as_type<uchar4>((q1.z >> 4u) & 0x0F0F0F0Fu)), x6)
                        + dot(half4(as_type<uchar4>((q1.w >> 4u) & 0x0F0F0F0Fu)), x7);
                acc1 = fma(float(h1), float(dm1.x), fma(xsum, float(dm1.y), acc1));
            }
        }
        acc0 = simd_sum(acc0);
        if (lane == 0u) b3[row0] = acc0 + ((pc.a2 != 0u) ? b4[row0] : 0.0f);
        if (has1) {
            acc1 = simd_sum(acc1);
            if (lane == 0u) b3[row0 + 1u] = acc1 + ((pc.a2 != 0u) ? b4[row0 + 1u] : 0.0f);
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 18: Decoder Q5_0 GEMV (+ optional bias, ZERO SLM, float4 dot accumulation, WG=128)
    // -------------------------------------------------------------------------
    if (OP == WHISP_OP_DEC_Q5_0_GEMV_BIAS) {
        uint N = pc.a0, nb = pc.a1;
        uint row0 = (tgid.x * 4u + sg) * 2u;
        if (row0 >= N) return;
        bool has1 = (row0 + 1u < N);
        device const float4* xf4 = reinterpret_cast<device const float4*>(b2);
        device const uint4* cbase = reinterpret_cast<device const uint4*>(b0);
        device const ushort* pbase = reinterpret_cast<device const ushort*>(b1);

        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint b = lane; b < nb; b += 32u) {
            uint xb4 = b * 8u;
            float4 x0 = xf4[xb4+0u], x1 = xf4[xb4+1u], x2 = xf4[xb4+2u], x3 = xf4[xb4+3u];
            float4 x4 = xf4[xb4+4u], x5 = xf4[xb4+5u], x6 = xf4[xb4+6u], x7 = xf4[xb4+7u];
            float4 fsum4 = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
            float neg16 = -16.0f * ((fsum4.x + fsum4.y) + (fsum4.z + fsum4.w));

            #define Q5_HI(qh, sh) float4( \
                float(((qh >> ((sh)+0u)) & 1u) << 4u), float(((qh >> ((sh)+1u)) & 1u) << 4u), \
                float(((qh >> ((sh)+2u)) & 1u) << 4u), float(((qh >> ((sh)+3u)) & 1u) << 4u))

            uint bi0 = row0 * nb + b;
            uint4 q0 = cbase[bi0];
            float d0 = float(as_type<half>(pbase[bi0 * 3u]));
            uint qh0 = uint(pbase[bi0 * 3u + 1u]) | (uint(pbase[bi0 * 3u + 2u]) << 16u);
            float f0 = dot(float4(as_type<uchar4>(q0.x & 0x0F0F0F0Fu)) + Q5_HI(qh0, 0u), x0)
                     + dot(float4(as_type<uchar4>(q0.y & 0x0F0F0F0Fu)) + Q5_HI(qh0, 4u), x1)
                     + dot(float4(as_type<uchar4>(q0.z & 0x0F0F0F0Fu)) + Q5_HI(qh0, 8u), x2)
                     + dot(float4(as_type<uchar4>(q0.w & 0x0F0F0F0Fu)) + Q5_HI(qh0, 12u), x3)
                     + dot(float4(as_type<uchar4>((q0.x >> 4u) & 0x0F0F0F0Fu)) + Q5_HI(qh0, 16u), x4)
                     + dot(float4(as_type<uchar4>((q0.y >> 4u) & 0x0F0F0F0Fu)) + Q5_HI(qh0, 20u), x5)
                     + dot(float4(as_type<uchar4>((q0.z >> 4u) & 0x0F0F0F0Fu)) + Q5_HI(qh0, 24u), x6)
                     + dot(float4(as_type<uchar4>((q0.w >> 4u) & 0x0F0F0F0Fu)) + Q5_HI(qh0, 28u), x7);
            acc0 = fma(f0 + neg16, d0, acc0);

            if (has1) {
                uint bi1 = (row0 + 1u) * nb + b;
                uint4 q1 = cbase[bi1];
                float d1 = float(as_type<half>(pbase[bi1 * 3u]));
                uint qh1 = uint(pbase[bi1 * 3u + 1u]) | (uint(pbase[bi1 * 3u + 2u]) << 16u);
                float f1 = dot(float4(as_type<uchar4>(q1.x & 0x0F0F0F0Fu)) + Q5_HI(qh1, 0u), x0)
                         + dot(float4(as_type<uchar4>(q1.y & 0x0F0F0F0Fu)) + Q5_HI(qh1, 4u), x1)
                         + dot(float4(as_type<uchar4>(q1.z & 0x0F0F0F0Fu)) + Q5_HI(qh1, 8u), x2)
                         + dot(float4(as_type<uchar4>(q1.w & 0x0F0F0F0Fu)) + Q5_HI(qh1, 12u), x3)
                         + dot(float4(as_type<uchar4>((q1.x >> 4u) & 0x0F0F0F0Fu)) + Q5_HI(qh1, 16u), x4)
                         + dot(float4(as_type<uchar4>((q1.y >> 4u) & 0x0F0F0F0Fu)) + Q5_HI(qh1, 20u), x5)
                         + dot(float4(as_type<uchar4>((q1.z >> 4u) & 0x0F0F0F0Fu)) + Q5_HI(qh1, 24u), x6)
                         + dot(float4(as_type<uchar4>((q1.w >> 4u) & 0x0F0F0F0Fu)) + Q5_HI(qh1, 28u), x7);
                acc1 = fma(f1 + neg16, d1, acc1);
            }
            #undef Q5_HI
        }
        acc0 = simd_sum(acc0);
        if (lane == 0u) b3[row0] = acc0 + ((pc.a2 != 0u) ? b4[row0] : 0.0f);
        if (has1) {
            acc1 = simd_sum(acc1);
            if (lane == 0u) b3[row0 + 1u] = acc1 + ((pc.a2 != 0u) ? b4[row0 + 1u] : 0.0f);
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 19: Decoder Argmax over vocab (<= 65536), optionally writing logprob (`a3!=0`) or probing
    // softmax probability of token `a4-1` (`a4!=0`, without advancing state).
    // Grid: (1, 1, 1), WG=256. b0=logits [V] F32, b1=state [4] u32, b2=out_toks [>= 2*K+1] u32.
    // pc: a0=V, a1=advance, a2=tok_slot, a3=score_slot, a4=probe_id_plus_1.
    // -------------------------------------------------------------------------
    if (OP == WHISP_OP_DEC_ARGMAX) {
        threadgroup float sm_v[8];
        threadgroup uint  sm_i[8];
        uint V = pc.a0;
        float best_v = -3.4e38f;
        uint  best_i = 0u;
        for (uint i = tid; i < V; i += 256u) {
            float v = b0[i];
            if (v > best_v) { best_v = v; best_i = i; }
        }
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(best_v, off);
            uint  oi = simd_shuffle_down(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) { sm_v[sg] = best_v; sm_i[sg] = best_i; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gv = sm_v[0]; uint gi = sm_i[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (sm_v[s] > gv || (sm_v[s] == gv && sm_i[s] < gi)) { gv = sm_v[s]; gi = sm_i[s]; }
            }
            sm_v[0] = gv;
            sm_i[0] = gi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gv = sm_v[0];
        uint  gi = sm_i[0];
        float total_se = 1.0f;
        if (pc.a3 != 0u || pc.a4 != 0u) {
            float se = 0.0f;
            for (uint i = tid; i < V; i += 256u) {
                se += exp(b0[i] - gv);
            }
            for (uint off = 16u; off > 0u; off >>= 1u) {
                se += simd_shuffle_down(se, off);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u) { sm_v[sg] = se; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                total_se = 0.0f;
                for (uint s = 0u; s < 8u; ++s) { total_se += sm_v[s]; }
            }
        }
        if (tid == 0u) {
            if (pc.a4 != 0u) {
                uint pid = pc.a4 - 1u;
                float prob = (pid < V && total_se > 0.0f) ? (exp(b0[pid] - gv) / total_se) : 0.0f;
                reinterpret_cast<device uint*>(b2)[pc.a3] = as_type<uint>(prob);
            } else {
                reinterpret_cast<device uint*>(b2)[pc.a2] = gi;
                if (pc.a3 != 0u) {
                    float lp = (total_se > 0.0f) ? -log(total_se) : 0.0f;
                    reinterpret_cast<device uint*>(b2)[pc.a3] = as_type<uint>(lp);
                }
                if (pc.a1 != 0u) {
                    device uint* st = reinterpret_cast<device uint*>(b1);
                    st[0] = gi;
                    st[1] += 1u;
                }
            }
        }
        return;
    }
}
