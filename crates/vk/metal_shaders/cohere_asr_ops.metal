// LMTL_SLOTS: 0,1,2,3,4,5,6
// LMTL_PUSH: 30
// Native Apple Silicon Metal kernels for Cohere Transcribe 2.0 (Nano 0.45B & Full 2.15B).
// Specialized per op via SPEC_0 so each pipeline compiles down to a single tight kernel.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 0u
#endif
#ifndef SPEC_1
#define SPEC_1 160u
#endif

constexpr constant uint OP = SPEC_0;
constexpr constant uint ATTN_D_MAX = SPEC_1;

constexpr constant uint COHERE_OP_SUB_CONV0         = 0u;
constexpr constant uint COHERE_OP_SUB_DW_PW         = 1u;
constexpr constant uint COHERE_OP_RMS_NORM_F16      = 2u;
constexpr constant uint COHERE_OP_SWIGLU_BIAS_F16   = 3u;
constexpr constant uint COHERE_OP_RES_ADD_BIAS      = 4u;
constexpr constant uint COHERE_OP_ENC_QKV_NORM_ROPE = 5u;
constexpr constant uint COHERE_OP_ENC_ATTN          = 6u;
constexpr constant uint COHERE_OP_CONV_GLU_DW_SILU  = 7u;
constexpr constant uint COHERE_OP_CROSS_KV_PREP     = 8u;
constexpr constant uint COHERE_OP_DEC_EMBED         = 9u;
constexpr constant uint COHERE_OP_DEC_RMS_NORM_Q8   = 10u;
constexpr constant uint COHERE_OP_DEC_SELF_ATTN     = 11u;
constexpr constant uint COHERE_OP_DEC_CROSS_ATTN    = 12u;
constexpr constant uint COHERE_OP_DEC_SWIGLU_Q8     = 13u;
constexpr constant uint COHERE_OP_DEC_F16_GEMV      = 14u;
constexpr constant uint COHERE_OP_DEC_ARGMAX        = 15u;
constexpr constant uint COHERE_OP_DEC_QUANT_Q8      = 16u;
constexpr constant uint COHERE_OP_DEC_RES_ADD       = 17u;
constexpr constant uint COHERE_OP_DEC_Q4_GEMV       = 18u;
constexpr constant uint COHERE_OP_SUB_BIAS_SILU     = 19u;
constexpr constant uint COHERE_OP_DEC_Q4_1_GEMV     = 20u;
constexpr constant uint COHERE_OP_DEC_Q5_0_GEMV     = 21u;
constexpr constant uint COHERE_OP_DEC_BF16_GEMV     = 22u;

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

inline float silu_f(float x) {
    return x / (1.0f + exp(-x));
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
    // 0: Subsampler Conv2D layer 0: mel [T0, 128] -> [C=256, T1, F1=64] F32 + SiLU
    // Grid: (T1, F1, 1), WG=256 (1 thread per output channel c).
    // b0=mel F32, b1=w [256, 9] F32, b2=bias [256] F32, b3=out [256, T1, F1] F32.
    // pc: a0=T0, a1=F0(128), a2=T1, a3=F1(64).
    // -------------------------------------------------------------------------
    if (OP == COHERE_OP_SUB_CONV0) {
        threadgroup float patch[9];
        uint t1 = tgid.x;
        uint f1 = tgid.y;
        uint T0 = pc.a0, F0 = pc.a1, T1 = pc.a2, F1 = pc.a3;
        if (tid < 9u) {
            int kt = int(tid / 3u) - 1;
            int kf = int(tid % 3u) - 1;
            int it = int(t1 * 2u) + kt;
            int if_ = int(f1 * 2u) + kf;
            patch[tid] = (it >= 0 && it < int(T0) && if_ >= 0 && if_ < int(F0))
                ? b0[uint(it) * F0 + uint(if_)] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint c = tid;
        device const float* w = b1 + c * 9u;
        float acc = b2[c];
        #pragma unroll
        for (uint k = 0u; k < 9u; ++k) {
            acc = fma(w[k], patch[k], acc);
        }
        device half* out_h = reinterpret_cast<device half*>(b3);
        out_h[(c * T1 + t1) * F1 + f1] = half(silu_f(acc));
        return;
    }

    // -------------------------------------------------------------------------
    // 1: Subsampler Depthwise Conv2D (k=3, s=2, pad=1) -> pixel-major [T_out * F_out, 256] F16
    // Grid: (T_out, F_out, 1), WG=256 (1 thread per channel c).
    // b0=in [256, T_in, F_in] F16, b1=dw_w [256, 9] F32, b2=dw_b [256] F32, b3=out [T_out*F_out, 256] F16.
    // pc: a0=T_in, a1=F_in, a2=T_out, a3=F_out.
    // -------------------------------------------------------------------------
    if (OP == COHERE_OP_SUB_DW_PW) {
        uint to = tgid.x;
        uint fo = tgid.y;
        uint Ti = pc.a0, Fi = pc.a1, Fo = pc.a3;
        uint c = tid;
        device const half* in_h = reinterpret_cast<device const half*>(b0);
        device const float* dw = b1 + c * 9u;
        float acc = b2[c];
        for (int kt = 0; kt < 3; ++kt) {
            int it = int(to * 2u) + kt - 1;
            if (it >= 0 && it < int(Ti)) {
                uint row = (c * Ti + uint(it)) * Fi;
                for (int kf = 0; kf < 3; ++kf) {
                    int if_ = int(fo * 2u) + kf - 1;
                    if (if_ >= 0 && if_ < int(Fi)) {
                        acc = fma(dw[kt * 3 + kf], float(in_h[row + uint(if_)]), acc);
                    }
                }
            }
        }
        device half* out_h = reinterpret_cast<device half*>(b3);
        out_h[(to * Fo + fo) * 256u + c] = half(acc);
        return;
    }

    // -------------------------------------------------------------------------
    // 19: Subsampler Pointwise Bias + SiLU + Layout Transpose
    // Grid: (T_out, F_out, 1), WG=256 (1 thread per channel c).
    // b0=pw_out [T_out*F_out, 256] F16, b1=pw_b [256] F32,
    // b2=out (F16 [256, T_out, F_out] if a4==0 else F16 [T_out, 256*F_out]).
    // pc: a2=T_out, a3=F_out, a4=final_f16_flat.
    // -------------------------------------------------------------------------
    if (OP == COHERE_OP_SUB_BIAS_SILU) {
        uint to = tgid.x;
        uint fo = tgid.y;
        uint To = pc.a2, Fo = pc.a3;
        uint c = tid;
        device const half* inp = reinterpret_cast<device const half*>(b0);
        half y = half(silu_f(float(inp[(to * Fo + fo) * 256u + c]) + b1[c]));
        device half* out_h = reinterpret_cast<device half*>(b2);
        if (pc.a4 == 0u) {
            out_h[(c * To + to) * Fo + fo] = y;
        } else {
            out_h[to * (256u * Fo) + c * Fo + fo] = y;
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 2: Encoder RMSNorm F32 -> F16 (or F32 if a1==1), with optional fused residual add + bias!
    // Grid: (T, 1, 1), WG=256.
    // b0=h [T, D] F32, b1=w [D] F32, b2=out [T, D] F16 (or F32),
    // b3=res_f16 [T, D] F16 (when a2!=0), b4=bias [D] F32 (when a2!=0).
    // pc: a0=D, a1=out_f32, a2=add_res, f0=eps, f1=res_scale.
    // -------------------------------------------------------------------------
    if (OP == COHERE_OP_RMS_NORM_F16) {
        threadgroup float sm[8];
        uint t = tgid.x;
        uint D = pc.a0;
        device float* x = b0 + t * D;
        float ss = 0.0f;
        if (pc.a2 != 0u) {
            device const half* rh = reinterpret_cast<device const half*>(b3) + t * D;
            for (uint i = tid; i < D; i += 256u) {
                float v = x[i] + pc.f1 * (float(rh[i]) + b4[i]);
                x[i] = v;
                ss = fma(v, v, ss);
            }
        } else {
            for (uint i = tid; i < D; i += 256u) {
                float v = x[i];
                ss = fma(v, v, ss);
            }
        }
        ss = simd_sum(ss);
        if (lane == 0u) sm[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]) + (sm[4] + sm[5]) + (sm[6] + sm[7]);
        float sc = rsqrt(tot / float(D) + pc.f0);
        if (pc.a1 == 0u) {
            device half* out_h = reinterpret_cast<device half*>(b2) + t * D;
            for (uint i = tid; i < D; i += 256u) {
                out_h[i] = half(x[i] * sc * b1[i]);
            }
        } else {
            device float* out_f = b2 + t * D;
            for (uint i = tid; i < D; i += 256u) {
                out_f[i] = x[i] * sc * b1[i];
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 3: Encoder SwiGLU + Bias: [T, 2*I] F16 -> [T, I] F16
    // Grid: (ceil(I / 256), T, 1), WG=256.
    // b0=gu [T, 2*I] F16, b1=bias [2*I] F32, b2=out [T, I] F16.
    // pc: a0=I.
    // -------------------------------------------------------------------------
    if (OP == COHERE_OP_SWIGLU_BIAS_F16) {
        uint i = tgid.x * 256u + tid;
        uint t = tgid.y;
        uint I = pc.a0;
        if (i < I) {
            device const half* gu = reinterpret_cast<device const half*>(b0) + t * (2u * I);
            device half* out_h = reinterpret_cast<device half*>(b2) + t * I;
            float g = float(gu[i]) + b1[i];
            float u = float(gu[I + i]) + b1[I + i];
            out_h[i] = half(silu_f(g) * u);
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 4: Encoder Residual Add + Bias: h[t, d] = (a3 ? 0 : h[t, d]) + f0 * (float(x_f16[t, d]) + (a2 ? bias[d] : 0))
    // Grid: (ceil(D / 256), T, 1), WG=256.
    // b0=h [T, D] F32, b1=x [T, D] F16, b2=bias [D] F32.
    // pc: a0=D, a2=has_bias, a3=overwrite, f0=scale.
    // -------------------------------------------------------------------------
    if (OP == COHERE_OP_RES_ADD_BIAS) {
        uint i = tgid.x * 256u + tid;
        uint t = tgid.y;
        uint D = pc.a0;
        if (i < D) {
            device const half* xh = reinterpret_cast<device const half*>(b1);
            float v = float(xh[t * D + i]);
            if (pc.a2 != 0u) v += b2[i];
            v *= pc.f0;
            uint idx = t * D + i;
            b0[idx] = (pc.a3 != 0u) ? v : (b0[idx] + v);
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 5: Encoder QKV split + per-head QK RMSNorm + split-half RoPE -> [H, T, Dh] F16
    // Grid: (T, H, 1), WG=256 (Dh <= 160).
    // b0=qkv [T, 3*D] F16, b1=q_norm [Dh] F32, b2=k_norm [Dh] F32,
    // b3=Q [H, T, Dh] F16, b4=K [H, T, Dh] F16, b5=V [H, T, Dh] F16.
    // pc: a0=T, a1=H, a2=Dh, f0=eps, f1=rope_theta.
    // -------------------------------------------------------------------------
    if (OP == COHERE_OP_ENC_QKV_NORM_ROPE) {
        threadgroup float sh_q[192];
        threadgroup float sh_k[192];
        threadgroup float sm_q[8];
        threadgroup float sm_k[8];
        uint t = tgid.x;
        uint h = tgid.y;
        uint T = pc.a0, H = pc.a1, Dh = pc.a2;
        uint D = H * Dh;
        device const half* qkv = reinterpret_cast<device const half*>(b0) + t * (3u * D);
        device half* qo = reinterpret_cast<device half*>(b3) + (h * T + t) * Dh;
        device half* ko = reinterpret_cast<device half*>(b4) + (h * T + t) * Dh;
        device half* vo = reinterpret_cast<device half*>(b5) + (h * T + t) * Dh;

        float qv = 0.0f, kv = 0.0f;
        if (tid < Dh) {
            qv = float(qkv[h * Dh + tid]);
            kv = float(qkv[D + h * Dh + tid]);
            vo[tid] = qkv[2u * D + h * Dh + tid];
        }
        float qss = simd_sum(qv * qv);
        float kss = simd_sum(kv * kv);
        if (lane == 0u) {
            sm_q[sg] = qss;
            sm_k[sg] = kss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float q_sc = rsqrt(((sm_q[0]+sm_q[1]) + (sm_q[2]+sm_q[3]) + (sm_q[4]+sm_q[5]) + (sm_q[6]+sm_q[7])) / float(Dh) + pc.f0);
        float k_sc = rsqrt(((sm_k[0]+sm_k[1]) + (sm_k[2]+sm_k[3]) + (sm_k[4]+sm_k[5]) + (sm_k[6]+sm_k[7])) / float(Dh) + pc.f0);
        if (tid < Dh) {
            sh_q[tid] = qv * q_sc * b1[tid];
            sh_k[tid] = kv * k_sc * b2[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint half_d = Dh >> 1u;
        if (tid < half_d) {
            // b6 = precomputed [MAX_ENC_FRAMES, Dh] float2(cos, sin) table!
            float2 cs = reinterpret_cast<device const float2*>(b6)[t * half_d + tid];
            float c = cs.x, s = cs.y;
            float q0 = sh_q[tid], q1 = sh_q[tid + half_d];
            float k0 = sh_k[tid], k1 = sh_k[tid + half_d];
            qo[tid]          = half(q0 * c - q1 * s);
            qo[tid + half_d] = half(q1 * c + q0 * s);
            ko[tid]          = half(k0 * c - k1 * s);
            ko[tid + half_d] = half(k1 * c + k0 * s);
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 6: Encoder Bidirectional FlashAttention-2 (`simdgroup_matrix`, Dh <= 160: 96 Nano / 160 Full)
    // Grid: (ceil(T / 32), H, 1), WG=128 (4 simdgroups x 8 Q-rows = 32 Q-rows -> 2x K/V reuse, half4 loads!).
    // -------------------------------------------------------------------------
    if (OP == COHERE_OP_ENC_ATTN) {
        constexpr uint BQ = 32u;
        constexpr uint BK = 32u;
        constexpr uint D_MAX = ATTN_D_MAX; // 96 for Nano, 160 for Full (both multiples of 32!)
        constexpr uint D_STR = D_MAX + 8u;
        constexpr uint D_MAX4 = D_MAX >> 2u;
        constexpr uint ND8_MAX = (D_MAX + 7u) >> 3u;
        threadgroup half  sh_q[BQ * D_STR];
        threadgroup half  sh_kv[BK * D_STR];
        threadgroup float sh_s[BQ * BK];
        threadgroup half  sh_p[BQ * BK];

        uint q0 = tgid.x * BQ;
        uint h  = tgid.y;
        uint T  = pc.a0;
        uint H  = pc.a1;
        uint D  = pc.a2;
        uint n_d8 = (D + 7u) >> 3u; // 12 for Dh=96, 20 for Dh=160
        device const half* q_in = reinterpret_cast<device const half*>(b0) + h * T * D;
        device const half* k_in = reinterpret_cast<device const half*>(b1) + h * T * D;
        device const half* v_in = reinterpret_cast<device const half*>(b2) + h * T * D;
        device half* o_out = reinterpret_cast<device half*>(b3);

        // Self-describing simdgroup_float8x8 lane -> row lookup (Apple M1..M5+) for zero-SLM register rescaling!
        if (tid < 64u) sh_s[tid] = float(tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 idx_m;
        simdgroup_load(idx_m, sh_s, 8u, ulong2(0, 0), false);
        uint tr0 = uint(idx_m.thread_elements()[0]) >> 3u;
        uint tr1 = uint(idx_m.thread_elements()[1]) >> 3u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Vectorized half4 load of Q[32, D] pre-scaled by 1/sqrt(Dh)
        half hscale = half(pc.f0);
        for (uint idx4 = tid; idx4 < BQ * D_MAX4; idx4 += 128u) {
            uint r = idx4 / D_MAX4;
            uint d4 = idx4 - r * D_MAX4;
            uint qt = q0 + r;
            half4 v = (qt < T)
                ? (reinterpret_cast<device const half4*>(q_in + qt * D)[d4] * hscale)
                : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sh_q + r * D_STR + (d4 << 2u)) = v;
        }

        uint qr0 = sg * 8u;
        float m_cur[8];
        float l_cur[8];
        simdgroup_float8x8 o_acc[ND8_MAX];
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            m_cur[r] = -3.4e38f;
            l_cur[r] = 0.0f;
        }
        for (uint dt = 0u; dt < n_d8; ++dt) {
            o_acc[dt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (uint k0 = 0u; k0 < T; k0 += BK) {
            uint k_len = min(BK, T - k0);
            for (uint idx4 = tid; idx4 < BK * D_MAX4; idx4 += 128u) {
                uint r = idx4 / D_MAX4;
                uint d4 = idx4 - r * D_MAX4;
                half4 v = (r < k_len)
                    ? reinterpret_cast<device const half4*>(k_in + (k0 + r) * D)[d4]
                    : half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(sh_kv + r * D_STR + (d4 << 2u)) = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // S[8, 32] = Q[8, D] @ K[32, D]^T
            for (uint ct = 0u; ct < 4u; ++ct) {
                simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (uint dt = 0u; dt < n_d8; ++dt) {
                    simdgroup_half8x8 mq, mk;
                    simdgroup_load(mq, sh_q + qr0 * D_STR + dt * 8u, D_STR, ulong2(0, 0), false);
                    simdgroup_load(mk, sh_kv + (ct * 8u) * D_STR + dt * 8u, D_STR, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc, mq, mk, acc);
                }
                simdgroup_store(acc, sh_s + qr0 * BK + ct * 8u, BK, ulong2(0, 0), false);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Online softmax for this simdgroup's 8 rows (32 lanes = 32 K positions!)
            float alpha[8];
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                float s_val = (lane < k_len) ? sh_s[(qr0 + r) * BK + lane] : -3.4e38f;
                float m_blk = simd_max(s_val);
                float m_new = max(m_cur[r], m_blk);
                float a = exp(m_cur[r] - m_new);
                float p = (lane < k_len) ? exp(s_val - m_new) : 0.0f;
                float l_blk = simd_sum(p);
                l_cur[r] = l_cur[r] * a + l_blk;
                m_cur[r] = m_new;
                alpha[r] = a;
                sh_p[(qr0 + r) * BK + lane] = half(p);
            }

            // Rescale o_acc DIRECTLY IN REGISTERS (zero SLM round-trips, zero barriers!)
            if (k0 > 0u) {
                float a0 = alpha[tr0];
                float a1 = alpha[tr1];
                for (uint dt = 0u; dt < n_d8; ++dt) {
                    o_acc[dt].thread_elements()[0] *= a0;
                    o_acc[dt].thread_elements()[1] *= a1;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Vectorized half4 load of V[32, D] into sh_kv
            for (uint idx4 = tid; idx4 < BK * D_MAX4; idx4 += 128u) {
                uint r = idx4 / D_MAX4;
                uint d4 = idx4 - r * D_MAX4;
                half4 v = (r < k_len)
                    ? reinterpret_cast<device const half4*>(v_in + (k0 + r) * D)[d4]
                    : half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(sh_kv + r * D_STR + (d4 << 2u)) = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Accumulate P[8, 32] @ V[32, D] directly into rescaled o_acc!
            for (uint dt = 0u; dt < n_d8; ++dt) {
                #pragma unroll
                for (uint kt = 0u; kt < 4u; ++kt) {
                    simdgroup_half8x8 mp, mv;
                    simdgroup_load(mp, sh_p + qr0 * BK + kt * 8u, BK, ulong2(0, 0), false);
                    simdgroup_load(mv, sh_kv + (kt * 8u) * D_STR + dt * 8u, D_STR, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(o_acc[dt], mp, mv, o_acc[dt]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Normalize by 1/l_cur[r] directly in registers & store O[t, h * D + d] F16
        float il0 = (l_cur[tr0] > 0.0f) ? (1.0f / l_cur[tr0]) : 0.0f;
        float il1 = (l_cur[tr1] > 0.0f) ? (1.0f / l_cur[tr1]) : 0.0f;
        for (uint dt = 0u; dt < n_d8; ++dt) {
            o_acc[dt].thread_elements()[0] *= il0;
            o_acc[dt].thread_elements()[1] *= il1;
            simdgroup_store(o_acc[dt], sh_s + qr0 * BK, BK, ulong2(0, 0), false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = lane; idx < 64u; idx += 32u) {
                uint r = idx >> 3u;
                uint c = idx & 7u;
                uint qt = q0 + qr0 + r;
                uint d  = dt * 8u + c;
                if (qt < T && d < D) {
                    o_out[qt * (H * D) + h * D + d] = half(sh_s[(qr0 + r) * BK + c]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 7: Encoder Fused Conformer Conv Module: GLU(pw1_out + bias) -> Depthwise Conv1D (k=9, folded BN) -> SiLU
    // Grid: (D, 1, 1), WG=256. Supports T <= 512 (35s audio = 438 frames).
    // b0=pw1_out [T, 2*D] F16, b1=pw1_bias [2*D] F32, b2=dw_w [D, 9] F32, b3=dw_b [D] F32, b4=out [T, D] F16.
    // pc: a0=T, a1=D.
    // -------------------------------------------------------------------------
    if (OP == COHERE_OP_CONV_GLU_DW_SILU) {
        threadgroup float sh_glu[520]; // 4 pad left + up to 512 frames + 4 pad right
        uint c = tgid.x;
        uint T = pc.a0, D = pc.a1;
        device const half* pw1 = reinterpret_cast<device const half*>(b0);
        device half* out_h = reinterpret_cast<device half*>(b4);
        float ba = b1[c];
        float bb = b1[D + c];

        if (tid < 4u) {
            sh_glu[tid] = 0.0f;
            sh_glu[4u + T + tid] = 0.0f;
        }
        for (uint t = tid; t < T; t += 256u) {
            float a = float(pw1[t * (2u * D) + c]) + ba;
            float b = float(pw1[t * (2u * D) + D + c]) + bb;
            sh_glu[4u + t] = a / (1.0f + exp(-b));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const float* w = b2 + c * 9u;
        float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4], w5 = w[5], w6 = w[6], w7 = w[7], w8 = w[8];
        float db = b3[c];
        for (uint t = tid; t < T; t += 256u) {
            float s = db;
            s = fma(w0, sh_glu[t + 0u], s);
            s = fma(w1, sh_glu[t + 1u], s);
            s = fma(w2, sh_glu[t + 2u], s);
            s = fma(w3, sh_glu[t + 3u], s);
            s = fma(w4, sh_glu[t + 4u], s);
            s = fma(w5, sh_glu[t + 5u], s);
            s = fma(w6, sh_glu[t + 6u], s);
            s = fma(w7, sh_glu[t + 7u], s);
            s = fma(w8, sh_glu[t + 8u], s);
            out_h[t * D + c] = half(silu_f(s));
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 8: Cross-Attention KV prep: [T, 2*D_dec] F16 -> cross_K [H, T, 128] (k_norm!) & cross_V [H, T, 128] F16
    // Grid: (T, H, 1), WG=128 (Dh = 128).
    // b0=kv [T, 2*D_dec] F16, b1=k_norm_w [128] F32, b2=cross_K [H, T, 128] F16, b3=cross_V [H, T, 128] F16.
    // pc: a0=T, a1=H(8), a2=Dh(128), f0=eps.
    // -------------------------------------------------------------------------
    if (OP == COHERE_OP_CROSS_KV_PREP) {
        threadgroup float sm[4];
        uint t = tgid.x;
        uint h = tgid.y;
        uint T = pc.a0, H = pc.a1, Dh = pc.a2;
        uint D = H * Dh;
        device const half* kv = reinterpret_cast<device const half*>(b0) + t * (2u * D);
        device half* ko = reinterpret_cast<device half*>(b2) + (h * T + t) * Dh;
        device half* vo = reinterpret_cast<device half*>(b3) + (h * T + t) * Dh;
        float k_val = float(kv[h * Dh + tid]);
        vo[tid] = kv[D + h * Dh + tid];
        float ss = simd_sum(k_val * k_val);
        if (lane == 0u) sm[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = rsqrt(((sm[0] + sm[1]) + (sm[2] + sm[3])) / float(Dh) + pc.f0);
        ko[tid] = half(k_val * sc * b1[tid]);
        return;
    }

    // -------------------------------------------------------------------------
    // 9: Decoder Embed Lookup: reads state[0] (or prompt_buf[a1] & sets state[1]=a1 when a2!=0) -> h [D_dec] F32
    // Grid: (ceil(D_dec / 256), 1, 1), WG=256.
    // b0=embed [vocab, D_dec] F16, b1=state [4] u32, b2=h [D_dec] F32, b3=prompt_buf [16] u32.
    // pc: a0=D_dec, a1=prompt_pos, a2=use_prompt_buf.
    // -------------------------------------------------------------------------
    if (OP == COHERE_OP_DEC_EMBED) {
        uint i = tgid.x * 256u + tid;
        uint D = pc.a0;
        if (pc.a2 != 0u && i == 0u) {
            reinterpret_cast<device uint*>(b1)[1] = pc.a1;
        }
        if (i < D) {
            uint tok = (pc.a2 != 0u)
                ? reinterpret_cast<device const uint*>(b3)[pc.a1]
                : reinterpret_cast<device const uint*>(b1)[0];
            device const half* emb = reinterpret_cast<device const half*>(b0);
            b2[i] = float(emb[tok * D + i]);
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 10: Decoder RMSNorm (+ optional residual add) -> F32 + Q8_0 (codes, scales)
    // Grid: (1, 1, 1), WG=256.
    // b0=h [D] F32, b1=w [D] F32, b2=out_f32 [D] F32, b3=q8_codes [D] i8, b4=q8_scales [D/32] F32, b5=res [D] F32.
    // pc: a0=D, a1=add_res, f0=eps.
    // -------------------------------------------------------------------------
    if (OP == COHERE_OP_DEC_RMS_NORM_Q8) {
        threadgroup float sm[8];
        uint D = pc.a0;
        float ss = 0.0f;
        for (uint i = tid; i < D; i += 256u) {
            float v = b0[i];
            if (pc.a1 != 0u) {
                v += b5[i];
                b0[i] = v;
            }
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0u) sm[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = rsqrt(((sm[0]+sm[1]) + (sm[2]+sm[3]) + (sm[4]+sm[5]) + (sm[6]+sm[7])) / float(D) + pc.f0);
        uint n_grp = D >> 5u;
        device int* q8_out = reinterpret_cast<device int*>(b3);
        for (uint g = sg; g < n_grp; g += 8u) {
            uint i = g * 32u + lane;
            float y = b0[i] * sc * b1[i];
            b2[i] = y;
            if (pc.a2 != 0u) {
                warp_quant_q8(y, lane, g, q8_out, b4);
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 11: Decoder Causal Self-Attention (8Q / 4KV, Dh=128, QK-RMSNorm + precomputed RoPE + KV write)
    // Grid: (1, 1, 1), WG=256 (8 simdgroups = 1 per Q head, 32 lanes x 4 dims = 128!).
    // b0=qkv [2048] F32, b1=q_norm [128] F32, b2=k_norm [128] F32,
    // b3=k_cache [4, max_dec, 128] F16, b4=v_cache [4, max_dec, 128] F16,
    // b5=state_and_rope (state [4] u32 at offset 0; rope_cs [MAX_DEC, 64] float2 at offset 16 bytes!),
    // b6=out [1024] F32.
    // pc: a0=max_dec, f0=eps, f1=rope_theta.
    // -------------------------------------------------------------------------
    if (OP == COHERE_OP_DEC_SELF_ATTN) {
        uint pos = reinterpret_cast<device const uint*>(b5)[1];
        uint max_dec = pc.a0;
        uint h = sg; // 0..7
        uint kvh = h >> 1u; // 0..3
        device half* k_cache = reinterpret_cast<device half*>(b3);
        device half* v_cache = reinterpret_cast<device half*>(b4);

        // Each lane owns 4 dims: d0=lane, d1=lane+32, d2=lane+64, d3=lane+96
        uint d0 = lane, d1 = lane + 32u, d2 = lane + 64u, d3 = lane + 96u;

        // 1. QK-RMSNorm + precomputed RoPE for Q[h] (zero pow/cos/sin!)
        uint qb = h * 128u;
        float q0 = b0[qb + d0], q1 = b0[qb + d1], q2 = b0[qb + d2], q3 = b0[qb + d3];
        float qss = simd_sum(q0*q0 + q1*q1 + q2*q2 + q3*q3);
        float qsc = rsqrt(qss * (1.0f / 128.0f) + pc.f0);
        q0 *= qsc * b1[d0]; q1 *= qsc * b1[d1]; q2 *= qsc * b1[d2]; q3 *= qsc * b1[d3];

        device const float2* rope_row = reinterpret_cast<device const float2*>(b5 + 4u) + pos * 64u;
        float2 cs0 = rope_row[d0];
        float2 cs1 = rope_row[d1];
        float c0 = cs0.x, s0 = cs0.y;
        float c1 = cs1.x, s1 = cs1.y;
        float rq0 = q0 * c0 - q2 * s0;
        float rq2 = q2 * c0 + q0 * s0;
        float rq1 = q1 * c1 - q3 * s1;
        float rq3 = q3 * c1 + q1 * s1;
        // Pre-scale Q by 1/sqrt(128)
        constexpr float ATTN_SCALE = 0.0883883476f;
        rq0 *= ATTN_SCALE; rq1 *= ATTN_SCALE; rq2 *= ATTN_SCALE; rq3 *= ATTN_SCALE;

        // 2. First 4 simdgroups (h < 4) also norm + RoPE K[h] and store K, V into cache at `pos`
        if (h < 4u) {
            uint kb = 1024u + h * 128u;
            uint vb = 1536u + h * 128u;
            float k0 = b0[kb + d0], k1 = b0[kb + d1], k2 = b0[kb + d2], k3 = b0[kb + d3];
            float kss = simd_sum(k0*k0 + k1*k1 + k2*k2 + k3*k3);
            float ksc = rsqrt(kss * (1.0f / 128.0f) + pc.f0);
            k0 *= ksc * b2[d0]; k1 *= ksc * b2[d1]; k2 *= ksc * b2[d2]; k3 *= ksc * b2[d3];
            uint c_off = (h * max_dec + pos) * 128u;
            k_cache[c_off + d0] = half(k0 * c0 - k2 * s0);
            k_cache[c_off + d2] = half(k2 * c0 + k0 * s0);
            k_cache[c_off + d1] = half(k1 * c1 - k3 * s1);
            k_cache[c_off + d3] = half(k3 * c1 + k1 * s1);
            v_cache[c_off + d0] = half(b0[vb + d0]);
            v_cache[c_off + d1] = half(b0[vb + d1]);
            v_cache[c_off + d2] = half(b0[vb + d2]);
            v_cache[c_off + d3] = half(b0[vb + d3]);
        }
        threadgroup_barrier(mem_flags::mem_device);

        // 3. Causal attention over 0..=pos
        device const half* kc = k_cache + kvh * max_dec * 128u;
        device const half* vc = v_cache + kvh * max_dec * 128u;
        float m_cur = -3.4e38f;
        float l_cur = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        for (uint p = 0u; p <= pos; ++p) {
            uint off = p * 128u;
            float dot = rq0 * float(kc[off + d0]) + rq1 * float(kc[off + d1])
                      + rq2 * float(kc[off + d2]) + rq3 * float(kc[off + d3]);
            dot = simd_sum(dot);
            float m_new = max(m_cur, dot);
            float a = exp(m_cur - m_new);
            float w = exp(dot - m_new);
            l_cur = l_cur * a + w;
            m_cur = m_new;
            o0 = o0 * a + w * float(vc[off + d0]);
            o1 = o1 * a + w * float(vc[off + d1]);
            o2 = o2 * a + w * float(vc[off + d2]);
            o3 = o3 * a + w * float(vc[off + d3]);
        }
        float inv_l = 1.0f / l_cur;
        b6[qb + d0] = o0 * inv_l;
        b6[qb + d1] = o1 * inv_l;
        b6[qb + d2] = o2 * inv_l;
        b6[qb + d3] = o3 * inv_l;
        return;
    }

    // -------------------------------------------------------------------------
    // 12: Decoder Cross-Attention (8Q / 8KV, Dh=128, Q-RMSNorm, no RoPE, precomputed cross_K/V)
    // Grid: (8, 1, 1), WG=128 (4 simdgroups split T_enc in parallel!).
    // b0=q [1024] F32, b1=q_norm [128] F32, b2=cross_K [8, T_enc, 128] F16,
    // b3=cross_V [8, T_enc, 128] F16, b4=state [4] u32 (t_enc = state[2]), b5=out [1024] F32.
    // pc: a0=max_enc_stride (T_enc), f0=eps.
    // -------------------------------------------------------------------------
    if (OP == COHERE_OP_DEC_CROSS_ATTN) {
        threadgroup float sh_m[4];
        threadgroup float sh_l[4];
        threadgroup float sh_o[4 * 128];
        threadgroup float sh_dots[512];
        uint h = tgid.x;
        uint T_enc = reinterpret_cast<device const uint*>(b4)[2];
        uint d0 = lane, d1 = lane + 32u, d2 = lane + 64u, d3 = lane + 96u;
        uint qb = h * 128u;

        float q0 = b0[qb + d0], q1 = b0[qb + d1], q2 = b0[qb + d2], q3 = b0[qb + d3];
        float qss = simd_sum(q0*q0 + q1*q1 + q2*q2 + q3*q3);
        float qsc = rsqrt(qss * (1.0f / 128.0f) + pc.f0) * 0.0883883476f;
        q0 *= qsc * b1[d0]; q1 *= qsc * b1[d1]; q2 *= qsc * b1[d2]; q3 *= qsc * b1[d3];

        device const half* kc = reinterpret_cast<device const half*>(b2) + h * T_enc * 128u;
        device const half* vc = reinterpret_cast<device const half*>(b3) + h * T_enc * 128u;
        float m_cur = -3.4e38f;
        float l_cur = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        for (uint p = sg; p < T_enc; p += 4u) {
            uint off = p * 128u;
            float dot = q0 * float(kc[off + d0]) + q1 * float(kc[off + d1])
                      + q2 * float(kc[off + d2]) + q3 * float(kc[off + d3]);
            dot = simd_sum(dot);
            if (pc.a2 != 0u && lane == 0u && p < 512u) {
                sh_dots[p] = dot;
            }
            float m_new = max(m_cur, dot);
            float a = exp(m_cur - m_new);
            float w = exp(dot - m_new);
            l_cur = l_cur * a + w;
            m_cur = m_new;
            o0 = o0 * a + w * float(vc[off + d0]);
            o1 = o1 * a + w * float(vc[off + d1]);
            o2 = o2 * a + w * float(vc[off + d2]);
            o3 = o3 * a + w * float(vc[off + d3]);
        }
        if (lane == 0u) {
            sh_m[sg] = m_cur;
            sh_l[sg] = l_cur;
        }
        sh_o[sg * 128u + d0] = o0;
        sh_o[sg * 128u + d1] = o1;
        sh_o[sg * 128u + d2] = o2;
        sh_o[sg * 128u + d3] = o3;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float gm = max(max(sh_m[0], sh_m[1]), max(sh_m[2], sh_m[3]));
            float w0 = exp(sh_m[0] - gm), w1 = exp(sh_m[1] - gm), w2 = exp(sh_m[2] - gm), w3 = exp(sh_m[3] - gm);
            float inv_l = 1.0f / (sh_l[0]*w0 + sh_l[1]*w1 + sh_l[2]*w2 + sh_l[3]*w3);
            b5[qb + d0] = (sh_o[0*128u + d0]*w0 + sh_o[1*128u + d0]*w1 + sh_o[2*128u + d0]*w2 + sh_o[3*128u + d0]*w3) * inv_l;
            b5[qb + d1] = (sh_o[0*128u + d1]*w0 + sh_o[1*128u + d1]*w1 + sh_o[2*128u + d1]*w2 + sh_o[3*128u + d1]*w3) * inv_l;
            b5[qb + d2] = (sh_o[0*128u + d2]*w0 + sh_o[1*128u + d2]*w1 + sh_o[2*128u + d2]*w2 + sh_o[3*128u + d2]*w3) * inv_l;
            b5[qb + d3] = (sh_o[0*128u + d3]*w0 + sh_o[1*128u + d3]*w1 + sh_o[2*128u + d3]*w2 + sh_o[3*128u + d3]*w3) * inv_l;
            if (pc.a2 != 0u && lane == 0u) {
                sh_m[0] = gm;
                sh_l[0] = inv_l;
            }
        }
        if (pc.a2 != 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint pos = reinterpret_cast<device const uint*>(b4)[1];
            uint stride = pc.a0;
            uint base = (pos * 8u + h) * stride;
            float gm_all = sh_m[0];
            float inv_l_all = sh_l[0];
            for (uint p = tid; p < T_enc && p < 512u; p += 128u) {
                float w = exp(sh_dots[p] - gm_all) * inv_l_all;
                b6[base + p] = (pc.a2 == 1u) ? w : (b6[base + p] + w);
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 13: Decoder SwiGLU -> F32 + Q8_0 (codes, scales)
    // Grid: (ceil(I / 256), 1, 1), WG=256.
    // b0=gu [2*I] F32, b1=out_f32 [I] F32, b2=q8_codes [I] i8, b3=q8_scales [I/32] F32.
    // pc: a0=I.
    // -------------------------------------------------------------------------
    if (OP == COHERE_OP_DEC_SWIGLU_Q8) {
        uint I = pc.a0;
        uint g = tgid.x * 8u + sg;
        uint i = g * 32u + lane;
        if (i < I) {
            float y = silu_f(b0[i]) * b0[I + i];
            b1[i] = y;
            if (pc.a1 != 0u) {
                warp_quant_q8(y, lane, g, reinterpret_cast<device int*>(b2), b3);
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 14: Decoder F16 GEMV: y[r] = dot(W_f16[r, 0..K], x_f32[0..K])
    // Grid: (ceil(N / 8), 1, 1), WG=256 (8 simdgroups = 8 rows per WG).
    // b0=W [N, K] F16, b1=x [K] F32, b2=y [N] F32.
    // pc: a0=N, a1=K.
    // -------------------------------------------------------------------------
    if (OP == COHERE_OP_DEC_F16_GEMV) {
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
            if (lane == 0u) b2[row] = acc;
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 15: Decoder Argmax over vocab (<= 65536), optionally advances state[0]=best, state[1]+=1
    // Grid: (1, 1, 1), WG=256.
    // b0=logits [V] F32, b1=state [4] u32, b2=out_tok [1] u32.
    // pc: a0=V, a1=advance_state.
    // -------------------------------------------------------------------------
    if (OP == COHERE_OP_DEC_ARGMAX) {
        threadgroup float sm_v[8];
        threadgroup uint  sm_i[8];
        uint V = pc.a0;
        float best_v = -3.4e38f;
        uint  best_i = 0u;
        for (uint i = tid; i < V; i += 256u) {
            float v = b0[i];
            if (v > best_v) { best_v = v; best_i = i; }
        }
        // Warp-level argmax
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(best_v, off);
            uint  oi = simd_shuffle_down(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) {
            sm_v[sg] = best_v;
            sm_i[sg] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gv = sm_v[0];
            uint  gi = sm_i[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (sm_v[s] > gv || (sm_v[s] == gv && sm_i[s] < gi)) { gv = sm_v[s]; gi = sm_i[s]; }
            }
            reinterpret_cast<device uint*>(b2)[pc.a2] = gi;
            if (pc.a1 != 0u) {
                device uint* st = reinterpret_cast<device uint*>(b1);
                st[0] = gi;
                st[1] += 1u;
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 16: Decoder Quantize F32 -> Q8_0 (codes, scales)
    // Grid: (ceil(D / 256), 1, 1), WG=256.
    // b0=x [D] F32, b1=q8_codes [D] i8, b2=q8_scales [D/32] F32.
    // pc: a0=D.
    // -------------------------------------------------------------------------
    if (OP == COHERE_OP_DEC_QUANT_Q8) {
        uint D = pc.a0;
        uint g = tgid.x * 8u + sg;
        uint i = g * 32u + lane;
        if (i < D) {
            warp_quant_q8(b0[i], lane, g, reinterpret_cast<device int*>(b1), b2);
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 17: Decoder Residual Add: h[i] += x[i]
    // Grid: (ceil(D / 256), 1, 1), WG=256.
    // b0=h [D] F32, b1=x [D] F32. pc: a0=D.
    // -------------------------------------------------------------------------
    if (OP == COHERE_OP_DEC_RES_ADD) {
        uint i = tgid.x * 256u + tid;
        if (i < pc.a0) {
            b0[i] += b1[i];
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 18: Decoder Q4_0 GEMV (ZERO SLM, ZERO barriers! WG=128 = 4 sgs x 2 rows = 8 rows/WG for max M1..M5 occupancy!)
    // Grid: (ceil(N / 8), 1, 1), WG=128.
    // -------------------------------------------------------------------------
    if (OP == COHERE_OP_DEC_Q4_GEMV) {
        uint N = pc.a0;
        uint nb = pc.a1;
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
            float4 f0 = xf4[xb4 + 0u], f1 = xf4[xb4 + 1u], f2 = xf4[xb4 + 2u], f3 = xf4[xb4 + 3u];
            float4 f4 = xf4[xb4 + 4u], f5 = xf4[xb4 + 5u], f6 = xf4[xb4 + 6u], f7 = xf4[xb4 + 7u];
            float4 fsum4 = (f0 + f1) + (f2 + f3) + (f4 + f5) + (f6 + f7);
            float neg8 = -8.0f * ((fsum4.x + fsum4.y) + (fsum4.z + fsum4.w));
            half4 x0 = half4(f0), x1 = half4(f1), x2 = half4(f2), x3 = half4(f3);
            half4 x4 = half4(f4), x5 = half4(f5), x6 = half4(f6), x7 = half4(f7);

            uint4 q0 = c0[b];
            half hsum0 =
                dot(half4(as_type<uchar4>(q0.x & 0x0F0F0F0Fu)), x0) +
                dot(half4(as_type<uchar4>(q0.y & 0x0F0F0F0Fu)), x1) +
                dot(half4(as_type<uchar4>(q0.z & 0x0F0F0F0Fu)), x2) +
                dot(half4(as_type<uchar4>(q0.w & 0x0F0F0F0Fu)), x3) +
                dot(half4(as_type<uchar4>((q0.x >> 4u) & 0x0F0F0F0Fu)), x4) +
                dot(half4(as_type<uchar4>((q0.y >> 4u) & 0x0F0F0F0Fu)), x5) +
                dot(half4(as_type<uchar4>((q0.z >> 4u) & 0x0F0F0F0Fu)), x6) +
                dot(half4(as_type<uchar4>((q0.w >> 4u) & 0x0F0F0F0Fu)), x7);
            acc0 = fma(float(hsum0) + neg8, float(s0[b]), acc0);

            if (has1) {
                uint4 q1 = c1[b];
                half hsum1 =
                    dot(half4(as_type<uchar4>(q1.x & 0x0F0F0F0Fu)), x0) +
                    dot(half4(as_type<uchar4>(q1.y & 0x0F0F0F0Fu)), x1) +
                    dot(half4(as_type<uchar4>(q1.z & 0x0F0F0F0Fu)), x2) +
                    dot(half4(as_type<uchar4>(q1.w & 0x0F0F0F0Fu)), x3) +
                    dot(half4(as_type<uchar4>((q1.x >> 4u) & 0x0F0F0F0Fu)), x4) +
                    dot(half4(as_type<uchar4>((q1.y >> 4u) & 0x0F0F0F0Fu)), x5) +
                    dot(half4(as_type<uchar4>((q1.z >> 4u) & 0x0F0F0F0Fu)), x6) +
                    dot(half4(as_type<uchar4>((q1.w >> 4u) & 0x0F0F0F0Fu)), x7);
                acc1 = fma(float(hsum1) + neg8, float(s1[b]), acc1);
            }
        }
        acc0 = simd_sum(acc0);
        if (lane == 0u) b3[row0] = acc0;
        if (has1) {
            acc1 = simd_sum(acc1);
            if (lane == 0u) b3[row0 + 1u] = acc1;
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 20: Decoder Q4_1 GEMV (ZERO SLM, ZERO barriers! WG=128 = 4 sgs x 2 rows = 8 rows/WG!)
    // Grid: (ceil(N / 8), 1, 1), WG=128.
    // -------------------------------------------------------------------------
    if (OP == COHERE_OP_DEC_Q4_1_GEMV) {
        uint N = pc.a0;
        uint nb = pc.a1;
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
            float4 f0 = xf4[xb4 + 0u], f1 = xf4[xb4 + 1u], f2 = xf4[xb4 + 2u], f3 = xf4[xb4 + 3u];
            float4 f4 = xf4[xb4 + 4u], f5 = xf4[xb4 + 5u], f6 = xf4[xb4 + 6u], f7 = xf4[xb4 + 7u];
            float4 fsum4 = (f0 + f1) + (f2 + f3) + (f4 + f5) + (f6 + f7);
            float xsum = (fsum4.x + fsum4.y) + (fsum4.z + fsum4.w);
            half4 x0 = half4(f0), x1 = half4(f1), x2 = half4(f2), x3 = half4(f3);
            half4 x4 = half4(f4), x5 = half4(f5), x6 = half4(f6), x7 = half4(f7);

            uint4 q0 = c0[b];
            half2 dm0 = p0[b];
            half hsum0 =
                dot(half4(as_type<uchar4>(q0.x & 0x0F0F0F0Fu)), x0) +
                dot(half4(as_type<uchar4>(q0.y & 0x0F0F0F0Fu)), x1) +
                dot(half4(as_type<uchar4>(q0.z & 0x0F0F0F0Fu)), x2) +
                dot(half4(as_type<uchar4>(q0.w & 0x0F0F0F0Fu)), x3) +
                dot(half4(as_type<uchar4>((q0.x >> 4u) & 0x0F0F0F0Fu)), x4) +
                dot(half4(as_type<uchar4>((q0.y >> 4u) & 0x0F0F0F0Fu)), x5) +
                dot(half4(as_type<uchar4>((q0.z >> 4u) & 0x0F0F0F0Fu)), x6) +
                dot(half4(as_type<uchar4>((q0.w >> 4u) & 0x0F0F0F0Fu)), x7);
            acc0 = fma(float(hsum0), float(dm0.x), fma(xsum, float(dm0.y), acc0));

            if (has1) {
                uint4 q1 = c1[b];
                half2 dm1 = p1[b];
                half hsum1 =
                    dot(half4(as_type<uchar4>(q1.x & 0x0F0F0F0Fu)), x0) +
                    dot(half4(as_type<uchar4>(q1.y & 0x0F0F0F0Fu)), x1) +
                    dot(half4(as_type<uchar4>(q1.z & 0x0F0F0F0Fu)), x2) +
                    dot(half4(as_type<uchar4>(q1.w & 0x0F0F0F0Fu)), x3) +
                    dot(half4(as_type<uchar4>((q1.x >> 4u) & 0x0F0F0F0Fu)), x4) +
                    dot(half4(as_type<uchar4>((q1.y >> 4u) & 0x0F0F0F0Fu)), x5) +
                    dot(half4(as_type<uchar4>((q1.z >> 4u) & 0x0F0F0F0Fu)), x6) +
                    dot(half4(as_type<uchar4>((q1.w >> 4u) & 0x0F0F0F0Fu)), x7);
                acc1 = fma(float(hsum1), float(dm1.x), fma(xsum, float(dm1.y), acc1));
            }
        }
        acc0 = simd_sum(acc0);
        if (lane == 0u) b3[row0] = acc0;
        if (has1) {
            acc1 = simd_sum(acc1);
            if (lane == 0u) b3[row0 + 1u] = acc1;
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 21: Decoder Q5_0 GEMV (5-bit symmetric: 16B lo4 + 6B params [d_f16, qh_u32], 5.5 bpw)
    // Grid: (ceil(N / 16), 1, 1), WG=256 (2 rows/simdgroup).
    // b0=codes [N, K/32, 16B] uint4, b1=params [N, K/32, 6B] uchar, b2=x [K] F32, b3=y [N] F32.
    // pc: a0=N, a1=n_blocks (K/32).
    // -------------------------------------------------------------------------
    if (OP == COHERE_OP_DEC_Q5_0_GEMV) {
        threadgroup half  sh_x[3072];
        threadgroup float sh_x16[96]; // -16.0f * sum(x)
        uint N = pc.a0;
        uint nb = pc.a1;
        for (uint b = sg; b < nb; b += 8u) {
            float xv = b2[b * 32u + lane];
            sh_x[b * 32u + lane] = half(xv);
            float bs = simd_sum(xv);
            if (lane == 0u) sh_x16[b] = -16.0f * bs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint row0 = (tgid.x * 8u + sg) * 2u;
        if (row0 >= N) return;

        device const uint4* cbase = reinterpret_cast<device const uint4*>(b0);
        device const ushort* pbase = reinterpret_cast<device const ushort*>(b1);
        float acc[2] = {0.0f, 0.0f};

        for (uint b = lane; b < nb; b += 32u) {
            threadgroup const half4* xh4 = reinterpret_cast<threadgroup const half4*>(sh_x + b * 32u);
            half4 x0 = xh4[0], x1 = xh4[1], x2 = xh4[2], x3 = xh4[3];
            half4 x4 = xh4[4], x5 = xh4[5], x6 = xh4[6], x7 = xh4[7];
            float neg16 = sh_x16[b];

            for (uint rr = 0u; rr < 2u; ++rr) {
                uint r = row0 + rr;
                if (r < N) {
                    uint bi = r * nb + b;
                    uint4 q = cbase[bi];
                    float d = float(as_type<half>(pbase[bi * 3u]));
                    uint qh = uint(pbase[bi * 3u + 1u]) | (uint(pbase[bi * 3u + 2u]) << 16u);
                    // Extract 4 high bits shifted to bit 4 for each group of 4 weights
                    #define Q5_HI(shift) float4( \
                        float(((qh >> ((shift) + 0u)) & 1u) << 4u), \
                        float(((qh >> ((shift) + 1u)) & 1u) << 4u), \
                        float(((qh >> ((shift) + 2u)) & 1u) << 4u), \
                        float(((qh >> ((shift) + 3u)) & 1u) << 4u))
                    float fsum =
                        dot(float4(as_type<uchar4>(q.x & 0x0F0F0F0Fu)) + Q5_HI(0u),  float4(x0)) +
                        dot(float4(as_type<uchar4>(q.y & 0x0F0F0F0Fu)) + Q5_HI(4u),  float4(x1)) +
                        dot(float4(as_type<uchar4>(q.z & 0x0F0F0F0Fu)) + Q5_HI(8u),  float4(x2)) +
                        dot(float4(as_type<uchar4>(q.w & 0x0F0F0F0Fu)) + Q5_HI(12u), float4(x3)) +
                        dot(float4(as_type<uchar4>((q.x >> 4u) & 0x0F0F0F0Fu)) + Q5_HI(16u), float4(x4)) +
                        dot(float4(as_type<uchar4>((q.y >> 4u) & 0x0F0F0F0Fu)) + Q5_HI(20u), float4(x5)) +
                        dot(float4(as_type<uchar4>((q.z >> 4u) & 0x0F0F0F0Fu)) + Q5_HI(24u), float4(x6)) +
                        dot(float4(as_type<uchar4>((q.w >> 4u) & 0x0F0F0F0Fu)) + Q5_HI(28u), float4(x7));
                    #undef Q5_HI
                    acc[rr] = fma(fsum + neg16, d, acc[rr]);
                }
            }
        }
        for (uint rr = 0u; rr < 2u; ++rr) {
            uint r = row0 + rr;
            if (r < N) {
                float v = simd_sum(acc[rr]);
                if (lane == 0u) b3[r] = v;
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 22: Decoder BF16 GEMV (exact HF checkpoint dtype!)
    // Grid: (ceil(N / 8), 1, 1), WG=256 (8 rows/WG).
    // b0=W [N, K] BF16 (packed as uint2 = 4 BF16s), b1=x [K] F32, b2=y [N] F32.
    // pc: a0=N, a1=K.
    // -------------------------------------------------------------------------
    if (OP == COHERE_OP_DEC_BF16_GEMV) {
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
            if (lane == 0u) b2[row] = acc;
        }
        return;
    }
}
