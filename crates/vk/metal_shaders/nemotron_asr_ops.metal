// LMTL_SLOTS: 0,1,2,3,4,5,6
// LMTL_PUSH: 30
// Native Apple Silicon Metal kernels for NVIDIA Nemotron 3.5 ASR Streaming 0.6B (FastConformer + RNN-T).
#include <metal_stdlib>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 0u
#endif

constexpr constant uint OP = SPEC_0;

constexpr constant uint NEM_OP_SUB_CONV0         = 0u;
constexpr constant uint NEM_OP_SUB_DW            = 1u;
constexpr constant uint NEM_OP_SUB_BIAS_SILU     = 2u;
constexpr constant uint NEM_OP_LAYERNORM_F16     = 3u;
constexpr constant uint NEM_OP_SILU_F16          = 4u;
constexpr constant uint NEM_OP_RES_ADD_F16       = 5u;
constexpr constant uint NEM_OP_CONV_GLU_CAUSAL   = 6u;
constexpr constant uint NEM_OP_LN_SILU_F16       = 7u;
constexpr constant uint NEM_OP_REL_ATTN          = 8u;
constexpr constant uint NEM_OP_BIAS_RELU_F16     = 9u;
constexpr constant uint NEM_OP_BIAS_F32          = 10u;
constexpr constant uint NEM_OP_JOINT_HEAD_F16    = 11u;
constexpr constant uint NEM_OP_JOINT_ARGMAX      = 12u;
constexpr constant uint NEM_OP_LSTM_GATES_F16    = 13u;
constexpr constant uint NEM_OP_LSTM_UPDATE       = 14u;
constexpr constant uint NEM_OP_DEC_PROJ_F16      = 15u;
constexpr constant uint NEM_OP_MAMBA2_STEP       = 16u;
constexpr constant uint NEM_OP_JOINT_HEAD_Q4_1   = 17u;
constexpr constant uint NEM_OP_LSTM_GATES_Q4_1   = 18u;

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
    // 0: Causal Subsampler Conv2D layer 0 (left_pad=2, right_pad=1 on BOTH T and F!)
    // Grid: (T1, F1, 1), WG=256 (1 thread per channel c).
    // b0=mel [T0, F0] F32, b1=w [256, 9] F32, b2=bias [256] F32, b3=out [256, T1, F1] F16.
    // pc: a0=T0, a1=F0(128), a2=T1, a3=F1(65).
    // -------------------------------------------------------------------------
    if (OP == NEM_OP_SUB_CONV0) {
        threadgroup float patch[9];
        uint t1 = tgid.x;
        uint f1 = tgid.y;
        uint T0 = pc.a0, F0 = pc.a1, T1 = pc.a2, F1 = pc.a3;
        if (tid < 9u) {
            int kt = int(tid / 3u) - 2; // causal left_pad = 2!
            int kf = int(tid % 3u) - 2; // causal left_pad = 2 on freq too!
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
        out_h[(c * T1 + t1) * F1 + f1] = half(max(acc, 0.0f));
        return;
    }

    // -------------------------------------------------------------------------
    // 1: Causal Subsampler Depthwise Conv2D (left_pad=2, right_pad=1 on T & F) -> [T_out*F_out, 256] F16
    // Grid: (T_out, F_out, 1), WG=256.
    // b0=in [256, T_in, F_in] F16, b1=dw_w [256, 9] F32, b2=dw_b [256] F32, b3=out [T_out*F_out, 256] F16.
    // pc: a0=T_in, a1=F_in, a2=T_out, a3=F_out.
    // -------------------------------------------------------------------------
    if (OP == NEM_OP_SUB_DW) {
        uint to = tgid.x;
        uint fo = tgid.y;
        uint Ti = pc.a0, Fi = pc.a1, Fo = pc.a3;
        uint c = tid;
        device const half* in_h = reinterpret_cast<device const half*>(b0);
        device const float* dw = b1 + c * 9u;
        float acc = b2[c];
        for (int kt = 0; kt < 3; ++kt) {
            int it = int(to * 2u) + kt - 2;
            if (it >= 0 && it < int(Ti)) {
                uint row = (c * Ti + uint(it)) * Fi;
                for (int kf = 0; kf < 3; ++kf) {
                    int if_ = int(fo * 2u) + kf - 2;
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
    // 2: Subsampler Pointwise Bias + SiLU + Layout Transpose
    // Grid: (T_out, F_out, 1), WG=256.
    // b0=pw_out [T_out*F_out, 256] F16, b1=pw_b [256] F32, b2=out F16.
    // pc: a2=T_out, a3=F_out, a4=final_flat.
    // -------------------------------------------------------------------------
    if (OP == NEM_OP_SUB_BIAS_SILU) {
        uint to = tgid.x;
        uint fo = tgid.y;
        uint To = pc.a2, Fo = pc.a3;
        uint c = tid;
        device const half* inp = reinterpret_cast<device const half*>(b0);
        half y = half(max(float(inp[(to * Fo + fo) * 256u + c]) + b1[c], 0.0f));
        device half* out_h = reinterpret_cast<device half*>(b2);
        if (pc.a4 == 0u) {
            out_h[(c * To + to) * Fo + fo] = y;
        } else {
            out_h[to * (256u * Fo) + c * Fo + fo] = y;
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 3: LayerNorm F32 -> F16 (or in-place F32 if a3!=0), with optional fused h += f1 * x_f16 (a1!=0)
    // Grid: (T, 1, 1), WG=256.
    // b0=h [T, D] F32, b1=w [D] F32, b2=b [D] F32, b3=out [T, D] F16 (or F32), b4=res_f16 [T, D] F16.
    // pc: a0=D, a1=add_res, a3=out_f32_inplace, f0=eps(1e-5), f1=res_scale.
    // -------------------------------------------------------------------------
    if (OP == NEM_OP_LAYERNORM_F16) {
        threadgroup float sm_s[8];
        threadgroup float sm_sq[8];
        uint t = tgid.x;
        uint D = pc.a0;
        device float* x = b0 + t * D;
        float s = 0.0f, sq = 0.0f;
        if (pc.a1 != 0u) {
            device const half* rh = reinterpret_cast<device const half*>(b4) + t * D;
            for (uint i = tid; i < D; i += 256u) {
                float v = x[i] + pc.f1 * float(rh[i]);
                x[i] = v;
                s += v;
                sq = fma(v, v, sq);
            }
        } else {
            for (uint i = tid; i < D; i += 256u) {
                float v = x[i];
                s += v;
                sq = fma(v, v, sq);
            }
        }
        s = simd_sum(s);
        sq = simd_sum(sq);
        if (lane == 0u) { sm_s[sg] = s; sm_sq[sg] = sq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean = ((sm_s[0]+sm_s[1]) + (sm_s[2]+sm_s[3]) + (sm_s[4]+sm_s[5]) + (sm_s[6]+sm_s[7])) / float(D);
        float var = ((sm_sq[0]+sm_sq[1]) + (sm_sq[2]+sm_sq[3]) + (sm_sq[4]+sm_sq[5]) + (sm_sq[6]+sm_sq[7])) / float(D) - mean * mean;
        float inv_std = rsqrt(max(var, 0.0f) + pc.f0);
        if (pc.a3 != 0u) {
            for (uint i = tid; i < D; i += 256u) {
                x[i] = (x[i] - mean) * inv_std * b1[i] + b2[i];
            }
        } else {
            device half* out_h = reinterpret_cast<device half*>(b3) + t * D;
            for (uint i = tid; i < D; i += 256u) {
                out_h[i] = half((x[i] - mean) * inv_std * b1[i] + b2[i]);
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 4: In-place SiLU on F16 buffer [T, I]
    // Grid: (ceil(I / 256), T, 1), WG=256. b0=x [T, I] F16. pc: a0=I.
    // -------------------------------------------------------------------------
    if (OP == NEM_OP_SILU_F16) {
        uint i = tgid.x * 256u + tid;
        uint t = tgid.y;
        uint I = pc.a0;
        if (i < I) {
            device half* xh = reinterpret_cast<device half*>(b0) + t * I;
            xh[i] = half(silu_f(float(xh[i])));
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 5: Residual Add / Overwrite with optional bias: h[t, d] = (a3 ? 0 : h) + f0 * (float(x_f16) + (a2 ? bias : 0))
    // Grid: (ceil(D / 256), T, 1), WG=256. b0=h F32, b1=x F16, b2=bias F32.
    // -------------------------------------------------------------------------
    if (OP == NEM_OP_RES_ADD_F16) {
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
    // 6: Causal Conformer Conv: GLU(pw1_out) -> Causal Depthwise Conv1D (k=9, left_pad=8, right_pad=0) -> F32
    // Grid: (D, 1, 1), WG=256. Supports T <= 512.
    // b0=pw1_out [T, 2*D] F16, b1=dw_w [D, 9] F32, b2=out [T, D] F32. pc: a0=T, a1=D.
    // -------------------------------------------------------------------------
    if (OP == NEM_OP_CONV_GLU_CAUSAL) {
        threadgroup float sh_glu[520]; // 8 left pad + up to 512 frames
        uint c = tgid.x;
        uint T = pc.a0, D = pc.a1;
        device const half* pw1 = reinterpret_cast<device const half*>(b0);
        if (tid < 8u) sh_glu[tid] = 0.0f;
        for (uint t = tid; t < T; t += 256u) {
            float a = float(pw1[t * (2u * D) + c]);
            float b = float(pw1[t * (2u * D) + D + c]);
            sh_glu[8u + t] = a / (1.0f + exp(-b));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const float* w = b1 + c * 9u;
        float w0=w[0], w1=w[1], w2=w[2], w3=w[3], w4=w[4], w5=w[5], w6=w[6], w7=w[7], w8=w[8];
        for (uint t = tid; t < T; t += 256u) {
            float s = 0.0f;
            s = fma(w0, sh_glu[t + 0u], s);
            s = fma(w1, sh_glu[t + 1u], s);
            s = fma(w2, sh_glu[t + 2u], s);
            s = fma(w3, sh_glu[t + 3u], s);
            s = fma(w4, sh_glu[t + 4u], s);
            s = fma(w5, sh_glu[t + 5u], s);
            s = fma(w6, sh_glu[t + 6u], s);
            s = fma(w7, sh_glu[t + 7u], s);
            s = fma(w8, sh_glu[t + 8u], s);
            b2[t * D + c] = s;
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 7: LayerNorm + SiLU: [T, D] F32 -> [T, D] F16 (for Conformer Conv norm + SiLU)
    // Grid: (T, 1, 1), WG=256. b0=in F32, b1=w F32, b2=b F32, b3=out F16. pc: a0=D, f0=eps.
    // -------------------------------------------------------------------------
    if (OP == NEM_OP_LN_SILU_F16) {
        threadgroup float sm_s[8];
        threadgroup float sm_sq[8];
        uint t = tgid.x;
        uint D = pc.a0;
        device const float* x = b0 + t * D;
        float s = 0.0f, sq = 0.0f;
        for (uint i = tid; i < D; i += 256u) {
            float v = x[i];
            s += v;
            sq = fma(v, v, sq);
        }
        s = simd_sum(s); sq = simd_sum(sq);
        if (lane == 0u) { sm_s[sg] = s; sm_sq[sg] = sq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean = ((sm_s[0]+sm_s[1]) + (sm_s[2]+sm_s[3]) + (sm_s[4]+sm_s[5]) + (sm_s[6]+sm_s[7])) / float(D);
        float var = ((sm_sq[0]+sm_sq[1]) + (sm_sq[2]+sm_sq[3]) + (sm_sq[4]+sm_sq[5]) + (sm_sq[6]+sm_sq[7])) / float(D) - mean * mean;
        float inv_std = rsqrt(max(var, 0.0f) + pc.f0);
        device half* out_h = reinterpret_cast<device half*>(b3) + t * D;
        for (uint i = tid; i < D; i += 256u) {
            float ln = (x[i] - mean) * inv_std * b1[i] + b2[i];
            out_h[i] = half(silu_f(ln));
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 8: Transformer-XL Relative-Position Chunked Sliding-Window Attention (Dh = 128, H = 8)
    // Grid: (T, H, 1), WG=128 (4 simdgroups split the <=60 attended keys in parallel!).
    // b0=qkv [T, 3*D] F16, b1=rel_k [2*T-1, D] F16, b2=bias_u [H, 128] F32, b3=bias_v [H, 128] F32, b4=out [T, D] F16.
    // pc: a0=T, a1=H(8), a2=chunk_size(right_ctx+1), a3=left_chunks(left_ctx/chunk_size), f0=scale(1/sqrt(128)).
    // -------------------------------------------------------------------------
    if (OP == NEM_OP_REL_ATTN) {
        threadgroup float sh_m[4];
        threadgroup float sh_l[4];
        threadgroup float sh_o[4 * 128];
        uint t = tgid.x;
        uint h = tgid.y;
        uint T = pc.a0;
        uint D = pc.a1 * 128u;
        uint csz = pc.a2;
        uint lchunks = pc.a3;
        uint rel_center = pc.a4; // (lchunks + 1) * csz - 1 (= 59 for sw=57, lookahead=3!)

        // Exact chunked_limited mask bounds: kv_chunk in [q_chunk - lchunks, q_chunk]
        uint q_chunk = t / csz;
        uint kv_start = (q_chunk > lchunks) ? ((q_chunk - lchunks) * csz) : 0u;
        uint kv_end = min(T, (q_chunk + 1u) * csz); // exclusive

        uint hb4 = (h * 128u) >> 2u;
        uint d4_stride = D >> 2u;
        device const half4* qkv4 = reinterpret_cast<device const half4*>(b0);
        device const half4* rel_k4 = reinterpret_cast<device const half4*>(b1);
        device const float4* bu4 = reinterpret_cast<device const float4*>(b2) + hb4;
        device const float4* bv4 = reinterpret_cast<device const float4*>(b3) + hb4;

        // Contiguous half4 per lane (lane * 4 .. lane * 4 + 3): 4x fewer memory ops, 100% coalesced!
        float4 q4 = float4(qkv4[t * (3u * d4_stride) + hb4 + lane]);
        float4 qu = (q4 + bu4[lane]) * pc.f0;
        float4 qv = (q4 + bv4[lane]) * pc.f0;

        float m_cur = -3.4e38f;
        float l_cur = 0.0f;
        float4 o4 = float4(0.0f);
        for (uint p = kv_start + sg; p < kv_end; p += 4u) {
            float4 k4 = float4(qkv4[p * (3u * d4_stride) + d4_stride + hb4 + lane]);
            float4 v4 = float4(qkv4[p * (3u * d4_stride) + 2u * d4_stride + hb4 + lane]);
            uint rel_idx = rel_center + p - t;
            float4 r4 = float4(rel_k4[rel_idx * d4_stride + hb4 + lane]);
            float score = simd_sum(dot(qu, k4) + dot(qv, r4));
            float m_new = max(m_cur, score);
            float a = exp(m_cur - m_new);
            float w = exp(score - m_new);
            l_cur = l_cur * a + w;
            m_cur = m_new;
            o4 = o4 * a + w * v4;
        }
        if (lane == 0u) { sh_m[sg] = m_cur; sh_l[sg] = l_cur; }
        reinterpret_cast<threadgroup float4*>(sh_o)[sg * 32u + lane] = o4;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float gm = max(max(sh_m[0], sh_m[1]), max(sh_m[2], sh_m[3]));
            float w0 = exp(sh_m[0] - gm), w1 = exp(sh_m[1] - gm), w2 = exp(sh_m[2] - gm), w3 = exp(sh_m[3] - gm);
            float inv_l = 1.0f / (sh_l[0]*w0 + sh_l[1]*w1 + sh_l[2]*w2 + sh_l[3]*w3);
            threadgroup const float4* sho4 = reinterpret_cast<threadgroup const float4*>(sh_o);
            float4 res = (sho4[0*32u + lane]*w0 + sho4[1*32u + lane]*w1 + sho4[2*32u + lane]*w2 + sho4[3*32u + lane]*w3) * inv_l;
            reinterpret_cast<device half4*>(b4)[t * d4_stride + hb4 + lane] = half4(res);
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 9: Add bias (+ optional ReLU if a1!=0) in-place on [T, D] F16
    // Grid: (ceil(D / 256), T, 1), WG=256. b0=x F16, b1=bias F32. pc: a0=D, a1=relu.
    // -------------------------------------------------------------------------
    if (OP == NEM_OP_BIAS_RELU_F16) {
        uint i = tgid.x * 256u + tid;
        uint t = tgid.y;
        uint D = pc.a0;
        if (i < D) {
            device half* xh = reinterpret_cast<device half*>(b0) + t * D;
            float v = float(xh[i]) + b1[i];
            if (pc.a1 != 0u) v = max(v, 0.0f);
            xh[i] = half(v);
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 10: Convert [T, D] F16 + bias F32 -> [T, D] F32 (for final encoder_projector output)
    // Grid: (ceil(D / 256), T, 1), WG=256. b0=in F16, b1=bias F32, b2=out F32. pc: a0=D.
    // -------------------------------------------------------------------------
    if (OP == NEM_OP_BIAS_F32) {
        uint i = tgid.x * 256u + tid;
        uint t = tgid.y;
        uint D = pc.a0;
        if (i < D) {
            device const half* xh = reinterpret_cast<device const half*>(b0);
            b2[t * D + i] = float(xh[t * D + i]) + b1[i];
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 11: Fused Batched RNN-T Joint Head (F16 weight, K=1..8 frames at once -> 8x weight reuse!)
    // Grid: (ceil(V / 8), 1, 1), WG=256 (8 rows/WG).
    // b0=W [V, 640] F16, b1=bias [V] F32, b2=enc_all [T_enc, 640] F32,
    // b3=dec_u [640] F32, b4=logits [K, V] F32, b5=state [4] u32 (t0=state[0], k_cnt=state[1]).
    // pc: a0=V(13088), a1=D(640).
    // -------------------------------------------------------------------------
    if (OP == NEM_OP_JOINT_HEAD_F16) {
        threadgroup half sh_j[8 * 640]; // 10.2 KiB SLM (up to 8 frames!)
        uint V = pc.a0, D = pc.a1;
        uint t0 = reinterpret_cast<device const uint*>(b5)[0];
        uint K  = reinterpret_cast<device const uint*>(b5)[1];
        for (uint k = 0u; k < K; ++k) {
            device const float* enc_k = b2 + (t0 + k) * D;
            for (uint i = tid; i < D; i += 256u) {
                sh_j[k * 640u + i] = half(max(enc_k[i] + b3[i], 0.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint row = tgid.x * 8u + sg;
        if (row < V) {
            device const half4* w4 = reinterpret_cast<device const half4*>(b0) + row * (D >> 2u);
            uint d4 = D >> 2u;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint i = lane; i < d4; i += 32u) {
                float4 wv = float4(w4[i]);
                for (uint k = 0u; k < K; ++k) {
                    float4 jv = float4(reinterpret_cast<threadgroup const half4*>(sh_j + k * 640u)[i]);
                    acc[k] = fma(wv.x, jv.x, acc[k]);
                    acc[k] = fma(wv.y, jv.y, acc[k]);
                    acc[k] = fma(wv.z, jv.z, acc[k]);
                    acc[k] = fma(wv.w, jv.w, acc[k]);
                }
            }
            float bias = b1[row];
            for (uint k = 0u; k < K; ++k) {
                float v = simd_sum(acc[k]);
                if (lane == 0u) b4[k * V + row] = v + bias;
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 12: Batched Joint Argmax: [K, V] -> out_tok[0..K]
    // Grid: (8, 1, 1), WG=256 (1 WG per batch frame k < K).
    // b0=logits [K, V] F32, b1=out_tok [8] u32, b2=state [4] u32 (K=state[1]). pc: a0=V.
    // -------------------------------------------------------------------------
    if (OP == NEM_OP_JOINT_ARGMAX) {
        threadgroup float sm_v[8];
        threadgroup uint  sm_i[8];
        uint k = tgid.x;
        uint K = reinterpret_cast<device const uint*>(b2)[1];
        if (k >= K) return;
        uint V = pc.a0;
        device const float* row = b0 + k * V;
        float best_v = -3.4e38f;
        uint  best_i = 0u;
        for (uint i = tid; i < V; i += 256u) {
            float v = row[i];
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
            reinterpret_cast<device uint*>(b1)[k] = gi;
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 13: LSTM Gates GEMV (F16 W_ih + W_hh concatenated [4*D, 2*D] -> gates [4*D] F32)
    // Grid: (ceil(4*D / 8), 1, 1), WG=256 (8 rows/WG).
    // b0=W_both [4*D, 2*D] F16 (row = [w_ih[D], w_hh[D]]), b1=bias [4*D] F32,
    // b2=inp [D] F32 (or embed[tok] when a2!=0), b3=h_prev [D] F32, b4=gates [4*D] F32, b5=tok_state [4] u32.
    // pc: a0=D(640), a1=4*D(2560), a2=from_embed.
    // -------------------------------------------------------------------------
    if (OP == NEM_OP_LSTM_GATES_F16) {
        threadgroup float sh_ih[1280]; // [inp[640], h_prev[640]]
        uint D = pc.a0;
        uint N = pc.a1;
        if (pc.a2 != 0u) {
            uint tok = reinterpret_cast<device const uint*>(b5)[0];
            device const half* emb = reinterpret_cast<device const half*>(b2) + tok * D;
            for (uint i = tid; i < D; i += 256u) {
                sh_ih[i] = float(emb[i]);
                sh_ih[D + i] = b3[i];
            }
        } else {
            for (uint i = tid; i < D; i += 256u) {
                sh_ih[i] = b2[i];
                sh_ih[D + i] = b3[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint row = tgid.x * 8u + sg;
        if (row < N) {
            uint k4 = (2u * D) >> 2u;
            device const half4* w4 = reinterpret_cast<device const half4*>(b0) + row * k4;
            threadgroup const float4* x4 = reinterpret_cast<threadgroup const float4*>(sh_ih);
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
            if (lane == 0u) b4[row] = acc + b1[row];
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 14: LSTM State Update (i, f, g, o) -> h_new, c_new
    // Grid: (ceil(D / 256), 1, 1), WG=256.
    // b0=gates [4*D] F32, b1=h [D] F32 (in/out), b2=c [D] F32 (in/out). pc: a0=D(640).
    // -------------------------------------------------------------------------
    if (OP == NEM_OP_LSTM_UPDATE) {
        uint j = tgid.x * 256u + tid;
        uint D = pc.a0;
        if (j < D) {
            float gi = 1.0f / (1.0f + exp(-b0[j]));
            float gf = 1.0f / (1.0f + exp(-b0[D + j]));
            float gg = tanh(b0[2u * D + j]);
            float go = 1.0f / (1.0f + exp(-b0[3u * D + j]));
            float c_new = fma(gf, b2[j], gi * gg);
            b2[j] = c_new;
            b1[j] = go * tanh(c_new);
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 15: Decoder Projector GEMV (F16 [D, D] + bias -> dec_out [D] F32)
    // Grid: (ceil(D / 8), 1, 1), WG=256.
    // b0=W [D, D] F16, b1=bias [D] F32, b2=h_last [D] F32, b3=dec_out [D] F32. pc: a0=D(640).
    // -------------------------------------------------------------------------
    if (OP == NEM_OP_DEC_PROJ_F16) {
        threadgroup float sh_h[640];
        uint D = pc.a0;
        for (uint i = tid; i < D; i += 256u) sh_h[i] = b2[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint row = tgid.x * 8u + sg;
        if (row < D) {
            uint d4 = D >> 2u;
            device const half4* w4 = reinterpret_cast<device const half4*>(b0) + row * d4;
            threadgroup const float4* h4 = reinterpret_cast<threadgroup const float4*>(sh_h);
            float acc = 0.0f;
            for (uint i = lane; i < d4; i += 32u) {
                float4 wv = float4(w4[i]);
                float4 hv = h4[i];
                acc = fma(wv.x, hv.x, acc);
                acc = fma(wv.y, hv.y, acc);
                acc = fma(wv.z, hv.z, acc);
                acc = fma(wv.w, hv.w, acc);
            }
            acc = simd_sum(acc);
            if (lane == 0u) b3[row] = acc + b1[row];
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 16: Mamba-2 SSM Single-Token Decode Step for `nemotron_h` (`NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`)
    //     64 heads, headdim=64, ssm_state_size=128 (or general H, P, N_state).
    // Grid: (n_heads, 1, 1), WG=64 (1 thread per p in 0..headdim; loops over n_state in registers!).
    // b0=x_conv [H, P] F32 (post-SiLU conv1d output), b1=B [G, N_state] F32, b2=C [G, N_state] F32,
    // b3=dt_A_D [H*3] F32 (packed: dt[H], A_log_neg_exp_ready A[H], D[H]),
    // b4=ssm_state [H, P, N_state] F32 (in/out), b5=out [H, P] F32.
    // pc: a0=H(64), a1=P(64), a2=N_state(128), a3=n_groups(8).
    // -------------------------------------------------------------------------
    if (OP == NEM_OP_MAMBA2_STEP) {
        uint h = tgid.x;
        uint p = tid;
        uint H = pc.a0, P = pc.a1, N = pc.a2, G = pc.a3;
        if (h >= H || p >= P) return;
        uint g = h / (H / G);
        float dt = b3[h];
        float A  = b3[H + h];      // negative decay rate A = -exp(A_log)
        float D_skip = b3[2u * H + h];
        float dA = exp(dt * A);
        float xp = b0[h * P + p];
        device const float* Bp = b1 + g * N;
        device const float* Cp = b2 + g * N;
        device float* st = b4 + (h * P + p) * N;
        float y = D_skip * xp;
        for (uint n = 0u; n < N; ++n) {
            float s = fma(dA, st[n], (dt * Bp[n]) * xp);
            st[n] = s;
            y = fma(s, Cp[n], y);
        }
        b5[h * P + p] = y;
        return;
    }

    // -------------------------------------------------------------------------
    // 17: Batched RNN-T Joint Head (Q4_1 weight: 5.2 MB instead of 16.8 MB F16 -> 3.2x less DRAM!)
    // Grid: (ceil(V / 8), 1, 1), WG=256 (8 rows/WG; nb = 640/32 = 20 blocks, lane < 20 active per sg).
    // b0=codes [V, 20, 16B] uint4, b1=params [V, 20] half2(d,m), b2=bias [V] F32,
    // b3=enc_all [T_enc, 640] F32, b4=dec_u [640] F32, b5=logits [K, V] F32, b6=state [4] u32.
    // pc: a0=V(13088), a1=D(640).
    // -------------------------------------------------------------------------
    if (OP == NEM_OP_JOINT_HEAD_Q4_1) {
        threadgroup half  sh_j[4 * 640]; // 5.1 KiB SLM (2x occupancy!)
        threadgroup float sh_js[4 * 20];
        uint V = pc.a0, D = pc.a1;
        uint nb = D >> 5u; // 20
        uint t0 = reinterpret_cast<device const uint*>(b6)[0];
        uint K  = reinterpret_cast<device const uint*>(b6)[1];
        for (uint k = 0u; k < K; ++k) {
            device const float* enc_k = b3 + (t0 + k) * D;
            for (uint b = sg; b < nb; b += 8u) {
                float v = max(enc_k[b * 32u + lane] + b4[b * 32u + lane], 0.0f);
                sh_j[k * 640u + b * 32u + lane] = half(v);
                float bs = simd_sum(v);
                if (lane == 0u) sh_js[k * 20u + b] = bs;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint row = tgid.x * 8u + sg;
        if (row < V) {
            device const uint4* c0 = reinterpret_cast<device const uint4*>(b0) + row * nb;
            device const half2* p0 = reinterpret_cast<device const half2*>(b1) + row * nb;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (lane < nb) {
                uint4 q = c0[lane];
                half2 dm = p0[lane];
                half4 q0 = half4(as_type<uchar4>(q.x & 0x0F0F0F0Fu));
                half4 q1 = half4(as_type<uchar4>(q.y & 0x0F0F0F0Fu));
                half4 q2 = half4(as_type<uchar4>(q.z & 0x0F0F0F0Fu));
                half4 q3 = half4(as_type<uchar4>(q.w & 0x0F0F0F0Fu));
                half4 q4 = half4(as_type<uchar4>((q.x >> 4u) & 0x0F0F0F0Fu));
                half4 q5 = half4(as_type<uchar4>((q.y >> 4u) & 0x0F0F0F0Fu));
                half4 q6 = half4(as_type<uchar4>((q.z >> 4u) & 0x0F0F0F0Fu));
                half4 q7 = half4(as_type<uchar4>((q.w >> 4u) & 0x0F0F0F0Fu));
                for (uint k = 0u; k < K; ++k) {
                    threadgroup const half4* jh4 = reinterpret_cast<threadgroup const half4*>(sh_j + k * 640u + lane * 32u);
                    half hsum = dot(q0, jh4[0]) + dot(q1, jh4[1]) + dot(q2, jh4[2]) + dot(q3, jh4[3])
                              + dot(q4, jh4[4]) + dot(q5, jh4[5]) + dot(q6, jh4[6]) + dot(q7, jh4[7]);
                    acc[k] = fma(float(hsum), float(dm.x), sh_js[k * 20u + lane] * float(dm.y));
                }
            }
            float bias = b2[row];
            for (uint k = 0u; k < K; ++k) {
                float v = simd_sum(acc[k]);
                if (lane == 0u) b5[k * V + row] = v + bias;
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 18: LSTM Gates GEMV (Q4_1 weight: 4.1 MB instead of 13.1 MB F16 -> 3.2x less DRAM!)
    // Grid: (ceil(4*D / 16), 1, 1), WG=256 (8 sgs x 2 rows = 16 rows/WG; nb = 1280/32 = 40 blocks).
    // b0=codes [4*D, 40, 16B] uint4, b1=params [4*D, 40] half2(d,m), b2=bias [4*D] F32,
    // b3=inp [D] F32 (or embed F16 when a2!=0), b4=h_prev [D] F32, b5=gates [4*D] F32, b6=tok_state [4] u32.
    // pc: a0=D(640), a1=4*D(2560), a2=from_embed.
    // -------------------------------------------------------------------------
    if (OP == NEM_OP_LSTM_GATES_Q4_1) {
        threadgroup half  sh_x[1280];
        threadgroup float sh_xs[40];
        uint D = pc.a0, N = pc.a1;
        uint nb = (2u * D) >> 5u; // 40
        if (pc.a2 != 0u) {
            uint tok = reinterpret_cast<device const uint*>(b6)[0];
            device const half* emb = reinterpret_cast<device const half*>(b3) + tok * D;
            for (uint b = sg; b < nb; b += 8u) {
                uint idx = b * 32u + lane;
                float v = (idx < D) ? float(emb[idx]) : b4[idx - D];
                sh_x[idx] = half(v);
                float bs = simd_sum(v);
                if (lane == 0u) sh_xs[b] = bs;
            }
        } else {
            for (uint b = sg; b < nb; b += 8u) {
                uint idx = b * 32u + lane;
                float v = (idx < D) ? b3[idx] : b4[idx - D];
                sh_x[idx] = half(v);
                float bs = simd_sum(v);
                if (lane == 0u) sh_xs[b] = bs;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint row0 = (tgid.x * 8u + sg) * 2u;
        if (row0 >= N) return;
        bool has1 = (row0 + 1u < N);
        device const uint4* c0 = reinterpret_cast<device const uint4*>(b0) + row0 * nb;
        device const half2* p0 = reinterpret_cast<device const half2*>(b1) + row0 * nb;
        device const uint4* c1 = has1 ? (c0 + nb) : c0;
        device const half2* p1 = has1 ? (p0 + nb) : p0;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint b = lane; b < nb; b += 32u) {
            threadgroup const half4* xh4 = reinterpret_cast<threadgroup const half4*>(sh_x + b * 32u);
            half4 x0 = xh4[0], x1 = xh4[1], x2 = xh4[2], x3 = xh4[3];
            half4 x4 = xh4[4], x5 = xh4[5], x6 = xh4[6], x7 = xh4[7];
            float xs = sh_xs[b];
            uint4 q0 = c0[b]; half2 dm0 = p0[b];
            half h0 = dot(half4(as_type<uchar4>(q0.x & 0x0F0F0F0Fu)), x0)
                    + dot(half4(as_type<uchar4>(q0.y & 0x0F0F0F0Fu)), x1)
                    + dot(half4(as_type<uchar4>(q0.z & 0x0F0F0F0Fu)), x2)
                    + dot(half4(as_type<uchar4>(q0.w & 0x0F0F0F0Fu)), x3)
                    + dot(half4(as_type<uchar4>((q0.x >> 4u) & 0x0F0F0F0Fu)), x4)
                    + dot(half4(as_type<uchar4>((q0.y >> 4u) & 0x0F0F0F0Fu)), x5)
                    + dot(half4(as_type<uchar4>((q0.z >> 4u) & 0x0F0F0F0Fu)), x6)
                    + dot(half4(as_type<uchar4>((q0.w >> 4u) & 0x0F0F0F0Fu)), x7);
            acc0 = fma(float(h0), float(dm0.x), fma(xs, float(dm0.y), acc0));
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
                acc1 = fma(float(h1), float(dm1.x), fma(xs, float(dm1.y), acc1));
            }
        }
        acc0 = simd_sum(acc0);
        if (lane == 0u) b5[row0] = acc0 + b2[row0];
        if (has1) {
            acc1 = simd_sum(acc1);
            if (lane == 0u) b5[row0 + 1u] = acc1 + b2[row0 + 1u];
        }
        return;
    }
}
