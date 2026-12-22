// LMTL_SLOTS: 0,1,2,3,4,5,6
// LMTL_PUSH: 30
// Native Apple Silicon Metal kernels for Nemotron-3-Diarization (Streaming Sortformer).
// The encoder also uses whisper_ops.metal (LayerNorm, FlashAttention, im2col) and qwen4_mm (GEMM).
#include <metal_stdlib>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 0u
#endif

constexpr constant uint OP = SPEC_0;

constexpr constant uint DIAR_OP_GATHER_LN         = 0u;
constexpr constant uint DIAR_OP_QKV_ROPE_SPLIT    = 1u;
constexpr constant uint DIAR_OP_BIAS_GELU_ERF_F16 = 2u;
constexpr constant uint DIAR_OP_BIAS_ACT_F16      = 3u;
constexpr constant uint DIAR_OP_HEAD_OUT          = 4u;
constexpr constant uint DIAR_OP_LN_SPLITK         = 5u;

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

// Abramowitz-Stegun 7.1.26 erf (max abs error < 1.5e-7), as in vit_ops.metal: Metal has no erf.
inline float erf_approx(float x) {
    float s = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = abs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    return s * (1.0f - poly * exp(-ax * ax));
}

inline float gelu_erf(float x) {
    return 0.5f * x * (1.0f + erf_approx(x * 0.7071067811865475f));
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
    // 0: Gather rows (src[t] >= 0: embeds row, -1: silence_embeds) -> LayerNorm -> residual h F32.
    // Two-pass mean / variance in F32 (simd_sum + threadgroup partials).
    // Grid: (L, 1, 1), WG=128 (4 simdgroups).
    // b0=embeds [n_enc, D] F32, b1=silence [D] F32, b2=src [L] I32, b3=ln_w [D] F32, b4=ln_b [D] F32,
    // b5=h [L, D] F32. pc: a0=L, a1=D (multiple of 4), f0=eps.
    // -------------------------------------------------------------------------
    if (OP == DIAR_OP_GATHER_LN) {
        constexpr uint WG = 128u;
        threadgroup float sm[WG / 32u];
        uint t = tgid.x;
        if (t >= pc.a0) { return; }
        uint D = pc.a1;
        uint D4 = D >> 2u;
        int s = reinterpret_cast<device const int*>(b2)[t];
        device const float4* x4 = (s >= 0)
            ? reinterpret_cast<device const float4*>(b0) + uint(s) * D4
            : reinterpret_cast<device const float4*>(b1);
        float sum = 0.0f;
        for (uint i = tid; i < D4; i += WG) {
            float4 v = x4[i];
            sum += (v.x + v.y) + (v.z + v.w);
        }
        sum = simd_sum(sum);
        if (lane == 0u) { sm[sg] = sum; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean = ((sm[0] + sm[1]) + (sm[2] + sm[3])) / float(D);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sq = 0.0f;
        for (uint i = tid; i < D4; i += WG) {
            float4 d = x4[i] - mean;
            sq = fma(d.x, d.x, fma(d.y, d.y, fma(d.z, d.z, fma(d.w, d.w, sq))));
        }
        sq = simd_sum(sq);
        if (lane == 0u) { sm[sg] = sq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float var = ((sm[0] + sm[1]) + (sm[2] + sm[3])) / float(D);
        float inv_std = precise::rsqrt(var + pc.f0);
        device const float4* w4 = reinterpret_cast<device const float4*>(b3);
        device const float4* bb4 = reinterpret_cast<device const float4*>(b4);
        device float4* h4 = reinterpret_cast<device float4*>(b5) + t * D4;
        for (uint i = tid; i < D4; i += WG) {
            h4[i] = (x4[i] - mean) * inv_std * w4[i] + bb4[i];
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 1: QKV split [L, 3*H*Dh] F16 -> Q, K, V [H, L, Dh] F16 with rotate-half RoPE on Q and K.
    // out[i] = x[i]*cos_i - x[i+Dh/2]*sin_i, out[i+Dh/2] = x[i+Dh/2]*cos_i + x[i]*sin_i (i < Dh/2),
    // position of row t is t. Same output layout as whisper op 4 (ENC_QKV_BIAS_SPLIT).
    // Grid: (L, 1, 1), WG=256.
    // b0=qkv [L, 3*H*Dh] F16, b1=rope [max_L, Dh/2] float2 (cos, sin), b2=Q, b3=K, b4=V.
    // pc: a0=L, a1=H, a2=Dh (multiple of 4).
    // -------------------------------------------------------------------------
    if (OP == DIAR_OP_QKV_ROPE_SPLIT) {
        constexpr uint WG = 256u;
        uint t = tgid.x;
        uint L = pc.a0, H = pc.a1, Dh = pc.a2;
        if (t >= L) { return; }
        uint hd = Dh >> 1u;
        uint D = H * Dh;
        device const half* row = reinterpret_cast<device const half*>(b0) + t * (3u * D);
        device const float2* tab = reinterpret_cast<device const float2*>(b1) + t * hd;
        device half* qo = reinterpret_cast<device half*>(b2);
        device half* ko = reinterpret_cast<device half*>(b3);
        for (uint j = tid; j < H * hd; j += WG) {
            uint h = j / hd;
            uint i = j - h * hd;
            float2 cs = tab[i];
            uint src = h * Dh + i;
            uint o = (h * L + t) * Dh + i;
            float q1 = float(row[src]), q2 = float(row[src + hd]);
            qo[o]      = half(q1 * cs.x - q2 * cs.y);
            qo[o + hd] = half(q2 * cs.x + q1 * cs.y);
            float k1 = float(row[D + src]), k2 = float(row[D + src + hd]);
            ko[o]      = half(k1 * cs.x - k2 * cs.y);
            ko[o + hd] = half(k2 * cs.x + k1 * cs.y);
        }
        uint D4 = D >> 2u, Dh4 = Dh >> 2u;
        device const half4* v_in = reinterpret_cast<device const half4*>(row + 2u * D);
        device half4* vo4 = reinterpret_cast<device half4*>(b4);
        for (uint i4 = tid; i4 < D4; i4 += WG) {
            uint h = i4 / Dh4;
            uint d4 = i4 - h * Dh4;
            vo4[(h * L + t) * Dh4 + d4] = v_in[i4];
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 2: In-place half4 bias + exact (erf) GELU: x[r, i] = gelu_erf(x[r, i] + bias[i]).
    // Grid: (ceil(D/4 / 256), rows, 1), WG=256. b0=x [rows, D] F16, b1=bias [D] F32.
    // pc: a0=D (multiple of 4), a1=rows.
    // -------------------------------------------------------------------------
    if (OP == DIAR_OP_BIAS_GELU_ERF_F16) {
        uint i4 = tgid.x * 256u + tid;
        uint r = tgid.y;
        uint D4 = pc.a0 >> 2u;
        if (i4 < D4 && r < pc.a1) {
            device half4* xh4 = reinterpret_cast<device half4*>(b0) + r * D4;
            device const float4* bb4 = reinterpret_cast<device const float4*>(b1);
            float4 v = float4(xh4[i4]) + bb4[i4];
            xh4[i4] = half4(gelu_erf(v.x), gelu_erf(v.y), gelu_erf(v.z), gelu_erf(v.w));
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 3: In-place half4 bias (+ ReLU when a2 = 1): x[r, i] = act(x[r, i] + bias[i]).
    // Grid: (ceil(cols/4 / 256), rows, 1), WG=256. b0=x [rows, cols] F16, b1=bias [cols] F32.
    // pc: a0=cols (multiple of 4), a1=rows, a2=relu.
    // -------------------------------------------------------------------------
    if (OP == DIAR_OP_BIAS_ACT_F16) {
        uint i4 = tgid.x * 256u + tid;
        uint r = tgid.y;
        uint C4 = pc.a0 >> 2u;
        if (i4 < C4 && r < pc.a1) {
            device half4* xh4 = reinterpret_cast<device half4*>(b0) + r * C4;
            device const float4* bb4 = reinterpret_cast<device const float4*>(b1);
            float4 v = float4(xh4[i4]) + bb4[i4];
            if (pc.a2 == 1u) { v = max(v, 0.0f); }
            xh4[i4] = half4(v);
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 4: Head tail for encoder frame t: simdgroup s takes sub-frame row r = 8t + s,
    // logits10[r, j] = out_b[j] + sum_k relu(dense[r, k] + dense_b[k]) * out_w[j, k] (8 speakers),
    // probs80[t, j] = mean_s sigmoid(logits10[8t + s, j]).
    // Grid: (L, 1, 1), WG=256 (8 simdgroups = 8 sub-frames).
    // b0=dense [8L, Hd] F16, b1=dense_b [Hd] F32, b2=out_w [8, Hd] F32, b3=out_b [8] F32,
    // b4=logits10 [8L, 8] F32, b5=probs80 [L, 8] F32. pc: a0=L, a1=Hd.
    // -------------------------------------------------------------------------
    if (OP == DIAR_OP_HEAD_OUT) {
        constexpr uint NS = 8u;
        threadgroup float sm_p[NS * NS];
        uint t = tgid.x;
        if (t >= pc.a0) { return; }
        uint Hd = pc.a1;
        uint r = t * NS + sg;
        device const half* x = reinterpret_cast<device const half*>(b0) + r * Hd;
        float acc[NS];
        for (uint j = 0u; j < NS; ++j) { acc[j] = 0.0f; }
        for (uint k = lane; k < Hd; k += 32u) {
            float v = max(float(x[k]) + b1[k], 0.0f);
            for (uint j = 0u; j < NS; ++j) { acc[j] = fma(v, b2[j * Hd + k], acc[j]); }
        }
        for (uint j = 0u; j < NS; ++j) { acc[j] = simd_sum(acc[j]); }
        if (lane == 0u) {
            for (uint j = 0u; j < NS; ++j) {
                float lg = acc[j] + b3[j];
                b4[r * NS + j] = lg;
                sm_p[sg * NS + j] = 1.0f / (1.0f + exp(-lg));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < NS) {
            float p = 0.0f;
            for (uint s = 0u; s < NS; ++s) { p += sm_p[s * NS + tid]; }
            b5[t * NS + tid] = p * 0.125f;
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 5: Encoder LayerNorm F32 -> F16 with the residual add of a split-K GEMM's f32 partial sums:
    // h[t] += (sum_s part[s, t]) + bias (when S > 0), then out[t] = half(LN(h[t])). The statistics
    // and the normalisation are those of whisper_ops.metal op 3 line for line (with S = 0 the output
    // is bit-identical to it); the partials are added in f32 instead of first being rounded to f16.
    // Grid: (T, 1, 1), WG=256.
    // b0=h [T, D] F32 (in/out), b1=ln_w [D] F32, b2=ln_b [D] F32, b3=out [T, D] F16,
    // b4=part [S, T, D] F32, b5=bias [D] F32. pc: a0=D (multiple of 4), a1=S (0-4), a2=T, f0=eps.
    // -------------------------------------------------------------------------
    if (OP == DIAR_OP_LN_SPLITK) {
        threadgroup float sm_s[8];
        threadgroup float sm_sq[8];
        uint t = tgid.x;
        uint D = pc.a0;
        uint D4 = D >> 2u;
        uint S = pc.a1;
        device float4* x4 = reinterpret_cast<device float4*>(b0) + t * D4;
        float s = 0.0f, sq = 0.0f;
        if (S != 0u) {
            device const float4* p4 = reinterpret_cast<device const float4*>(b4) + t * D4;
            uint slice4 = pc.a2 * D4;
            device const float4* rb4 = reinterpret_cast<device const float4*>(b5);
            for (uint i = tid; i < D4; i += 256u) {
                float4 r = p4[i];
                for (uint k = 1u; k < S; ++k) { r += p4[k * slice4 + i]; }
                float4 v = x4[i] + r + rb4[i];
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
}
