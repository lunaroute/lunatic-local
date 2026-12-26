// LMTL_SLOTS: 0,1,2,3,4,5,6
// LMTL_PUSH: 30
// Native Apple Silicon Metal kernels for Nemotron 3.5 Transcribe PEE audio encoder & speaker fusion.
// Bindings and push constants match `crates/vk/shaders/nemotron_pee_ops.comp` (`kernels::nemotron_pee`).
#include <metal_stdlib>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 0u
#endif

constexpr constant uint OP = SPEC_0;

constexpr constant uint PEE_OP_QKV_NORM_ROPE     = 0u;
constexpr constant uint PEE_OP_FUSE_INPLACE_F16  = 1u;
constexpr constant uint PEE_OP_F16_BIAS_TO_F32   = 2u;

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
    // 0: QKV split + optional per-head Q/K LayerNorm + NeoX partial half-split RoPE.
    // b0=qkv f16 [T, 3D], b1=qk_ln f32 [4*Dh] (q_w, q_b, k_w, k_b; dummy if a4=0),
    // b2=Q, b3=K, b4=V f16 [H, T, Dh], b5=rope table f32 [T, rot/2, 2].
    // pc: a0=T, a1=H, a2=Dh (<=128), a3=rot, a4=has_qk_norm, f0=eps.
    // Grid: (T, H, 1), WG=128 (4 simdgroups).
    // -------------------------------------------------------------------------
    if (OP == PEE_OP_QKV_NORM_ROPE) {
        threadgroup float sm_s[4];
        threadgroup float sm_sq[4];
        threadgroup float s_q[128];
        threadgroup float s_k[128];

        uint T = pc.a0, H = pc.a1, Dh = pc.a2, rot = pc.a3;
        uint D = H * Dh;
        uint t = tgid.x, h = tgid.y;
        device const half* h0 = reinterpret_cast<device const half*>(b0);
        device half* h2 = reinterpret_cast<device half*>(b2);
        device half* h3 = reinterpret_cast<device half*>(b3);
        device half* h4 = reinterpret_cast<device half*>(b4);

        float qv = 0.0f, kv = 0.0f;
        uint hd = h * Dh + tid;
        if (tid < Dh) {
            uint row = t * 3u * D;
            qv = float(h0[row + hd]);
            kv = float(h0[row + D + hd]);
            h4[(h * T + t) * Dh + tid] = h0[row + 2u * D + hd];
        }
        if (pc.a4 != 0u) {
            float qs = simd_sum(qv);
            float qsq = simd_sum(qv * qv);
            if (lane == 0u) { sm_s[sg] = qs; sm_sq[sg] = qsq; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float qm = ((sm_s[0] + sm_s[1]) + (sm_s[2] + sm_s[3])) / float(Dh);
            float qvar = ((sm_sq[0] + sm_sq[1]) + (sm_sq[2] + sm_sq[3])) / float(Dh) - qm * qm;
            float qis = precise::rsqrt(max(0.0f, qvar) + pc.f0);
            if (tid < Dh) { qv = (qv - qm) * qis * b1[tid] + b1[Dh + tid]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float ks = simd_sum(kv);
            float ksq = simd_sum(kv * kv);
            if (lane == 0u) { sm_s[sg] = ks; sm_sq[sg] = ksq; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float km = ((sm_s[0] + sm_s[1]) + (sm_s[2] + sm_s[3])) / float(Dh);
            float kvar = ((sm_sq[0] + sm_sq[1]) + (sm_sq[2] + sm_sq[3])) / float(Dh) - km * km;
            float kis = precise::rsqrt(max(0.0f, kvar) + pc.f0);
            if (tid < Dh) { kv = (kv - km) * kis * b1[2u * Dh + tid] + b1[3u * Dh + tid]; }
        }
        if (tid < Dh) {
            s_q[tid] = qv;
            s_k[tid] = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < Dh) {
            float qo = s_q[tid], ko = s_k[tid];
            if (tid < rot) {
                uint half_r = rot >> 1u;
                uint j = (tid < half_r) ? tid : (tid - half_r);
                uint ri = (t * half_r + j) * 2u;
                float co = b5[ri], si = b5[ri + 1u];
                if (tid < half_r) {
                    qo = qo * co - s_q[tid + half_r] * si;
                    ko = ko * co - s_k[tid + half_r] * si;
                } else {
                    qo = s_q[j] * si + qo * co;
                    ko = s_k[j] * si + ko * co;
                }
            }
            uint dst = (h * T + t) * Dh + tid;
            h2[dst] = half(qo);
            h3[dst] = half(ko);
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 1: PEE speaker fusion, in place on ASR output.
    // b0=spk_logits f16 [8T, n_spk], b1=p24 f32 [24] (spk_bias[8], diar_norm_w[8], diar_norm_b[8]),
    // b2=diar_kernel f32 [n_spk, D], b3=asr_ln_w f32 [D], b4=asr_ln_b f32 [D], b5=asr_out f16 [T, D].
    // pc: a0=T_mel, a1=D, a2=n_spk, f0=threshold, f1=eps. Grid: (T, 1, 1), WG=256 (8 simdgroups).
    // -------------------------------------------------------------------------
    if (OP == PEE_OP_FUSE_INPLACE_F16) {
        threadgroup float s_spk[8];
        threadgroup float sm_s[8];
        threadgroup float sm_sq[8];

        uint T_mel = pc.a0, D = pc.a1, n_spk = pc.a2;
        uint t = tgid.x;
        device const half* h0 = reinterpret_cast<device const half*>(b0);
        device half* h5 = reinterpret_cast<device half*>(b5);

        if (tid < 8u) {
            float sb = b1[tid];
            float num = 0.0f, den = 0.0f;
            for (uint k = 0u; k < 8u; ++k) {
                uint mf = t * 8u + k;
                if (mf < T_mel) {
                    float logit = float(h0[mf * n_spk + tid]) + sb;
                    num += 1.0f / (1.0f + exp(-logit));
                    den += 1.0f;
                }
            }
            float p80 = (den > 0.0f) ? (num / den) : 0.0f;
            s_spk[tid] = (p80 > pc.f0) ? 1.0f : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float s = 0.0f, sq = 0.0f;
            for (uint j = 0u; j < 8u; ++j) {
                float v = s_spk[j];
                s += v;
                sq += v * v;
            }
            float m = s * 0.125f;
            float inv = precise::rsqrt(max(0.0f, sq * 0.125f - m * m) + pc.f1);
            for (uint j = 0u; j < 8u; ++j) {
                s_spk[j] = (s_spk[j] - m) * inv * b1[8u + j] + b1[16u + j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s = 0.0f, sq = 0.0f;
        for (uint i = tid; i < D; i += 256u) {
            float v = float(h5[t * D + i]);
            s += v;
            sq = fma(v, v, sq);
        }
        s = simd_sum(s);
        sq = simd_sum(sq);
        if (lane == 0u) { sm_s[sg] = s; sm_sq[sg] = sq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean = ((sm_s[0] + sm_s[1]) + (sm_s[2] + sm_s[3]) + (sm_s[4] + sm_s[5]) + (sm_s[6] + sm_s[7])) / float(D);
        float var = ((sm_sq[0] + sm_sq[1]) + (sm_sq[2] + sm_sq[3]) + (sm_sq[4] + sm_sq[5]) + (sm_sq[6] + sm_sq[7])) / float(D) - mean * mean;
        float inv = precise::rsqrt(max(0.0f, var) + pc.f1);
        for (uint i = tid; i < D; i += 256u) {
            float v = (float(h5[t * D + i]) - mean) * inv * b3[i] + b4[i];
            float inf = 0.0f;
            for (uint sp = 0u; sp < n_spk; ++sp) {
                inf = fma(s_spk[sp], b2[sp * D + i], inf);
            }
            h5[t * D + i] = half(v + inf);
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 2: F16 + F32 bias -> F32 conversion.
    // b0=in f16 [T, D], b1=bias f32 [D], b2=out f32 [T, D].
    // pc: a0=D. Grid: (ceil(D/256), T, 1), WG=256.
    // -------------------------------------------------------------------------
    if (OP == PEE_OP_F16_BIAS_TO_F32) {
        uint idx = tgid.x * 256u + tid;
        uint D = pc.a0;
        if (idx < D) {
            b2[tgid.y * D + idx] = float(reinterpret_cast<device const half*>(b0)[tgid.y * D + idx]) + b1[idx];
        }
        return;
    }
}
