// LMTL_SLOTS: 0, 1, 2, 3, 4
// LMTL_PUSH: 30
// Native Apple Silicon Metal NoPE GQA Attention for Nemotron 3 / 3.5 Hybrid:
// - SPEC_1 == 0: Split-K Decode Attention (F16 KV, M >= 1, NoPE)
// - SPEC_1 == 1: Split-K Reduce -> F32 [M, n_head, HD]
// - SPEC_1 == 2: Causal NoPE FlashAttention-2 Prefill + Segmented `eval_logits_batch`
// SPEC_0 (id=0): HD (multiple of 16, 64 or 128).
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 128u
#endif
#ifndef SPEC_1
#define SPEC_1 0u
#endif

constexpr constant uint HD      = SPEC_0;
constexpr constant uint OP      = SPEC_1;
constexpr constant uint HD2     = HD >> 1u;
constexpr constant uint SD      = HD2 + 2u;
constexpr constant uint SDH     = SD * 2u;
constexpr constant uint SC      = 18u;
constexpr constant uint SCH     = 36u;
constexpr constant uint SCF     = 34u;
constexpr constant uint KS_Q    = HD >> 3u;
constexpr constant uint D_TILES = (HD >> 1u) >> 3u;
constexpr constant uint SH_KV_SZ = (32u * SD > 512u) ? (32u * SD) : 512u;

struct Pc {
    uint layer_slot;
    uint kv_len;
    uint n_head;
    uint n_kv;
    uint n_segs_or_m;
    uint split_k;
    float scale;
};

inline float warp_max(float v) {
    v = max(v, simd_shuffle_xor(v, 16u));
    v = max(v, simd_shuffle_xor(v, 8u));
    v = max(v, simd_shuffle_xor(v, 4u));
    v = max(v, simd_shuffle_xor(v, 2u));
    v = max(v, simd_shuffle_xor(v, 1u));
    return v;
}

inline float warp_sum(float v) {
    v += simd_shuffle_xor(v, 16u);
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

kernel void main0(
    device float* b0f [[buffer(0)]],
    device float* b1f [[buffer(1)]],
    device float* b2f [[buffer(2)]],
    device float* b3f [[buffer(3)]],
    device float* b4f [[buffer(4)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    device const uint* b0u = reinterpret_cast<device const uint*>(b0f);
    device const uint* b1u = reinterpret_cast<device const uint*>(b1f);
    device uint*       b2u = reinterpret_cast<device uint*>(b2f);
    device const uint* b3u = reinterpret_cast<device const uint*>(b3f);
    device const uint* b4u = reinterpret_cast<device const uint*>(b4f);

    if (OP == 0u) {
        // Split-K Decode Attention: grid = (split_k, n_kv, M), WG=256 (8 warps parallelize K).
        // b0f=Q [M, n_head, HD], b1u=kv_cache, b2f=part_o [split_k, M, n_head, HD],
        // b3f=part_ml [split_k, M, n_head, 2], b4u=frame [pos0].
        threadgroup float sh_q[HD];
        threadgroup float sh_o[8u * HD];
        threadgroup float sh_m[8];
        threadgroup float sh_l[8];

        uint sk_id = tgid.x;
        uint kvh = tgid.y;
        uint m_idx = tgid.z;
        uint pos0 = b4u[0];
        uint q_pos = pos0 + m_idx;
        uint total_k = q_pos + 1u;
        uint per_sk = (total_k + pc.split_k - 1u) / pc.split_k;
        uint k_beg = sk_id * per_sk;
        uint k_end = min((sk_id + 1u) * per_sk, total_k);

        uint gqa = pc.n_head / pc.n_kv;
        uint h0 = kvh * gqa;
        uint slot_u32 = 2u * pc.n_kv * HD2;
        uint kv_layer_base = pc.layer_slot * pc.kv_len * slot_u32;

        for (uint g = 0u; g < gqa; ++g) {
            uint h = h0 + g;
            if (k_beg >= k_end) {
                if (tid == 0u) {
                    uint ml_off = ((sk_id * pc.n_segs_or_m + m_idx) * pc.n_head + h) * 2u;
                    b3f[ml_off + 0u] = -3.4e38f;
                    b3f[ml_off + 1u] = 0.0f;
                }
                continue;
            }
            for (uint d = tid; d < HD; d += 256u) {
                sh_q[d] = b0f[(m_idx * pc.n_head + h) * HD + d] * pc.scale;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float m_loc = -3.4e38f;
            float l_loc = 0.0f;
            float o_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f }; // HD <= 128 across 32 lanes => 4 dims/lane

            for (uint kp = k_beg + sg; kp < k_end; kp += 8u) {
                uint k_base = kv_layer_base + kp * slot_u32 + kvh * HD2;
                float dot = 0.0f;
                #pragma unroll
                for (uint k2 = 0u; k2 < 2u; ++k2) {
                    uint p = k2 * 32u + lane;
                    if (p < HD2) {
                        float2 kv = float2(as_type<half2>(b1u[k_base + p]));
                        dot = fma(kv.x, sh_q[p * 2u + 0u], dot);
                        dot = fma(kv.y, sh_q[p * 2u + 1u], dot);
                    }
                }
                float s = warp_sum(dot);
                float m_new = max(m_loc, s);
                float alpha = (m_loc > -1e30f) ? exp(m_loc - m_new) : 0.0f;
                float w = exp(s - m_new);
                l_loc = l_loc * alpha + w;
                m_loc = m_new;

                uint v_base = kv_layer_base + kp * slot_u32 + (pc.n_kv + kvh) * HD2;
                #pragma unroll
                for (uint k2 = 0u; k2 < 2u; ++k2) {
                    uint p = k2 * 32u + lane;
                    if (p < HD2) {
                        float2 vv = float2(as_type<half2>(b1u[v_base + p]));
                        o_acc[k2 * 2u + 0u] = fma(w, vv.x, o_acc[k2 * 2u + 0u] * alpha);
                        o_acc[k2 * 2u + 1u] = fma(w, vv.y, o_acc[k2 * 2u + 1u] * alpha);
                    }
                }
            }

            if (lane == 0u) {
                sh_m[sg] = m_loc;
                sh_l[sg] = l_loc;
            }
            for (uint k2 = 0u; k2 < 2u; ++k2) {
                uint p = k2 * 32u + lane;
                if (p < HD2) {
                    sh_o[sg * HD + p * 2u + 0u] = o_acc[k2 * 2u + 0u];
                    sh_o[sg * HD + p * 2u + 1u] = o_acc[k2 * 2u + 1u];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < HD) {
                float gm = -3.4e38f;
                for (uint w = 0u; w < 8u; ++w) { gm = max(gm, sh_m[w]); }
                float gl = 0.0f;
                float go = 0.0f;
                for (uint w = 0u; w < 8u; ++w) {
                    if (sh_l[w] > 0.0f) {
                        float sc = exp(sh_m[w] - gm);
                        gl += sh_l[w] * sc;
                        go += sh_o[w * HD + tid] * sc;
                    }
                }
                uint out_off = ((sk_id * pc.n_segs_or_m + m_idx) * pc.n_head + h) * HD + tid;
                b2f[out_off] = (gl > 0.0f) ? (go / gl) : 0.0f;
                if (tid == 0u) {
                    uint ml_off = ((sk_id * pc.n_segs_or_m + m_idx) * pc.n_head + h) * 2u;
                    b3f[ml_off + 0u] = gm;
                    b3f[ml_off + 1u] = gl;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    if (OP == 1u) {
        // Split-K Reduce: grid = (n_head, M, 1), WG=256.
        // b0f=part_o, b1f=part_ml, b2f=out_f32 [M, n_head, HD].
        uint h = tgid.x;
        uint m_idx = tgid.y;
        if (tid >= HD) { return; }
        float gm = -3.4e38f;
        for (uint sk = 0u; sk < pc.split_k; ++sk) {
            uint ml_off = ((sk * pc.n_segs_or_m + m_idx) * pc.n_head + h) * 2u;
            gm = max(gm, b1f[ml_off]);
        }
        float gl = 0.0f;
        float go = 0.0f;
        for (uint sk = 0u; sk < pc.split_k; ++sk) {
            uint ml_off = ((sk * pc.n_segs_or_m + m_idx) * pc.n_head + h) * 2u;
            float m_sk = b1f[ml_off + 0u];
            float l_sk = b1f[ml_off + 1u];
            if (l_sk > 0.0f) {
                float w = l_sk * exp(m_sk - gm);
                gl += w;
                uint o_off = ((sk * pc.n_segs_or_m + m_idx) * pc.n_head + h) * HD + tid;
                go += w * b0f[o_off];
            }
        }
        b2f[(m_idx * pc.n_head + h) * HD + tid] = (gl > 0.0f) ? (go / gl) : 0.0f;
        return;
    }

    // OP == 2: Causal NoPE FlashAttention-2 Prefill + Segmented `eval_logits_batch`
    // b0f=q_f32 [N, n_head, HD], b1u=kv_cache, b2u=out_f16 [N, n_head, HD/2], b3u=segs [n_segs, 8]
    threadgroup half2 sh_q[32u * SD];
    threadgroup half2 sh_kv[SH_KV_SZ];
    threadgroup float sh_s[32u * SCF];
    threadgroup half2 sh_p[32u * SC];
    threadgroup float sh_m[32];
    threadgroup float sh_l[32];
    threadgroup float sh_alpha[32];

    threadgroup half* sh_qh  = reinterpret_cast<threadgroup half*>(sh_q);
    threadgroup half* sh_kvh = reinterpret_cast<threadgroup half*>(sh_kv);
    threadgroup half* sh_ph  = reinterpret_cast<threadgroup half*>(sh_p);

    uint q_blk   = tgid.x;
    uint h       = tgid.y;
    uint seg_idx = tgid.z;
    if (seg_idx >= pc.n_segs_or_m || h >= pc.n_head) { return; }

    uint seg_off     = seg_idx * 8u;
    uint seg_q_start = b3u[seg_off + 0u];
    uint seg_q_end   = b3u[seg_off + 1u];
    uint q_start     = seg_q_start + q_blk * 32u;
    if (q_start >= seg_q_end) { return; }
    uint q_len = min(32u, seg_q_end - q_start);
    uint kvh   = h / (pc.n_head / pc.n_kv);
    uint pos0    = b3u[seg_off + 6u];
    uint ks1_beg = b3u[seg_off + 4u];

    uint slot_u32 = 2u * pc.n_kv * HD2;
    uint kv_layer_base = pc.layer_slot * pc.kv_len * slot_u32;

    for (uint r = sg; r < 32u; r += 8u) {
        uint dst = r * SD;
        if (r < q_len) {
            uint base = ((q_start + r) * pc.n_head + h) * HD;
            for (uint col2 = lane; col2 < HD2; col2 += 32u) {
                float2 qv = float2(b0f[base + col2 * 2u], b0f[base + col2 * 2u + 1u]) * pc.scale;
                sh_q[dst + col2] = half2(qv);
            }
        } else {
            for (uint col2 = lane; col2 < HD2; col2 += 32u) {
                sh_q[dst + col2] = half2(0.0h);
            }
        }
    }
    if (tid < 32u) {
        sh_m[tid] = -3.4e38f;
        sh_l[tid] = 0.0f;
        sh_alpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_m = sg & 3u;
    uint sg_d = sg >> 2u;
    uint r0 = sg_m * 8u;
    uint d0 = sg_d * (HD >> 1u);

    simdgroup_float8x8 o_reg[D_TILES];
    #pragma unroll
    for (uint j = 0u; j < D_TILES; ++j) {
        o_reg[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint max_causal_k = ks1_beg + (q_start - seg_q_start) + q_len - 1u;

    for (uint span = 0u; span < 2u; ++span) {
        uint ks_beg = b3u[seg_off + 2u + span * 2u];
        uint ks_end = b3u[seg_off + 3u + span * 2u];
        if (span == 1u) {
            ks_end = min(ks_end, max_causal_k + 1u);
        }
        for (uint k_start = ks_beg; k_start < ks_end; k_start += 32u) {
            uint k_len = min(32u, ks_end - k_start);

            for (uint c = sg; c < 32u; c += 8u) {
                uint dst = c * SD;
                if (c < k_len) {
                    uint k_base = kv_layer_base + (k_start + c) * slot_u32 + kvh * HD2;
                    for (uint col2 = lane; col2 < HD2; col2 += 32u) {
                        sh_kv[dst + col2] = as_type<half2>(b1u[k_base + col2]);
                    }
                } else {
                    for (uint col2 = lane; col2 < HD2; col2 += 32u) {
                        sh_kv[dst + col2] = half2(0.0h);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            {
                uint c0 = sg_d * 16u;
                simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                #pragma unroll
                for (uint ks = 0u; ks < KS_Q; ++ks) {
                    simdgroup_half8x8 ma, mb0, mb1;
                    simdgroup_load(ma,  sh_qh + r0 * SDH + ks * 8u,         SDH, ulong2(0, 0), false);
                    simdgroup_load(mb0, sh_kvh + (c0 + 0u) * SDH + ks * 8u, SDH, ulong2(0, 0), true);
                    simdgroup_load(mb1, sh_kvh + (c0 + 8u) * SDH + ks * 8u, SDH, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s0, ma, mb0, s0);
                    simdgroup_multiply_accumulate(s1, ma, mb1, s1);
                }
                simdgroup_store(s0, sh_s + r0 * SCF + c0 + 0u, SCF, ulong2(0, 0), false);
                simdgroup_store(s1, sh_s + r0 * SCF + c0 + 8u, SCF, ulong2(0, 0), false);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint rr = 0u; rr < 4u; ++rr) {
                uint r = sg * 4u + rr;
                uint k_abs = k_start + lane;
                bool causal_ok = (span == 0u) || (k_abs <= ks1_beg + (q_start - seg_q_start) + r);
                bool keep = (r < q_len) && (lane < k_len) && causal_ok;
                uint sb = r * SCF;
                float s = keep ? sh_s[sb + lane] : -3.4e38f;
                float m_blk = simd_max(s);
                float m_old = sh_m[r];
                if (m_blk > -1e30f) {
                    float m_new = max(m_old, m_blk);
                    float alpha = (m_old > -1e30f) ? exp(m_old - m_new) : 0.0f;
                    float p = (s > -1e30f) ? exp(s - m_new) : 0.0f;
                    float l_blk = simd_sum(p);
                    sh_ph[r * SCH + lane] = half(p);
                    if (lane == 0u) {
                        sh_alpha[r] = alpha;
                        sh_l[r] = sh_l[r] * alpha + l_blk;
                        sh_m[r] = m_new;
                    }
                } else {
                    sh_ph[r * SCH + lane] = 0.0h;
                    if (lane == 0u) { sh_alpha[r] = 1.0f; }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint c = sg; c < 32u; c += 8u) {
                uint dst = c * SD;
                if (c < k_len) {
                    uint v_base = kv_layer_base + (k_start + c) * slot_u32 + (pc.n_kv + kvh) * HD2;
                    for (uint col2 = lane; col2 < HD2; col2 += 32u) {
                        sh_kv[dst + col2] = as_type<half2>(b1u[v_base + col2]);
                    }
                } else {
                    for (uint col2 = lane; col2 < HD2; col2 += 32u) {
                        sh_kv[dst + col2] = half2(0.0h);
                    }
                }
            }
            if (tid < 256u) {
                uint blk_m = tid >> 6u;
                uint sub64 = tid & 63u;
                uint dr = sub64 >> 3u, dc = sub64 & 7u;
                sh_s[tid] = (dr == dc) ? sh_alpha[blk_m * 8u + dr] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 dmat;
            simdgroup_load(dmat, sh_s + sg_m * 64u, 8u, ulong2(0, 0), false);
            #pragma unroll
            for (uint j = 0u; j < D_TILES; ++j) {
                simdgroup_multiply(o_reg[j], dmat, o_reg[j]);
            }
            #pragma unroll
            for (uint ks = 0u; ks < 4u; ++ks) {
                simdgroup_half8x8 ma;
                simdgroup_load(ma, sh_ph + r0 * SCH + ks * 8u, SCH, ulong2(0, 0), false);
                #pragma unroll
                for (uint j = 0u; j < D_TILES; ++j) {
                    simdgroup_half8x8 mb;
                    simdgroup_load(mb, sh_kvh + (ks * 8u) * SDH + d0 + j * 8u, SDH, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(o_reg[j], ma, mb, o_reg[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* sg_stg = reinterpret_cast<threadgroup float*>(sh_kv) + sg * 64u;
    #pragma unroll
    for (uint j = 0u; j < D_TILES; ++j) {
        simdgroup_store(o_reg[j], sg_stg, 8u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint r_sub = lane >> 2u;
        uint p2    = lane & 3u;
        uint r     = r0 + r_sub;
        if (r < q_len) {
            uint tok = q_start + r;
            float inv_l = (sh_l[r] > 0.0f) ? (1.0f / sh_l[r]) : 0.0f;
            float v0 = sg_stg[r_sub * 8u + p2 * 2u + 0u] * inv_l;
            float v1 = sg_stg[r_sub * 8u + p2 * 2u + 1u] * inv_l;
            uint col2 = (d0 + j * 8u + p2 * 2u) >> 1u;
            b2u[(tok * pc.n_head + h) * HD2 + col2] = as_type<uint>(half2(half(v0), half(v1)));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
