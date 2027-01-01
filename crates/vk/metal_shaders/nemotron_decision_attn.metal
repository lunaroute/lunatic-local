// LMTL_SLOTS: 0, 1, 2, 3, 4
// LMTL_PUSH: 30
// Native Apple Silicon Metal Bidirectional Segment FlashAttention-2
// for Nemotron 3.5 Decision 8B (`HD=128, BR=32`) and Perplexity `pplx-decider-v4` (`HD=256, BR=16`).
// - M1–M4 (Apple7..9): `simdgroup_matrix<half/float, 8, 8>`
// - M5+   (Apple10+):  Metal 4 `mpp::tensor_ops::matmul2d` Neural Accelerator (NAX) path
// Grid: (max_q_tiles, n_head / HEAD_GROUP, n_segs), WG = N_SG_M * N_SG_D * HEAD_GROUP simdgroups of 32
// lanes (256 threads for the stock tiles, 384 for the paired tile), BC=32.
// SPEC_0 (id=0): HD (multiple of 16, default 128).
// SPEC_1 (id=1): BR, query rows of one head a threadgroup covers (32 for HD<=128, 16 for HD==256;
//                keeps threadgroup memory < 32 KiB).
// SPEC_4 (id=4): HEAD_GROUP, heads a threadgroup covers (default 1). 2 pairs two heads that share a
//                key-value head: the keys and values are staged once for both, and with BR=24 and
//                384 threads the threadgroup memory is 31,680 bytes (the stock 32-row tile with two
//                heads would need 39,424, over the 32 KiB limit of Apple7 to Apple9).
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#if (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define HAS_MPP_MATMUL 1
#else
#define HAS_MPP_MATMUL 0
#endif
#if defined(LUNATIC_HAS_NAX) && LUNATIC_HAS_NAX && HAS_MPP_MATMUL
#define USE_M5_NAX 1
#else
#define USE_M5_NAX 0
#endif
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 128u
#endif
#ifndef SPEC_1
#define SPEC_1 32u
#endif
#ifndef SPEC_4
#define SPEC_4 1u
#endif

constexpr constant uint HD   = SPEC_0;
constexpr constant uint BR   = SPEC_1;
constexpr constant uint HEAD_GROUP = SPEC_4;
constexpr constant uint ROWS = BR * HEAD_GROUP;
constexpr constant uint HD2  = HD >> 1u;
constexpr constant uint SD   = HD2 + 2u;
constexpr constant uint SDH  = SD * 2u;
constexpr constant uint SC   = 18u;
constexpr constant uint SCH  = 36u;
constexpr constant uint SCF  = 34u;
constexpr constant uint KS_Q = HD >> 3u;
constexpr constant uint N_SG_M = BR >> 3u;
constexpr constant uint N_SG_D = 8u / N_SG_M;
constexpr constant uint SGS = N_SG_M * N_SG_D * HEAD_GROUP; // 8 simdgroups a head
constexpr constant uint D_SLICE = HD / N_SG_D;
constexpr constant uint D_TILES = D_SLICE >> 3u;
constexpr constant uint C_TILES = 4u / N_SG_D;
constexpr constant uint RR_PER_SG = ROWS / SGS;
constexpr constant uint SH_KV_SZ = (32u * SD > 512u) ? (32u * SD) : 512u;

struct Pc {
    uint n_head;
    uint n_kv;
    uint n_segs;
    uint pad;
    float scale;
};

kernel void main0(
    device const uint* b0u [[buffer(0)]],
    device const uint* b1u [[buffer(1)]],
    device const uint* b2u [[buffer(2)]],
    device uint*       b3u [[buffer(3)]],
    device const uint* b4u [[buffer(4)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup half2 sh_q[ROWS * SD];
    threadgroup half2 sh_kv[SH_KV_SZ];
    threadgroup float sh_s[ROWS * SCF];
    threadgroup half2 sh_p[ROWS * SC];
    threadgroup float sh_m[ROWS];
    threadgroup float sh_l[ROWS];
    threadgroup float sh_alpha[ROWS];

    threadgroup half* sh_qh  = reinterpret_cast<threadgroup half*>(sh_q);
    threadgroup half* sh_kvh = reinterpret_cast<threadgroup half*>(sh_kv);
    threadgroup half* sh_ph  = reinterpret_cast<threadgroup half*>(sh_p);

    uint q_blk   = tgid.x;
    uint h       = tgid.y * HEAD_GROUP;
    uint seg_idx = tgid.z;
    if (seg_idx >= pc.n_segs || h >= pc.n_head) { return; }

    uint seg_off = seg_idx * 8u;
    uint seg_q_start = b4u[seg_off + 0u];
    uint seg_q_end   = b4u[seg_off + 1u];
    uint q_start = seg_q_start + q_blk * BR;
    if (q_start >= seg_q_end) { return; }
    uint q_len = min(BR, seg_q_end - q_start);
    uint kvh = h / (pc.n_head / pc.n_kv);

    for (uint r = sg; r < ROWS; r += SGS) {
        uint dst = r * SD;
        uint row = r % BR;
        if (row < q_len) {
            uint base = ((q_start + row) * pc.n_head + h + r / BR) * HD2;
            for (uint col2 = lane; col2 < HD2; col2 += 32u) {
                half2 qv = as_type<half2>(b0u[base + col2]);
                sh_q[dst + col2] = half2(float2(qv) * pc.scale);
            }
        } else {
            for (uint col2 = lane; col2 < HD2; col2 += 32u) {
                sh_q[dst + col2] = half2(0.0h);
            }
        }
    }
    if (tid < ROWS) {
        sh_m[tid] = -3.4e38f;
        sh_l[tid] = 0.0f;
        sh_alpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#if USE_M5_NAX && ((BR == 32u && HD == 128u) || (BR == 16u && HD == 256u))
    // M5+ Metal 4 NAX path:
    // Both (BR=32, HD=128) and (BR=16, HD=256) partition [BR, HD] into EXACTLY 8 simdgroups of 16x32!
    constexpr constant uint NAX_M_SLICES = BR / 16u;  // 2 for BR=32, 1 for BR=16
    uint nax_m = sg % NAX_M_SLICES;
    uint nax_d = sg / NAX_M_SLICES;                   // 0..3 for HD=128, 0..7 for HD=256
    uint nax_r0 = nax_m * 16u;
    uint nax_d0 = nax_d * 32u;

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        16, 8, int(HD), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroup> op_qk;

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, false, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroup> op_pv;

    auto tP_proto = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        sh_ph, dextents<int32_t, 2>(32, 16), array<int32_t, 2>{1, int(SCH)}
    );
    auto tV_proto = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        sh_kvh, dextents<int32_t, 2>(32, 32), array<int32_t, 2>{1, int(SDH)}
    );
    auto o_acc = op_pv.get_destination_cooperative_tensor<decltype(tP_proto), decltype(tV_proto), float>();
    #pragma unroll
    for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
        if (o_acc.is_valid_element(i)) { o_acc[i] = 0.0f; }
    }

    for (uint span = 0u; span < 2u; ++span) {
        uint ks_beg = b4u[seg_off + 2u + span * 2u];
        uint ks_end = b4u[seg_off + 3u + span * 2u];
        for (uint k_start = ks_beg; k_start < ks_end; k_start += 32u) {
            uint k_len = min(32u, ks_end - k_start);

            for (uint c = sg; c < 32u; c += 8u) {
                uint dst = c * SD;
                if (c < k_len) {
                    uint k_base = ((k_start + c) * pc.n_kv + kvh) * HD2;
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

            if (nax_d < 4u) {
                uint c0 = nax_d * 8u;
                auto tQ = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
                    sh_qh + nax_r0 * SDH, dextents<int32_t, 2>(int(HD), 16), array<int32_t, 2>{1, int(SDH)}
                );
                auto tK = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
                    sh_kvh + c0 * SDH, dextents<int32_t, 2>(int(HD), 8), array<int32_t, 2>{1, int(SDH)}
                );
                auto tS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
                    sh_s + nax_r0 * SCF + c0, dextents<int32_t, 2>(8, 16), array<int32_t, 2>{1, int(SCF)}
                );
                op_qk.run(tQ, tK, tS);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint rr = 0u; rr < RR_PER_SG; ++rr) {
                uint r = sg * RR_PER_SG + rr;
                bool keep = (r < q_len) && (lane < k_len);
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
                    uint v_base = ((k_start + c) * pc.n_kv + kvh) * HD2;
                    for (uint col2 = lane; col2 < HD2; col2 += 32u) {
                        sh_kv[dst + col2] = as_type<half2>(b2u[v_base + col2]);
                    }
                } else {
                    for (uint col2 = lane; col2 < HD2; col2 += 32u) {
                        sh_kv[dst + col2] = half2(0.0h);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto tP = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
                sh_ph + nax_r0 * SCH, dextents<int32_t, 2>(32, 16), array<int32_t, 2>{1, int(SCH)}
            );
            auto tV = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
                sh_kvh + nax_d0, dextents<int32_t, 2>(32, 32), array<int32_t, 2>{1, int(SDH)}
            );
            auto o_blk = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
            op_pv.run(tP, tV, o_blk);
            #pragma unroll
            for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
                if (o_acc.is_valid_element(i)) {
                    auto coords = o_acc.get_multidimensional_index(i);
                    uint r = nax_r0 + uint(coords[1]);
                    o_acc[i] = fma(o_acc[i], sh_alpha[r], o_blk[i]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    device half* b3h = reinterpret_cast<device half*>(b3u);
    #pragma unroll
    for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
        if (o_acc.is_valid_element(i)) {
            auto coords = o_acc.get_multidimensional_index(i);
            uint d = nax_d0 + uint(coords[0]);
            uint r = nax_r0 + uint(coords[1]);
            if (r < q_len) {
                float inv_l = (sh_l[r] > 0.0f) ? (1.0f / sh_l[r]) : 0.0f;
                b3h[((q_start + r) * pc.n_head + h) * HD + d] = half(o_acc[i] * inv_l);
            }
        }
    }
    return;
#endif

    uint sg_m = sg % N_SG_M;
    uint sg_d = (sg / N_SG_M) % N_SG_D;
    uint h_slot = sg / (N_SG_M * N_SG_D);
    uint r0 = h_slot * BR + sg_m * 8u;
    uint d0 = sg_d * D_SLICE;

    simdgroup_float8x8 o_reg[D_TILES];
    #pragma unroll
    for (uint j = 0u; j < D_TILES; ++j) {
        o_reg[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint span = 0u; span < 2u; ++span) {
        uint ks_beg = b4u[seg_off + 2u + span * 2u];
        uint ks_end = b4u[seg_off + 3u + span * 2u];
        for (uint k_start = ks_beg; k_start < ks_end; k_start += 32u) {
            uint k_len = min(32u, ks_end - k_start);

            for (uint c = sg; c < 32u; c += SGS) {
                uint dst = c * SD;
                if (c < k_len) {
                    uint k_base = ((k_start + c) * pc.n_kv + kvh) * HD2;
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
                uint c0 = sg_d * (C_TILES * 8u);
                simdgroup_float8x8 s_tile[C_TILES];
                #pragma unroll
                for (uint ct = 0u; ct < C_TILES; ++ct) {
                    s_tile[ct] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
                #pragma unroll
                for (uint ks = 0u; ks < KS_Q; ++ks) {
                    simdgroup_half8x8 ma;
                    simdgroup_load(ma, sh_qh + r0 * SDH + ks * 8u, SDH, ulong2(0, 0), false);
                    #pragma unroll
                    for (uint ct = 0u; ct < C_TILES; ++ct) {
                        simdgroup_half8x8 mb;
                        simdgroup_load(mb, sh_kvh + (c0 + ct * 8u) * SDH + ks * 8u, SDH, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(s_tile[ct], ma, mb, s_tile[ct]);
                    }
                }
                #pragma unroll
                for (uint ct = 0u; ct < C_TILES; ++ct) {
                    simdgroup_store(s_tile[ct], sh_s + r0 * SCF + c0 + ct * 8u, SCF, ulong2(0, 0), false);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint rr = 0u; rr < RR_PER_SG; ++rr) {
                uint r = sg * RR_PER_SG + rr;
                bool keep = (r % BR < q_len) && (lane < k_len);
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

            for (uint c = sg; c < 32u; c += SGS) {
                uint dst = c * SD;
                if (c < k_len) {
                    uint v_base = ((k_start + c) * pc.n_kv + kvh) * HD2;
                    for (uint col2 = lane; col2 < HD2; col2 += 32u) {
                        sh_kv[dst + col2] = as_type<half2>(b2u[v_base + col2]);
                    }
                } else {
                    for (uint col2 = lane; col2 < HD2; col2 += 32u) {
                        sh_kv[dst + col2] = half2(0.0h);
                    }
                }
            }
            if (tid < ROWS * 8u) {
                uint blk_m = tid >> 6u;
                uint sub64 = tid & 63u;
                uint dr = sub64 >> 3u, dc = sub64 & 7u;
                sh_s[tid] = (dr == dc) ? sh_alpha[blk_m * 8u + dr] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 dmat;
            simdgroup_load(dmat, sh_s + (r0 / 8u) * 64u, 8u, ulong2(0, 0), false);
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
        if (r % BR < q_len) {
            uint tok = q_start + r % BR;
            float inv_l = (sh_l[r] > 0.0f) ? (1.0f / sh_l[r]) : 0.0f;
            float v0 = sg_stg[r_sub * 8u + p2 * 2u + 0u] * inv_l;
            float v1 = sg_stg[r_sub * 8u + p2 * 2u + 1u] * inv_l;
            uint col2 = (d0 + j * 8u + p2 * 2u) >> 1u;
            b3u[(tok * pc.n_head + h + h_slot) * HD2 + col2] = as_type<uint>(half2(half(v0), half(v1)));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
