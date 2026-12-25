// LMTL_SLOTS: 0,1,2,3,4,5
// LMTL_PUSH: 30
// Native Apple Silicon Metal `simdgroup_matrix` 4-Query Union Gather Sparse FA2 (`qwen4_qsa_fa_sparse.metal`).
// 256 threads = 8 native 32-lane `simdgroup`s, BR=32 (4 queries x 8 GQA heads), BC=32 (two 16-row KV sub-tiles -> 30.6 KiB < 32 KiB!).
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 0u
#endif
constexpr constant uint KV_Q8 = SPEC_0;

struct Pc {
    uint layer;
    uint ctx;
    uint n_head;
    uint n_kv;
    uint n_tokens;
    uint top_blk;
    float scale;
};

constexpr constant uint BR  = 32u;
constexpr constant uint BC  = 32u;
constexpr constant uint HD  = 256u;
constexpr constant uint HD2 = 128u;
constexpr constant uint SD2 = 130u;
constexpr constant uint SDH = 260u;
constexpr constant uint SCH = 36u;
constexpr constant uint SCF = 34u;
constexpr constant uint UNION_STRIDE = 2049u;

inline void load_kv256_sg32(device const uint* kv_u, uint kb, uint dst_h2, uint lane32, threadgroup half2* sh_kv) {
#if SPEC_0 == 0u
    #pragma unroll
    for (uint p = 0u; p < 4u; ++p) {
        uint k2 = p * 32u + lane32;
        sh_kv[dst_h2 + k2] = as_type<half2>(kv_u[kb + k2]);
    }
#else
    uint sw = (lane32 < 4u) ? kv_u[kb + lane32] : 0u;
    half2 sc01 = as_type<half2>(simd_broadcast(sw, 0u));
    half2 sc23 = as_type<half2>(simd_broadcast(sw, 1u));
    half2 sc45 = as_type<half2>(simd_broadcast(sw, 2u));
    half2 sc67 = as_type<half2>(simd_broadcast(sw, 3u));
    uint grp0 = lane32 >> 3u;
    float d_lo = (grp0 == 0u) ? float(sc01.x) : (grp0 == 1u) ? float(sc01.y) : (grp0 == 2u) ? float(sc23.x) : float(sc23.y);
    float d_hi = (grp0 == 0u) ? float(sc45.x) : (grp0 == 1u) ? float(sc45.y) : (grp0 == 2u) ? float(sc67.x) : float(sc67.y);
    char4 c_lo = as_type<char4>(kv_u[kb + 4u + lane32]);
    char4 c_hi = as_type<char4>(kv_u[kb + 36u + lane32]);
    sh_kv[dst_h2 + lane32 * 2u + 0u]         = half2(float2(float(c_lo.x), float(c_lo.y)) * d_lo);
    sh_kv[dst_h2 + lane32 * 2u + 1u]         = half2(float2(float(c_lo.z), float(c_lo.w)) * d_lo);
    sh_kv[dst_h2 + (32u + lane32) * 2u + 0u] = half2(float2(float(c_hi.x), float(c_hi.y)) * d_hi);
    sh_kv[dst_h2 + (32u + lane32) * 2u + 1u] = half2(float2(float(c_hi.z), float(c_hi.w)) * d_hi);
#endif
}

kernel void main0(
    device const float* qb [[buffer(0)]],
    device const float* gb [[buffer(1)]],
    device const uint*  kv [[buffer(2)]],
    device uint*        ou [[buffer(3)]],
    device const uint*  fr [[buffer(4)]],
    device const uint*  ublks [[buffer(5)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    // 15.25 KiB total threadgroup SRAM (< 16 KiB -> unlocks 2 concurrent 256-thread WGs/core!)
    threadgroup half2 sh_kv16[16u * SD2];
    threadgroup float sh_s[BR * SCF];
    threadgroup half  sh_ph[BR * SCH];
    threadgroup float sh_m[BR];
    threadgroup float sh_l[BR];
    threadgroup float sh_alpha[BR];
    threadgroup uint  sh_kpos[BC];
    threadgroup uint  sh_kmask[BC];
    threadgroup uint  sh_need_rescale;

    threadgroup half*  sh_kvh  = reinterpret_cast<threadgroup half*>(sh_kv16);
    threadgroup float* sh_s_hi = reinterpret_cast<threadgroup float*>(sh_ph);

    uint g = tgid.x;
    uint y_idx = tgid.y; // [n_kv * q_blks]: each group handles up to 8 of the query heads sharing a KV head
    uint pos0 = fr[0];
    uint n_segs = ((fr[3] & 0x40000000u) != 0u) ? fr[5] : 0u;
    uint N = (pc.n_tokens > 0u) ? pc.n_tokens : (fr[3] & 0x0FFFFFFFu);
    uint seg_off = 0u;
    uint seg_len = N;
    uint seg_gbase = 0u;
    if (n_segs > 0u) {
        uint seg_idx = tgid.z;
        if (seg_idx >= n_segs) { return; }
        uint stab = fr[6] + seg_idx * 4u;
        seg_off = fr[stab];
        seg_len = fr[stab + 1u];
        seg_gbase = fr[stab + 3u];
    }
    uint q_local = g * 4u;
    if (q_local >= seg_len) { return; }
    uint q_len = min(4u, seg_len - q_local);
    uint q0 = seg_off + q_local;
    uint q_pos_base = pos0 + q_local;
    uint gqa = max(pc.n_head / max(pc.n_kv, 1u), 1u);
    uint q_blks = (gqa + 7u) >> 3u;
    uint kvh = y_idx / q_blks;
    uint q_blk = y_idx - kvh * q_blks;
    uint h0 = kvh * gqa + q_blk * 8u;
    uint gqa_n = min(8u, gqa - q_blk * 8u);
    uint head_u32 = (KV_Q8 != 0u) ? 68u : HD2;
    uint slot_stride = 2u * pc.n_kv * head_u32;
    uint kv_layer_base = pc.layer * pc.ctx * slot_stride;

    uint sg_m = sg & 3u; // q_loc (0..3)
    uint sg_d = sg >> 2u;
    uint r0 = sg_m * 8u;
    uint d0 = sg_d * 128u;

    // Hold this simdgroup's 8x128 half-dim slice of Q in 16 `simdgroup_half8x8` registers (16 VGPRs),
    // eliminating the 16.6 KiB `sh_q` array so 2 threadgroups run concurrently per GPU core!
    simdgroup_half8x8 q_reg[16];
    for (uint q_pass = 0u; q_pass < 2u; ++q_pass) {
        uint r_off = q_pass * 16u;
        for (uint r_loc = sg; r_loc < 16u; r_loc += 8u) {
            uint r = r_off + r_loc;
            uint q_loc = r >> 3u;
            uint h_loc = r & 7u;
            uint dst = r_loc * SD2;
            if (q_loc < q_len && h_loc < gqa_n && (h0 + h_loc) < pc.n_head) {
                uint base = ((q0 + q_loc) * pc.n_head + h0 + h_loc) * HD;
                #pragma unroll
                for (uint p = 0u; p < 4u; ++p) {
                    uint k2 = p * 32u + lane;
                    sh_kv16[dst + k2] = half2(float2(qb[base + k2 * 2u], qb[base + k2 * 2u + 1u]) * pc.scale);
                }
            } else {
                #pragma unroll
                for (uint p = 0u; p < 4u; ++p) { sh_kv16[dst + p * 32u + lane] = half2(0.0h); }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((sg_m >> 1u) == q_pass) {
            uint loc_r0 = (sg_m & 1u) * 8u;
            #pragma unroll
            for (uint ks = 0u; ks < 16u; ++ks) {
                simdgroup_load(q_reg[ks], sh_kvh + loc_r0 * SDH + d0 + ks * 8u, SDH, ulong2(0, 0), false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < BR) {
        sh_m[tid] = -3.4e38f;
        sh_l[tid] = 0.0f;
        sh_alpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 o_reg[16];
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) { o_reg[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); }

    uint ubase = (seg_gbase + g) * UNION_STRIDE;
    uint n_union = min(ublks[ubase], 2048u);
    uint blk_iters = (n_union + 7u) >> 3u;

    uint tail_start = ((q_pos_base + 1u) >> 2u) << 2u;
    uint tail_end = q_pos_base + q_len;
    uint n_tail_span = (tail_end > tail_start) ? (tail_end - tail_start) : 0u;
    uint total_iters = blk_iters + ((n_tail_span > 0u) ? 1u : 0u);

    for (uint it = 0u; it < total_iters; ++it) {
        if (tid < BC) {
            if (it < blk_iters) {
                uint bi = it * 8u + (tid >> 2u);
                if (bi < n_union) {
                    uint packed = ublks[ubase + 1u + bi];
                    uint blk = packed >> 4u;
                    uint kp_log = (blk << 2u) + (tid & 3u);
                    uint kp_phys = (n_segs > 0u && kp_log >= pos0) ? (pos0 + seg_off + (kp_log - pos0)) : kp_log;
                    sh_kpos[tid] = (kp_phys < pc.ctx) ? kp_phys : 0xFFFFFFFFu;
                    sh_kmask[tid] = (kp_phys < pc.ctx) ? (packed & 0xFu) : 0u;
                } else {
                    sh_kpos[tid] = 0xFFFFFFFFu;
                    sh_kmask[tid] = 0u;
                }
            } else {
                if (tid < n_tail_span) {
                    uint kp_log = tail_start + tid;
                    uint kp_phys = (n_segs > 0u && kp_log >= pos0) ? (pos0 + seg_off + (kp_log - pos0)) : kp_log;
                    sh_kpos[tid] = (kp_phys < pc.ctx) ? kp_phys : 0xFFFFFFFFu;
                    uint m4 = 0u;
                    for (uint ql = 0u; ql < q_len; ++ql) {
                        uint qp = q_pos_base + ql;
                        uint np_end = ((qp + 1u) >> 2u) << 2u;
                        if (kp_log >= np_end && kp_log <= qp) { m4 |= (1u << ql); }
                    }
                    sh_kmask[tid] = m4;
                } else {
                    sh_kpos[tid] = 0xFFFFFFFFu;
                    sh_kmask[tid] = 0u;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kh_sub = 0u; kh_sub < 2u; ++kh_sub) {
            uint c_off = kh_sub * 16u;
            for (uint c = sg; c < 16u; c += 8u) {
                uint dst = c * SD2;
                uint kp = sh_kpos[c_off + c];
                if (kp != 0xFFFFFFFFu && sh_kmask[c_off + c] != 0u) {
                    load_kv256_sg32(kv, kv_layer_base + kp * slot_stride + kvh * head_u32, dst, lane, sh_kv16);
                } else {
                    #pragma unroll
                    for (uint p = 0u; p < 4u; ++p) { sh_kv16[dst + p * 32u + lane] = half2(0.0h); }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint ks = 0u; ks < 16u; ++ks) {
                simdgroup_half8x8 mb0, mb1;
                simdgroup_load(mb0, sh_kvh + 0u * SDH + d0 + ks * 8u, SDH, ulong2(0, 0), true);
                simdgroup_load(mb1, sh_kvh + 8u * SDH + d0 + ks * 8u, SDH, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s0, q_reg[ks], mb0, s0);
                simdgroup_multiply_accumulate(s1, q_reg[ks], mb1, s1);
            }
            if (sg_d == 0u) {
                simdgroup_store(s0, sh_s + r0 * SCF + c_off + 0u, SCF, ulong2(0, 0), false);
                simdgroup_store(s1, sh_s + r0 * SCF + c_off + 8u, SCF, ulong2(0, 0), false);
            } else {
                simdgroup_store(s0, sh_s_hi + r0 * 18u + 0u, 18u, ulong2(0, 0), false);
                simdgroup_store(s1, sh_s_hi + r0 * 18u + 8u, 18u, ulong2(0, 0), false);
            }
            if (tid == 0u) { sh_need_rescale = 0u; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                uint r_add0 = tid >> 4u;
                uint c_add  = tid & 15u;
                sh_s[r_add0 * SCF + c_off + c_add]         += sh_s_hi[r_add0 * 18u + c_add];
                sh_s[(r_add0 + 16u) * SCF + c_off + c_add] += sh_s_hi[(r_add0 + 16u) * 18u + c_add];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint km = sh_kmask[lane];
        #pragma unroll
        for (uint rr = 0u; rr < 4u; ++rr) {
            uint r = sg * 4u + rr;
            uint ql = r >> 3u;
            bool keep = (ql < q_len) && ((km & (1u << ql)) != 0u);
            float s = keep ? sh_s[r * SCF + lane] : -3.4e38f;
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
                    if (alpha != 1.0f) { sh_need_rescale = 1u; }
                    sh_l[r] = sh_l[r] * alpha + l_blk;
                    sh_m[r] = m_new;
                }
            } else {
                sh_ph[r * SCH + lane] = 0.0h;
                if (lane == 0u) { sh_alpha[r] = 1.0f; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sh_need_rescale != 0u) {
            if (tid < 256u) {
                uint blk_m = tid >> 6u, sub64 = tid & 63u;
                uint dr = sub64 >> 3u, dc = sub64 & 7u;
                sh_s[tid] = (dr == dc) ? sh_alpha[blk_m * 8u + dr] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                simdgroup_float8x8 dmat;
                simdgroup_load(dmat, sh_s + sg_m * 64u, 8u, ulong2(0, 0), false);
                #pragma unroll
                for (uint j = 0u; j < 16u; ++j) { simdgroup_multiply(o_reg[j], dmat, o_reg[j]); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint vh_sub = 0u; vh_sub < 2u; ++vh_sub) {
            uint c_off = vh_sub * 16u;
            for (uint c = sg; c < 16u; c += 8u) {
                uint dst = c * SD2;
                uint kp = sh_kpos[c_off + c];
                if (kp != 0xFFFFFFFFu && sh_kmask[c_off + c] != 0u) {
                    load_kv256_sg32(kv, kv_layer_base + kp * slot_stride + (pc.n_kv + kvh) * head_u32, dst, lane, sh_kv16);
                } else {
                    #pragma unroll
                    for (uint p = 0u; p < 4u; ++p) { sh_kv16[dst + p * 32u + lane] = half2(0.0h); }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 2u; ++ks) {
                simdgroup_half8x8 ma;
                simdgroup_load(ma, sh_ph + r0 * SCH + c_off + ks * 8u, SCH, ulong2(0, 0), false);
                #pragma unroll
                for (uint j = 0u; j < 16u; ++j) {
                    simdgroup_half8x8 mb;
                    simdgroup_load(mb, sh_kvh + (ks * 8u) * SDH + d0 + j * 8u, SDH, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(o_reg[j], ma, mb, o_reg[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (sg_m < q_len) {
        uint tok = q0 + sg_m;
        threadgroup float* sg_stg = reinterpret_cast<threadgroup float*>(sh_kv16) + sg * 64u;
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_store(o_reg[j], sg_stg, 8u, ulong2(0, 0), false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint h_sub = lane >> 2u; // 0..7 (GQA head offset)
            uint p2    = lane & 3u;
            uint r     = r0 + h_sub;
            uint h     = h0 + h_sub;
            if (h_sub < gqa_n && h < pc.n_head) {
                uint col0  = d0 + j * 8u + p2 * 2u;
                float inv_l = (sh_l[r] > 0.0f) ? (1.0f / sh_l[r]) : 0.0f;
                float g0 = gb[(tok * pc.n_head + h) * HD + col0 + 0u];
                float g1 = gb[(tok * pc.n_head + h) * HD + col0 + 1u];
                float v0 = (sg_stg[h_sub * 8u + p2 * 2u + 0u] * inv_l) / (1.0f + exp(-g0));
                float v1 = (sg_stg[h_sub * 8u + p2 * 2u + 1u] * inv_l) / (1.0f + exp(-g1));
                float2 cv = clamp(float2(v0, v1), float2(-65504.0f), float2(65504.0f));
                ou[(tok * pc.n_head + h) * HD2 + (col0 >> 1u)] = as_type<uint>(half2(half(cv.x), half(cv.y)));
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
