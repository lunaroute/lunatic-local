// LMTL_SLOTS: 0,1,2,3,4,5,6
// LMTL_PUSH: 30
// Native Apple Silicon Metal `simdgroup_matrix` Causal FlashAttention-2 for Qwen4 QSA Prefill (`qwen4_qsa_fa.metal`).
// 256 threads = 8 native 32-lane `simdgroup`s, BR=32, BC=32 (streamed in two 16-row KV halves so
// total Threadgroup SRAM = sh_q (16.0 KiB) + sh_kv16 (8.0 KiB) + sh_s (4.0 KiB) + sh_p (2.0 KiB) + stats = 30.4 KiB < 32 KiB!).
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 0u
#endif
#ifndef SPEC_1
#define SPEC_1 0u
#endif

constexpr constant uint KV_Q8  = SPEC_0;
constexpr constant uint SPARSE = SPEC_1;

struct Pc {
    uint layer;
    uint ctx;
    uint n_head;
    uint n_kv;
    uint n_tokens;
    float scale;
    uint mask_stride;
    uint tmask_stride;
};

constexpr constant uint BR  = 32u;
constexpr constant uint BC  = 32u;
constexpr constant uint HD  = 256u;
constexpr constant uint HD2 = 128u;
constexpr constant uint SD2 = 130u;
constexpr constant uint SDH = 260u;
constexpr constant uint SCH = 36u;
constexpr constant uint SCF = 34u;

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
    device const uint*  smask [[buffer(5)]],
    device const uint*  tmask [[buffer(6)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    // 15.0 KiB total threadgroup SRAM (< 16 KiB -> unlocks 2 concurrent 256-thread WGs/core!)
    threadgroup half2 sh_kv16[16u * SD2];
    threadgroup float sh_s[BR * SCF];
    threadgroup half  sh_ph[BR * SCH];
    threadgroup float sh_m[BR];
    threadgroup float sh_l[BR];
    threadgroup float sh_alpha[BR];
    threadgroup uint  sh_need_rescale;

    threadgroup half*  sh_kvh  = reinterpret_cast<threadgroup half*>(sh_kv16);
    threadgroup float* sh_s_hi = reinterpret_cast<threadgroup float*>(sh_ph);

    uint q_blk = tgid.x;
    uint h = tgid.y;
    uint pos0 = fr[0];
    uint n_segs = ((fr[3] & 0x40000000u) != 0u) ? fr[5] : 0u;
    uint N = (pc.n_tokens > 0u) ? pc.n_tokens : (fr[3] & 0x0FFFFFFFu);
    uint seg_off = 0u;
    uint seg_len = N;
    if (n_segs > 0u) {
        uint seg_idx = tgid.z;
        if (seg_idx >= n_segs) { return; }
        uint stab = fr[6] + seg_idx * 4u;
        seg_off = fr[stab];
        seg_len = fr[stab + 1u];
    }
    uint q_local = q_blk * BR;
    if (q_local >= seg_len) { return; }
    uint q_len = min(BR, seg_len - q_local);
    uint q_start = seg_off + q_local;
    uint log_q_pos0 = pos0 + q_local;

    uint kvh = h / (pc.n_head / pc.n_kv);
    uint head_u32 = (KV_Q8 != 0u) ? 68u : HD2;
    uint slot_stride = 2u * pc.n_kv * head_u32;
    uint kv_layer_base = pc.layer * pc.ctx * slot_stride;

    // 8 simdgroups partition O[32, 256] as 4 along M (8 Q-rows/sg) x 2 along D (128 D-cols/sg = 16 `8x8` tiles = 32 regs/thread!)
    uint sg_m = sg & 3u;
    uint sg_d = sg >> 2u; // 0 or 1
    uint r0 = sg_m * 8u;
    uint d0 = sg_d * 128u;

    simdgroup_half8x8 q_reg[16];
    for (uint q_pass = 0u; q_pass < 2u; ++q_pass) {
        uint r_off = q_pass * 16u;
        for (uint r_loc = sg; r_loc < 16u; r_loc += 8u) {
            uint r = r_off + r_loc;
            uint dst = r_loc * SD2;
            if (r < q_len) {
                uint base = ((q_start + r) * pc.n_head + h) * HD;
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

    uint max_k_pos = log_q_pos0 + q_len;
    uint tail_safe_limit = log_q_pos0 & ~3u;

    for (uint k_start = 0u; k_start < max_k_pos; k_start += BC) {
        if (SPARSE != 0u && (k_start + BC) <= tail_safe_limit) {
            uint k_tile = k_start >> 5u;
            if ((tmask[q_blk * pc.tmask_stride + (k_tile >> 5u)] & (1u << (k_tile & 31u))) == 0u) {
                continue;
            }
        }
        uint k_len = min(BC, max_k_pos - k_start);

        // Load K & compute S[32, 32] in two 16-key sub-tiles (`kh = 0..1`)
        for (uint kh_sub = 0u; kh_sub < 2u; ++kh_sub) {
            uint c_off = kh_sub * 16u;
            for (uint c = sg; c < 16u; c += 8u) {
                uint dst = c * SD2;
                if (c_off + c < k_len) {
                    uint k_log = k_start + c_off + c;
                    uint k_phys = (k_log < pos0) ? k_log : (pos0 + seg_off + (k_log - pos0));
                    uint kb = kv_layer_base + k_phys * slot_stride + kvh * head_u32;
                    load_kv256_sg32(kv, kb, dst, lane, sh_kv16);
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

        // Causal + sparse top-512 block mask + online softmax across 32 Q-rows (4 rows/sg, 32 lanes = 32 keys!)
        uint k_pos = k_start + lane;
        uint blk = k_pos >> 2u;
        uint bw = blk >> 5u;
        uint bbit = 1u << (blk & 31u);
        #pragma unroll
        for (uint rr = 0u; rr < 4u; ++rr) {
            uint r = sg * 4u + rr;
            uint q_pos = log_q_pos0 + r;
            bool keep = (r < q_len && lane < k_len && k_pos <= q_pos);
            if (SPARSE != 0u && keep) {
                uint n_pool = (q_pos + 1u) >> 2u;
                if (n_pool > 512u && k_pos < (n_pool << 2u)) {
                    keep = (smask[(q_start + r) * pc.mask_stride + bw] & bbit) != 0u;
                }
            }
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

        // Rescale o_reg via 4x 8x8 diagonal alpha matrices in sh_s[0..255] only when max increased!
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

        // Load V & accumulate P * V in two 16-key sub-tiles (`vh_sub = 0..1`)
        for (uint vh_sub = 0u; vh_sub < 2u; ++vh_sub) {
            uint c_off = vh_sub * 16u;
            for (uint c = sg; c < 16u; c += 8u) {
                uint dst = c * SD2;
                if (c_off + c < k_len) {
                    uint k_log = k_start + c_off + c;
                    uint k_phys = (k_log < pos0) ? k_log : (pos0 + seg_off + (k_log - pos0));
                    uint vb = kv_layer_base + k_phys * slot_stride + (pc.n_kv + kvh) * head_u32;
                    load_kv256_sg32(kv, vb, dst, lane, sh_kv16);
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

    // Epilogue: O / l * sigmoid(gate) -> packed F16 out_u32
    threadgroup float* sg_stg = reinterpret_cast<threadgroup float*>(sh_kv16) + sg * 64u;
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) {
        simdgroup_store(o_reg[j], sg_stg, 8u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint r_sub = lane >> 2u;
        uint p2    = lane & 3u;
        uint r     = r0 + r_sub;
        if (r < q_len) {
            uint tok = q_start + r;
            uint col0 = d0 + j * 8u + p2 * 2u;
            float inv_l = (sh_l[r] > 0.0f) ? (1.0f / sh_l[r]) : 0.0f;
            float g0 = gb[(tok * pc.n_head + h) * HD + col0 + 0u];
            float g1 = gb[(tok * pc.n_head + h) * HD + col0 + 1u];
            float v0 = (sg_stg[r_sub * 8u + p2 * 2u + 0u] * inv_l) / (1.0f + exp(-g0));
            float v1 = (sg_stg[r_sub * 8u + p2 * 2u + 1u] * inv_l) / (1.0f + exp(-g1));
            float2 cv = clamp(float2(v0, v1), float2(-65504.0f), float2(65504.0f));
            ou[(tok * pc.n_head + h) * HD2 + (col0 >> 1u)] = as_type<uint>(half2(half(cv.x), half(cv.y)));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
