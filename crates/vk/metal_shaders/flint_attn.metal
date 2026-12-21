// LMTL_SLOTS: 0,1,2,3,4
// LMTL_PUSH: 30
// Native Apple Silicon Metal `simdgroup_matrix` GQA-8 Attention for RecursiveSI Flint (`flint_attn.metal`).
// Supports learned `attn_sinks[32]`, SWA-513 ring & global NoPE, and F16 / Q8_0 KV cache!
//   SPEC_OP 0 (WG=128 = 4 simdgroups): Split-K GQA-8 Decode partials
//   SPEC_OP 1 (WG=128 = 4 simdgroups): Reduce SK partials + learned sink + int8 quant
//   SPEC_OP 2 (WG=256 = 8 simdgroups): Causal FlashAttention-2 Prefill -> packed F16
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 0u
#endif
#ifndef SPEC_1
#define SPEC_1 0u
#endif
#ifndef SPEC_2
#define SPEC_2 128u
#endif

constexpr constant uint SPEC_OP = SPEC_0;
constexpr constant uint KV_Q8   = SPEC_1;
constexpr constant uint WG_SIZE = SPEC_2;

struct Pc {
    uint layer;
    uint kv_len;
    uint n_head;
    uint n_kv;
    uint n_swa;
    uint split_k;
    float scale;
};

constexpr constant uint HD  = 128u;
constexpr constant uint HD2 = 64u;
constexpr constant uint SD  = 66u;  // 64 half2 + 2 pad (132 halfs)
constexpr constant uint SDH = 132u;
constexpr constant uint SC  = 18u;  // 16 half2 + 2 pad (36 halfs)
constexpr constant uint SCH = 36u;
constexpr constant uint SCF = 34u;

inline void load_kv128_sg32(device const uint* kv_u, uint kb, uint dst_h2, uint lane32, threadgroup half2* sh_kv) {
#if SPEC_1 == 0u
    // 64 u32s = 2 u32s per lane across 32-lane simdgroup!
    sh_kv[dst_h2 + lane32]       = as_type<half2>(kv_u[kb + lane32]);
    sh_kv[dst_h2 + 32u + lane32] = as_type<half2>(kv_u[kb + 32u + lane32]);
#else
    // 2 u32 scales (4 f16s for 4 blocks of 32) + 32 u32 int8 codes (1 u32 = 4 int8s per lane!)
    uint sw = (lane32 < 2u) ? kv_u[kb + lane32] : 0u;
    half2 sc01 = as_type<half2>(simd_broadcast(sw, 0u));
    half2 sc23 = as_type<half2>(simd_broadcast(sw, 1u));
    uint grp = lane32 >> 3u; // 0..3 (8 lanes = 32 int8s per Q8 block!)
    float d = (grp == 0u) ? float(sc01.x) : (grp == 1u) ? float(sc01.y) : (grp == 2u) ? float(sc23.x) : float(sc23.y);
    char4 c4 = as_type<char4>(kv_u[kb + 2u + lane32]);
    sh_kv[dst_h2 + lane32 * 2u + 0u] = half2(float2(float(c4.x), float(c4.y)) * d);
    sh_kv[dst_h2 + lane32 * 2u + 1u] = half2(float2(float(c4.z), float(c4.w)) * d);
#endif
}

kernel void main0(
    device const void* b0_raw [[buffer(0)]],
    device const void* b1_raw [[buffer(1)]],
    device void* b2_raw [[buffer(2)]],
    device void* b3_raw [[buffer(3)]],
    device void* b4_raw [[buffer(4)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    device const float* b0f = static_cast<device const float*>(b0_raw);
    device const uint*  b1u = static_cast<device const uint*>(b1_raw);
    device const float* b1f = static_cast<device const float*>(b1_raw);
    device float*       b2f = static_cast<device float*>(b2_raw);
    device float*       b3f = static_cast<device float*>(b3_raw);
    device uint*        b3u = static_cast<device uint*>(b3_raw);
    device float*       b4f = static_cast<device float*>(b4_raw);
    device const uint*  b4u = static_cast<device const uint*>(b4_raw);

#if SPEC_0 == 1u
    // OP 1: Reduce SK partials + learned attn_sinks[h] + int8 quant (128 threads = 4 simdgroups of 32!)
    uint h = tgid.x;
    uint sk = pc.split_k;
    float sink = b0f[h];
    float m_tot = sink;
    float ms[8];
    float ls[8];
    for (uint s = 0u; s < sk; ++s) {
        uint ml_off = (s * pc.n_head + h) * 2u;
        ms[s] = b2f[ml_off];
        ls[s] = b2f[ml_off + 1u];
        if (ls[s] > 0.0f) { m_tot = max(m_tot, ms[s]); }
    }
    float l_tot = exp(sink - m_tot);
    float o_tot = 0.0f;
    for (uint s = 0u; s < sk; ++s) {
        if (ls[s] > 0.0f) {
            float w = exp(ms[s] - m_tot);
            l_tot += ls[s] * w;
            o_tot += b1f[(s * pc.n_head + h) * HD + tid] * w;
        }
    }
    float out_v = o_tot / l_tot;

    // Each 32-lane Apple simdgroup IS already one 32-element Q8_0 block (zero SLM barrier needed!)
    float amax = simd_max(abs(out_v));
    float d = amax / 127.0f;
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = clamp(int(rint(out_v * inv)), -127, 127);
    int q1 = simd_shuffle_xor(q, 1u);
    int q2 = simd_shuffle_xor(q, 2u);
    int q3 = simd_shuffle_xor(q1, 2u);
    uint qblk = h * 4u + sg;
    if ((lane & 3u) == 0u) {
        uint packed = (uint(q) & 0xFFu)
                    | ((uint(q1) & 0xFFu) << 8u)
                    | ((uint(q2) & 0xFFu) << 16u)
                    | ((uint(q3) & 0xFFu) << 24u);
        b3u[qblk * 8u + (lane >> 2u)] = packed;
    }
    if (lane == 0u) { b4f[qblk] = d; }
    return;

#elif SPEC_0 == 0u
    // OP 0: Split-K GQA-8 Decode Attention (WG=128 = 4 simdgroups of 32 lanes)
    threadgroup half2 sh_q[8u * SD];
    threadgroup half2 sh_kv[32u * SD];
    threadgroup float sh_s[8u * SCF];
    threadgroup half2 sh_p[8u * SC];
    threadgroup float sh_m[8];
    threadgroup float sh_l[8];
    threadgroup float sh_alpha[8];

    threadgroup half* sh_qh  = reinterpret_cast<threadgroup half*>(sh_q);
    threadgroup half* sh_kvh = reinterpret_cast<threadgroup half*>(sh_kv);
    threadgroup half* sh_ph  = reinterpret_cast<threadgroup half*>(sh_p);

    uint pos0 = b4u[0];
    uint head_u32 = (KV_Q8 != 0u) ? 34u : HD2;
    uint slot_stride = 2u * pc.n_kv * head_u32;
    uint kv_layer_base = pc.layer * pc.kv_len * slot_stride;

    uint sk_id = tgid.x;
    uint kvh   = tgid.y;
    uint q_pos = pos0;
    uint k_min = (pc.n_swa > 0u && q_pos + 1u > pc.n_swa) ? (q_pos + 1u - pc.n_swa) : 0u;
    uint total_k = q_pos + 1u - k_min;
    uint total_tiles = (total_k + 31u) >> 5u;
    uint per_sk = (total_tiles + pc.split_k - 1u) / pc.split_k;
    uint t_start = sk_id * per_sk;
    uint t_end = min((sk_id + 1u) * per_sk, total_tiles);

    uint h0 = kvh * 8u;
    if (t_start >= t_end) {
        if (tid < 8u) {
            uint ml_off = (sk_id * pc.n_head + h0 + tid) * 2u;
            b3f[ml_off] = -3.4e38f;
            b3f[ml_off + 1u] = 0.0f;
        }
        return;
    }

    // Load 8 GQA Q-heads across 4 simdgroups (2 heads per sg)
    #pragma unroll
    for (uint hh = 0u; hh < 2u; ++hh) {
        uint head_loc = sg * 2u + hh;
        uint qb_base = (h0 + head_loc) * HD;
        uint dst = head_loc * SD;
        sh_q[dst + lane]       = half2(float2(b0f[qb_base + lane * 2u],       b0f[qb_base + lane * 2u + 1u]) * pc.scale);
        sh_q[dst + 32u + lane] = half2(float2(b0f[qb_base + (32u + lane)*2u], b0f[qb_base + (32u + lane)*2u + 1u]) * pc.scale);
    }
    if (tid < 8u) { sh_m[tid] = -3.4e38f; sh_l[tid] = 0.0f; sh_alpha[tid] = 1.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 simdgroups partition O[8, 128] along D: each sg owns O[8, 32] = 4 `simdgroup_float8x8` tiles!
    uint d0 = sg * 32u;
    simdgroup_float8x8 o_reg[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        o_reg[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint ti = t_start; ti < t_end; ++ti) {
        uint k_start = k_min + ti * 32u;
        uint k_len = min(32u, q_pos + 1u - k_start);

        for (uint c = sg; c < 32u; c += 4u) {
            uint dst = c * SD;
            if (c < k_len) {
                uint kp = (pc.n_swa > 0u) ? ((k_start + c) % pc.kv_len) : (k_start + c);
                load_kv128_sg32(b1u, kv_layer_base + kp * slot_stride + kvh * head_u32, dst, lane, sh_kv);
            } else {
                sh_kv[dst + lane]       = half2(0.0h);
                sh_kv[dst + 32u + lane] = half2(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S[8, 32] = Q[8, 128] * K[32, 128]^T: sg 0..3 each owns one 8x8 block (col = sg*8 .. sg*8+7) across all K=0..128!
        {
            uint c0 = sg * 8u;
            simdgroup_float8x8 s_tile = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint ks = 0u; ks < 16u; ++ks) {
                simdgroup_half8x8 ma, mb;
                simdgroup_load(ma, sh_qh + ks * 8u, SDH, ulong2(0, 0), false);
                simdgroup_load(mb, sh_kvh + c0 * SDH + ks * 8u, SDH, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_tile, ma, mb, s_tile);
            }
            simdgroup_store(s_tile, sh_s + c0, SCF, ulong2(0, 0), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax across 8 Q-heads (4 simdgroups -> 2 heads per sg, 32 lanes = all 32 keys!)
        #pragma unroll
        for (uint hh = 0u; hh < 2u; ++hh) {
            uint r = sg * 2u + hh;
            uint sb = r * SCF;
            float s = (lane < k_len) ? sh_s[sb + lane] : -3.4e38f;
            float m_blk = simd_max(s);
            float m_old = sh_m[r];
            float m_new = max(m_old, m_blk);
            float alpha = (m_old > -1e30f) ? exp(m_old - m_new) : 0.0f;
            float p = (lane < k_len && s > -1e30f) ? exp(s - m_new) : 0.0f;
            float l_blk = simd_sum(p);
            sh_ph[r * SCH + lane] = half(p);
            if (lane == 0u) {
                sh_alpha[r] = alpha;
                sh_l[r] = sh_l[r] * alpha + l_blk;
                sh_m[r] = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load V[32, 128] + build 8x8 diagonal alpha matrix in sh_s[0..63]
        for (uint c = sg; c < 32u; c += 4u) {
            uint dst = c * SD;
            if (c < k_len) {
                uint kp = (pc.n_swa > 0u) ? ((k_start + c) % pc.kv_len) : (k_start + c);
                load_kv128_sg32(b1u, kv_layer_base + kp * slot_stride + (pc.n_kv + kvh) * head_u32, dst, lane, sh_kv);
            } else {
                sh_kv[dst + lane]       = half2(0.0h);
                sh_kv[dst + 32u + lane] = half2(0.0h);
            }
        }
        if (tid < 64u) {
            uint dr = tid >> 3u, dc = tid & 7u;
            sh_s[tid] = (dr == dc) ? sh_alpha[dr] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 dmat;
        simdgroup_load(dmat, sh_s, 8u, ulong2(0, 0), false);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_multiply(o_reg[j], dmat, o_reg[j]);
        }
        #pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            simdgroup_half8x8 ma;
            simdgroup_load(ma, sh_ph + ks * 8u, SCH, ulong2(0, 0), false);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, sh_kvh + (ks * 8u) * SDH + d0 + j * 8u, SDH, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(o_reg[j], ma, mb, o_reg[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store O[8, 32] directly via `simdgroup_store` to `part_o[(sk_id * n_head + h0 + r) * HD + d0 + j*8]`!
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        simdgroup_store(o_reg[j], b2f + (sk_id * pc.n_head + h0) * HD + d0 + j * 8u, HD, ulong2(0, 0), false);
    }
    if (tid < 8u) {
        uint ml_off = (sk_id * pc.n_head + h0 + tid) * 2u;
        b3f[ml_off] = sh_m[tid];
        b3f[ml_off + 1u] = sh_l[tid];
    }
    return;

#else
    // OP 2: Causal FlashAttention-2 Prefill (WG=256 = 8 simdgroups of 32 lanes, BR=32, BC=32, HD=128)
    // Total SLM = 8.45 + 8.45 + 4.35 + 2.3 + 0.4 = 24.0 KiB < 32 KiB!
    threadgroup half2 sh_q[32u * SD];
    threadgroup half2 sh_kv[32u * SD];
    threadgroup float sh_s[32u * SCF];
    threadgroup half2 sh_p[32u * SC];
    threadgroup float sh_m[32];
    threadgroup float sh_l[32];
    threadgroup float sh_alpha[32];

    threadgroup half* sh_qh  = reinterpret_cast<threadgroup half*>(sh_q);
    threadgroup half* sh_kvh = reinterpret_cast<threadgroup half*>(sh_kv);
    threadgroup half* sh_ph  = reinterpret_cast<threadgroup half*>(sh_p);

    uint pos0 = b4u[0];
    uint head_u32 = (KV_Q8 != 0u) ? 34u : HD2;
    uint slot_stride = 2u * pc.n_kv * head_u32;
    uint kv_layer_base = pc.layer * pc.kv_len * slot_stride;

    uint q_blk = tgid.x;
    uint h = tgid.y;
    uint n_segs = ((b4u[3] & 0x40000000u) != 0u) ? b4u[5] : 0u;
    uint N = (pc.split_k > 0u) ? pc.split_k : (b4u[3] & 0x0FFFFFFFu);
    uint seg_off = 0u;
    uint seg_len = N;
    if (n_segs > 0u) {
        uint seg_idx = tgid.z;
        if (seg_idx >= n_segs) { return; }
        uint stab = b4u[6] + seg_idx * 4u;
        seg_off = b4u[stab];
        seg_len = b4u[stab + 1u];
    }
    uint q_local = q_blk * 32u;
    if (q_local >= seg_len) { return; }
    uint q_len = min(32u, seg_len - q_local);
    uint q_start = seg_off + q_local;
    uint log_q_pos0 = pos0 + q_local;
    uint kvh = h / (pc.n_head / pc.n_kv);

    for (uint r = sg; r < 32u; r += 8u) {
        uint dst = r * SD;
        if (r < q_len) {
            uint base = ((q_start + r) * pc.n_head + h) * HD;
            sh_q[dst + lane]       = half2(float2(b0f[base + lane * 2u],       b0f[base + lane * 2u + 1u]) * pc.scale);
            sh_q[dst + 32u + lane] = half2(float2(b0f[base + (32u + lane)*2u], b0f[base + (32u + lane)*2u + 1u]) * pc.scale);
        } else {
            sh_q[dst + lane]       = half2(0.0h);
            sh_q[dst + 32u + lane] = half2(0.0h);
        }
    }
    float sink_h = b2f[h];
    if (tid < 32u) {
        sh_m[tid] = sink_h;
        sh_l[tid] = 1.0f;
        sh_alpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 8 simdgroups partition O[32, 128] as 4 along M (8 Q-rows/sg) x 2 along D (64 D-cols/sg = 8 `8x8` tiles!)
    uint sg_m = sg & 3u;
    uint sg_d = sg >> 2u; // 0 or 1
    uint r0 = sg_m * 8u;
    uint d0 = sg_d * 64u;

    simdgroup_float8x8 o_reg[8];
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        o_reg[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint max_k_pos = log_q_pos0 + q_len;
    uint min_k_pos = (pc.n_swa > 0u && log_q_pos0 + 1u > pc.n_swa) ? (log_q_pos0 + 1u - pc.n_swa) : 0u;
    uint k_begin = min_k_pos & ~31u;

    for (uint k_start = k_begin; k_start < max_k_pos; k_start += 32u) {
        uint k_len = min(32u, max_k_pos - k_start);

        for (uint c = sg; c < 32u; c += 8u) {
            uint dst = c * SD;
            if (c < k_len) {
                uint k_log = k_start + c;
                uint k_phys = (k_log < pos0) ? k_log : (pos0 + seg_off + (k_log - pos0));
                uint kp = (pc.n_swa > 0u) ? (k_phys % pc.kv_len) : k_phys;
                load_kv128_sg32(b1u, kv_layer_base + kp * slot_stride + kvh * head_u32, dst, lane, sh_kv);
            } else {
                sh_kv[dst + lane]       = half2(0.0h);
                sh_kv[dst + 32u + lane] = half2(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S[32, 32] = Q[32, 128] * K[32, 128]^T: sg_m=0..3 (8 rows) x sg_d=0..1 (16 cols = two 8x8 tiles!)
        {
            uint c0 = sg_d * 16u;
            simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint ks = 0u; ks < 16u; ++ks) {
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

        // Mask + online softmax across 32 Q-rows (8 simdgroups -> 4 rows per sg, 32 lanes = 32 keys!)
        #pragma unroll
        for (uint rr = 0u; rr < 4u; ++rr) {
            uint r = sg * 4u + rr;
            uint q_pos = log_q_pos0 + r;
            uint k_pos = k_start + lane;
            bool keep = (r < q_len) && (lane < k_len) && (k_pos <= q_pos);
            if (pc.n_swa > 0u && keep) {
                keep = (k_pos + pc.n_swa > q_pos);
            }
            uint sb = r * SCF;
            float s = keep ? sh_s[sb + lane] : -3.4e38f;
            float m_blk = simd_max(s);
            float m_old = sh_m[r];
            if (m_blk > -1e30f) {
                float m_new = max(m_old, m_blk);
                float alpha = exp(m_old - m_new);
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

        // Load V[32, 128] + build 4x 8x8 diagonal alpha matrices in sh_s[0..255]
        for (uint c = sg; c < 32u; c += 8u) {
            uint dst = c * SD;
            if (c < k_len) {
                uint k_log = k_start + c;
                uint k_phys = (k_log < pos0) ? k_log : (pos0 + seg_off + (k_log - pos0));
                uint kp = (pc.n_swa > 0u) ? (k_phys % pc.kv_len) : k_phys;
                load_kv128_sg32(b1u, kv_layer_base + kp * slot_stride + (pc.n_kv + kvh) * head_u32, dst, lane, sh_kv);
            } else {
                sh_kv[dst + lane]       = half2(0.0h);
                sh_kv[dst + 32u + lane] = half2(0.0h);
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
        for (uint j = 0u; j < 8u; ++j) {
            simdgroup_multiply(o_reg[j], dmat, o_reg[j]);
        }
        #pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            simdgroup_half8x8 ma;
            simdgroup_load(ma, sh_ph + r0 * SCH + ks * 8u, SCH, ulong2(0, 0), false);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, sh_kvh + (ks * 8u) * SDH + d0 + j * 8u, SDH, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(o_reg[j], ma, mb, o_reg[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Stage 8x64 per simdgroup via sh_kv (reinterpreted as float: 8 sgs * 64 floats = 2 KiB <= 8.4 KiB!)
    threadgroup float* sg_stg = reinterpret_cast<threadgroup float*>(sh_kv) + sg * 64u;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        simdgroup_store(o_reg[j], sg_stg, 8u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint r_sub = lane >> 2u;  // 0..7
        uint p2    = lane & 3u;   // 0..3 (4 half2 pairs = 8 cols)
        uint r     = r0 + r_sub;
        if (r < q_len) {
            uint tok = q_start + r;
            float inv_l = 1.0f / sh_l[r];
            float v0 = sg_stg[r_sub * 8u + p2 * 2u + 0u] * inv_l;
            float v1 = sg_stg[r_sub * 8u + p2 * 2u + 1u] * inv_l;
            uint col2 = (d0 + j * 8u + p2 * 2u) >> 1u;
            b3u[(tok * pc.n_head + h) * HD2 + col2] = as_type<uint>(half2(half(v0), half(v1)));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
}
