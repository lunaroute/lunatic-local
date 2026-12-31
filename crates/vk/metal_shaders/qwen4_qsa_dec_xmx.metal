// LMTL_SLOTS: 0,1,2,3,4,5
// LMTL_PUSH: 30
// Native Apple Silicon Metal `simdgroup_matrix` Split-K GQA-8 Decode Attention for Qwen4 QSA (`qwen4_qsa_dec_xmx.metal`).
// Threadgroup SRAM: sh_q (4.1 KiB) + sh_kv (16.4 KiB) + sh_s (1.1 KiB) + sh_p (0.5 KiB) = 22.3 KiB < 32 KiB!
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
constexpr constant uint KV_FMT  = SPEC_1;
constexpr constant uint WG_SIZE = SPEC_2;

struct Pc {
    uint layer;
    uint ctx;
    uint n_head;
    uint n_kv;
    uint top_blk;
    uint split_k;
    float scale;
};

constexpr constant uint HD  = 256u;
constexpr constant uint HD2 = 128u;
constexpr constant uint SD2 = 130u;
constexpr constant uint SDH = 260u;
constexpr constant uint SCH = 36u;
constexpr constant uint SCF = 34u;
constexpr constant uint Q4_RMODE_MULTISLOT = 0x04000000u;
constexpr constant uint Q4_MS_POS_OFF      = 16u;
constexpr constant uint Q4_MS_SLOT_OFF     = 24u;

constant half NVFP4_LUT_XMX[16] = {
     0.0h,  0.5h,  1.0h,  1.5h,  2.0h,  3.0h,  4.0h,  6.0h,
    -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h,
};

inline void load_kv256_sg32(device const uint* kv_u, uint kb, uint dst_h2, uint lane32, threadgroup half2* sh_kv) {
#if SPEC_1 == 0u
    #pragma unroll
    for (uint p = 0u; p < 4u; ++p) {
        uint k2 = p * 32u + lane32;
        sh_kv[dst_h2 + k2] = as_type<half2>(kv_u[kb + k2]);
    }
#elif SPEC_1 == 2u
    uint sw = (lane32 < 4u) ? kv_u[kb + lane32] : 0u;
    uint s0 = simd_broadcast(sw, 0u);
    uint s1 = simd_broadcast(sw, 1u);
    uint s2 = simd_broadcast(sw, 2u);
    uint s3 = simd_broadcast(sw, 3u);
    uint nb = lane32 >> 1u;
    uint s_word = (nb < 4u) ? s0 : (nb < 8u) ? s1 : (nb < 12u) ? s2 : s3;
    uint sb = (s_word >> ((nb & 3u) * 8u)) & 0xFFu;
    half sc_h = as_type<half>(ushort((sb & 0x7Fu) << 7u)) * 256.0h;
    ushort nan_h = (sb == 0x7Fu) ? ushort(0x7E00u) : ushort(0u);
    uint w = kv_u[kb + 4u + lane32];
    #pragma unroll
    for (uint p = 0u; p < 4u; ++p) {
        uint byte = (w >> (p * 8u)) & 0xFFu;
        half2 h2 = half2(NVFP4_LUT_XMX[byte & 0xFu], NVFP4_LUT_XMX[byte >> 4u]) * sc_h;
        sh_kv[dst_h2 + lane32 * 4u + p] = as_type<half2>(as_type<ushort2>(h2) | nan_h);
    }
#else
    // 4 u32 scales (8 f16s for 8 blocks of 32) + 64 u32 int8 codes (2 u32s per lane!)
    uint sw = (lane32 < 4u) ? kv_u[kb + lane32] : 0u;
    half2 sc01 = as_type<half2>(simd_broadcast(sw, 0u));
    half2 sc23 = as_type<half2>(simd_broadcast(sw, 1u));
    half2 sc45 = as_type<half2>(simd_broadcast(sw, 2u));
    half2 sc67 = as_type<half2>(simd_broadcast(sw, 3u));
    uint grp0 = lane32 >> 3u; // 0..3
    float d_lo = (grp0 == 0u) ? float(sc01.x) : (grp0 == 1u) ? float(sc01.y) : (grp0 == 2u) ? float(sc23.x) : float(sc23.y);
    float d_hi = (grp0 == 0u) ? float(sc45.x) : (grp0 == 1u) ? float(sc45.y) : (grp0 == 2u) ? float(sc67.x) : float(sc67.y);
    char4 c_lo = as_type<char4>(kv_u[kb + 4u + lane32]);
    char4 c_hi = as_type<char4>(kv_u[kb + 36u + lane32]);
    sh_kv[dst_h2 + lane32 * 2u + 0u]        = half2(float2(float(c_lo.x), float(c_lo.y)) * d_lo);
    sh_kv[dst_h2 + lane32 * 2u + 1u]        = half2(float2(float(c_lo.z), float(c_lo.w)) * d_lo);
    sh_kv[dst_h2 + (32u + lane32) * 2u + 0u] = half2(float2(float(c_hi.x), float(c_hi.y)) * d_hi);
    sh_kv[dst_h2 + (32u + lane32) * 2u + 1u] = half2(float2(float(c_hi.z), float(c_hi.w)) * d_hi);
#endif
}

kernel void main0(
    device float*       b0f [[buffer(0)]],
    device const void*  b1_raw [[buffer(1)]],
    device const void*  b2_raw [[buffer(2)]],
    device void*        b3_raw [[buffer(3)]],
    device float*       b4f [[buffer(4)]],
    device const uint*  b5u [[buffer(5)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    device const uint*  b1u = static_cast<device const uint*>(b1_raw);
    device const float* b1f = static_cast<device const float*>(b1_raw);
    device const uint*  b2u = static_cast<device const uint*>(b2_raw);
    device const float* b2f = static_cast<device const float*>(b2_raw);
    device float*       b3f = static_cast<device float*>(b3_raw);
    device uint*        b3u = static_cast<device uint*>(b3_raw);

#if SPEC_0 == 1u || SPEC_0 == 2u
    // OP 1: Reduce SK partials + sigmoid(gate) + int8 quant (256 threads = 8 simdgroups of 32!)
    // OP 2: Same, with fused normalized 128-point WHT across each 128-element half before Q8_0 quant.
    uint h = tgid.x;
    uint tok_m = tgid.y;
    uint sk = pc.split_k;
    if ((b5u[6] & Q4_RMODE_MULTISLOT) != 0u
        && tok_m >= (((b5u[6] & 0xFFu) > 0u) ? min(8u, b5u[6] & 0xFFu) : 8u)) { return; }

    float m_tot = -3.4e38f;
    float ms[8];
    float ls[8];
    for (uint s = 0u; s < sk; ++s) {
        uint ml_off = ((tok_m * sk + s) * pc.n_head + h) * 2u;
        ms[s] = b2f[ml_off];
        ls[s] = b2f[ml_off + 1u];
        if (ls[s] > 0.0f) { m_tot = max(m_tot, ms[s]); }
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (uint s = 0u; s < sk; ++s) {
        if (ls[s] > 0.0f) {
            float w = exp(ms[s] - m_tot);
            l_tot += ls[s] * w;
            o_tot += b1f[((tok_m * sk + s) * pc.n_head + h) * HD + tid] * w;
        }
    }
    uint g_off = (tok_m * pc.n_head + h) * HD + tid;
    float out_v = (l_tot > 0.0f) ? ((o_tot / l_tot) / (1.0f + exp(-b0f[g_off]))) : 0.0f;
    if (pc.top_blk == 0x7FFFFFFFu) { b0f[g_off] = out_v; }

#if SPEC_0 == 2u
    threadgroup float sm_wht[256];
    float wv = out_v;
    #pragma unroll
    for (uint st = 1u; st < 32u; st <<= 1u) {
        float o = simd_shuffle_xor(wv, st);
        wv = ((lane & st) == 0u) ? (wv + o) : (o - wv);
    }
    sm_wht[tid] = wv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base_sg = sg & ~3u;
    uint sub_sg = sg & 3u;
    float a0 = sm_wht[(base_sg + 0u) * 32u + lane];
    float a1 = sm_wht[(base_sg + 1u) * 32u + lane];
    float a2 = sm_wht[(base_sg + 2u) * 32u + lane];
    float a3 = sm_wht[(base_sg + 3u) * 32u + lane];
    out_v = ((sub_sg == 0u) ? ((a0 + a1) + (a2 + a3))
          :  (sub_sg == 1u) ? ((a0 - a1) + (a2 - a3))
          :  (sub_sg == 2u) ? ((a0 + a1) - (a2 + a3))
                            : ((a0 - a1) - (a2 - a3))) * 0.08838834764831844f;
#endif

    float amax = simd_max(abs(out_v));
    float d = amax / 127.0f;
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = clamp(int(rint(out_v * inv)), -127, 127);
    int q1 = simd_shuffle_xor(q, 1u);
    int q2 = simd_shuffle_xor(q, 2u);
    int q3 = simd_shuffle_xor(q1, 2u);
    uint qblk = (tok_m * pc.n_head + h) * 8u + sg;
    if ((lane & 3u) == 0u) {
        uint packed = (uint(q) & 0xFFu)
                    | ((uint(q1) & 0xFFu) << 8u)
                    | ((uint(q2) & 0xFFu) << 16u)
                    | ((uint(q3) & 0xFFu) << 24u);
        b3u[qblk * 8u + (lane >> 2u)] = packed;
    }
    if (lane == 0u) { b4f[qblk] = d; }
    return;
#else
    // OP 0: Split-K GQA-8 Decode Attention (WG=128 = 4 simdgroups of 32!)
    threadgroup half2 sh_q[8u * SD2];
    threadgroup half2 sh_kv[32u * SD2];
    threadgroup float sh_s[8u * SCF];
    threadgroup half  sh_ph[8u * SCH];
    threadgroup float sh_m[8];
    threadgroup float sh_l[8];
    threadgroup float sh_alpha[8];
    threadgroup uint  sh_kpos[32];

    threadgroup half* sh_qh  = reinterpret_cast<threadgroup half*>(sh_q);
    threadgroup half* sh_kvh = reinterpret_cast<threadgroup half*>(sh_kv);

    uint sk_id = tgid.x;
    uint gqa = pc.n_head / pc.n_kv;
    uint q_blks = (gqa + 7u) >> 3u;
    uint y_idx = tgid.y;
    uint tok_m = y_idx / (pc.n_kv * q_blks);
    uint rem_y = y_idx - tok_m * (pc.n_kv * q_blks);
    uint kvh   = rem_y / q_blks;
    uint q_blk = rem_y - kvh * q_blks;
    uint h0    = kvh * gqa + q_blk * 8u;
    uint gqa_n = min(8u, gqa - q_blk * 8u);
    uint pos0 = b5u[0];
    bool is_tree = (b5u[6] & 0x08000000u) != 0u;
    bool ms = (b5u[6] & Q4_RMODE_MULTISLOT) != 0u;
    uint m_lim_t = ((b5u[6] & 0xFFu) > 0u) ? min(16u, b5u[6] & 0xFFu) : 8u;
    if (ms && tok_m >= m_lim_t) { return; }
    uint anc_mask = is_tree
        ? ((m_lim_t <= 8u)
            ? (((tok_m < 4u ? b5u[10] : b5u[11]) >> ((tok_m & 3u) * 8u)) & 0xFFu)
            : ((b5u[16u + (tok_m >> 1u)] >> ((tok_m & 1u) * 16u)) & 0xFFFFu))
        : 0xFFFFu;
    uint q_pos = ms ? b5u[Q4_MS_POS_OFF + tok_m] : (is_tree ? (pos0 + m_lim_t - 1u) : (pos0 + tok_m));
    uint n_pool = is_tree ? (pos0 >> 2u) : ((q_pos + 1u) >> 2u);
    bool is_sparse = n_pool > pc.top_blk;

    uint iter_start = 0u, iter_end = 0u, n_tail = 0u;
    bool do_tail = false;
    if (is_sparse) {
        uint total_blk_iters = (pc.top_blk + 7u) >> 3u;
        uint per_sk = (total_blk_iters + pc.split_k - 1u) / pc.split_k;
        iter_start = sk_id * per_sk;
        iter_end = min((sk_id + 1u) * per_sk, total_blk_iters);
        n_tail = q_pos + 1u - (n_pool << 2u);
        do_tail = (sk_id == pc.split_k - 1u) && (n_tail > 0u);
    } else {
        uint total_tiles = (q_pos + 1u + 31u) >> 5u;
        uint per_sk = (total_tiles + pc.split_k - 1u) / pc.split_k;
        iter_start = sk_id * per_sk;
        iter_end = min((sk_id + 1u) * per_sk, total_tiles);
    }

    if (iter_start >= iter_end && !do_tail) {
        if (tid < gqa_n) {
            uint ml_off = ((tok_m * pc.split_k + sk_id) * pc.n_head + h0 + tid) * 2u;
            b4f[ml_off] = -3.4e38f;
            b4f[ml_off + 1u] = 0.0f;
        }
        return;
    }

    uint head_u32 = (KV_FMT == 2u) ? 36u : ((KV_FMT == 1u) ? 68u : HD2);
    uint slot_stride = 2u * pc.n_kv * head_u32;
    uint kv_layer = ms ? (b5u[Q4_MS_SLOT_OFF + tok_m] * b5u[13] + pc.layer * pc.ctx) : (pc.layer * pc.ctx);
    uint kv_layer_base = kv_layer * slot_stride;

    // Load up to 8 GQA query heads (2 heads per sg across 4 sgs)
    #pragma unroll
    for (uint hh = 0u; hh < 2u; ++hh) {
        uint head_loc = sg * 2u + hh;
        uint dst = head_loc * SD2;
        if (head_loc < gqa_n) {
            uint qb_base = ((tok_m * pc.n_head) + h0 + head_loc) * HD;
            #pragma unroll
            for (uint p = 0u; p < 4u; ++p) {
                uint k2 = p * 32u + lane;
                sh_q[dst + k2] = half2(float2(b0f[qb_base + k2 * 2u], b0f[qb_base + k2 * 2u + 1u]) * pc.scale);
            }
        } else {
            #pragma unroll
            for (uint p = 0u; p < 4u; ++p) {
                sh_q[dst + p * 32u + lane] = half2(0.0h);
            }
        }
    }
    if (tid < 8u) { sh_m[tid] = -3.4e38f; sh_l[tid] = 0.0f; sh_alpha[tid] = 1.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 simdgroups partition O[8, 256] along D: each sg owns O[8, 64] = 8 `simdgroup_float8x8` tiles!
    uint d0 = sg * 64u;
    simdgroup_float8x8 o_reg[8];
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) { o_reg[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); }

    uint sel_base = tok_m * pc.top_blk;
    uint n_main = (iter_end > iter_start) ? (iter_end - iter_start) : 0u;
    uint n_loop = n_main + (do_tail ? 1u : 0u);

    for (uint step = 0u; step < n_loop; ++step) {
        if (tid < 32u) {
            if (is_sparse) {
                if (step < n_main) {
                    uint bi = (iter_start + step) * 8u + (tid >> 2u);
                    if (bi < pc.top_blk) {
                        uint blk = b2u[sel_base + bi];
                        sh_kpos[tid] = (blk << 2u) + (tid & 3u);
                    } else {
                        sh_kpos[tid] = 0xFFFFFFFFu;
                    }
                } else {
                    uint kp = (n_pool << 2u) + tid;
                    bool ok = (tid < n_tail) && (!is_tree || kp < pos0 || (((anc_mask >> (kp - pos0)) & 1u) != 0u));
                    sh_kpos[tid] = ok ? kp : 0xFFFFFFFFu;
                }
            } else {
                uint kp = (iter_start + step) * 32u + tid;
                bool ok = (kp <= q_pos) && (!is_tree || kp < pos0 || (((anc_mask >> (kp - pos0)) & 1u) != 0u));
                sh_kpos[tid] = ok ? kp : 0xFFFFFFFFu;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint c = sg; c < 32u; c += 4u) {
            uint dst = c * SD2;
            uint kp = sh_kpos[c];
            if (kp != 0xFFFFFFFFu) {
                load_kv256_sg32(b1u, kv_layer_base + kp * slot_stride + kvh * head_u32, dst, lane, sh_kv);
            } else {
                #pragma unroll
                for (uint p = 0u; p < 4u; ++p) { sh_kv[dst + p * 32u + lane] = half2(0.0h); }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S[8, 32] = Q[8, 256] * K[32, 256]^T: sg 0..3 each owns one 8x8 tile (c0 = sg*8)!
        {
            uint c0 = sg * 8u;
            simdgroup_float8x8 s_tile = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ++ks) {
                simdgroup_half8x8 ma, mb;
                simdgroup_load(ma, sh_qh + ks * 8u, SDH, ulong2(0, 0), false);
                simdgroup_load(mb, sh_kvh + c0 * SDH + ks * 8u, SDH, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_tile, ma, mb, s_tile);
            }
            simdgroup_store(s_tile, sh_s + c0, SCF, ulong2(0, 0), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool valid_k = sh_kpos[lane] != 0xFFFFFFFFu;
        #pragma unroll
        for (uint hh = 0u; hh < 2u; ++hh) {
            uint r = sg * 2u + hh;
            float s = valid_k ? sh_s[r * SCF + lane] : -3.4e38f;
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

        for (uint c = sg; c < 32u; c += 4u) {
            uint dst = c * SD2;
            uint kp = sh_kpos[c];
            if (kp != 0xFFFFFFFFu) {
                load_kv256_sg32(b1u, kv_layer_base + kp * slot_stride + (pc.n_kv + kvh) * head_u32, dst, lane, sh_kv);
            } else {
                #pragma unroll
                for (uint p = 0u; p < 4u; ++p) { sh_kv[dst + p * 32u + lane] = half2(0.0h); }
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
        for (uint j = 0u; j < 8u; ++j) { simdgroup_multiply(o_reg[j], dmat, o_reg[j]); }

        #pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            simdgroup_half8x8 ma;
            simdgroup_load(ma, sh_ph + ks * 8u, SCH, ulong2(0, 0), false);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, sh_kvh + (ks * 8u) * SDH + d0 + j * 8u, SDH, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(o_reg[j], ma, mb, o_reg[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (gqa_n == 8u) {
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            simdgroup_store(o_reg[j], b3f + ((tok_m * pc.split_k + sk_id) * pc.n_head + h0) * HD + d0 + j * 8u, HD, ulong2(0, 0), false);
        }
    } else {
        // Safe guarded store when gqa_n < 8 (e.g. GQA 4:1 or 6:1) so trailing rows don't clobber next head!
        threadgroup float* sg_stg = sh_s + sg * 64u;
        uint r_loc = lane >> 3u;
        uint c_loc = lane & 7u;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            simdgroup_store(o_reg[j], sg_stg, 8u, ulong2(0, 0), false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint rr = r_loc; rr < gqa_n; rr += 4u) {
                b3f[((tok_m * pc.split_k + sk_id) * pc.n_head + h0 + rr) * HD + d0 + j * 8u + c_loc] = sg_stg[rr * 8u + c_loc];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (tid < gqa_n) {
        uint ml_off = ((tok_m * pc.split_k + sk_id) * pc.n_head + h0 + tid) * 2u;
        b4f[ml_off] = sh_m[tid];
        b4f[ml_off + 1u] = sh_l[tid];
    }
#endif
}
