// LMTL_SLOTS: 0, 1, 2, 3, 4, 5, 6
// LMTL_PUSH: 30
// Native Apple Silicon MSL kernel for Qwen3.5 KV append, coalesced online-softmax GQA decode attention,
// and hardware `simdgroup_matrix` (`8x8`) Causal GQA Prefill FlashAttention (`ATTEND_PREFILL = 2`)!
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constexpr constant uint APPEND              = 0u;
constexpr constant uint ATTEND              = 1u;
constexpr constant uint ATTEND_PREFILL      = 2u;
constexpr constant uint ATTEND_SIGMUL_QUANT = 3u;
constexpr constant uint ATTEND_DFLASH       = 4u;
constexpr constant uint ATTEND_PLAIN_QUANT  = 6u; // Hy-MT3, 128-wide, no gate
constexpr constant uint ATTEND_TRANSLATION_BATCH = 7u; // one query per independent KV slot
constexpr constant uint ATTEND_PLAIN_PREFILL = 5u; // packed Q, pos = full-width pos0, ctx = token count
#ifndef SPEC_0
#define SPEC_0 256u
#endif
// Specialize the matrix tile at pipeline compilation; decode and DFlash keep the default.
#ifndef SPEC_3
#define SPEC_3 0u
#endif
constexpr constant uint FA_HD = SPEC_0;
constexpr constant uint KV_WARPS = 8u;
constexpr constant uint KV_STRIDE = (FA_HD == 128u) ? 64u : 128u;

struct Pc {
    uint  op;
    uint  pos;     // full-width `pos0` (`0xFFFFFFFF` = read `pos_buf[0]`, `0xFFFFFFFE` = segmented prefill, bit 29 = plain-prefill frame slot)
    uint  ctx;
    uint  n_heads;
    uint  n_kv;
    uint  hd;
    float scale;
    uint  meta;    // ATTEND_PREFILL/ATTEND_PLAIN_PREFILL/ATTEND_DFLASH: `n_tok | (l_main << 16) | (parent_b << 24)`
};

kernel void main0(
    device const float* A       [[buffer(0)]],
    device float*       B       [[buffer(1)]],
    device uint*        K       [[buffer(2)]],
    device uint*        V       [[buffer(3)]],
    device float*       O       [[buffer(4)]],
    device float*       scr     [[buffer(5)]],
    device const uint*  pos_buf [[buffer(6)]],
    constant Pc&        pc      [[buffer(30)]],
    uint3               wg_id [[threadgroup_position_in_grid]],
    uint3               gid   [[thread_position_in_grid]],
    uint                t     [[thread_index_in_threadgroup]],
    uint                lane  [[thread_index_in_simdgroup]],
    uint                warp  [[simdgroup_index_in_threadgroup]]
) {
    (void)scr;
#ifdef SPEC_1
    if (pc.op != SPEC_1 || pc.hd != FA_HD) return;
#endif
    uint kvw  = pc.n_kv * pc.hd;
    uint kvw2 = kvw >> 1u;

    if (pc.op == APPEND) {
        uint eff_pos = (pc.pos == 0xFFFFFFFFu) ? pos_buf[0] : pc.pos;
        uint i = gid.x;
        if (i < kvw2) {
            K[eff_pos * kvw2 + i] = as_type<uint>(half2(half(A[2u * i]), half(A[2u * i + 1u])));
            V[eff_pos * kvw2 + i] = as_type<uint>(half2(half(B[2u * i]), half(B[2u * i + 1u])));
        }
        return;
    }

    // Shared prefill / decode pool. The byte counts below are for FA_HD=256;
    // at 128, sh_q and sh_kv shrink to 8704 and 4352 bytes respectively.
    constexpr uint STRIDE_H = FA_HD + 8u;
    threadgroup half  sh_q[32u * STRIDE_H];  // 16,896 B (aliased as `sh_o[8][128]` = 8,192 B in `ATTEND`!)
    threadgroup half  sh_kv[16u * STRIDE_H]; //  8,448 B
    threadgroup float sh_s[32u * 17u];       //  2,176 B (aliased as `sm[8]` in fallback!)
    threadgroup half  sh_p[32u * 16u];       //  1,024 B
    threadgroup float sh_alpha[32];          //    128 B (aliased as `sh_m[8]` in `ATTEND`!)
    threadgroup float sh_l[32];              //    128 B

    if ((pc.op == ATTEND_PREFILL || pc.op == ATTEND_PLAIN_PREFILL) && pc.hd == FA_HD) {
        constexpr bool gated = FA_HD == 256u;

        bool is_seg   = (pc.pos == 0xFFFFFFFEu);
        device const uint* fr = reinterpret_cast<device const uint*>(scr);
        uint pos0     = is_seg ? fr[0] : pc.pos;
        uint slot = 0u;
        if (!gated && !is_seg && (pos0 & 0x20000000u)) {
            slot = fr[8];
            pos0 &= 0x1FFFFFFFu;
        }
        uint n_tok    = pc.meta & 0xFFFFu;
        uint l_main   = (is_seg || !gated) ? 0u : ((pc.meta >> 16u) & 0xFFu);
        uint parent_b = is_seg ? 0u : (pc.meta >> 24u);
        uint seg_off  = 0u;
        uint kv_off   = 0u;
        if (is_seg) {
            uint n_segs = fr[5];
            if (wg_id.z >= n_segs) return;
            uint stab = fr[6] + wg_id.z * 4u;
            seg_off = fr[stab];
            n_tok   = fr[stab + 1u];
            kv_off  = gated ? seg_off : fr[stab + 2u];
        }
        uint q_tile   = wg_id.x / pc.n_heads;
        uint h      = wg_id.x - q_tile * pc.n_heads;
        uint q_base = q_tile * 32u;
        if (q_base >= n_tok) return;

        uint rep      = pc.n_heads / pc.n_kv;
        uint kvh      = h / rep;
        uint q_stride = pc.n_heads * FA_HD;

        // Discover `simdgroup_float8x8` `(tr, tc)` mapping once
        if (t < 64u) sh_s[t] = float(t);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 idx_m;
        simdgroup_load(idx_m, sh_s, 8u, ulong2(0, 0), false);
        uint rc0 = uint(idx_m.thread_elements()[0]);
        uint rc1 = uint(idx_m.thread_elements()[1]);
        uint tr0 = rc0 >> 3u, tc0 = rc0 & 7u;
        uint tr1 = rc1 >> 3u, tc1 = rc1 & 7u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Cooperatively load 32 query rows.
        for (uint idx = t; idx < 32u * FA_HD; idx += 256u) {
            uint qr = idx / FA_HD;
            uint qc = idx % FA_HD;
            uint gt = q_base + qr;
            uint g_tok = seg_off + gt;
            sh_q[qr * STRIDE_H + qc] = (gt < n_tok)
                ? half(A[(g_tok * (gated ? 2u : 1u) * q_stride) + h * FA_HD + qc] * pc.scale)
                : 0.0h;
        }
        if (t < 32u) {
            sh_l[t] = 0.0f;
            sh_alpha[t] = -3.4e38f; // reuse `sh_alpha` initially? No, keep `m_row` in warp 0!
        }

        uint sg_q = warp >> 1u;        // 0..3 -> Q rows `sg_q * 8 .. sg_q * 8 + 7`
        uint sg_h = warp & 1u;         // first or second half of the K rows and V columns
        uint q0   = sg_q * 8u;
        uint d0   = sg_h * (FA_HD / 2u);

        constexpr uint tiles = FA_HD / 16u;
        simdgroup_float8x8 o_acc[tiles];
        #pragma unroll
        for (uint d8 = 0u; d8 < tiles; ++d8) {
            o_acc[d8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        float m_prev = -3.4e38f; // maintained by `warp == 0` (`lane < 32` -> 1 thread per Q row `0..31`!)
        float l_prev = 0.0f;

        uint max_q_tok = min(q_base + 31u, n_tok - 1u);
        uint max_kv    = (l_main > 0u) ? (pos0 + n_tok) : (pos0 + max_q_tok + 1u);
        device const half* K_h = reinterpret_cast<device const half*>(K);
        device const half* V_h = reinterpret_cast<device const half*>(V);

        for (uint k0 = 0u; k0 < max_kv; k0 += 16u) {
            // 1. Load 16 rows of K as half4 vectors.
            for (uint idx4 = t; idx4 < 16u * (FA_HD / 4u); idx4 += 256u) {
                uint kr = idx4 / (FA_HD / 4u);
                uint kc = (idx4 % (FA_HD / 4u)) * 4u;
                uint kp = k0 + kr;
                uint kp_phys = (is_seg && kp >= pos0) ? (kv_off + kp) : slot + kp;
                half4 kv4 = (kp < max_kv)
                    ? *reinterpret_cast<device const half4*>(K_h + (kp_phys * kvw + kvh * FA_HD + kc))
                    : half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(sh_kv + kr * STRIDE_H + kc) = kv4;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 2. Q @ K^T: one 8x8 score tile per warp.
            simdgroup_float8x8 s_tile = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            uint k_sub = sg_h * 8u;
            #pragma unroll
            for (uint ks = 0u; ks < FA_HD / 8u; ++ks) {
                simdgroup_half8x8 mq, mk;
                simdgroup_load(mq, sh_q  + q0 * STRIDE_H + ks * 8u,    STRIDE_H, ulong2(0, 0), false);
                simdgroup_load(mk, sh_kv + k_sub * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_tile, mq, mk, s_tile);
            }
            sh_s[(q0 + tr0) * 17u + (k_sub + tc0)] = s_tile.thread_elements()[0];
            sh_s[(q0 + tr1) * 17u + (k_sub + tc1)] = s_tile.thread_elements()[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 3. Warp 0 (`lane = 0..31`, 1 lane per Q row `0..31`!) applies causal / 2-branch Weaver tree mask & online-softmax update!
            if (warp == 0u) {
                uint qr = lane;
                uint gt = q_base + qr;
                uint q_pos = pos0 + gt;
                bool is_alt = (l_main > 0u && gt >= l_main);
                float m_new = m_prev;
                if (gt < n_tok) {
                    #pragma unroll
                    for (uint kc = 0u; kc < 16u; ++kc) {
                        uint kp = k0 + kc;
                        bool vis = !is_alt ? (kp <= q_pos) : ((kp <= pos0 + parent_b) || (kp >= pos0 + l_main && kp <= q_pos));
                        float sv = vis ? sh_s[qr * 17u + kc] : -3.4e38f;
                        sh_s[qr * 17u + kc] = sv;
                        m_new = max(m_new, sv);
                    }
                    float alpha = (l_prev > 0.0f) ? exp(m_prev - m_new) : 0.0f;
                    float l_new = l_prev * alpha;
                    #pragma unroll
                    for (uint kc = 0u; kc < 16u; ++kc) {
                        uint kp = k0 + kc;
                        bool vis = !is_alt ? (kp <= q_pos) : ((kp <= pos0 + parent_b) || (kp >= pos0 + l_main && kp <= q_pos));
                        float pv = vis ? exp(sh_s[qr * 17u + kc] - m_new) : 0.0f;
                        l_new += pv;
                        sh_p[qr * 16u + kc] = half(pv);
                    }
                    m_prev = m_new;
                    l_prev = l_new;
                    sh_alpha[qr] = alpha;
                    sh_l[qr]     = l_new;
                } else {
                    sh_alpha[qr] = 0.0f;
                    #pragma unroll
                    for (uint kc = 0u; kc < 16u; ++kc) sh_p[qr * 16u + kc] = 0.0h;
                }
            }

            // QK's barrier released sh_kv. V staging does not touch the
            // softmax scratch, so one barrier can publish both results.
            for (uint idx4 = t; idx4 < 16u * (FA_HD / 4u); idx4 += 256u) {
                uint vr = idx4 / (FA_HD / 4u);
                uint vc = (idx4 % (FA_HD / 4u)) * 4u;
                uint vp = k0 + vr;
                uint vp_phys = (is_seg && vp >= pos0) ? (kv_off + vp) : slot + vp;
                half4 vv4 = (vp < max_kv)
                    ? *reinterpret_cast<device const half4*>(V_h + (vp_phys * kvw + kvh * FA_HD + vc))
                    : half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(sh_kv + vr * STRIDE_H + vc) = vv4;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float a_r0 = sh_alpha[q0 + tr0];
            float a_r1 = sh_alpha[q0 + tr1];
            // With specialization 3 a row's output is rescaled only when its alpha is not
            // exactly 1: x * 1.0f is x for every x, so skipping it changes no bit, and the running
            // maximum of a row rarely rises once a few key steps are in. The rescale is the
            // largest part of what this kernel costs under sustained load on an M5 Ultra (sixty
            // back-to-back batches of eight dispatches: 342 against 180 ms), where it takes 36 to
            // 42 percent off a long prompt's first token through the server; a base M1 and an M2
            // Ultra gain 5 to 9 percent. On an M6 the same guard as a runtime branch cost 4 to 11
            // percent, so the specialization is requested only for the measured chips and every
            // other build compiles this loop exactly as before.
            #pragma unroll
            for (uint d8 = 0u; d8 < tiles; ++d8) {
                #if SPEC_3
                if (a_r0 != 1.0f) {
                    o_acc[d8].thread_elements()[0] *= a_r0;
                }
                if (a_r1 != 1.0f) {
                    o_acc[d8].thread_elements()[1] *= a_r1;
                }
                #else
                o_acc[d8].thread_elements()[0] *= a_r0;
                o_acc[d8].thread_elements()[1] *= a_r1;
                #endif
            }

            // 4. P @ V: each warp owns half of the head's output channels.
            simdgroup_half8x8 mp0, mp1;
            simdgroup_load(mp0, sh_p + q0 * 16u + 0u, 16u, ulong2(0, 0), false);
            simdgroup_load(mp1, sh_p + q0 * 16u + 8u, 16u, ulong2(0, 0), false);
            #pragma unroll
            for (uint d8 = 0u; d8 < tiles; ++d8) {
                simdgroup_half8x8 mv0, mv1;
                simdgroup_load(mv0, sh_kv + 0u * STRIDE_H + d0 + d8 * 8u, STRIDE_H, ulong2(0, 0), false);
                simdgroup_load(mv1, sh_kv + 8u * STRIDE_H + d0 + d8 * 8u, STRIDE_H, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(o_acc[d8], mp0, mv0, o_acc[d8]);
                simdgroup_multiply_accumulate(o_acc[d8], mp1, mv1, o_acc[d8]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 5. Normalize by `1 / sh_l[row]`, fuse `sigmoid(gate)`, and store `half` output!
        device half* O_h = reinterpret_cast<device half*>(O);
        uint gr0 = q_base + q0 + tr0;
        uint gr1 = q_base + q0 + tr1;
        uint g_tok0 = seg_off + gr0;
        uint g_tok1 = seg_off + gr1;
        float inv0 = (gr0 < n_tok && sh_l[q0 + tr0] > 0.0f) ? (1.0f / sh_l[q0 + tr0]) : 0.0f;
        float inv1 = (gr1 < n_tok && sh_l[q0 + tr1] > 0.0f) ? (1.0f / sh_l[q0 + tr1]) : 0.0f;
        #pragma unroll
        for (uint d8 = 0u; d8 < tiles; ++d8) {
            uint col0 = d0 + d8 * 8u + tc0;
            uint col1 = d0 + d8 * 8u + tc1;
            if (gr0 < n_tok) {
                float sig = gated ? 1.0f / (1.0f + exp(-A[(g_tok0 * 2u + 1u) * q_stride + h * FA_HD + col0])) : 1.0f;
                O_h[(g_tok0 * pc.n_heads + h) * FA_HD + col0] = half(o_acc[d8].thread_elements()[0] * inv0 * sig);
            }
            if (gr1 < n_tok) {
                float sig = gated ? 1.0f / (1.0f + exp(-A[(g_tok1 * 2u + 1u) * q_stride + h * FA_HD + col1])) : 1.0f;
                O_h[(g_tok1 * pc.n_heads + h) * FA_HD + col1] = half(o_acc[d8].thread_elements()[1] * inv1 * sig);
            }
        }
        return;
    }

    // ATTEND / ATTEND_SIGMUL_QUANT / ATTEND_DFLASH / ATTEND_PREFILL fallback: 1 WG (256 threads) per (token, Q head)!
    uint eff_pos = (pc.pos == 0xFFFFFFFFu) ? pos_buf[0] : pc.pos;
    bool batch_row = pc.op == ATTEND_TRANSLATION_BATCH;
    bool plain = pc.op == ATTEND_PLAIN_PREFILL || batch_row;
    bool is_pf = (pc.op == ATTEND_PREFILL) || plain;
    bool is_df = (pc.op == ATTEND_DFLASH);
    bool is_seg_pf = is_pf && (pc.pos == 0xFFFFFFFEu);
    bool fuse_sigq = (pc.op == ATTEND_SIGMUL_QUANT);
    uint tok = (is_pf || is_df) ? (wg_id.x / pc.n_heads) : 0u;
    uint h   = (is_pf || is_df) ? (wg_id.x - tok * pc.n_heads) : wg_id.x;
    uint seg_off = 0u;
    uint pos0_df = pc.pos;
    uint ntok_df = pc.meta & 0xFFFFu;
    if (is_seg_pf) {
        device const uint* fr = reinterpret_cast<device const uint*>(scr);
        uint n_segs = fr[5];
        if (wg_id.z >= n_segs) return;
        uint stab = fr[6] + wg_id.z * 4u;
        seg_off = fr[stab];
        uint seg_len = fr[stab + 1u];
        if (tok >= seg_len) return;
        pos0_df = fr[0];
        ntok_df = seg_len;
    }
    if (is_pf || is_df) eff_pos = pos0_df + tok;
    uint slot = 0u;
    if (batch_row) {
        device const uint* fr = reinterpret_cast<device const uint*>(scr);
        slot = fr[8u + 2u * tok];
        eff_pos = fr[9u + 2u * tok];
    }
    uint g_tok = is_seg_pf ? (seg_off + tok) : tok;
    uint rep = pc.n_heads / pc.n_kv;
    uint kvh = h / rep;
    uint hd  = pc.hd;
    uint hd2 = hd >> 1u;
    uint kvh2 = kvh * hd2;
    uint kv_len   = (is_df && pc.ctx == 0u) ? (pos0_df + ntok_df) : (eff_pos + 1u);
    uint kv_start = (is_df && pc.ctx > 0u && eff_pos + 1u > pc.ctx) ? (eff_pos + 1u - pc.ctx) : 0u;

    if (hd <= 256u && (hd & 63u) == 0u) {
        constexpr uint MAX_PAIRS_PER_LANE = 4u;
        uint n_pairs = hd2 >> 5u;
        float2 q2[MAX_PAIRS_PER_LANE];
        float2 acc2[MAX_PAIRS_PER_LANE];
        uint q_stride = pc.n_heads * hd;
        uint qb = g_tok * (is_pf && !plain ? 2u : 1u) * q_stride + h * hd;
        for (uint c = 0u; c < n_pairs; ++c) {
            uint d0 = (c * 32u + lane) * 2u;
            q2[c]   = float2(A[qb + d0], A[qb + d0 + 1u]) * pc.scale;
            acc2[c] = float2(0.0f);
        }

        float m_w = -3.4e38f;
        float l_w = 0.0f;
        uint cursor = kv_start + warp;
#if defined(SPEC_1) && SPEC_1 == 6u && SPEC_0 == 128u && defined(SPEC_2) && SPEC_2 > 1
        // Stage several independent KV loads per lane before the dependent
        // online-softmax updates. The scalar tail never reads beyond kv_len.
        constexpr uint batch = SPEC_2;
        for (; cursor + (batch - 1u) * KV_WARPS < kv_len; cursor += batch * KV_WARPS) {
            float scores[batch];
            half2 values[batch][2];
            #pragma unroll
            for (uint i = 0; i < batch; ++i) {
                uint base = (cursor + i * KV_WARPS) * kvw2 + kvh2 + lane;
                float d = 0.0f;
                #pragma unroll
                for (uint c = 0; c < 2; ++c) {
                    float2 k = float2(as_type<half2>(K[base + c * 32u]));
                    values[i][c] = as_type<half2>(V[base + c * 32u]);
                    d = fma(q2[c].x, k.x, fma(q2[c].y, k.y, d));
                }
                scores[i] = simd_sum(d);
            }
            #pragma unroll
            for (uint i = 0; i < batch; ++i) {
                float next = max(m_w, scores[i]);
                float alpha = exp(m_w - next);
                float w = exp(scores[i] - next);
                l_w = l_w * alpha + w;
                m_w = next;
                #pragma unroll
                for (uint c = 0; c < 2; ++c) {
                    acc2[c] = fma(float2(w), float2(values[i][c]), acc2[c] * alpha);
                }
            }
        }
#endif
        for (uint p = cursor; p < kv_len; p += KV_WARPS) {
            // Independent translations share the read-only instruction KV at [0, pc.pos).
            uint kp_phys = p;
            if (is_seg_pf && p >= pos0_df) kp_phys += seg_off;
            if (batch_row && p >= pc.pos) kp_phys += slot;
            uint row_u = kp_phys * kvw2 + kvh2;
            float dot_p = 0.0f;
            for (uint c = 0u; c < n_pairs; ++c) {
                float2 kv = float2(as_type<half2>(K[row_u + c * 32u + lane]));
                dot_p = fma(q2[c].x, kv.x, fma(q2[c].y, kv.y, dot_p));
            }
            float score = simd_sum(dot_p);
            float m_new = max(m_w, score);
            float alpha = exp(m_w - m_new);
            float w     = exp(score - m_new);
            l_w = l_w * alpha + w;
            m_w = m_new;
            for (uint c = 0u; c < n_pairs; ++c) {
                float2 vv = float2(as_type<half2>(V[row_u + c * 32u + lane]));
                acc2[c] = fma(float2(w), vv, acc2[c] * alpha);
            }
        }

        threadgroup float*  sh_m = sh_alpha;
        threadgroup float2* sh_o = reinterpret_cast<threadgroup float2*>(sh_q);
        if (lane == 0u) {
            sh_m[warp] = m_w;
            sh_l[warp] = l_w;
        }
        for (uint c = 0u; c < n_pairs; ++c) {
            sh_o[warp * KV_STRIDE + c * 32u + lane] = acc2[c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((fuse_sigq && hd == 256u) || pc.op == ATTEND_PLAIN_QUANT) {
            // One SIMD group per 32-channel Q8 block. All 8 groups participated
            // in the KV reduction; only four need to pack a 128-wide head.
            if (t >= hd) return;
            float m_all = -3.4e38f;
            #pragma unroll
            for (uint w = 0u; w < KV_WARPS; ++w) {
                if (sh_l[w] > 0.0f) m_all = max(m_all, sh_m[w]);
            }
            float l_all = 0.0f;
            float o_val = 0.0f;
            uint pair_i = t >> 1u;
            bool is_odd = (t & 1u) != 0u;
            #pragma unroll
            for (uint w = 0u; w < KV_WARPS; ++w) {
                if (sh_l[w] > 0.0f) {
                    float e_w = exp(sh_m[w] - m_all);
                    l_all += sh_l[w] * e_w;
                    float2 p2 = sh_o[w * KV_STRIDE + pair_i];
                    o_val = fma(is_odd ? p2.y : p2.x, e_w, o_val);
                }
            }
            float y = fuse_sigq ? (o_val / l_all) / (1.0f + exp(-A[q_stride + qb + t]))
                                : o_val * (1.0f / l_all);
            B[qb + t] = y;
            float amax = simd_max(fabs(y));
            float d    = amax * (1.0f / 127.0f);
            float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q0 = clamp(int(rint(y * inv)), -127, 127);
            int q1 = simd_shuffle_xor(q0, 1u);
            int q2 = simd_shuffle_xor(q0, 2u);
            int q3 = simd_shuffle_xor(q1, 2u);
            uint grp_idx = (qb >> 5u) + warp;
            if ((lane & 3u) == 0u) {
                uint pk = (uint(q0) & 0xFFu)
                        | ((uint(q1) & 0xFFu) << 8u)
                        | ((uint(q2) & 0xFFu) << 16u)
                        | ((uint(q3) & 0xFFu) << 24u);
                O[grp_idx * 8u + (lane >> 2u)] = as_type<float>(pk);
            }
            if (lane == 0u) {
                scr[grp_idx] = d;
            }
            return;
        }

        if (t < hd2) {
            float m_all = -3.4e38f;
            #pragma unroll
            for (uint w = 0u; w < 8u; ++w) {
                if (sh_l[w] > 0.0f) m_all = max(m_all, sh_m[w]);
            }
            float l_all = 0.0f;
            float2 o_all = float2(0.0f);
            #pragma unroll
            for (uint w = 0u; w < 8u; ++w) {
                if (sh_l[w] > 0.0f) {
                    float e_w = exp(sh_m[w] - m_all);
                    l_all += sh_l[w] * e_w;
                    o_all = fma(sh_o[w * KV_STRIDE + t], float2(e_w), o_all);
                }
            }
            float inv_l = 1.0f / l_all;
            if (is_pf && !plain) {
                uint gb = qb + q_stride + t * 2u;
                float g0 = 1.0f / (1.0f + exp(-A[gb + 0u]));
                float g1 = 1.0f / (1.0f + exp(-A[gb + 1u]));
                device half2* O_h2 = reinterpret_cast<device half2*>(O);
                O_h2[(g_tok * pc.n_heads + h) * hd2 + t] = half2(half(o_all.x * inv_l * g0), half(o_all.y * inv_l * g1));
            } else if (is_df || plain) {
                device half2* O_h2 = reinterpret_cast<device half2*>(O);
                O_h2[(g_tok * pc.n_heads + h) * hd2 + t] = half2(half(o_all.x * inv_l), half(o_all.y * inv_l));
            } else {
                O[qb + t * 2u + 0u] = o_all.x * inv_l;
                O[qb + t * 2u + 1u] = o_all.y * inv_l;
            }
        }
        return;
    }

    threadgroup float* sm = sh_s;
    float lmax = -3.4e38f;
    for (uint p = t; p < kv_len; p += 256u) {
        float acc = 0.0f;
        uint kb = p * kvw2 + kvh2;
        uint qb = h * hd;
        for (uint ip = 0u; ip < hd2; ++ip) {
            float2 kk = float2(as_type<half2>(K[kb + ip]));
            acc += A[qb + 2u * ip] * kk.x + A[qb + 2u * ip + 1u] * kk.y;
        }
        acc *= pc.scale;
        scr[h * pc.ctx + p] = acc;
        lmax = max(lmax, acc);
    }
    lmax = simd_max(lmax);
    if (lane == 0u) sm[warp] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = max(max(max(sm[0], sm[1]), max(sm[2], sm[3])), max(max(sm[4], sm[5]), max(sm[6], sm[7])));
    float lsum = 0.0f;
    for (uint p = t; p < kv_len; p += 256u) lsum += exp(scr[h * pc.ctx + p] - mx);
    lsum = simd_sum(lsum);
    if (lane == 0u) sm[8u + warp] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = (sm[8]+sm[9]) + (sm[10]+sm[11]) + (sm[12]+sm[13]) + (sm[14]+sm[15]);
    for (uint i = t; i < hd; i += 256u) {
        float acc = 0.0f;
        uint vbase = kvh2 + (i >> 1u);
        for (uint p = 0u; p < kv_len; ++p) {
            float2 vv = float2(as_type<half2>(V[p * kvw2 + vbase]));
            float w0 = exp(scr[h * pc.ctx + p] - mx);
            acc += ((i & 1u) == 0u) ? (w0 * vv.x) : (w0 * vv.y);
        }
        O[h * hd + i] = acc / sum;
    }
}
