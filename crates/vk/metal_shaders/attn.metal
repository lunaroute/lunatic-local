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

struct Pc {
    uint  op;
    uint  pos;     // for ATTEND_PREFILL: `pos0 | (n_tok << 16)`
    uint  ctx;
    uint  n_heads;
    uint  n_kv;
    uint  hd;
    float scale;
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

    // Shared 28.1 KiB threadgroup pool used by both `ATTEND_PREFILL` (`simdgroup_matrix` FA) and `ATTEND` (`M=1` decode)!
    constexpr uint STRIDE_H = 264u;
    threadgroup half  sh_q[32u * STRIDE_H];  // 16,896 B (aliased as `sh_o[8][128]` = 8,192 B in `ATTEND`!)
    threadgroup half  sh_kv[16u * STRIDE_H]; //  8,448 B
    threadgroup float sh_s[32u * 17u];       //  2,176 B (aliased as `sm[8]` in fallback!)
    threadgroup half  sh_p[32u * 16u];       //  1,024 B
    threadgroup float sh_alpha[32];          //    128 B (aliased as `sh_m[8]` in `ATTEND`!)
    threadgroup float sh_l[32];              //    128 B

    if (pc.op == ATTEND_PREFILL && pc.hd == 256u) {

        uint pos0     = pc.pos & 0xFFFFu;
        uint l_main   = (pc.pos >> 24u) & 0xFu;
        uint parent_b = pc.pos >> 28u;
        // When `l_main == 0` (standard prefill chunk, e.g. `n_tok == 512 = 0x0200`), bits `16..31` hold full 16-bit `n_tok`!
        uint n_tok    = (l_main > 0u) ? ((pc.pos >> 16u) & 0xFFu) : (pc.pos >> 16u);
        uint q_tile   = wg_id.x / pc.n_heads;
        uint h      = wg_id.x - q_tile * pc.n_heads;
        uint q_base = q_tile * 32u;
        if (q_base >= n_tok) return;

        uint rep      = pc.n_heads / pc.n_kv;
        uint kvh      = h / rep;
        uint q_stride = pc.n_heads * 256u;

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

        // Cooperatively load `32 x 256` Q (`* pc.scale`) into `sh_q`
        for (uint idx = t; idx < 32u * 256u; idx += 256u) {
            uint qr = idx >> 8u;
            uint qc = idx & 255u;
            uint gt = q_base + qr;
            sh_q[qr * STRIDE_H + qc] = (gt < n_tok)
                ? half(A[(gt * 2u * q_stride) + h * 256u + qc] * pc.scale)
                : 0.0h;
        }
        if (t < 32u) {
            sh_l[t] = 0.0f;
            sh_alpha[t] = -3.4e38f; // reuse `sh_alpha` initially? No, keep `m_row` in warp 0!
        }

        uint sg_q = warp >> 1u;        // 0..3 -> Q rows `sg_q * 8 .. sg_q * 8 + 7`
        uint sg_h = warp & 1u;         // 0..1 -> K half `0..7` / `8..15`, and V dims `0..127` / `128..255`
        uint q0   = sg_q * 8u;
        uint d0   = sg_h * 128u;

        simdgroup_float8x8 o_acc[16];
        #pragma unroll
        for (uint d8 = 0u; d8 < 16u; ++d8) {
            o_acc[d8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        float m_prev = -3.4e38f; // maintained by `warp == 0` (`lane < 32` -> 1 thread per Q row `0..31`!)
        float l_prev = 0.0f;

        uint max_q_tok = min(q_base + 31u, n_tok - 1u);
        uint max_kv    = (l_main > 0u) ? (pos0 + n_tok) : (pos0 + max_q_tok + 1u);
        device const half* K_h = reinterpret_cast<device const half*>(K);
        device const half* V_h = reinterpret_cast<device const half*>(V);

        for (uint k0 = 0u; k0 < max_kv; k0 += 16u) {
            // 1. Load `16 x 256` K tile (`half4` vectorized: `16 * 64 = 1024` `half4`s across 256 threads = 4 `half4` loads/thread!)
            for (uint idx4 = t; idx4 < 16u * 64u; idx4 += 256u) {
                uint kr = idx4 >> 6u;
                uint kc = (idx4 & 63u) * 4u;
                uint kp = k0 + kr;
                half4 kv4 = (kp < max_kv)
                    ? *reinterpret_cast<device const half4*>(K_h + (kp * kvw + kvh * 256u + kc))
                    : half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(sh_kv + kr * STRIDE_H + kc) = kv4;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 2. Hardware `simdgroup_matrix` `Q[8x256] @ K[8x256]^T` (`1` `8x8` tile per warp!)
            simdgroup_float8x8 s_tile = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            uint k_sub = sg_h * 8u;
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ++ks) {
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

            // While warp 0 finishes softmax, load `16 x 256` V tile after barrier!
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Rescale `o_acc[0..15]` by per-row `alpha` (`tr0`, `tr1`) and load `V` into `sh_kv`
            float a_r0 = sh_alpha[q0 + tr0];
            float a_r1 = sh_alpha[q0 + tr1];
            #pragma unroll
            for (uint d8 = 0u; d8 < 16u; ++d8) {
                o_acc[d8].thread_elements()[0] *= a_r0;
                o_acc[d8].thread_elements()[1] *= a_r1;
            }
            for (uint idx4 = t; idx4 < 16u * 64u; idx4 += 256u) {
                uint vr = idx4 >> 6u;
                uint vc = (idx4 & 63u) * 4u;
                uint vp = k0 + vr;
                half4 vv4 = (vp < max_kv)
                    ? *reinterpret_cast<device const half4*>(V_h + (vp * kvw + kvh * 256u + vc))
                    : half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(sh_kv + vr * STRIDE_H + vc) = vv4;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 4. Hardware `simdgroup_matrix` `P[8x16] @ V[16x128]` (`16` `8x8` tiles per warp!)
            simdgroup_half8x8 mp0, mp1;
            simdgroup_load(mp0, sh_p + q0 * 16u + 0u, 16u, ulong2(0, 0), false);
            simdgroup_load(mp1, sh_p + q0 * 16u + 8u, 16u, ulong2(0, 0), false);
            #pragma unroll
            for (uint d8 = 0u; d8 < 16u; ++d8) {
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
        float inv0 = (gr0 < n_tok && sh_l[q0 + tr0] > 0.0f) ? (1.0f / sh_l[q0 + tr0]) : 0.0f;
        float inv1 = (gr1 < n_tok && sh_l[q0 + tr1] > 0.0f) ? (1.0f / sh_l[q0 + tr1]) : 0.0f;
        #pragma unroll
        for (uint d8 = 0u; d8 < 16u; ++d8) {
            uint col0 = d0 + d8 * 8u + tc0;
            uint col1 = d0 + d8 * 8u + tc1;
            if (gr0 < n_tok) {
                float gv = A[(gr0 * 2u * q_stride) + q_stride + h * 256u + col0];
                float sig = 1.0f / (1.0f + exp(-gv));
                O_h[(gr0 * pc.n_heads + h) * 256u + col0] = half(o_acc[d8].thread_elements()[0] * inv0 * sig);
            }
            if (gr1 < n_tok) {
                float gv = A[(gr1 * 2u * q_stride) + q_stride + h * 256u + col1];
                float sig = 1.0f / (1.0f + exp(-gv));
                O_h[(gr1 * pc.n_heads + h) * 256u + col1] = half(o_acc[d8].thread_elements()[1] * inv1 * sig);
            }
        }
        return;
    }

    // ATTEND / ATTEND_SIGMUL_QUANT / ATTEND_DFLASH / ATTEND_PREFILL fallback: 1 WG (256 threads) per (token, Q head)!
    uint eff_pos = (pc.pos == 0xFFFFFFFFu) ? pos_buf[0] : pc.pos;
    bool is_pf = (pc.op == ATTEND_PREFILL);
    bool is_df = (pc.op == ATTEND_DFLASH);
    bool fuse_sigq = (pc.op == ATTEND_SIGMUL_QUANT);
    uint tok = (is_pf || is_df) ? (wg_id.x / pc.n_heads) : 0u;
    uint h   = (is_pf || is_df) ? (wg_id.x - tok * pc.n_heads) : wg_id.x;
    uint pos0_df = pc.pos & 0xFFFFu;
    uint ntok_df = pc.pos >> 16u;
    if (is_pf || is_df) eff_pos = pos0_df + tok;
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
        uint qb = is_pf ? (tok * 2u * q_stride + h * hd) : (is_df ? (tok * q_stride + h * hd) : (h * hd));
        for (uint c = 0u; c < n_pairs; ++c) {
            uint d0 = (c * 32u + lane) * 2u;
            q2[c]   = float2(A[qb + d0], A[qb + d0 + 1u]) * pc.scale;
            acc2[c] = float2(0.0f);
        }

        float m_w = -3.4e38f;
        float l_w = 0.0f;
        for (uint p = kv_start + warp; p < kv_len; p += 8u) {
            uint row_u = p * kvw2 + kvh2;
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
            sh_o[warp * 128u + c * 32u + lane] = acc2[c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (fuse_sigq && hd == 256u) {
            // All 256 threads (`8` warps x `32` lanes) reconstruct 1 output float `t in 0..255`,
            // multiply by `sigmoid(gate)`, and quantize directly in registers to `O` (`q8_attn`) + `scr` (`sa_attn`)!
            float m_all = -3.4e38f;
            #pragma unroll
            for (uint w = 0u; w < 8u; ++w) {
                if (sh_l[w] > 0.0f) m_all = max(m_all, sh_m[w]);
            }
            float l_all = 0.0f;
            float o_val = 0.0f;
            uint pair_i = t >> 1u;
            bool is_odd = (t & 1u) != 0u;
            #pragma unroll
            for (uint w = 0u; w < 8u; ++w) {
                if (sh_l[w] > 0.0f) {
                    float e_w = exp(sh_m[w] - m_all);
                    l_all += sh_l[w] * e_w;
                    float2 p2 = sh_o[w * 128u + pair_i];
                    o_val = fma(is_odd ? p2.y : p2.x, e_w, o_val);
                }
            }
            float gv = A[q_stride + qb + t];
            float y  = (o_val / l_all) / (1.0f + exp(-gv));
            B[qb + t] = y;
            float amax = simd_max(fabs(y));
            float d    = amax * (1.0f / 127.0f);
            float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q0 = clamp(int(rint(y * inv)), -127, 127);
            int q1 = simd_shuffle_xor(q0, 1u);
            int q2 = simd_shuffle_xor(q0, 2u);
            int q3 = simd_shuffle_xor(q1, 2u);
            uint grp_idx = h * 8u + warp;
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
                    o_all = fma(sh_o[w * 128u + t], float2(e_w), o_all);
                }
            }
            float inv_l = 1.0f / l_all;
            if (is_pf) {
                uint gb = qb + q_stride + t * 2u;
                float g0 = 1.0f / (1.0f + exp(-A[gb + 0u]));
                float g1 = 1.0f / (1.0f + exp(-A[gb + 1u]));
                device half2* O_h2 = reinterpret_cast<device half2*>(O);
                O_h2[(tok * pc.n_heads + h) * hd2 + t] = half2(half(o_all.x * inv_l * g0), half(o_all.y * inv_l * g1));
            } else if (is_df) {
                device half2* O_h2 = reinterpret_cast<device half2*>(O);
                O_h2[(tok * pc.n_heads + h) * hd2 + t] = half2(half(o_all.x * inv_l), half(o_all.y * inv_l));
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
