// LMTL_SLOTS: 0, 1, 2, 3, 4, 5, 6, 7, 8
// LMTL_PUSH: 30
// Native Apple Silicon `simdgroup_matrix` expert-grouped GEMM for the non-NVFP4 MoE formats
// (`gemm_misc_moe.metal`): FMT=0 Q5_0, FMT=1 IQ4_NL, FMT=2 IQ4_XS, FMT=3 Q4_K, FMT=4 Q5_K, FMT=5 Q8_0.
// FMT=6 Q6_K and FMT=7 Q2_K (per-16-element scales) fall back to the SPIRV-Cross path.
// Exact-integer FP16 MMA (`half(int8) x half(int8) -> exact FP32 dp32`) + FP32 block scale FMA.
// Tile: 64 rows x 32 slots, BK = 32, WG = 128 (4 simdgroups in 2x2: 2 row-tiles of 32 x 2 slot-tiles of 16).
// Dispatch: (ceil(n_rows / 64), max_tiles, 1), local_size_x = 128.
// Bindings: 0 codes, 1 params, 2 int8 acts (ivec4), 3 act scales, 4 tiles, 5 sorted_slots, 6 r_weight, 7 out
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 0u
#endif
constexpr constant uint FMT = SPEC_0;

struct Pc {
    uint n_rows;
    uint n_blocks;       // k/32 for Q5_0/IQ4_NL/Q8_0, k/256 for IQ4_XS/Q4_K/Q5_K
    uint act_stride_u32; // k / 4
    uint sa_stride;      // k / 32
    uint apply_rw;       // 0 gate_up (act_row = slot>>3, no routing weight), 1 down (act_row = slot, rwb applied)
};

constexpr constant uint STRIDE_H = 40u;
constexpr constant uint STRIDE2  = 20u;

constant half IQ4NL_H[16] = {
    -127.0h, -104.0h, -83.0h, -65.0h, -49.0h, -35.0h, -22.0h, -10.0h,
      1.0h,   13.0h,   25.0h,   38.0h,   53.0h,   69.0h,   89.0h,  113.0h
};

inline uint p8(device const uint* params, uint off) {
    return (params[off >> 2u] >> ((off & 3u) * 8u)) & 0xFFu;
}
inline float pi8f(uint v) {
    return float(int(v << 24u) >> 24);
}
inline uint u16_p(device const uint* params, uint bo) {
    return p8(params, bo) | (p8(params, bo + 1u) << 8u);
}
inline uint u32_p(device const uint* params, uint bo) {
    return u16_p(params, bo) | (u16_p(params, bo + 2u) << 16u);
}
inline float h16_p(device const uint* params, uint bo) {
    uint w = params[bo >> 2u];
    half2 h = as_type<half2>(w);
    return float(((bo & 2u) == 0u) ? h.x : h.y);
}

void scale_min_k4(uint j, uint base_bo, device const uint* params, thread uint& sc, thread uint& mn) {
    if (j < 4u) {
        sc = p8(params, base_bo + j) & 63u;
        mn = p8(params, base_bo + j + 4u) & 63u;
    } else {
        uint q = p8(params, base_bo + j + 4u);
        sc = (q & 15u) | ((p8(params, base_bo + j - 4u) >> 6u) << 4u);
        mn = (q >> 4u) | ((p8(params, base_bo + j) >> 6u) << 4u);
    }
}

kernel void main0(
    device const uint*  codes [[buffer(0)]],
    device const uint*  params [[buffer(1)]],
    device const int4*  act4   [[buffer(2)]],
    device const float* asc    [[buffer(3)]],
    device const uint*  tlb    [[buffer(4)]],
    device const uint*  slb    [[buffer(5)]],
    device const float* rwb    [[buffer(6)]],
    device float*       outv   [[buffer(7)]],
    constant Pc&        pc     [[buffer(30)]],
    uint3               wg_id  [[threadgroup_position_in_grid]],
    uint                tid    [[thread_index_in_threadgroup]],
    uint                sg_id  [[simdgroup_index_in_threadgroup]]
) {
    uint ti = wg_id.y;
    if (ti >= tlb[0]) return;

    threadgroup half2 sh_w[64u * STRIDE2];
    threadgroup half2 sh_a[32u * STRIDE2];
    threadgroup float sh_sa[32];
    threadgroup float sh_dw[64];
    threadgroup float sh_mw[64];
    threadgroup float sh_asum[32];
    threadgroup uint  sh_sl[32];
    threadgroup uint  sh_as[32];

    if (tid < 64u) {
        reinterpret_cast<threadgroup float*>(sh_w)[tid] = float(tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 idx_m;
    simdgroup_load(idx_m, reinterpret_cast<threadgroup float*>(sh_w), 8u, ulong2(0, 0), false);
    uint rc0 = uint(idx_m.thread_elements()[0]);
    uint rc1 = uint(idx_m.thread_elements()[1]);
    uint tr0 = rc0 >> 3u, tc0 = rc0 & 7u;
    uint tr1 = rc1 >> 3u, tc1 = rc1 & 7u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tb = 1u + ti * 3u;
    uint eid   = tlb[tb + 0u];
    uint start = tlb[tb + 1u];
    uint tlen  = tlb[tb + 2u];
    if (tid < 32u) {
        uint sl = (tid < tlen) ? slb[start + tid] : 0u;
        sh_sl[tid] = sl;
        sh_as[tid] = (pc.apply_rw == 0u) ? (sl >> 3u) : sl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup half* sh_wh = reinterpret_cast<threadgroup half*>(sh_w);
    threadgroup half* sh_ah = reinterpret_cast<threadgroup half*>(sh_a);

    uint row0 = wg_id.x * 64u;
    uint exp_row_base = eid * pc.n_rows;
    uint act_stride4  = pc.act_stride_u32 >> 2u;
    uint sa_str       = pc.sa_stride;
    uint n_k32        = (FMT == 0u || FMT == 1u || FMT == 5u) ? pc.n_blocks : (pc.n_blocks * 8u);
    bool has_asum     = (FMT == 0u || FMT == 3u || FMT == 4u);

    uint lr = tid >> 1u; // 0..63
    uint lh = tid & 1u;  // 0..1
    uint r_load = row0 + lr;
    bool r_valid = r_load < pc.n_rows;

    uint sg_m = sg_id >> 1u; // 0..1 (32 rows per sg)
    uint sg_n = sg_id & 1u;  // 0..1 (16 slots per sg)
    uint r_off = sg_m * 32u;
    uint m_off = sg_n * 16u;

    float acc0[4][2];
    float acc1[4][2];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        acc0[r][0] = 0.0f; acc0[r][1] = 0.0f;
        acc1[r][0] = 0.0f; acc1[r][1] = 0.0f;
    }

    for (uint k32 = 0u; k32 < n_k32; ++k32) {
        uint dst_w = lr * STRIDE2 + lh * 8u;
        if (r_valid) {
            uint total_row = exp_row_base + r_load;
            if (FMT == 0u) {
                uint pb = (total_row * pc.n_blocks + k32) * 6u;
                uint qh = u32_p(params, pb + 2u);
                uint cb = (total_row * pc.n_blocks + k32) * 4u;
                #pragma unroll
                for (uint lc = 0u; lc < 4u; ++lc) {
                    uint vui = codes[cb + lc];
                    uint qh_bits = (qh >> ((lh * 16u) + lc * 4u)) & 0xFu;
                    uint hb = ((qh_bits & 1u) << 4u) | (((qh_bits >> 1u) & 1u) << 12u)
                            | (((qh_bits >> 2u) & 1u) << 20u) | (((qh_bits >> 3u) & 1u) << 28u);
                    uint nib = (lh == 0u) ? (vui & 0x0F0F0F0Fu) : ((vui >> 4u) & 0x0F0F0F0Fu);
                    uint v = nib | hb;
                    sh_w[dst_w + lc * 2u + 0u] = half2(half(v & 0xFFu), half((v >> 8u) & 0xFFu));
                    sh_w[dst_w + lc * 2u + 1u] = half2(half((v >> 16u) & 0xFFu), half((v >> 24u) & 0xFFu));
                }
            } else if (FMT == 1u || FMT == 2u) {
                uint cb;
                if (FMT == 1u) {
                    cb = (total_row * pc.n_blocks + k32) * 4u;
                } else {
                    uint b = k32 >> 3u;
                    uint ib = k32 & 7u;
                    cb = (total_row * pc.n_blocks + b) * 32u + ib * 4u;
                }
                #pragma unroll
                for (uint lc = 0u; lc < 4u; ++lc) {
                    uint vui = codes[cb + lc];
                    uint nib = (lh == 0u) ? (vui & 0x0F0F0F0Fu) : ((vui >> 4u) & 0x0F0F0F0Fu);
                    uint n0 = nib & 0xFFu, n1 = (nib >> 8u) & 0xFFu, n2 = (nib >> 16u) & 0xFFu, n3 = (nib >> 24u) & 0xFFu;
                    sh_w[dst_w + lc * 2u + 0u] = half2(IQ4NL_H[n0], IQ4NL_H[n1]);
                    sh_w[dst_w + lc * 2u + 1u] = half2(IQ4NL_H[n2], IQ4NL_H[n3]);
                }
            } else if (FMT == 3u) {
                uint b = k32 >> 3u;
                uint ib = k32 & 7u;
                uint cb = (total_row * pc.n_blocks + b) * 128u;
                uint qoff = ((cb + (ib >> 1u) * 32u) >> 2u) + lh * 4u;
                uint sh = (ib & 1u) * 4u;
                #pragma unroll
                for (uint lc = 0u; lc < 4u; ++lc) {
                    uint v = (codes[qoff + lc] >> sh) & 0x0F0F0F0Fu;
                    sh_w[dst_w + lc * 2u + 0u] = half2(half(v & 0xFFu), half((v >> 8u) & 0xFFu));
                    sh_w[dst_w + lc * 2u + 1u] = half2(half((v >> 16u) & 0xFFu), half((v >> 24u) & 0xFFu));
                }
            } else if (FMT == 4u) {
                uint b = k32 >> 3u;
                uint ib = k32 & 7u;
                uint cb = (total_row * pc.n_blocks + b) * 160u;
                uint qoff = ((cb + 32u + (ib >> 1u) * 32u) >> 2u) + lh * 4u;
                uint hoff = (cb >> 2u) + lh * 4u;
                uint sh = (ib & 1u) * 4u;
                #pragma unroll
                for (uint lc = 0u; lc < 4u; ++lc) {
                    uint v = ((codes[qoff + lc] >> sh) & 0x0F0F0F0Fu) | (((codes[hoff + lc] >> ib) & 0x01010101u) << 4u);
                    sh_w[dst_w + lc * 2u + 0u] = half2(half(v & 0xFFu), half((v >> 8u) & 0xFFu));
                    sh_w[dst_w + lc * 2u + 1u] = half2(half((v >> 16u) & 0xFFu), half((v >> 24u) & 0xFFu));
                }
            } else { // FMT == 5u (Q8_0)
                uint coff = (total_row * pc.n_blocks + k32) * 8u + lh * 4u;
                #pragma unroll
                for (uint lc = 0u; lc < 4u; ++lc) {
                    uint v = codes[coff + lc];
                    char4 c4 = as_type<char4>(v);
                    sh_w[dst_w + lc * 2u + 0u] = half2(half(c4.x), half(c4.y));
                    sh_w[dst_w + lc * 2u + 1u] = half2(half(c4.z), half(c4.w));
                }
            }
            if (lh == 0u) {
                float d0 = 0.0f, d1 = 0.0f;
                if (FMT == 0u) {
                    float d = h16_p(params, (total_row * pc.n_blocks + k32) * 6u);
                    d0 = d; d1 = -16.0f * d;
                } else if (FMT == 1u) {
                    d0 = h16_p(params, (total_row * pc.n_blocks + k32) * 2u); d1 = 0.0f;
                } else if (FMT == 2u) {
                    uint b = k32 >> 3u;
                    uint ib = k32 & 7u;
                    uint u0 = params[(total_row * pc.n_blocks + b) * 2u];
                    uint u1 = params[(total_row * pc.n_blocks + b) * 2u + 1u];
                    float d = float(as_type<half2>(u0).x);
                    uint ls = ((u1 >> (8u * (ib >> 1u) + 4u * (ib & 1u))) & 0xFu) | ((((u0 >> 16u) >> (2u * ib)) & 3u) << 4u);
                    d0 = d * float(int(ls) - 32); d1 = 0.0f;
                } else if (FMT == 3u || FMT == 4u) {
                    uint b = k32 >> 3u;
                    uint ib = k32 & 7u;
                    uint pb = (total_row * pc.n_blocks + b) * 16u;
                    float d = h16_p(params, pb);
                    float dmin = h16_p(params, pb + 2u);
                    uint sc, mn;
                    scale_min_k4(ib, pb + 4u, params, sc, mn);
                    d0 = d * float(sc); d1 = -dmin * float(mn);
                } else { // FMT == 5u (Q8_0)
                    uint pidx = total_row * pc.n_blocks + k32;
                    uint pw = params[pidx >> 1u];
                    half2 h0 = as_type<half2>(pw);
                    d0 = float(((pidx & 1u) == 0u) ? h0.x : h0.y); d1 = 0.0f;
                }
                sh_dw[lr] = d0;
                sh_mw[lr] = d1;
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh_w[dst_w + j] = half2(0.0h);
            if (lh == 0u) { sh_dw[lr] = 0.0f; sh_mw[lr] = 0.0f; }
        }

        if (tid < 64u) {
            uint am = tid >> 1u;
            uint ah = tid & 1u;
            uint dst_a = am * STRIDE2 + ah * 8u;
            if (am < tlen) {
                uint act_row = sh_as[am];
                if (ah == 0u) sh_sa[am] = asc[act_row * sa_str + k32];
                int4 a4 = act4[act_row * act_stride4 + k32 * 2u + ah];
                char4 c0 = as_type<char4>(a4.x), c1 = as_type<char4>(a4.y);
                char4 c2 = as_type<char4>(a4.z), c3 = as_type<char4>(a4.w);
                sh_a[dst_a + 0u] = half2(half(c0.x), half(c0.y));
                sh_a[dst_a + 1u] = half2(half(c0.z), half(c0.w));
                sh_a[dst_a + 2u] = half2(half(c1.x), half(c1.y));
                sh_a[dst_a + 3u] = half2(half(c1.z), half(c1.w));
                sh_a[dst_a + 4u] = half2(half(c2.x), half(c2.y));
                sh_a[dst_a + 5u] = half2(half(c2.z), half(c2.w));
                sh_a[dst_a + 6u] = half2(half(c3.x), half(c3.y));
                sh_a[dst_a + 7u] = half2(half(c3.z), half(c3.w));
            } else {
                if (ah == 0u) sh_sa[am] = 0.0f;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sh_a[dst_a + j] = half2(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (has_asum && tid < 32u) {
            float sa = 0.0f;
            if (tid < tlen) {
                #pragma unroll
                for (uint j = 0u; j < 16u; ++j) {
                    half2 a2 = sh_a[tid * STRIDE2 + j];
                    sa += float(a2.x) + float(a2.y);
                }
            }
            sh_asum[tid] = sa;
        }
        if (has_asum) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_float8x8 dp[4][2];
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            dp[r][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            dp[r][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        #pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            simdgroup_half8x8 ma[2];
            simdgroup_load(ma[0], sh_ah + (m_off + 0u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), false);
            simdgroup_load(ma[1], sh_ah + (m_off + 8u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), false);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                simdgroup_half8x8 mw;
                simdgroup_load(mw, sh_wh + (r_off + r * 8u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(dp[r][0], ma[0], mw, dp[r][0]);
                simdgroup_multiply_accumulate(dp[r][1], ma[1], mw, dp[r][1]);
            }
        }

        #pragma unroll
        for (uint c = 0u; c < 2u; ++c) {
            float sa0 = sh_sa[m_off + c * 8u + tr0];
            float sa1 = sh_sa[m_off + c * 8u + tr1];
            float as0 = has_asum ? (sh_asum[m_off + c * 8u + tr0] * sa0) : 0.0f;
            float as1 = has_asum ? (sh_asum[m_off + c * 8u + tr1] * sa1) : 0.0f;
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                float dw0 = sh_dw[r_off + r * 8u + tc0];
                float dw1 = sh_dw[r_off + r * 8u + tc1];
                float mw0 = sh_mw[r_off + r * 8u + tc0];
                float mw1 = sh_mw[r_off + r * 8u + tc1];
                acc0[r][c] = fma(dp[r][c].thread_elements()[0], dw0 * sa0, fma(mw0, as0, acc0[r][c]));
                acc1[r][c] = fma(dp[r][c].thread_elements()[1], dw1 * sa1, fma(mw1, as1, acc1[r][c]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint c = 0u; c < 2u; ++c) {
        uint m0 = m_off + c * 8u + tr0;
        uint m1 = m_off + c * 8u + tr1;
        uint sl0 = (m0 < tlen) ? sh_sl[m0] : 0u;
        uint sl1 = (m1 < tlen) ? sh_sl[m1] : 0u;
        float s0 = (pc.apply_rw != 0u && m0 < tlen) ? rwb[sl0] : 1.0f;
        float s1 = (pc.apply_rw != 0u && m1 < tlen) ? rwb[sl1] : 1.0f;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            uint gr0 = row0 + r_off + r * 8u + tc0;
            uint gr1 = row0 + r_off + r * 8u + tc1;
            if (m0 < tlen && gr0 < pc.n_rows) outv[sl0 * pc.n_rows + gr0] = acc0[r][c] * s0;
            if (m1 < tlen && gr1 < pc.n_rows) outv[sl1 * pc.n_rows + gr1] = acc1[r][c] * s1;
        }
    }
}
