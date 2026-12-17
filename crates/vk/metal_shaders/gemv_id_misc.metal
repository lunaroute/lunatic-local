// LMTL_SLOTS: 0, 1, 2, 3, 4, 5, 6, 7
// LMTL_PUSH: 30
// Native Apple Silicon MSL kernel for quantized MoE expert decode & M<=8 verify (`gemv_id_misc.metal`)
// - Zero-bank-conflict `SB_STRIDE = 17` (`gcd(17, 32) == 1`) `threadgroup half2 sh_af[128 * 17]`
// - Zero-extra-SLM `int sh_ai8[2048]` alias when `1024 < cnt * k_u32 <= 2048` (covers cnt=3..4 @ K=2048 M=4 MTP verify!)
// - 16-lane/block 100% simdgroup utilization even at `K=512` (`n_blocks=2` `w_down_exps`!)
#include <metal_stdlib>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 2u
#endif
#ifndef SPEC_1
#define SPEC_1 1u
#endif

// Flint IQ2_XXS expert decode specializes K/256 and threadgroup width.
#ifndef SPEC_2
#define SPEC_2 0u
#endif
#ifndef SPEC_3
#define SPEC_3 256u
#endif
constexpr constant uint WG = SPEC_3;
constexpr constant uint FMT = SPEC_0;
constexpr constant uint M   = SPEC_1;

struct Pc {
    uint n_rows;
    uint n_blocks;
    uint act_stride_u32;
    uint sa_stride;
    uint apply_rw;
};

constant half IQ4NL_H[16] = {
    -127.0h, -104.0h, -83.0h, -65.0h, -49.0h, -35.0h, -22.0h, -10.0h,
       1.0h,   13.0h,  25.0h,  38.0h,  53.0h,  69.0h,  89.0h, 113.0h
};

inline uint p8(device const uint* params, uint off) {
    return (params[off >> 2u] >> ((off & 3u) * 8u)) & 0xFFu;
}
inline float pi8f(uint v) {
    return float(int(v) - (int(v & 0x80u) << 1));
}
inline float h16_p(device const uint* params, uint off) {
    uint lo = p8(params, off) | (p8(params, off + 1u) << 8u);
    return float(as_type<half2>(lo).x);
}
inline uint u32_p(device const uint* params, uint off) {
    return p8(params, off) | (p8(params, off + 1u) << 8u) | (p8(params, off + 2u) << 16u) | (p8(params, off + 3u) << 24u);
}
inline float dot4_u8_i8(uint w, int a) {
    uchar4 wb = as_type<uchar4>(w);
    char4  ab = as_type<char4>(a);
    return (float(wb.x) * float(ab.x) + float(wb.y) * float(ab.y))
         + (float(wb.z) * float(ab.z) + float(wb.w) * float(ab.w));
}
inline int sum4_i8(int a) {
    char4 ab = as_type<char4>(a);
    return (int(ab.x) + int(ab.y)) + (int(ab.z) + int(ab.w));
}
inline float4 unpack_iq_u8x4(uint gword, uint s4) {
    if (M == 1u && FMT >= 13u && FMT <= 16u) {
        // IQ3_XXS, IQ2_S, IQ2_XS and IQ2_XXS: spread four sign bits to
        // byte LSBs. All grid magnitudes are in 1..127, so negating
        // selected bytes in two's complement cannot carry across bytes.
        uint neg = (s4 * 0x204081u) & 0x01010101u;
        return float4(as_type<char4>((gword ^ (neg * 255u)) + neg));
    }
    float4 f = float4(as_type<uchar4>(gword));
    uint4 sb = (uint4(s4) << uint4(31u, 30u, 29u, 28u)) & 0x80000000u;
    return as_type<float4>(as_type<uint4>(f) ^ sb);
}
inline float4 unpack_iq1_s8x4(uint gword, float dv) {
    char4 b = as_type<char4>(gword);
    return float4(float(b.x) + dv, float(b.y) + dv, float(b.z) + dv, float(b.w) + dv);
}

template <uint MAX_M>
inline void accum_sub16_f4(
    float4 w0,
    float4 w1,
    float4 w2,
    float4 w3,
    float scale_db,
    uint sb,
    uint h,
    uint cnt,
    uint k_sc,
    uint k_u32,
    bool use_sh,
    bool use_sh_multi,
    bool use_sh_i8,
    threadgroup const half2* sh_af,
    threadgroup const float* sh_sa,
    threadgroup const int* sh_ai8,
    device const int* act,
    device const float* asc,
    thread const uint* ao,
    thread const uint* so,
    thread float* acc_m
) {
    constexpr uint SB_STR = 17u;
    if (use_sh) {
        uint a2 = sb * SB_STR + h * 8u;
        float4 p = w0 * float4(half4(sh_af[a2 + 0u], sh_af[a2 + 1u]));
        p = fma(w1, float4(half4(sh_af[a2 + 2u], sh_af[a2 + 3u])), p);
        p = fma(w2, float4(half4(sh_af[a2 + 4u], sh_af[a2 + 5u])), p);
        p = fma(w3, float4(half4(sh_af[a2 + 6u], sh_af[a2 + 7u])), p);
        acc_m[0] = fma(scale_db * sh_sa[sb], (p.x + p.y) + (p.z + p.w), acc_m[0]);
    } else if (use_sh_multi) {
        if (MAX_M == 2u && cnt == 2u) {
            uint a2_0 = sb * SB_STR + h * 8u;
            uint a2_1 = (k_sc + sb) * SB_STR + h * 8u;
            float4 p0 = w0 * float4(half4(sh_af[a2_0 + 0u], sh_af[a2_0 + 1u]));
            p0 = fma(w1, float4(half4(sh_af[a2_0 + 2u], sh_af[a2_0 + 3u])), p0);
            p0 = fma(w2, float4(half4(sh_af[a2_0 + 4u], sh_af[a2_0 + 5u])), p0);
            p0 = fma(w3, float4(half4(sh_af[a2_0 + 6u], sh_af[a2_0 + 7u])), p0);
            float4 p1 = w0 * float4(half4(sh_af[a2_1 + 0u], sh_af[a2_1 + 1u]));
            p1 = fma(w1, float4(half4(sh_af[a2_1 + 2u], sh_af[a2_1 + 3u])), p1);
            p1 = fma(w2, float4(half4(sh_af[a2_1 + 4u], sh_af[a2_1 + 5u])), p1);
            p1 = fma(w3, float4(half4(sh_af[a2_1 + 6u], sh_af[a2_1 + 7u])), p1);
            acc_m[0] = fma(scale_db * sh_sa[sb],        (p0.x + p0.y) + (p0.z + p0.w), acc_m[0]);
            acc_m[1] = fma(scale_db * sh_sa[k_sc + sb], (p1.x + p1.y) + (p1.z + p1.w), acc_m[1]);
        } else {
            for (uint k = 0u; k < cnt; ++k) {
                uint a2 = (k * k_sc + sb) * SB_STR + h * 8u;
                float4 p = w0 * float4(half4(sh_af[a2 + 0u], sh_af[a2 + 1u]));
                p = fma(w1, float4(half4(sh_af[a2 + 2u], sh_af[a2 + 3u])), p);
                p = fma(w2, float4(half4(sh_af[a2 + 4u], sh_af[a2 + 5u])), p);
                p = fma(w3, float4(half4(sh_af[a2 + 6u], sh_af[a2 + 7u])), p);
                acc_m[k] = fma(scale_db * sh_sa[k * k_sc + sb], (p.x + p.y) + (p.z + p.w), acc_m[k]);
            }
        }
    } else {
        uint a_off = sb * 8u + h * 4u;
        for (uint k = 0u; k < cnt; ++k) {
            int4 av = use_sh_i8
                ? *reinterpret_cast<threadgroup const int4*>(sh_ai8 + k * k_u32 + a_off)
                : *reinterpret_cast<device const int4*>(act + ao[k] + a_off);
            float sa = use_sh_i8 ? sh_sa[k * k_sc + sb] : asc[so[k] + sb];
            float4 p = w0 * float4(as_type<char4>(av.x));
            p = fma(w1, float4(as_type<char4>(av.y)), p);
            p = fma(w2, float4(as_type<char4>(av.z)), p);
            p = fma(w3, float4(as_type<char4>(av.w)), p);
            acc_m[k] = fma(scale_db * sa, (p.x + p.y) + (p.z + p.w), acc_m[k]);
        }
    }
}

kernel void main0(
    device const uint*  codes  [[buffer(0)]],
    device const uint*  params [[buffer(1)]],
    device const int*   act    [[buffer(2)]],
    device const float* asc    [[buffer(3)]],
    device const uint*  ids    [[buffer(4)]],
    device const float* rwb    [[buffer(5)]],
    device float*       outv   [[buffer(6)]],
    device const uint*  tab    [[buffer(7)]],
    constant Pc&        pc     [[buffer(30)]],
    uint3               wg_id  [[threadgroup_position_in_grid]],
    uint                tid    [[thread_index_in_threadgroup]],
    uint                lane   [[thread_index_in_simdgroup]],
    uint                sg_id  [[simdgroup_index_in_threadgroup]]
) {
    if (M > 1u && wg_id.y >= ids[0]) return;

    uint eid, cnt;
    uint sl[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    if (M == 1u) {
        sl[0] = wg_id.y;
        eid   = ids[sl[0]];
        cnt   = 1u;
    } else {
        uint ubase = 1u + wg_id.y * (2u + M);
        eid = ids[ubase + 0u];
        cnt = ids[ubase + 1u];
        #pragma unroll
        for (uint k = 0u; k < M; ++k) {
            sl[k] = (k < cnt) ? ids[ubase + 2u + k] : 0u;
        }
    }

    uint rw_lo = pc.apply_rw & 0xFFu;
    uint act_ov = pc.apply_rw >> 8u;
    uint as0 = (act_ov != 0u) ? (act_ov - 1u) : ((rw_lo == 0u) ? (sl[0] >> 3u) : sl[0]);
    uint ao0 = as0 * pc.act_stride_u32;
    uint so0 = as0 * pc.sa_stride;

    // Fit all SLM strictly within ~10 KiB for Q4_K (FMT 3) so M4 executes 3 WGs/core at M=8;
    // keep 2048 words for IQ4_XS (FMT 2) at M>=4 so K=2048 uses 2 passes instead of 4.
    constexpr uint K_WORDS_HALF = SPEC_2 != 0u ? SPEC_2 * 64u : (FMT == 3u) ? 1024u : (M >= 2u) ? 2048u : 1024u;
    constexpr uint K_WORDS_I8   = (SPEC_2 != 0u) ? 0u : ((FMT == 3u) ? 1024u : 2048u);
    constexpr uint SB_STRIDE    = 17u;
#if SPEC_0 == 1u || SPEC_0 == 2u
    threadgroup half2 pair_tab[256]; // 1,024 B (no unused codebook grids)
    threadgroup half2 sh_af[(K_WORDS_HALF >> 3u) * SB_STRIDE];
    threadgroup float sh_sa[SPEC_2 != 0u ? SPEC_2 * 8u : 256u];
    threadgroup int*  sh_ai8 = reinterpret_cast<threadgroup int*>(sh_af);
#elif SPEC_0 == 3u || SPEC_0 == 4u || SPEC_0 == 5u || SPEC_0 == 6u || SPEC_0 == 7u || SPEC_0 == 10u || SPEC_0 == 11u || SPEC_0 == 12u
    threadgroup half2 sh_af[(K_WORDS_HALF >> 3u) * SB_STRIDE];
    threadgroup float sh_sa[SPEC_2 != 0u ? SPEC_2 * 8u : 256u];
    threadgroup int*  sh_ai8 = reinterpret_cast<threadgroup int*>(sh_af);
#if SPEC_0 == 3u || SPEC_0 == 4u
    threadgroup float sh_sum[K_WORDS_HALF >> 3u];
#endif
#else
    threadgroup uint  sh_grid[512]; // IQ3/IQ2 codebook grids (FMT 8,13,15,16)
    threadgroup uchar sh_ksigns[128];
    threadgroup uint2 sh_neg[128];
    threadgroup half2 sh_af[(K_WORDS_HALF >> 3u) * SB_STRIDE];
    threadgroup float sh_sa[SPEC_2 != 0u ? SPEC_2 * 8u : 256u];
    threadgroup int*  sh_ai8 = reinterpret_cast<threadgroup int*>(sh_af);
#endif

#if SPEC_0 == 1u || SPEC_0 == 2u
    pair_tab[tid] = half2(IQ4NL_H[tid & 15u], IQ4NL_H[tid >> 4u]);
#elif SPEC_0 == 8u
    sh_grid[tid]        = tab[3976u + tid];
    sh_grid[tid + 256u] = tab[3976u + 256u + tid];
#elif SPEC_0 == 13u
    sh_grid[tid] = tab[3720u + tid];
    if (tid < 128u) sh_ksigns[tid] = uchar(tab[8u + tid]);
#elif SPEC_0 == 15u
    sh_grid[tid]        = tab[648u + tid];
    sh_grid[tid + 256u] = tab[648u + 256u + tid];
    if (tid < 128u) sh_ksigns[tid] = uchar(tab[8u + tid]);
#elif SPEC_0 == 16u
    if (M == 1u) {
        if (tid < 256u) reinterpret_cast<threadgroup uint2*>(sh_grid)[tid] = uint2(tab[136u + tid], tab[392u + tid]);
        if (tid < 128u) {
            uint signs = tab[8u + tid];
            sh_neg[tid] = (uint2(signs & 15u, signs >> 4u) * 0x204081u) & 0x01010101u;
        }
    } else {
        sh_grid[tid]        = tab[136u + tid];
        sh_grid[tid + 256u] = tab[392u + tid];
        if (tid < 128u) sh_ksigns[tid] = uchar(tab[8u + tid]);
    }
#endif

    uint k_u32 = (FMT == 0u || FMT == 1u || FMT == 5u || FMT == 10u || FMT == 11u || FMT == 12u || FMT >= 19u)
        ? (pc.n_blocks * 8u) : (pc.n_blocks * 64u);
    uint k_sc  = (FMT == 0u || FMT == 1u || FMT == 5u || FMT == 10u || FMT == 11u || FMT == 12u || FMT >= 19u)
        ? pc.n_blocks        : (pc.n_blocks * 8u);
    if (SPEC_2 != 0u) { k_u32 = SPEC_2 * 64u; k_sc = SPEC_2 * 8u; }
    bool use_sh       = (cnt == 1u) && (k_u32 <= K_WORDS_HALF);
    bool use_sh_multi = (cnt > 1u)  && (cnt * k_u32 <= K_WORDS_HALF);
    bool use_sh_i8    = (cnt > 1u)  && (!use_sh_multi) && (cnt * k_u32 <= K_WORDS_I8);

    if (use_sh) {
        for (uint i = tid; i < k_u32; i += WG) {
            uint sb    = i >> 3u;
            uint in_sb = (i & 7u) * 2u;
            char4 c4 = as_type<char4>(act[ao0 + i]);
            sh_af[sb * SB_STRIDE + in_sb + 0u] = half2(half(c4.x), half(c4.y));
            sh_af[sb * SB_STRIDE + in_sb + 1u] = half2(half(c4.z), half(c4.w));
#if SPEC_0 == 3u || SPEC_0 == 4u
            float s4 = float(int(c4.x) + int(c4.y) + int(c4.z) + int(c4.w));
            s4 += simd_shuffle_xor(s4, 1u);
            s4 += simd_shuffle_xor(s4, 2u);
            s4 += simd_shuffle_xor(s4, 4u);
            if ((i & 7u) == 0u) sh_sum[sb] = s4;
#endif
        }
        for (uint i = tid; i < k_sc; i += 256u) sh_sa[i] = asc[so0 + i];
    } else if (use_sh_multi) {
        for (uint k = 0u; k < cnt; ++k) {
            uint ask = (act_ov != 0u) ? (act_ov - 1u) : ((rw_lo == 0u) ? (sl[k] >> 3u) : sl[k]);
            uint aok = ask * pc.act_stride_u32;
            uint sok = ask * pc.sa_stride;
            for (uint i = tid; i < k_u32; i += 256u) {
                uint sb    = k * k_sc + (i >> 3u);
                uint in_sb = (i & 7u) * 2u;
                char4 c4 = as_type<char4>(act[aok + i]);
                sh_af[sb * SB_STRIDE + in_sb + 0u] = half2(half(c4.x), half(c4.y));
                sh_af[sb * SB_STRIDE + in_sb + 1u] = half2(half(c4.z), half(c4.w));
#if SPEC_0 == 3u || SPEC_0 == 4u
                float s4 = float(int(c4.x) + int(c4.y) + int(c4.z) + int(c4.w));
                s4 += simd_shuffle_xor(s4, 1u);
                s4 += simd_shuffle_xor(s4, 2u);
                s4 += simd_shuffle_xor(s4, 4u);
                if ((i & 7u) == 0u) sh_sum[sb] = s4;
#endif
            }
            for (uint i = tid; i < k_sc; i += 256u) sh_sa[k * k_sc + i] = asc[sok + i];
        }
    } else if (use_sh_i8) {
        for (uint k = 0u; k < cnt; ++k) {
            uint ask = (act_ov != 0u) ? (act_ov - 1u) : ((rw_lo == 0u) ? (sl[k] >> 3u) : sl[k]);
            uint aok = ask * pc.act_stride_u32;
            uint sok = ask * pc.sa_stride;
            for (uint i = tid; i < k_u32; i += 256u) sh_ai8[k * k_u32 + i] = act[aok + i];
            for (uint i = tid; i < k_sc;  i += 256u) sh_sa[k * k_sc + i]   = asc[sok + i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = wg_id.x * (WG / 32u) + sg_id;
    bool row_valid = (row < pc.n_rows);
    uint total_row = row_valid ? (eid * pc.n_rows + row) : 0u;
    if (!row_valid && !(M >= 4u && (FMT == 2u || FMT == 8u || FMT == 13u || FMT == 15u || FMT == 16u))) return;

    if (cnt == 1u && FMT <= 7u) {
        float acc = 0.0f;
#if SPEC_0 == 2u
        uint sub16 = lane & 15u, ib = sub16 >> 1u, h = sub16 & 1u, lb2 = lane >> 4u;
        uint cbase = total_row * pc.n_blocks * 32u;
        uint pbase = total_row * pc.n_blocks * 2u;
        for (uint blk_base = 0u; blk_base < pc.n_blocks; blk_base += 2u) {
            uint blk = blk_base + lb2;
            if (blk < pc.n_blocks) {
                uint2 pu = *reinterpret_cast<device const uint2*>(params + pbase + blk * 2u);
                float d  = float(as_type<half2>(pu.x).x);
                uint ls  = ((pu.y >> (8u * (ib >> 1u) + 4u * (ib & 1u))) & 0xFu) | ((((pu.x >> 16u) >> (2u * ib)) & 3u) << 4u);
                float dl = d * float(int(ls) - 32);
                uint2 vui = *reinterpret_cast<device const uint2*>(codes + cbase + blk * 32u + ib * 4u + h * 2u);
                uint2 vhi = vui >> 4u;
                half4 wl0 = half4(pair_tab[(vui.x & 15u) | (((vui.x >> 8u) & 15u) << 4u)], pair_tab[((vui.x >> 16u) & 15u) | (((vui.x >> 24u) & 15u) << 4u)]);
                half4 wl1 = half4(pair_tab[(vui.y & 15u) | (((vui.y >> 8u) & 15u) << 4u)], pair_tab[((vui.y >> 16u) & 15u) | (((vui.y >> 24u) & 15u) << 4u)]);
                half4 wh0 = half4(pair_tab[(vhi.x & 15u) | (((vhi.x >> 8u) & 15u) << 4u)], pair_tab[((vhi.x >> 16u) & 15u) | (((vhi.x >> 24u) & 15u) << 4u)]);
                half4 wh1 = half4(pair_tab[(vhi.y & 15u) | (((vhi.y >> 8u) & 15u) << 4u)], pair_tab[((vhi.y >> 16u) & 15u) | (((vhi.y >> 24u) & 15u) << 4u)]);
                uint sb = blk * 8u + ib;
                if (use_sh) {
                    uint a2 = sb * SB_STRIDE + h * 4u;
                    float4 p = float4(wl0) * float4(half4(sh_af[a2 + 0u],  sh_af[a2 + 1u]));
                    p = fma(float4(wl1), float4(half4(sh_af[a2 + 2u],  sh_af[a2 + 3u])),  p);
                    p = fma(float4(wh0), float4(half4(sh_af[a2 + 8u],  sh_af[a2 + 9u])),  p);
                    p = fma(float4(wh1), float4(half4(sh_af[a2 + 10u], sh_af[a2 + 11u])), p);
                    acc = fma(dl * sh_sa[sb], (p.x + p.y) + (p.z + p.w), acc);
                } else {
                    uint a_off = ao0 + sb * 8u + h * 2u;
                    int2 alo = *reinterpret_cast<device const int2*>(act + a_off);
                    int2 ahi = *reinterpret_cast<device const int2*>(act + a_off + 4u);
                    float4 p = float4(wl0) * float4(as_type<char4>(alo.x));
                    p = fma(float4(wl1), float4(as_type<char4>(alo.y)), p);
                    p = fma(float4(wh0), float4(as_type<char4>(ahi.x)), p);
                    p = fma(float4(wh1), float4(as_type<char4>(ahi.y)), p);
                    acc = fma(dl * asc[so0 + sb], (p.x + p.y) + (p.z + p.w), acc);
                }
            }
        }
#elif SPEC_0 == 3u || SPEC_0 == 4u
        uint sub16 = lane & 15u, pair = sub16 >> 2u, qlane = sub16 & 3u, lb2 = lane >> 4u;
        constexpr uint CW = (FMT == 3u) ? 32u : 40u;
        uint cbase_u32 = total_row * pc.n_blocks * CW;
        uint pbase_u32 = total_row * pc.n_blocks * 4u;
        for (uint blk_base = 0u; blk_base < pc.n_blocks; blk_base += 2u) {
            uint b = blk_base + lb2;
            if (b < pc.n_blocks) {
                uint4 pv = *reinterpret_cast<device const uint4*>(params + pbase_u32 + b * 4u);
                half2 d_dm = as_type<half2>(pv.x);
                float d = float(d_dm.x), dmin = float(d_dm.y);
                uint sc_lo, mn_lo, sc_hi, mn_hi;
                if (pair < 2u) {
                    uint sh16 = pair * 16u;
                    sc_lo = (pv.y >> sh16) & 63u;         sc_hi = (pv.y >> (sh16 + 8u)) & 63u;
                    mn_lo = (pv.z >> sh16) & 63u;         mn_hi = (pv.z >> (sh16 + 8u)) & 63u;
                } else {
                    uint sh16 = (pair - 2u) * 16u;
                    uint pw = pv.w >> sh16, py = pv.y >> sh16, pz = pv.z >> sh16;
                    sc_lo = (pw & 0xFu)         | (((py >> 6u)  & 3u) << 4u);
                    sc_hi = ((pw >> 8u) & 0xFu) | (((py >> 14u) & 3u) << 4u);
                    mn_lo = ((pw >> 4u) & 0xFu) | (((pz >> 6u)  & 3u) << 4u);
                    mn_hi = ((pw >> 12u)& 0xFu) | (((pz >> 14u) & 3u) << 4u);
                }
                float dl_lo = d * float(sc_lo), ml_lo = dmin * float(mn_lo);
                float dl_hi = d * float(sc_hi), ml_hi = dmin * float(mn_hi);
                uint sb_lo = pair * 2u, sb_hi = sb_lo + 1u;
                uint c_u32 = cbase_u32 + b * CW;
                uint2 qw = *reinterpret_cast<device const uint2*>(codes + c_u32 + ((FMT == 4u) ? 8u : 0u) + sub16 * 2u);
                uint2 w_lo = qw & 0x0F0F0F0Fu;
                uint2 w_hi = (qw >> 4u) & 0x0F0F0F0Fu;
                if (FMT == 4u) {
                    uint2 hw = *reinterpret_cast<device const uint2*>(codes + c_u32 + qlane * 2u);
                    w_lo |= (((hw >> sb_lo) & 0x01010101u) << 4u);
                    w_hi |= (((hw >> sb_hi) & 0x01010101u) << 4u);
                }
                float4 wl0 = float4(as_type<uchar4>(w_lo.x)), wl1 = float4(as_type<uchar4>(w_lo.y));
                float4 wh0 = float4(as_type<uchar4>(w_hi.x)), wh1 = float4(as_type<uchar4>(w_hi.y));
                if (use_sh) {
                    uint sb_base = b * 8u;
                    uint a2_lo = (sb_base + sb_lo) * SB_STRIDE + qlane * 4u;
                    uint a2_hi = a2_lo + SB_STRIDE;
                    float4 al0 = float4(half4(sh_af[a2_lo + 0u], sh_af[a2_lo + 1u]));
                    float4 al1 = float4(half4(sh_af[a2_lo + 2u], sh_af[a2_lo + 3u]));
                    float4 ah0 = float4(half4(sh_af[a2_hi + 0u], sh_af[a2_hi + 1u]));
                    float4 ah1 = float4(half4(sh_af[a2_hi + 2u], sh_af[a2_hi + 3u]));
                    float4 pl = fma(wl1, al1, wl0 * al0);
                    float4 ph = fma(wh1, ah1, wh0 * ah0);
                    float mln = (qlane == 0u) ? ml_lo : 0.0f;
                    float mhn = (qlane == 0u) ? ml_hi : 0.0f;
                    acc = fma(sh_sa[sb_base + sb_lo], fma(dl_lo, (pl.x + pl.y) + (pl.z + pl.w), -mln * sh_sum[sb_base + sb_lo]), acc);
                    acc = fma(sh_sa[sb_base + sb_hi], fma(dl_hi, (ph.x + ph.y) + (ph.z + ph.w), -mhn * sh_sum[sb_base + sb_hi]), acc);
                } else {
                    uint ao_lo = b * 64u + sb_lo * 8u;
                    int2 alo = *reinterpret_cast<device const int2*>(act + ao0 + ao_lo + qlane * 2u);
                    int2 ahi = *reinterpret_cast<device const int2*>(act + ao0 + ao_lo + 8u + qlane * 2u);
                    char4 cl0 = as_type<char4>(alo.x), cl1 = as_type<char4>(alo.y);
                    char4 ch0 = as_type<char4>(ahi.x), ch1 = as_type<char4>(ahi.y);
                    float4 pl = fma(wl1, float4(cl1), wl0 * float4(cl0));
                    float4 ph = fma(wh1, float4(ch1), wh0 * float4(ch0));
                    short4 sl8 = short4(cl0) + short4(cl1), sh8 = short4(ch0) + short4(ch1);
                    acc = fma(asc[so0 + b * 8u + sb_lo], dl_lo * ((pl.x + pl.y) + (pl.z + pl.w)) - ml_lo * float((sl8.x + sl8.y) + (sl8.z + sl8.w)), acc);
                    acc = fma(asc[so0 + b * 8u + sb_hi], dl_hi * ((ph.x + ph.y) + (ph.z + ph.w)) - ml_hi * float((sh8.x + sh8.y) + (sh8.z + sh8.w)), acc);
                }
            }
        }
#elif SPEC_0 == 5u
        uint lb = lane >> 2u, sub = lane & 3u;
        uint cbase = total_row * pc.n_blocks * 8u;
        uint pbase = total_row * pc.n_blocks;
        for (uint base = 0u; base < pc.n_blocks; base += 8u) {
            uint blk = base + lb;
            if (blk < pc.n_blocks) {
                uint2 qw = *reinterpret_cast<device const uint2*>(codes + cbase + blk * 8u + sub * 2u);
                uint pidx = pbase + blk;
                half2 ph = as_type<half2>(params[pidx >> 1u]);
                float d = float(((pidx & 1u) == 0u) ? ph.x : ph.y);
                char4 w0 = as_type<char4>(qw.x), w1 = as_type<char4>(qw.y);
                if (use_sh) {
                    uint a2 = blk * SB_STRIDE + sub * 4u;
                    float4 p = fma(float4(w1), float4(half4(sh_af[a2 + 2u], sh_af[a2 + 3u])), float4(w0) * float4(half4(sh_af[a2 + 0u], sh_af[a2 + 1u])));
                    acc = fma(d * sh_sa[blk], (p.x + p.y) + (p.z + p.w), acc);
                } else {
                    int2 av = *reinterpret_cast<device const int2*>(act + ao0 + blk * 8u + sub * 2u);
                    float4 p = fma(float4(w1), float4(as_type<char4>(av.y)), float4(w0) * float4(as_type<char4>(av.x)));
                    acc = fma(d * asc[so0 + blk], (p.x + p.y) + (p.z + p.w), acc);
                }
            }
        }
#elif SPEC_0 == 6u
        uint sub16 = lane & 15u, half128 = sub16 >> 3u, l8 = sub16 & 7u, h16 = l8 >> 2u, lb2 = lane >> 4u;
        uint cbase_u32 = total_row * pc.n_blocks * 48u;
        uint pbase     = total_row * pc.n_blocks * 18u;
        for (uint blk_base = 0u; blk_base < pc.n_blocks; blk_base += 2u) {
            uint b = blk_base + lb2;
            if (b < pc.n_blocks) {
                uint pb = pbase + b * 18u;
                float d25 = 0.25f * h16_p(params, pb + 16u);
                uint so = pb + half128 * 8u;
                float ds0 = d25 * pi8f(p8(params, so + 0u + h16)), ds1 = d25 * pi8f(p8(params, so + 2u + h16));
                float ds2 = d25 * pi8f(p8(params, so + 4u + h16)), ds3 = d25 * pi8f(p8(params, so + 6u + h16));
                uint c_u32 = cbase_u32 + b * 48u;
                uint ql0 = codes[c_u32 + half128 * 16u + l8], ql1 = codes[c_u32 + half128 * 16u + 8u + l8], qhw = codes[c_u32 + 32u + half128 * 8u + l8];
                float4 w0 = float4(as_type<char4>((((ql0 & 0x0F0F0F0Fu) << 2u) | ((qhw & 0x03030303u) << 6u)) ^ 0x80808080u));
                float4 w1 = float4(as_type<char4>((((ql1 & 0x0F0F0F0Fu) << 2u) | (((qhw >> 2u) & 0x03030303u) << 6u)) ^ 0x80808080u));
                float4 w2 = float4(as_type<char4>((((ql0 >> 2u) & 0x3C3C3C3Cu) | (((qhw >> 4u) & 0x03030303u) << 6u)) ^ 0x80808080u));
                float4 w3 = float4(as_type<char4>((((ql1 >> 2u) & 0x3C3C3C3Cu) | (((qhw >> 6u) & 0x03030303u) << 6u)) ^ 0x80808080u));
                uint sb_base = half128 * 4u;
                if (use_sh) {
                    uint sc_idx = b * 8u + sb_base;
                    uint a2_0   = sc_idx * SB_STRIDE + l8 * 2u;
                    float4 a0 = float4(half4(sh_af[a2_0 + 0u],                sh_af[a2_0 + 1u]));
                    float4 a1 = float4(half4(sh_af[a2_0 + SB_STRIDE + 0u],    sh_af[a2_0 + SB_STRIDE + 1u]));
                    float4 a2 = float4(half4(sh_af[a2_0 + 2u*SB_STRIDE + 0u], sh_af[a2_0 + 2u*SB_STRIDE + 1u]));
                    float4 a3 = float4(half4(sh_af[a2_0 + 3u*SB_STRIDE + 0u], sh_af[a2_0 + 3u*SB_STRIDE + 1u]));
                    acc = fma(sh_sa[sc_idx + 0u] * ds0, dot(w0, a0), acc);
                    acc = fma(sh_sa[sc_idx + 1u] * ds1, dot(w1, a1), acc);
                    acc = fma(sh_sa[sc_idx + 2u] * ds2, dot(w2, a2), acc);
                    acc = fma(sh_sa[sc_idx + 3u] * ds3, dot(w3, a3), acc);
                } else {
                    uint ao_base = b * 64u + sb_base * 8u + l8;
                    float4 a0 = float4(as_type<char4>(act[ao0 + ao_base + 0u])),  a1 = float4(as_type<char4>(act[ao0 + ao_base + 8u]));
                    float4 a2 = float4(as_type<char4>(act[ao0 + ao_base + 16u])), a3 = float4(as_type<char4>(act[ao0 + ao_base + 24u]));
                    uint sc_idx = so0 + b * 8u + sb_base;
                    acc = fma(asc[sc_idx + 0u] * ds0, dot(w0, a0), acc);
                    acc = fma(asc[sc_idx + 1u] * ds1, dot(w1, a1), acc);
                    acc = fma(asc[sc_idx + 2u] * ds2, dot(w2, a2), acc);
                    acc = fma(asc[sc_idx + 3u] * ds3, dot(w3, a3), acc);
                }
            }
        }
#elif SPEC_0 == 0u
        uint cbase = total_row * pc.n_blocks * 4u, pbase = total_row * pc.n_blocks * 6u;
        for (uint blk = lane; blk < pc.n_blocks; blk += 32u) {
            uint pb = pbase + blk * 6u;
            float d = h16_p(params, pb);
            uint qh = u32_p(params, pb + 2u), cb = cbase + blk * 4u;
            float dot = 0.0f; int asum = 0;
            for (uint j = 0u; j < 4u; ++j) {
                uint vui = codes[cb + j], qh_lo = (qh >> (j * 4u)) & 0xFu, qh_hi = (qh >> (16u + j * 4u)) & 0xFu;
                uint h0 = ((qh_lo & 1u) << 4u) | (((qh_lo >> 1u) & 1u) << 12u) | (((qh_lo >> 2u) & 1u) << 20u) | (((qh_lo >> 3u) & 1u) << 28u);
                uint h1 = ((qh_hi & 1u) << 4u) | (((qh_hi >> 1u) & 1u) << 12u) | (((qh_hi >> 2u) & 1u) << 20u) | (((qh_hi >> 3u) & 1u) << 28u);
                int a0 = act[ao0 + blk * 8u + j], a1 = act[ao0 + blk * 8u + 4u + j];
                dot += dot4_u8_i8((vui & 0x0F0F0F0Fu) | h0, a0) + dot4_u8_i8(((vui >> 4u) & 0x0F0F0F0Fu) | h1, a1);
                asum += sum4_i8(a0) + sum4_i8(a1);
            }
            acc += asc[so0 + blk] * d * (dot - 16.0f * float(asum));
        }
#elif SPEC_0 == 1u
        uint cbase = total_row * pc.n_blocks * 4u, pbase = total_row * pc.n_blocks * 2u;
        for (uint blk = lane; blk < pc.n_blocks; blk += 32u) {
            float d = h16_p(params, pbase + blk * 2u), dot = 0.0f;
            uint cb = cbase + blk * 4u;
            for (uint j = 0u; j < 4u; ++j) {
                uint vui = codes[cb + j], vhi = vui >> 4u;
                float4 wl = float4(half4(pair_tab[(vui & 15u) | (((vui >> 8u) & 15u) << 4u)], pair_tab[((vui >> 16u) & 15u) | (((vui >> 24u) & 15u) << 4u)]));
                float4 wh = float4(half4(pair_tab[(vhi & 15u) | (((vhi >> 8u) & 15u) << 4u)], pair_tab[((vhi >> 16u) & 15u) | (((vhi >> 24u) & 15u) << 4u)]));
                float4 p = fma(wh, float4(as_type<char4>(act[ao0 + blk * 8u + 4u + j])), wl * float4(as_type<char4>(act[ao0 + blk * 8u + j])));
                dot += (p.x + p.y) + (p.z + p.w);
            }
            acc += asc[so0 + blk] * d * dot;
        }
#else
        uint ib = lane & 7u, lb = lane >> 3u;
        uint cbase = total_row * pc.n_blocks * 64u, pbase = total_row * pc.n_blocks * 20u;
        uint sh = (ib & 3u) * 2u, half_off = (ib >> 2u) * 32u;
        for (uint base = 0u; base < pc.n_blocks; base += 4u) {
            uint blk = base + lb;
            if (blk < pc.n_blocks) {
                uint qo = (cbase + blk * 64u + half_off) >> 2u, pb = pbase + blk * 20u;
                float d = h16_p(params, pb + 16u), dmin = h16_p(params, pb + 18u);
                uint sc0 = p8(params, pb + ib * 2u), sc1 = p8(params, pb + ib * 2u + 1u);
                float dl0 = d * float(sc0 & 15u), ml0 = dmin * float(sc0 >> 4u);
                float dl1 = d * float(sc1 & 15u), ml1 = dmin * float(sc1 >> 4u);
                uint sb_idx = blk * 8u + ib, a_rel = ao0 + sb_idx * 8u;
                float da = 0.0f, db = 0.0f; int ha = 0, hb = 0;
                for (uint j = 0u; j < 4u; ++j) {
                    int a0 = act[a_rel + j], a1 = act[a_rel + 4u + j];
                    da += dot4_u8_i8((codes[qo + j] >> sh) & 0x03030303u, a0);
                    db += dot4_u8_i8((codes[qo + 4u + j] >> sh) & 0x03030303u, a1);
                    ha += sum4_i8(a0); hb += sum4_i8(a1);
                }
                acc += asc[so0 + sb_idx] * ((dl0 * da - ml0 * float(ha)) + (dl1 * db - ml1 * float(hb)));
            }
        }
#endif
        if (!row_valid) return;
        acc = simd_sum(acc);
        if (lane == 0u) {
            if (rw_lo != 0u) acc *= rwb[sl[0]];
            outv[sl[0] * pc.n_rows + row] = acc;
        }
        return;
    }

    uint ao[M], so[M];
    float acc_m[M];
    #pragma unroll
    for (uint k = 0u; k < M; ++k) {
        uint ask = (act_ov != 0u) ? (act_ov - 1u) : ((rw_lo == 0u) ? (sl[k] >> 3u) : sl[k]);
        ao[k] = ask * pc.act_stride_u32;
        so[k] = ask * pc.sa_stride;
        acc_m[k] = 0.0f;
    }

#if SPEC_0 == 2u
    uint sub16 = lane & 15u, ib = sub16 >> 1u, h = sub16 & 1u, lb2 = lane >> 4u;
    uint cbase = total_row * pc.n_blocks * 32u, pbase = total_row * pc.n_blocks * 2u;
    if (M >= 4u && !use_sh_multi && cnt > 1u && SPEC_2 == 0u) {
        // Zero-bank-conflict `SB_STRIDE = 17` K-tiled `sh_af` path for `cnt = 5..8` @ `K = 2048..8192` (`0` extra SLM!)
        uint tile_blks = max(32u / cnt, 2u) & ~1u;
        for (uint b_tile = 0u; b_tile < pc.n_blocks; b_tile += tile_blks) {
            uint t_blks = min(tile_blks, pc.n_blocks - b_tile);
            uint t_words = t_blks * 64u, t_sc = t_blks * 8u;
            for (uint k = 0u; k < cnt; ++k) {
                uint aok = ao[k] + b_tile * 64u;
                uint sok = so[k] + b_tile * 8u;
                for (uint i = tid; i < t_words; i += 256u) {
                    uint sb_l  = k * t_sc + (i >> 3u);
                    uint in_sb = (i & 7u) * 2u;
                    char4 c4 = as_type<char4>(act[aok + i]);
                    sh_af[sb_l * SB_STRIDE + in_sb + 0u] = half2(half(c4.x), half(c4.y));
                    sh_af[sb_l * SB_STRIDE + in_sb + 1u] = half2(half(c4.z), half(c4.w));
                }
                for (uint i = tid; i < t_sc; i += 256u) sh_sa[k * t_sc + i] = asc[sok + i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (row_valid) {
                for (uint lb_off = 0u; lb_off < t_blks; lb_off += 2u) {
                    uint tb = lb_off + lb2;
                    if (tb < t_blks) {
                        uint blk = b_tile + tb;
                        uint2 pu = *reinterpret_cast<device const uint2*>(params + pbase + blk * 2u);
                        float d  = float(as_type<half2>(pu.x).x);
                        uint ls  = ((pu.y >> (8u * (ib >> 1u) + 4u * (ib & 1u))) & 0xFu) | ((((pu.x >> 16u) >> (2u * ib)) & 3u) << 4u);
                        float dl = d * float(int(ls) - 32);
                        uint2 vui = *reinterpret_cast<device const uint2*>(codes + cbase + blk * 32u + ib * 4u + h * 2u);
                        uint2 vhi = vui >> 4u;
                        float4 wl0 = float4(half4(pair_tab[(vui.x & 15u) | (((vui.x >> 8u) & 15u) << 4u)], pair_tab[((vui.x >> 16u) & 15u) | (((vui.x >> 24u) & 15u) << 4u)]));
                        float4 wl1 = float4(half4(pair_tab[(vui.y & 15u) | (((vui.y >> 8u) & 15u) << 4u)], pair_tab[((vui.y >> 16u) & 15u) | (((vui.y >> 24u) & 15u) << 4u)]));
                        float4 wh0 = float4(half4(pair_tab[(vhi.x & 15u) | (((vhi.x >> 8u) & 15u) << 4u)], pair_tab[((vhi.x >> 16u) & 15u) | (((vhi.x >> 24u) & 15u) << 4u)]));
                        float4 wh1 = float4(half4(pair_tab[(vhi.y & 15u) | (((vhi.y >> 8u) & 15u) << 4u)], pair_tab[((vhi.y >> 16u) & 15u) | (((vhi.y >> 24u) & 15u) << 4u)]));
                        uint sb_loc = tb * 8u + ib;
                        for (uint k = 0u; k < cnt; ++k) {
                            uint a2 = (k * t_sc + sb_loc) * SB_STRIDE + h * 4u;
                            float4 p = wl0 * float4(half4(sh_af[a2 + 0u],  sh_af[a2 + 1u]));
                            p = fma(wl1, float4(half4(sh_af[a2 + 2u],  sh_af[a2 + 3u])),  p);
                            p = fma(wh0, float4(half4(sh_af[a2 + 8u],  sh_af[a2 + 9u])),  p);
                            p = fma(wh1, float4(half4(sh_af[a2 + 10u], sh_af[a2 + 11u])), p);
                            acc_m[k] = fma(dl * sh_sa[k * t_sc + sb_loc], (p.x + p.y) + (p.z + p.w), acc_m[k]);
                        }
                    }
                }
            }
            if (b_tile + tile_blks < pc.n_blocks) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (row_valid) for (uint blk_base = 0u; blk_base < pc.n_blocks; blk_base += 2u) {
        uint blk = blk_base + lb2;
        if (blk < pc.n_blocks) {
            uint2 pu = *reinterpret_cast<device const uint2*>(params + pbase + blk * 2u);
            float d  = float(as_type<half2>(pu.x).x);
            uint ls  = ((pu.y >> (8u * (ib >> 1u) + 4u * (ib & 1u))) & 0xFu) | ((((pu.x >> 16u) >> (2u * ib)) & 3u) << 4u);
            float dl = d * float(int(ls) - 32);
            uint2 vui = *reinterpret_cast<device const uint2*>(codes + cbase + blk * 32u + ib * 4u + h * 2u);
            uint2 vhi = vui >> 4u;
            float4 wl0 = float4(half4(pair_tab[(vui.x & 15u) | (((vui.x >> 8u) & 15u) << 4u)], pair_tab[((vui.x >> 16u) & 15u) | (((vui.x >> 24u) & 15u) << 4u)]));
            float4 wl1 = float4(half4(pair_tab[(vui.y & 15u) | (((vui.y >> 8u) & 15u) << 4u)], pair_tab[((vui.y >> 16u) & 15u) | (((vui.y >> 24u) & 15u) << 4u)]));
            float4 wh0 = float4(half4(pair_tab[(vhi.x & 15u) | (((vhi.x >> 8u) & 15u) << 4u)], pair_tab[((vhi.x >> 16u) & 15u) | (((vhi.x >> 24u) & 15u) << 4u)]));
            float4 wh1 = float4(half4(pair_tab[(vhi.y & 15u) | (((vhi.y >> 8u) & 15u) << 4u)], pair_tab[((vhi.y >> 16u) & 15u) | (((vhi.y >> 24u) & 15u) << 4u)]));
            uint sb = blk * 8u + ib;
            if (use_sh_multi) {
                if (M == 2u) {
                    // Compile-time hoisted 2-slot deduplicated MTP verify fast path (zero dynamic loop/array spill!)
                    uint a2_0 = sb * SB_STRIDE + h * 4u;
                    uint a2_1 = (k_sc + sb) * SB_STRIDE + h * 4u;
                    float4 p0 = wl0 * float4(half4(sh_af[a2_0 + 0u],  sh_af[a2_0 + 1u]));
                    p0 = fma(wl1, float4(half4(sh_af[a2_0 + 2u],  sh_af[a2_0 + 3u])),  p0);
                    p0 = fma(wh0, float4(half4(sh_af[a2_0 + 8u],  sh_af[a2_0 + 9u])),  p0);
                    p0 = fma(wh1, float4(half4(sh_af[a2_0 + 10u], sh_af[a2_0 + 11u])), p0);
                    float4 p1 = wl0 * float4(half4(sh_af[a2_1 + 0u],  sh_af[a2_1 + 1u]));
                    p1 = fma(wl1, float4(half4(sh_af[a2_1 + 2u],  sh_af[a2_1 + 3u])),  p1);
                    p1 = fma(wh0, float4(half4(sh_af[a2_1 + 8u],  sh_af[a2_1 + 9u])),  p1);
                    p1 = fma(wh1, float4(half4(sh_af[a2_1 + 10u], sh_af[a2_1 + 11u])), p1);
                    acc_m[0] = fma(dl * sh_sa[sb],        (p0.x + p0.y) + (p0.z + p0.w), acc_m[0]);
                    acc_m[1] = fma(dl * sh_sa[k_sc + sb], (p1.x + p1.y) + (p1.z + p1.w), acc_m[1]);
                } else {
                    for (uint k = 0u; k < cnt; ++k) {
                        uint a2 = (k * k_sc + sb) * SB_STRIDE + h * 4u;
                        float4 p = wl0 * float4(half4(sh_af[a2 + 0u],  sh_af[a2 + 1u]));
                        p = fma(wl1, float4(half4(sh_af[a2 + 2u],  sh_af[a2 + 3u])),  p);
                        p = fma(wh0, float4(half4(sh_af[a2 + 8u],  sh_af[a2 + 9u])),  p);
                        p = fma(wh1, float4(half4(sh_af[a2 + 10u], sh_af[a2 + 11u])), p);
                        acc_m[k] = fma(dl * sh_sa[k * k_sc + sb], (p.x + p.y) + (p.z + p.w), acc_m[k]);
                    }
                }
            } else {
                for (uint k = 0u; k < cnt; ++k) {
                    uint a_off = sb * 8u + h * 2u;
                    int2 alo = use_sh_i8
                        ? *reinterpret_cast<threadgroup const int2*>(sh_ai8 + k * k_u32 + a_off)
                        : *reinterpret_cast<device const int2*>(act + ao[k] + a_off);
                    int2 ahi = use_sh_i8
                        ? *reinterpret_cast<threadgroup const int2*>(sh_ai8 + k * k_u32 + a_off + 4u)
                        : *reinterpret_cast<device const int2*>(act + ao[k] + a_off + 4u);
                    float sa = use_sh_i8 ? sh_sa[k * k_sc + sb] : asc[so[k] + sb];
                    float4 p = wl0 * float4(as_type<char4>(alo.x));
                    p = fma(wl1, float4(as_type<char4>(alo.y)), p);
                    p = fma(wh0, float4(as_type<char4>(ahi.x)), p);
                    p = fma(wh1, float4(as_type<char4>(ahi.y)), p);
                    acc_m[k] = fma(dl * sa, (p.x + p.y) + (p.z + p.w), acc_m[k]);
                }
            }
        }
    }
#elif SPEC_0 == 3u || SPEC_0 == 4u
    uint sub16 = lane & 15u, pair = sub16 >> 2u, qlane = sub16 & 3u, lb2 = lane >> 4u;
    constexpr uint CW = (FMT == 3u) ? 32u : 40u;
    uint cbase_u32 = total_row * pc.n_blocks * CW, pbase_u32 = total_row * pc.n_blocks * 4u;
    for (uint blk_base = 0u; blk_base < pc.n_blocks; blk_base += 2u) {
        uint b = blk_base + lb2;
        if (b < pc.n_blocks) {
            uint4 pv = *reinterpret_cast<device const uint4*>(params + pbase_u32 + b * 4u);
            half2 d_dm = as_type<half2>(pv.x);
            float d = float(d_dm.x), dmin = float(d_dm.y);
            float scales = 0.0f;
            uint scales_u = pair < 2u ? pv.y : (pv.w & 0x0f0f0f0fu) | ((pv.y >> 2u) & 0x30303030u);
            uint mins_u   = pair < 2u ? pv.z : ((pv.w >> 4u) & 0x0f0f0f0fu) | ((pv.z >> 2u) & 0x30303030u);
            uint shift16  = (pair & 1u) * 16u;
            uint sc_lo    = (scales_u >> shift16) & 63u, sc_hi = (scales_u >> (shift16 + 8u)) & 63u;
            uint mn_lo    = (mins_u   >> shift16) & 63u, mn_hi = (mins_u   >> (shift16 + 8u)) & 63u;
            (void)scales;
            float dl_lo = d * float(sc_lo), ml_lo = dmin * float(mn_lo);
            float dl_hi = d * float(sc_hi), ml_hi = dmin * float(mn_hi);
            uint sb_lo = pair * 2u, sb_hi = sb_lo + 1u;
            uint c_u32 = cbase_u32 + b * CW;
            uint2 qw = *reinterpret_cast<device const uint2*>(codes + c_u32 + ((FMT == 4u) ? 8u : 0u) + sub16 * 2u);
            uint2 w_lo = qw & 0x0F0F0F0Fu, w_hi = (qw >> 4u) & 0x0F0F0F0Fu;
            if (FMT == 4u) {
                uint2 hw = *reinterpret_cast<device const uint2*>(codes + c_u32 + qlane * 2u);
                w_lo |= (((hw >> sb_lo) & 0x01010101u) << 4u);
                w_hi |= (((hw >> sb_hi) & 0x01010101u) << 4u);
            }
            float4 wl0 = float4(as_type<uchar4>(w_lo.x)), wl1 = float4(as_type<uchar4>(w_lo.y));
            float4 wh0 = float4(as_type<uchar4>(w_hi.x)), wh1 = float4(as_type<uchar4>(w_hi.y));
            if (use_sh_multi) {
                float mln = (qlane == 0u) ? ml_lo : 0.0f;
                float mhn = (qlane == 0u) ? ml_hi : 0.0f;
                for (uint k = 0u; k < cnt; ++k) {
                    uint sb_m  = k * k_sc + b * 8u;
                    uint a2_lo = (sb_m + sb_lo) * SB_STRIDE + qlane * 4u;
                    uint a2_hi = a2_lo + SB_STRIDE;
                    float4 al0 = float4(half4(sh_af[a2_lo + 0u], sh_af[a2_lo + 1u]));
                    float4 al1 = float4(half4(sh_af[a2_lo + 2u], sh_af[a2_lo + 3u]));
                    float4 ah0 = float4(half4(sh_af[a2_hi + 0u], sh_af[a2_hi + 1u]));
                    float4 ah1 = float4(half4(sh_af[a2_hi + 2u], sh_af[a2_hi + 3u]));
                    float4 pl = fma(wl1, al1, wl0 * al0);
                    float4 ph = fma(wh1, ah1, wh0 * ah0);
                    acc_m[k] = fma(sh_sa[sb_m + sb_lo], fma(dl_lo, (pl.x + pl.y) + (pl.z + pl.w), -mln * sh_sum[sb_m + sb_lo]), acc_m[k]);
                    acc_m[k] = fma(sh_sa[sb_m + sb_hi], fma(dl_hi, (ph.x + ph.y) + (ph.z + ph.w), -mhn * sh_sum[sb_m + sb_hi]), acc_m[k]);
                }
            } else {
                uint ao_lo = b * 64u + sb_lo * 8u;
                for (uint k = 0u; k < cnt; ++k) {
                    int2 alo = use_sh_i8
                        ? *reinterpret_cast<threadgroup const int2*>(sh_ai8 + k * k_u32 + ao_lo + qlane * 2u)
                        : *reinterpret_cast<device const int2*>(act + ao[k] + ao_lo + qlane * 2u);
                    int2 ahi = use_sh_i8
                        ? *reinterpret_cast<threadgroup const int2*>(sh_ai8 + k * k_u32 + ao_lo + 8u + qlane * 2u)
                        : *reinterpret_cast<device const int2*>(act + ao[k] + ao_lo + 8u + qlane * 2u);
                    float sa_lo = use_sh_i8 ? sh_sa[k * k_sc + b * 8u + sb_lo] : asc[so[k] + b * 8u + sb_lo];
                    float sa_hi = use_sh_i8 ? sh_sa[k * k_sc + b * 8u + sb_hi] : asc[so[k] + b * 8u + sb_hi];
                    char4 cl0 = as_type<char4>(alo.x), cl1 = as_type<char4>(alo.y);
                    char4 ch0 = as_type<char4>(ahi.x), ch1 = as_type<char4>(ahi.y);
                    float4 pl = fma(wl1, float4(cl1), wl0 * float4(cl0));
                    float4 ph = fma(wh1, float4(ch1), wh0 * float4(ch0));
                    short4 sl8 = short4(cl0) + short4(cl1), sh8 = short4(ch0) + short4(ch1);
                    acc_m[k] = fma(sa_lo, dl_lo * ((pl.x + pl.y) + (pl.z + pl.w)) - ml_lo * float((sl8.x + sl8.y) + (sl8.z + sl8.w)), acc_m[k]);
                    acc_m[k] = fma(sa_hi, dl_hi * ((ph.x + ph.y) + (ph.z + ph.w)) - ml_hi * float((sh8.x + sh8.y) + (sh8.z + sh8.w)), acc_m[k]);
                }
            }
        }
    }
#elif SPEC_0 == 0u
    uint cbase = total_row * pc.n_blocks * 4u, pbase = total_row * pc.n_blocks * 6u;
    for (uint blk = lane; blk < pc.n_blocks; blk += 32u) {
        uint pb = pbase + blk * 6u, qh = u32_p(params, pb + 2u), cb = cbase + blk * 4u;
        float d = h16_p(params, pb);
        float dm[M]; int sm[M];
        #pragma unroll
        for (uint k = 0u; k < M; ++k) { dm[k] = 0.0f; sm[k] = 0; }
        for (uint j = 0u; j < 4u; ++j) {
            uint vui = codes[cb + j], qh_lo = (qh >> (j * 4u)) & 0xFu, qh_hi = (qh >> (16u + j * 4u)) & 0xFu;
            uint h0 = ((qh_lo & 1u) << 4u) | (((qh_lo >> 1u) & 1u) << 12u) | (((qh_lo >> 2u) & 1u) << 20u) | (((qh_lo >> 3u) & 1u) << 28u);
            uint h1 = ((qh_hi & 1u) << 4u) | (((qh_hi >> 1u) & 1u) << 12u) | (((qh_hi >> 2u) & 1u) << 20u) | (((qh_hi >> 3u) & 1u) << 28u);
            uint w0 = (vui & 0x0F0F0F0Fu) | h0, w1 = ((vui >> 4u) & 0x0F0F0F0Fu) | h1;
            for (uint k = 0u; k < cnt; ++k) {
                int a0 = act[ao[k] + blk * 8u + j], a1 = act[ao[k] + blk * 8u + 4u + j];
                dm[k] += dot4_u8_i8(w0, a0) + dot4_u8_i8(w1, a1);
                sm[k] += sum4_i8(a0) + sum4_i8(a1);
            }
        }
        for (uint k = 0u; k < cnt; ++k) acc_m[k] += asc[so[k] + blk] * d * (dm[k] - 16.0f * float(sm[k]));
    }
#elif SPEC_0 == 1u
    uint cbase = total_row * pc.n_blocks * 4u, pbase = total_row * pc.n_blocks * 2u;
    for (uint blk = lane; blk < pc.n_blocks; blk += 32u) {
        float d = h16_p(params, pbase + blk * 2u), dm[M];
        uint cb = cbase + blk * 4u;
        #pragma unroll
        for (uint k = 0u; k < M; ++k) dm[k] = 0.0f;
        for (uint j = 0u; j < 4u; ++j) {
            uint vui = codes[cb + j], vhi = vui >> 4u;
            float4 wl = float4(half4(pair_tab[(vui & 15u) | (((vui >> 8u) & 15u) << 4u)], pair_tab[((vui >> 16u) & 15u) | (((vui >> 24u) & 15u) << 4u)]));
            float4 wh = float4(half4(pair_tab[(vhi & 15u) | (((vhi >> 8u) & 15u) << 4u)], pair_tab[((vhi >> 16u) & 15u) | (((vhi >> 24u) & 15u) << 4u)]));
            for (uint k = 0u; k < cnt; ++k) {
                float4 p = fma(wh, float4(as_type<char4>(act[ao[k] + blk * 8u + 4u + j])), wl * float4(as_type<char4>(act[ao[k] + blk * 8u + j])));
                dm[k] += (p.x + p.y) + (p.z + p.w);
            }
        }
        for (uint k = 0u; k < cnt; ++k) acc_m[k] += asc[so[k] + blk] * d * dm[k];
    }
#elif SPEC_0 == 5u
    uint lb = lane >> 2u, sub = lane & 3u;
    uint cbase = total_row * pc.n_blocks * 8u, pbase = total_row * pc.n_blocks;
    for (uint base = 0u; base < pc.n_blocks; base += 8u) {
        uint blk = base + lb;
        if (blk < pc.n_blocks) {
            uint2 qw = *reinterpret_cast<device const uint2*>(codes + cbase + blk * 8u + sub * 2u);
            uint pidx = pbase + blk;
            half2 ph = as_type<half2>(params[pidx >> 1u]);
            float d = float(((pidx & 1u) == 0u) ? ph.x : ph.y);
            float4 w0 = float4(as_type<char4>(qw.x)), w1 = float4(as_type<char4>(qw.y));
            for (uint k = 0u; k < cnt; ++k) {
                int2 av = *reinterpret_cast<device const int2*>(act + ao[k] + blk * 8u + sub * 2u);
                float4 p = fma(w1, float4(as_type<char4>(av.y)), w0 * float4(as_type<char4>(av.x)));
                acc_m[k] = fma(d * asc[so[k] + blk], (p.x + p.y) + (p.z + p.w), acc_m[k]);
            }
        }
    }
#elif SPEC_0 == 6u
    uint sub16 = lane & 15u, half128 = sub16 >> 3u, l8 = sub16 & 7u, h16 = l8 >> 2u, lb2 = lane >> 4u;
    uint cbase_u32 = total_row * pc.n_blocks * 48u, pbase = total_row * pc.n_blocks * 18u;
    for (uint blk_base = 0u; blk_base < pc.n_blocks; blk_base += 2u) {
        uint b = blk_base + lb2;
        if (b < pc.n_blocks) {
            uint pb = pbase + b * 18u, sop = pb + half128 * 8u;
            float d25 = 0.25f * h16_p(params, pb + 16u);
            float ds0 = d25 * pi8f(p8(params, sop + 0u + h16)), ds1 = d25 * pi8f(p8(params, sop + 2u + h16));
            float ds2 = d25 * pi8f(p8(params, sop + 4u + h16)), ds3 = d25 * pi8f(p8(params, sop + 6u + h16));
            uint c_u32 = cbase_u32 + b * 48u;
            uint ql0 = codes[c_u32 + half128 * 16u + l8], ql1 = codes[c_u32 + half128 * 16u + 8u + l8], qhw = codes[c_u32 + 32u + half128 * 8u + l8];
            float4 w0 = float4(as_type<char4>((((ql0 & 0x0F0F0F0Fu) << 2u) | ((qhw & 0x03030303u) << 6u)) ^ 0x80808080u));
            float4 w1 = float4(as_type<char4>((((ql1 & 0x0F0F0F0Fu) << 2u) | (((qhw >> 2u) & 0x03030303u) << 6u)) ^ 0x80808080u));
            float4 w2 = float4(as_type<char4>((((ql0 >> 2u) & 0x3C3C3C3Cu) | (((qhw >> 4u) & 0x03030303u) << 6u)) ^ 0x80808080u));
            float4 w3 = float4(as_type<char4>((((ql1 >> 2u) & 0x3C3C3C3Cu) | (((qhw >> 6u) & 0x03030303u) << 6u)) ^ 0x80808080u));
            uint sb_base = half128 * 4u, ao_base = b * 64u + sb_base * 8u + l8;
            for (uint k = 0u; k < cnt; ++k) {
                if (use_sh_multi) {
                    uint sc_idx = k * k_sc + b * 8u + sb_base;
                    uint a2_0   = sc_idx * SB_STRIDE + l8 * 2u;
                    float4 a0 = float4(half4(sh_af[a2_0 + 0u],                sh_af[a2_0 + 1u]));
                    float4 a1 = float4(half4(sh_af[a2_0 + SB_STRIDE + 0u],    sh_af[a2_0 + SB_STRIDE + 1u]));
                    float4 a2 = float4(half4(sh_af[a2_0 + 2u*SB_STRIDE + 0u], sh_af[a2_0 + 2u*SB_STRIDE + 1u]));
                    float4 a3 = float4(half4(sh_af[a2_0 + 3u*SB_STRIDE + 0u], sh_af[a2_0 + 3u*SB_STRIDE + 1u]));
                    acc_m[k] = fma(sh_sa[sc_idx + 0u] * ds0, dot(w0, a0), acc_m[k]);
                    acc_m[k] = fma(sh_sa[sc_idx + 1u] * ds1, dot(w1, a1), acc_m[k]);
                    acc_m[k] = fma(sh_sa[sc_idx + 2u] * ds2, dot(w2, a2), acc_m[k]);
                    acc_m[k] = fma(sh_sa[sc_idx + 3u] * ds3, dot(w3, a3), acc_m[k]);
                } else {
                    float4 a0 = float4(as_type<char4>(use_sh_i8 ? sh_ai8[k * k_u32 + ao_base + 0u]  : act[ao[k] + ao_base + 0u]));
                    float4 a1 = float4(as_type<char4>(use_sh_i8 ? sh_ai8[k * k_u32 + ao_base + 8u]  : act[ao[k] + ao_base + 8u]));
                    float4 a2 = float4(as_type<char4>(use_sh_i8 ? sh_ai8[k * k_u32 + ao_base + 16u] : act[ao[k] + ao_base + 16u]));
                    float4 a3 = float4(as_type<char4>(use_sh_i8 ? sh_ai8[k * k_u32 + ao_base + 24u] : act[ao[k] + ao_base + 24u]));
                    uint sc_idx = b * 8u + sb_base;
                    float s0 = use_sh_i8 ? sh_sa[k * k_sc + sc_idx + 0u] : asc[so[k] + sc_idx + 0u];
                    float s1 = use_sh_i8 ? sh_sa[k * k_sc + sc_idx + 1u] : asc[so[k] + sc_idx + 1u];
                    float s2 = use_sh_i8 ? sh_sa[k * k_sc + sc_idx + 2u] : asc[so[k] + sc_idx + 2u];
                    float s3 = use_sh_i8 ? sh_sa[k * k_sc + sc_idx + 3u] : asc[so[k] + sc_idx + 3u];
                    acc_m[k] = fma(s0 * ds0, dot(w0, a0), acc_m[k]);
                    acc_m[k] = fma(s1 * ds1, dot(w1, a1), acc_m[k]);
                    acc_m[k] = fma(s2 * ds2, dot(w2, a2), acc_m[k]);
                    acc_m[k] = fma(s3 * ds3, dot(w3, a3), acc_m[k]);
                }
            }
        }
    }
#elif SPEC_0 == 7u
    uint ib = lane & 7u, lb = lane >> 3u;
    uint cbase = total_row * pc.n_blocks * 64u, pbase = total_row * pc.n_blocks * 20u;
    uint sh = (ib & 3u) * 2u, half_off = (ib >> 2u) * 32u;
    for (uint base = 0u; base < pc.n_blocks; base += 4u) {
        uint blk = base + lb;
        if (blk < pc.n_blocks) {
            uint qo = (cbase + blk * 64u + half_off) >> 2u, pb = pbase + blk * 20u;
            float d = h16_p(params, pb + 16u), dmin = h16_p(params, pb + 18u);
            uint sc0 = p8(params, pb + ib * 2u), sc1 = p8(params, pb + ib * 2u + 1u);
            float dl0 = d * float(sc0 & 15u), ml0 = dmin * float(sc0 >> 4u);
            float dl1 = d * float(sc1 & 15u), ml1 = dmin * float(sc1 >> 4u);
            uint sb_idx = blk * 8u + ib;
            for (uint k = 0u; k < cnt; ++k) {
                uint a_rel = ao[k] + sb_idx * 8u;
                float da = 0.0f, db = 0.0f; int ha = 0, hb = 0;
                for (uint j = 0u; j < 4u; ++j) {
                    int a0 = act[a_rel + j], a1 = act[a_rel + 4u + j];
                    da += dot4_u8_i8((codes[qo + j] >> sh) & 0x03030303u, a0);
                    db += dot4_u8_i8((codes[qo + 4u + j] >> sh) & 0x03030303u, a1);
                    ha += sum4_i8(a0); hb += sum4_i8(a1);
                }
                acc_m[k] += asc[so[k] + sb_idx] * ((dl0 * da - ml0 * float(ha)) + (dl1 * db - ml1 * float(hb)));
            }
        }
    }
#elif SPEC_0 == 8u
    // FMT == 8u: IQ3_S (64B codes + 46B params/block; 16 lanes/block -> 100% SIMD at K=512; sh_grid[512] + K-tiled sh_af SRAM!)
    uint sub16 = lane & 15u, ib = sub16 >> 1u, h = sub16 & 1u, lb2 = lane >> 4u;
    uint cbase = total_row * pc.n_blocks * 64u, pbase = total_row * pc.n_blocks * 46u;
    device const uchar* params8 = reinterpret_cast<device const uchar*>(params);
    bool ktile = (M >= 4u) && (!use_sh) && (!use_sh_multi) && (cnt > 1u) && (SPEC_2 == 0u);
    uint tile_blks = ktile ? (max(32u / cnt, 2u) & ~1u) : pc.n_blocks;
    for (uint b_tile = 0u; b_tile < pc.n_blocks; b_tile += tile_blks) {
        uint t_blks = min(tile_blks, pc.n_blocks - b_tile);
        uint t_sc   = t_blks * 8u;
        if (ktile) {
            uint t_words = t_blks * 64u;
            for (uint k = 0u; k < cnt; ++k) {
                uint aok = ao[k] + b_tile * 64u, sok = so[k] + b_tile * 8u;
                for (uint i = tid; i < t_words; i += 256u) {
                    uint sb_l = k * t_sc + (i >> 3u), in_sb = (i & 7u) * 2u;
                    char4 c4 = as_type<char4>(act[aok + i]);
                    sh_af[sb_l * SB_STRIDE + in_sb + 0u] = half2(half(c4.x), half(c4.y));
                    sh_af[sb_l * SB_STRIDE + in_sb + 1u] = half2(half(c4.z), half(c4.w));
                }
                for (uint i = tid; i < t_sc; i += 256u) sh_sa[k * t_sc + i] = asc[sok + i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (row_valid) {
            for (uint lb_off = 0u; lb_off < t_blks; lb_off += 2u) {
                uint tb = lb_off + lb2;
                if (tb < t_blks) {
                    uint blk = b_tile + tb;
                    device const uchar* pb8 = params8 + pbase + blk * 46u;
                    float d = float(*reinterpret_cast<device const half*>(pb8));
                    uint sc_b = uint(pb8[42u + (ib >> 1u)]);
                    float db = d * float(1 + 2 * int(((ib & 1u) == 0u) ? (sc_b & 0xFu) : (sc_b >> 4u)));
                    uint qhb = uint(pb8[2u + ib]);
                    uint cw = codes[(cbase + blk * 64u + ib * 8u + h * 4u) >> 2u];
                    uint i0 = (cw & 0xFFu)          | ((qhb << (8u - 4u * h)) & 0x100u);
                    uint i1 = ((cw >> 8u) & 0xFFu)  | ((qhb << (7u - 4u * h)) & 0x100u);
                    uint i2 = ((cw >> 16u) & 0xFFu) | ((qhb << (6u - 4u * h)) & 0x100u);
                    uint i3 = (cw >> 24u)           | ((qhb << (5u - 4u * h)) & 0x100u);
                    ushort s16 = *reinterpret_cast<device const ushort*>(pb8 + 10u + ib * 4u + h * 2u);
                    uint sgn0 = uint(s16 & 0xFFu), sgn1 = uint(s16 >> 8u);
                    float4 w0 = unpack_iq_u8x4(sh_grid[i0], sgn0 & 0xFu);
                    float4 w1 = unpack_iq_u8x4(sh_grid[i1], sgn0 >> 4u);
                    float4 w2 = unpack_iq_u8x4(sh_grid[i2], sgn1 & 0xFu);
                    float4 w3 = unpack_iq_u8x4(sh_grid[i3], sgn1 >> 4u);
                    accum_sub16_f4<M>(
                        w0, w1, w2, w3, db, (ktile ? tb : blk) * 8u + ib, h, cnt, ktile ? t_sc : k_sc, k_u32,
                        use_sh, use_sh_multi || ktile, use_sh_i8, sh_af, sh_sa, sh_ai8, act, asc, ao, so, acc_m
                    );
                }
            }
        }
        if (ktile && b_tile + tile_blks < pc.n_blocks) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#elif SPEC_0 == 9u
    // FMT == 9u: Q3_K (96B codes = hmask[32] + qs[64], 14B params = scales[12] + d[2] per 256-elem block)
    uint ib = lane & 7u, lb = lane >> 3u;
    uint cbase = total_row * pc.n_blocks * 96u, pbase = total_row * pc.n_blocks * 14u;
    uint half_i = ib >> 2u, shift = (ib & 3u) * 2u;
    for (uint base = 0u; base < pc.n_blocks; base += 4u) {
        uint blk = base + lb;
        if (blk < pc.n_blocks) {
            uint cb = cbase + blk * 96u, pb = pbase + blk * 14u;
            float d_all = h16_p(params, pb + 12u);
            uint sc0 = u32_p(params, pb), sc1 = u32_p(params, pb + 4u), tmp = u32_p(params, pb + 8u);
            uint km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
            uint aux[4] = {
                (sc0 & km2) | ((tmp & km1) << 4u),
                (sc1 & km2) | (((tmp >> 2u) & km1) << 4u),
                ((sc0 >> 4u) & km2) | (((tmp >> 4u) & km1) << 4u),
                ((sc1 >> 4u) & km2) | (((tmp >> 6u) & km1) << 4u)
            };
            uint is0 = ib * 2u, is1 = is0 + 1u;
            float dl0 = d_all * float(int((aux[is0 >> 2u] >> ((is0 & 3u) * 8u)) & 0xFFu) - 32);
            float dl1 = d_all * float(int((aux[is1 >> 2u] >> ((is1 & 3u) * 8u)) & 0xFFu) - 32);
            uint hb = cb >> 2u, qb = (cb + 32u + half_i * 32u) >> 2u;
            uint sb_idx = blk * 8u + ib, a_rel = sb_idx * 8u;
            for (uint k = 0u; k < cnt; ++k) {
                float da = 0.0f, db = 0.0f; int ha = 0, hb_s = 0;
                for (uint u = 0u; u < 4u; ++u) {
                    uint w0 = ((codes[qb + u] >> shift) & 0x03030303u) | (((codes[hb + u] >> ib) & 0x01010101u) << 2u);
                    uint w1 = ((codes[qb + 4u + u] >> shift) & 0x03030303u) | (((codes[hb + 4u + u] >> ib) & 0x01010101u) << 2u);
                    int a0 = act[ao[k] + a_rel + u], a1 = act[ao[k] + a_rel + 4u + u];
                    da += dot4_u8_i8(w0, a0); ha += sum4_i8(a0);
                    db += dot4_u8_i8(w1, a1); hb_s += sum4_i8(a1);
                }
                acc_m[k] += asc[so[k] + sb_idx] * (dl0 * (da - 4.0f * float(ha)) + dl1 * (db - 4.0f * float(hb_s)));
            }
        }
    }
#elif SPEC_0 == 10u || SPEC_0 == 11u
    // FMT == 10u: Q4_0 (16B codes + 2B params), FMT == 11u: Q4_1 (16B codes + 4B params); 4 lanes/block + sh_af SRAM!
    constexpr uint PB = (FMT == 10u) ? 2u : 4u;
    uint lb = lane >> 2u, sub = lane & 3u;
    uint cbase = total_row * pc.n_blocks * 4u, pbase = total_row * pc.n_blocks * PB;
    device const uchar* params8 = reinterpret_cast<device const uchar*>(params);
    for (uint base = 0u; base < pc.n_blocks; base += 8u) {
        uint blk = base + lb;
        if (blk < pc.n_blocks) {
            device const half* ph = reinterpret_cast<device const half*>(params8 + pbase + blk * PB);
            float d = float(ph[0]);
            float m_val = (FMT == 10u) ? (-8.0f * d) : float(ph[1]);
            uint vui = codes[cbase + blk * 4u + sub];
            float4 wl = float4(as_type<uchar4>(vui & 0x0F0F0F0Fu));
            float4 wh = float4(as_type<uchar4>((vui >> 4u) & 0x0F0F0F0Fu));
            if (use_sh) {
                uint a2 = blk * SB_STRIDE + sub * 2u;
                float4 al = float4(half4(sh_af[a2 + 0u], sh_af[a2 + 1u]));
                float4 ah = float4(half4(sh_af[a2 + 8u], sh_af[a2 + 9u]));
                float4 p = fma(wh, ah, wl * al);
                float4 s = al + ah;
                acc_m[0] = fma(sh_sa[blk], d * ((p.x + p.y) + (p.z + p.w)) + m_val * ((s.x + s.y) + (s.z + s.w)), acc_m[0]);
            } else if (use_sh_multi) {
                for (uint k = 0u; k < cnt; ++k) {
                    uint sb_k = k * k_sc + blk;
                    uint a2 = sb_k * SB_STRIDE + sub * 2u;
                    float4 al = float4(half4(sh_af[a2 + 0u], sh_af[a2 + 1u]));
                    float4 ah = float4(half4(sh_af[a2 + 8u], sh_af[a2 + 9u]));
                    float4 p = fma(wh, ah, wl * al);
                    float4 s = al + ah;
                    acc_m[k] = fma(sh_sa[sb_k], d * ((p.x + p.y) + (p.z + p.w)) + m_val * ((s.x + s.y) + (s.z + s.w)), acc_m[k]);
                }
            } else {
                for (uint k = 0u; k < cnt; ++k) {
                    int a0 = use_sh_i8 ? sh_ai8[k * k_u32 + blk * 8u + sub]      : act[ao[k] + blk * 8u + sub];
                    int a1 = use_sh_i8 ? sh_ai8[k * k_u32 + blk * 8u + 4u + sub] : act[ao[k] + blk * 8u + 4u + sub];
                    float sa = use_sh_i8 ? sh_sa[k * k_sc + blk] : asc[so[k] + blk];
                    float4 al = float4(as_type<char4>(a0)), ah = float4(as_type<char4>(a1));
                    float4 p = fma(wh, ah, wl * al);
                    float4 s = al + ah;
                    acc_m[k] = fma(sa, d * ((p.x + p.y) + (p.z + p.w)) + m_val * ((s.x + s.y) + (s.z + s.w)), acc_m[k]);
                }
            }
        }
    }
#elif SPEC_0 == 12u
    // FMT == 12u: Q5_1 (16B codes + 8B params = d[2], m[2], qh[4]); 4 lanes/block + sh_af SRAM!
    uint lb = lane >> 2u, sub = lane & 3u;
    uint cbase = total_row * pc.n_blocks * 4u, pbase = total_row * pc.n_blocks * 8u;
    device const uchar* params8 = reinterpret_cast<device const uchar*>(params);
    for (uint base = 0u; base < pc.n_blocks; base += 8u) {
        uint blk = base + lb;
        if (blk < pc.n_blocks) {
            device const uint* pu = reinterpret_cast<device const uint*>(params8 + pbase + blk * 8u);
            half2 dmh = as_type<half2>(pu[0]);
            float d = float(dmh.x), m_val = float(dmh.y);
            uint qh = pu[1];
            uint vui = codes[cbase + blk * 4u + sub];
            uint qh_lo = (qh >> (sub * 4u)) & 0xFu, qh_hi = (qh >> (16u + sub * 4u)) & 0xFu;
            uint h0 = ((qh_lo & 1u) << 4u) | (((qh_lo >> 1u) & 1u) << 12u) | (((qh_lo >> 2u) & 1u) << 20u) | (((qh_lo >> 3u) & 1u) << 28u);
            uint h1 = ((qh_hi & 1u) << 4u) | (((qh_hi >> 1u) & 1u) << 12u) | (((qh_hi >> 2u) & 1u) << 20u) | (((qh_hi >> 3u) & 1u) << 28u);
            float4 wl = float4(as_type<uchar4>((vui & 0x0F0F0F0Fu) | h0));
            float4 wh = float4(as_type<uchar4>(((vui >> 4u) & 0x0F0F0F0Fu) | h1));
            if (use_sh) {
                uint a2 = blk * SB_STRIDE + sub * 2u;
                float4 al = float4(half4(sh_af[a2 + 0u], sh_af[a2 + 1u]));
                float4 ah = float4(half4(sh_af[a2 + 8u], sh_af[a2 + 9u]));
                float4 p = fma(wh, ah, wl * al);
                float4 s = al + ah;
                acc_m[0] = fma(sh_sa[blk], d * ((p.x + p.y) + (p.z + p.w)) + m_val * ((s.x + s.y) + (s.z + s.w)), acc_m[0]);
            } else if (use_sh_multi) {
                for (uint k = 0u; k < cnt; ++k) {
                    uint sb_k = k * k_sc + blk;
                    uint a2 = sb_k * SB_STRIDE + sub * 2u;
                    float4 al = float4(half4(sh_af[a2 + 0u], sh_af[a2 + 1u]));
                    float4 ah = float4(half4(sh_af[a2 + 8u], sh_af[a2 + 9u]));
                    float4 p = fma(wh, ah, wl * al);
                    float4 s = al + ah;
                    acc_m[k] = fma(sh_sa[sb_k], d * ((p.x + p.y) + (p.z + p.w)) + m_val * ((s.x + s.y) + (s.z + s.w)), acc_m[k]);
                }
            } else {
                for (uint k = 0u; k < cnt; ++k) {
                    int a0 = use_sh_i8 ? sh_ai8[k * k_u32 + blk * 8u + sub]      : act[ao[k] + blk * 8u + sub];
                    int a1 = use_sh_i8 ? sh_ai8[k * k_u32 + blk * 8u + 4u + sub] : act[ao[k] + blk * 8u + 4u + sub];
                    float sa = use_sh_i8 ? sh_sa[k * k_sc + blk] : asc[so[k] + blk];
                    float4 al = float4(as_type<char4>(a0)), ah = float4(as_type<char4>(a1));
                    float4 p = fma(wh, ah, wl * al);
                    float4 s = al + ah;
                    acc_m[k] = fma(sa, d * ((p.x + p.y) + (p.z + p.w)) + m_val * ((s.x + s.y) + (s.z + s.w)), acc_m[k]);
                }
            }
        }
    }
#elif SPEC_0 == 13u
    // FMT == 13u: IQ3_XXS (96B codes + 2B params/block; 16 lanes/block; sh_grid[256] + sh_ksigns[128] + K-tiled sh_af SRAM!)
    uint sub16 = lane & 15u, ib = sub16 >> 1u, h = sub16 & 1u, lb2 = lane >> 4u;
    uint cbase = total_row * pc.n_blocks * 96u, pbase = total_row * pc.n_blocks * 2u;
    device const uchar* params8 = reinterpret_cast<device const uchar*>(params);
    bool ktile = (M >= 4u) && (!use_sh) && (!use_sh_multi) && (cnt > 1u) && (SPEC_2 == 0u);
    uint tile_blks = ktile ? (max(32u / cnt, 2u) & ~1u) : pc.n_blocks;
    for (uint b_tile = 0u; b_tile < pc.n_blocks; b_tile += tile_blks) {
        uint t_blks = min(tile_blks, pc.n_blocks - b_tile), t_sc = t_blks * 8u;
        if (ktile) {
            uint t_words = t_blks * 64u;
            for (uint k = 0u; k < cnt; ++k) {
                uint aok = ao[k] + b_tile * 64u, sok = so[k] + b_tile * 8u;
                for (uint i = tid; i < t_words; i += 256u) {
                    uint sb_l = k * t_sc + (i >> 3u), in_sb = (i & 7u) * 2u;
                    char4 c4 = as_type<char4>(act[aok + i]);
                    sh_af[sb_l * SB_STRIDE + in_sb + 0u] = half2(half(c4.x), half(c4.y));
                    sh_af[sb_l * SB_STRIDE + in_sb + 1u] = half2(half(c4.z), half(c4.w));
                }
                for (uint i = tid; i < t_sc; i += 256u) sh_sa[k * t_sc + i] = asc[sok + i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (row_valid) {
            for (uint lb_off = 0u; lb_off < t_blks; lb_off += 2u) {
                uint tb = lb_off + lb2;
                if (tb < t_blks) {
                    uint blk = b_tile + tb;
                    uint cb = cbase + blk * 96u;
                    float d = float(*reinterpret_cast<device const half*>(params8 + pbase + blk * 2u));
                    uint aux = codes[(cb + 64u + 4u * ib) >> 2u];
                    float db = d * (0.5f + float(aux >> 28u)) * 0.5f;
                    uint cw = codes[(cb + 8u * ib + 4u * h) >> 2u];
                    uint sgn0 = uint(sh_ksigns[(aux >> (14u * h)) & 127u]);
                    uint sgn1 = uint(sh_ksigns[(aux >> (14u * h + 7u)) & 127u]);
                    float4 w0 = unpack_iq_u8x4(sh_grid[cw & 0xFFu], sgn0 & 0xFu);
                    float4 w1 = unpack_iq_u8x4(sh_grid[(cw >> 8u) & 0xFFu], sgn0 >> 4u);
                    float4 w2 = unpack_iq_u8x4(sh_grid[(cw >> 16u) & 0xFFu], sgn1 & 0xFu);
                    float4 w3 = unpack_iq_u8x4(sh_grid[cw >> 24u], sgn1 >> 4u);
                    accum_sub16_f4<M>(
                        w0, w1, w2, w3, db, (ktile ? tb : blk) * 8u + ib, h, cnt, ktile ? t_sc : k_sc, k_u32,
                        use_sh, use_sh_multi || ktile, use_sh_i8, sh_af, sh_sa, sh_ai8, act, asc, ao, so, acc_m
                    );
                }
            }
        }
        if (ktile && b_tile + tile_blks < pc.n_blocks) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#elif SPEC_0 == 16u && SPEC_1 == 1u
    uint ib = (lane & 15u) >> 1u, h = lane & 1u;
    uint nb = SPEC_2 != 0u ? SPEC_2 : pc.n_blocks;
    for (uint b = lane >> 4u; b < nb; b += 2u) {
        uint index = total_row * nb + b;
        uint2 u2 = reinterpret_cast<device const uint2*>(codes)[index * 8u + ib];
        float d = float(reinterpret_cast<device const half*>(params)[index]);
        float db = d * (0.5f + float(u2.y >> 28u)) * 0.25f;
        uint idx = u2.x >> (16u * h), signs = u2.y >> (14u * h);
        uint i0 = idx & 255u, i1 = (idx >> 8u) & 255u;
        uint2 s0 = sh_neg[signs & 127u], s1 = sh_neg[(signs >> 7u) & 127u];
        uint2 lo = (reinterpret_cast<threadgroup uint2*>(sh_grid)[i0] ^ (s0 * 255u)) + s0;
        uint2 hi = (reinterpret_cast<threadgroup uint2*>(sh_grid)[i1] ^ (s1 * 255u)) + s1;
        accum_sub16_f4<M>(float4(as_type<char4>(lo.x)), float4(as_type<char4>(lo.y)),
            float4(as_type<char4>(hi.x)), float4(as_type<char4>(hi.y)), db, b * 8u + ib, h,
            cnt, k_sc, k_u32, use_sh, false, false, sh_af, sh_sa, sh_ai8, act, asc, ao, so, acc_m);
    }
#elif SPEC_0 == 14u || SPEC_0 == 15u || SPEC_0 == 16u
    // FMT == 14u: IQ2_S (64B+18B), 15u: IQ2_XS (64B+10B), 16u: IQ2_XXS (64B+2B); 16 lanes/block + sh_grid + K-tiled sh_af SRAM!
    constexpr uint PB = (FMT == 14u) ? 18u : ((FMT == 15u) ? 10u : 2u);
    uint sub16 = lane & 15u, ib = sub16 >> 1u, h = sub16 & 1u, lb2 = lane >> 4u;
    uint cbase = total_row * pc.n_blocks * 64u, pbase = total_row * pc.n_blocks * PB;
    device const uchar* params8 = reinterpret_cast<device const uchar*>(params);
    bool ktile = (M >= 4u && FMT != 14u) && (!use_sh) && (!use_sh_multi) && (cnt > 1u) && (SPEC_2 == 0u);
    uint tile_blks = ktile ? (max(32u / cnt, 2u) & ~1u) : pc.n_blocks;
    for (uint b_tile = 0u; b_tile < pc.n_blocks; b_tile += tile_blks) {
        uint t_blks = min(tile_blks, pc.n_blocks - b_tile), t_sc = t_blks * 8u;
        if (ktile) {
            uint t_words = t_blks * 64u;
            for (uint k = 0u; k < cnt; ++k) {
                uint aok = ao[k] + b_tile * 64u, sok = so[k] + b_tile * 8u;
                for (uint i = tid; i < t_words; i += 256u) {
                    uint sb_l = k * t_sc + (i >> 3u), in_sb = (i & 7u) * 2u;
                    char4 c4 = as_type<char4>(act[aok + i]);
                    sh_af[sb_l * SB_STRIDE + in_sb + 0u] = half2(half(c4.x), half(c4.y));
                    sh_af[sb_l * SB_STRIDE + in_sb + 1u] = half2(half(c4.z), half(c4.w));
                }
                for (uint i = tid; i < t_sc; i += 256u) sh_sa[k * t_sc + i] = asc[sok + i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (row_valid) {
            for (uint lb_off = 0u; lb_off < t_blks; lb_off += 2u) {
                uint tb = lb_off + lb2;
                if (tb < t_blks) {
                    uint blk = b_tile + tb;
                    uint cb = cbase + blk * 64u;
                    device const uchar* pb8 = params8 + pbase + blk * PB;
                    float d = float(*reinterpret_cast<device const half*>(pb8));
                    float db_h;
                    uint g0_lo, g0_hi, g1_lo, g1_hi, sgn0, sgn1;
                    if (FMT == 14u) {
                        uint scb = uint(pb8[10u + ib]), qh = uint(pb8[2u + ib]);
                        db_h = d * (0.5f + float((h == 0u) ? (scb & 0xFu) : (scb >> 4u))) * 0.25f;
                        uint idx_pair = (codes[(cb + 4u * ib) >> 2u] >> (16u * h)) & 0xFFFFu;
                        uint sgn_pair = (codes[(cb + 32u + 4u * ib) >> 2u] >> (16u * h)) & 0xFFFFu;
                        uint i0 = (idx_pair & 0xFFu) | ((qh << (8u - 4u * h)) & 0x300u);
                        uint i1 = (idx_pair >> 8u)   | ((qh << (6u - 4u * h)) & 0x300u);
                        sgn0 = sgn_pair & 0xFFu;
                        sgn1 = sgn_pair >> 8u;
                        g0_lo = tab[1672u + i0]; g0_hi = tab[2696u + i0];
                        g1_lo = tab[1672u + i1]; g1_hi = tab[2696u + i1];
                    } else if (FMT == 15u) {
                        uint scb = uint(pb8[2u + ib]);
                        db_h = d * (0.5f + float((h == 0u) ? (scb & 0xFu) : (scb >> 4u))) * 0.25f;
                        uint qpair = codes[((cb + 8u * ib) >> 2u) + h];
                        uint q0 = qpair & 0xFFFFu, q1 = qpair >> 16u;
                        uint i0 = q0 & 511u, i1 = q1 & 511u;
                        sgn0 = uint(sh_ksigns[q0 >> 9u]);
                        sgn1 = uint(sh_ksigns[q1 >> 9u]);
                        g0_lo = sh_grid[i0]; g0_hi = tab[1160u + i0];
                        g1_lo = sh_grid[i1]; g1_hi = tab[1160u + i1];
                    } else {
                        uint2 u2 = *reinterpret_cast<device const uint2*>(codes + ((cb + 8u * ib) >> 2u));
                        db_h = d * (0.5f + float(u2.y >> 28u)) * 0.25f;
                        uint idx_pair = (u2.x >> (16u * h)) & 0xFFFFu;
                        uint i0 = idx_pair & 0xFFu, i1 = idx_pair >> 8u;
                        sgn0 = uint(sh_ksigns[(u2.y >> (14u * h)) & 127u]);
                        sgn1 = uint(sh_ksigns[(u2.y >> (14u * h + 7u)) & 127u]);
                        g0_lo = sh_grid[i0]; g0_hi = sh_grid[256u + i0];
                        g1_lo = sh_grid[i1]; g1_hi = sh_grid[256u + i1];
                    }
                    float4 w0 = unpack_iq_u8x4(g0_lo, sgn0 & 0xFu);
                    float4 w1 = unpack_iq_u8x4(g0_hi, sgn0 >> 4u);
                    float4 w2 = unpack_iq_u8x4(g1_lo, sgn1 & 0xFu);
                    float4 w3 = unpack_iq_u8x4(g1_hi, sgn1 >> 4u);
                    accum_sub16_f4<M>(
                        w0, w1, w2, w3, db_h, (ktile ? tb : blk) * 8u + ib, h, cnt, ktile ? t_sc : k_sc, k_u32,
                        use_sh, use_sh_multi || ktile, use_sh_i8, sh_af, sh_sa, sh_ai8, act, asc, ao, so, acc_m
                    );
                }
            }
        }
        if (ktile && b_tile + tile_blks < pc.n_blocks) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#elif SPEC_0 == 17u || SPEC_0 == 18u
    // FMT == 17u: IQ1_S (32B+18B), 18u: IQ1_M (32B+24B); 16 lanes/block + sh_af SRAM!
    constexpr uint PB = (FMT == 17u) ? 18u : 24u;
    uint sub16 = lane & 15u, ib = sub16 >> 1u, h = sub16 & 1u, lb2 = lane >> 4u;
    uint cbase = total_row * pc.n_blocks * 32u, pbase = total_row * pc.n_blocks * PB;
    device const uchar* params8 = reinterpret_cast<device const uchar*>(params);
    for (uint base = 0u; base < pc.n_blocks; base += 2u) {
        uint blk = base + lb2;
        if (blk < pc.n_blocks) {
            device const uchar* pb8 = params8 + pbase + blk * PB;
            uint qs_pair = (codes[(cbase + blk * 32u + 4u * ib) >> 2u] >> (16u * h)) & 0xFFFFu;
            float dl_h, dv0, dv1;
            uint i0, i1;
            if (FMT == 17u) {
                float d = float(*reinterpret_cast<device const half*>(pb8));
                uint qh_ib = uint(*reinterpret_cast<device const ushort*>(pb8 + 2u + 2u * ib));
                dl_h = d * float(2u * ((qh_ib >> 12u) & 7u) + 1u);
                dv0 = dv1 = ((qh_ib & 0x8000u) != 0u) ? -0.125f : 0.125f;
                i0 = (qs_pair & 0xFFu) | (((qh_ib >> (6u * h)) & 7u) << 8u);
                i1 = (qs_pair >> 8u)   | (((qh_ib >> (6u * h + 3u)) & 7u) << 8u);
            } else {
                device const ushort* sc16 = reinterpret_cast<device const ushort*>(pb8 + 16u);
                uint sc0 = uint(sc16[0]), sc1 = uint(sc16[1]), sc2 = uint(sc16[2]), sc3 = uint(sc16[3]);
                uint d_bits = (sc0 >> 12u) | ((sc1 >> 8u) & 0x00F0u) | ((sc2 >> 4u) & 0x0F00u) | (sc3 & 0xF000u);
                float d = float(as_type<half>(ushort(d_bits)));
                uint sw = uint(sc16[ib >> 1u]);
                uint sh = 6u * (ib & 1u) + 3u * h;
                dl_h = d * float(2u * ((sw >> sh) & 7u) + 1u);
                uint qh_b = uint(pb8[2u * ib + h]);
                i0 = (qs_pair & 0xFFu) | ((qh_b << 8u) & 0x700u);
                i1 = (qs_pair >> 8u)   | ((qh_b << 4u) & 0x700u);
                dv0 = ((qh_b & 0x08u) != 0u) ? -0.125f : 0.125f;
                dv1 = ((qh_b & 0x80u) != 0u) ? -0.125f : 0.125f;
            }
            float4 w0 = unpack_iq1_s8x4(tab[4488u + i0], dv0);
            float4 w1 = unpack_iq1_s8x4(tab[6536u + i0], dv0);
            float4 w2 = unpack_iq1_s8x4(tab[4488u + i1], dv1);
            float4 w3 = unpack_iq1_s8x4(tab[6536u + i1], dv1);
            accum_sub16_f4<M>(
                w0, w1, w2, w3, dl_h, blk * 8u + ib, h, cnt, k_sc, k_u32,
                use_sh, use_sh_multi, use_sh_i8, sh_af, sh_sa, sh_ai8, act, asc, ao, so, acc_m
            );
        }
    }
#elif SPEC_0 == 19u || SPEC_0 == 20u
    // FMT == 19u: BF16, FMT == 20u: F16 (32 elems = 16 u32 words per blk, 0B params)
    uint lb = lane >> 2u, sub = lane & 3u;
    uint cbase = total_row * pc.n_blocks * 16u;
    for (uint base = 0u; base < pc.n_blocks; base += 8u) {
        uint blk = base + lb;
        if (blk < pc.n_blocks) {
            uint4 wu = *reinterpret_cast<device const uint4*>(codes + cbase + blk * 16u + sub * 4u);
            float4 w0, w1;
            if (FMT == 19u) {
                w0 = float4(as_type<float>((wu.x & 0xFFFFu) << 16u), as_type<float>(wu.x & 0xFFFF0000u),
                            as_type<float>((wu.y & 0xFFFFu) << 16u), as_type<float>(wu.y & 0xFFFF0000u));
                w1 = float4(as_type<float>((wu.z & 0xFFFFu) << 16u), as_type<float>(wu.z & 0xFFFF0000u),
                            as_type<float>((wu.w & 0xFFFFu) << 16u), as_type<float>(wu.w & 0xFFFF0000u));
            } else {
                half2 h0 = as_type<half2>(wu.x), h1 = as_type<half2>(wu.y);
                half2 h2 = as_type<half2>(wu.z), h3 = as_type<half2>(wu.w);
                w0 = float4(float(h0.x), float(h0.y), float(h1.x), float(h1.y));
                w1 = float4(float(h2.x), float(h2.y), float(h3.x), float(h3.y));
            }
            for (uint k = 0u; k < cnt; ++k) {
                int2 av = *reinterpret_cast<device const int2*>(act + ao[k] + blk * 8u + sub * 2u);
                float4 p = fma(w1, float4(as_type<char4>(av.y)), w0 * float4(as_type<char4>(av.x)));
                acc_m[k] = fma(asc[so[k] + blk], (p.x + p.y) + (p.z + p.w), acc_m[k]);
            }
        }
    }
#else
    // FMT == 21u: F32 (32 elems = 32 u32 words per blk, 0B params)
    uint lb = lane >> 2u, sub = lane & 3u;
    uint cbase = total_row * pc.n_blocks * 32u;
    for (uint base = 0u; base < pc.n_blocks; base += 8u) {
        uint blk = base + lb;
        if (blk < pc.n_blocks) {
            uint co = cbase + blk * 32u + sub * 8u;
            float4 w0 = *reinterpret_cast<device const float4*>(codes + co);
            float4 w1 = *reinterpret_cast<device const float4*>(codes + co + 4u);
            for (uint k = 0u; k < cnt; ++k) {
                int2 av = *reinterpret_cast<device const int2*>(act + ao[k] + blk * 8u + sub * 2u);
                float4 p = fma(w1, float4(as_type<char4>(av.y)), w0 * float4(as_type<char4>(av.x)));
                acc_m[k] = fma(asc[so[k] + blk], (p.x + p.y) + (p.z + p.w), acc_m[k]);
            }
        }
    }
#endif

    if (!row_valid) return;
    for (uint k = 0u; k < cnt; ++k) {
        float v = simd_sum(acc_m[k]);
        if (lane == 0u) {
            if (rw_lo != 0u) v *= rwb[sl[k]];
            outv[sl[k] * pc.n_rows + row] = v;
        }
    }
}
