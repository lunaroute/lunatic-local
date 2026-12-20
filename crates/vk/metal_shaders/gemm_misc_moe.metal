// LMTL_SLOTS: 0, 1, 2, 3, 4, 5, 6, 7, 8
// LMTL_PUSH: 30
// Native Apple Silicon `simdgroup_matrix` expert-grouped GEMM for the non-NVFP4 MoE formats
// (`gemm_misc_moe.metal`): FMT=0 Q5_0, FMT=1 IQ4_NL, FMT=2 IQ4_XS, FMT=3 Q4_K, FMT=4 Q5_K, FMT=5 Q8_0,
// FMT=8 IQ3_S, FMT=9 Q3_K, FMT=10 Q4_0, FMT=11 Q4_1, FMT=12 Q5_1, FMT=13 IQ3_XXS,
// FMT=14 IQ2_S, FMT=15 IQ2_XS, FMT=16 IQ2_XXS, FMT=17 IQ1_S, FMT=18 IQ1_M.
// FMT=6 Q6_K and FMT=7 Q2_K (per-16-element scales) fall back to the SPIRV-Cross path.
// Exact-integer FP16 MMA (`half(int8) x half(int8) -> exact FP32 dp32`) + FP32 block scale FMA.
// Tile: 64 rows x 32 slots, BK = 32, WG = 128 (4 simdgroups in 2x2: 2 row-tiles of 32 x 2 slot-tiles of 16).
// Dispatch: (ceil(n_rows / 64), max_tiles, 1), local_size_x = 128.
// Bindings: 0 codes, 1 params, 2 int8 acts (ivec4), 3 act scales, 4 tiles, 5 sorted_slots, 6 r_weight, 7 out, 8 IQ tables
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

// IQ codebook words hold four unsigned magnitudes (1..127); spread the 4 sign
// bits to byte LSBs and negate selected bytes in two's complement.
inline half4 grid4_signed_h4(uint g, uint signs) {
    uint sm = ((signs & 1u) ? 0x000000FFu : 0u) | ((signs & 2u) ? 0x0000FF00u : 0u)
            | ((signs & 4u) ? 0x00FF0000u : 0u) | ((signs & 8u) ? 0xFF000000u : 0u);
    uint am = ((signs & 1u) ? 0x00000001u : 0u) | ((signs & 2u) ? 0x00000100u : 0u)
            | ((signs & 4u) ? 0x00010000u : 0u) | ((signs & 8u) ? 0x01000000u : 0u);
    char4 c = as_type<char4>((g ^ sm) + am);
    return half4(half(int(c.x)), half(int(c.y)), half(int(c.z)), half(int(c.w)));
}

// IQ1 grids store signed int8 values (-1, 0, 1); `(g + dv) * dl` is represented as
// integer `8*g + sign(dv)` with scale `dl * 0.125`.
inline half4 iq1_grid4_h4(uint g, int sgn) {
    char4 c = as_type<char4>(g);
    return half4(half(int(c.x) * 8 + sgn), half(int(c.y) * 8 + sgn),
                 half(int(c.z) * 8 + sgn), half(int(c.w) * 8 + sgn));
}

// Decode four consecutive integer weights of the 32-element chunk `k32`.
// `j4` selects the 8-element group (0..3), `part` the first/second 4 elements.
inline half4 misc_decode4(
    uint total_row,
    uint k32,
    uint j4,
    uint part,
    device const uint* codes,
    device const uint* params,
    device const uint* tab,
    constant Pc& pc
) {
    if (FMT == 8u) { // IQ3_S
        uint blk_idx = total_row * pc.n_blocks + (k32 >> 3u);
        uint ib = k32 & 7u;
        uint cb = blk_idx * 64u;
        uint qhb = p8(params, blk_idx * 46u + 2u + ib);
        uint cw = codes[(cb + ib * 8u + j4 * 2u) >> 2u];
        uint b_pair = ((j4 & 1u) == 0u) ? (cw & 0xFFFFu) : (cw >> 16u);
        uint i1 = (b_pair & 0xFFu) | ((qhb << (8u - 2u * j4)) & 0x100u);
        uint i2 = (b_pair >> 8u)   | ((qhb << (7u - 2u * j4)) & 0x100u);
        uint signs = p8(params, blk_idx * 46u + 10u + ib * 4u + j4);
        uint g = tab[3976u + ((part == 0u) ? i1 : i2)];
        return grid4_signed_h4(g, (part == 0u) ? (signs & 0xFu) : (signs >> 4u));
    } else if (FMT == 9u) { // Q3_K
        uint blk_idx = total_row * pc.n_blocks + (k32 >> 3u);
        uint ib = k32 & 7u;
        uint cb = blk_idx * 96u;
        uint half_i = ib >> 2u;
        uint shift = (ib & 3u) * 2u;
        uint q = ((cb + 32u + half_i * 32u) >> 2u) + j4 * 2u + part;
        uint h = (cb >> 2u) + j4 * 2u + part;
        uint w = ((codes[q] >> shift) & 0x03030303u) | (((codes[h] >> ib) & 0x01010101u) << 2u);
        uint wm = ((w | 0x80808080u) - 0x04040404u) ^ 0x80808080u;
        char4 c = as_type<char4>(wm);
        return half4(half(int(c.x)), half(int(c.y)), half(int(c.z)), half(int(c.w)));
    } else if (FMT == 10u || FMT == 11u || FMT == 12u) { // Q4_0 / Q4_1 / Q5_1
        uint blk32 = total_row * pc.n_blocks + k32;
        uint word = codes[blk32 * 4u + (j4 & 1u) * 2u + part];
        uint nibs = (word >> ((j4 >> 1u) * 4u)) & 0x0F0F0F0Fu;
        uint w;
        if (FMT == 10u) {
            w = ((nibs | 0x80808080u) - 0x08080808u) ^ 0x80808080u; // q - 8
        } else if (FMT == 11u) {
            w = nibs;
        } else {
            uint qh = u32_p(params, blk32 * 8u + 4u);
            uint h4 = (qh >> (j4 * 8u + part * 4u)) & 0xFu;
            uint add = ((h4 & 1u) ? 0x10u : 0u) | ((h4 & 2u) ? 0x1000u : 0u)
                     | ((h4 & 4u) ? 0x100000u : 0u) | ((h4 & 8u) ? 0x10000000u : 0u);
            w = nibs | add;
        }
        char4 c = as_type<char4>(w);
        return half4(half(int(c.x)), half(int(c.y)), half(int(c.z)), half(int(c.w)));
    } else if (FMT == 13u) { // IQ3_XXS
        uint blk_idx = total_row * pc.n_blocks + (k32 >> 3u);
        uint ib = k32 & 7u;
        uint cb = blk_idx * 96u;
        uint aux = codes[(cb + 64u + 4u * ib) >> 2u];
        uint bp = (codes[((cb + 8u * ib) >> 2u) + (j4 >> 1u)] >> (16u * (j4 & 1u))) & 0xFFFFu;
        uint g = tab[3720u + ((part == 0u) ? (bp & 0xFFu) : (bp >> 8u))];
        uint signs = tab[8u + ((aux >> (7u * j4)) & 127u)] & 0xFFu;
        return grid4_signed_h4(g, (part == 0u) ? (signs & 0xFu) : (signs >> 4u));
    } else if (FMT == 14u) { // IQ2_S
        uint blk_idx = total_row * pc.n_blocks + (k32 >> 3u);
        uint ib = k32 & 7u;
        uint cb = blk_idx * 64u;
        uint qh = p8(params, blk_idx * 18u + 2u + ib);
        uint gidx = ((codes[(cb + 4u * ib) >> 2u] >> (8u * j4)) & 0xFFu) | ((qh << (8u - 2u * j4)) & 0x300u);
        uint signs = (codes[(cb + 32u + 4u * ib) >> 2u] >> (8u * j4)) & 0xFFu;
        uint g = (part == 0u) ? tab[1672u + gidx] : tab[2696u + gidx];
        return grid4_signed_h4(g, (part == 0u) ? (signs & 0xFu) : (signs >> 4u));
    } else if (FMT == 15u) { // IQ2_XS
        uint blk_idx = total_row * pc.n_blocks + (k32 >> 3u);
        uint ib = k32 & 7u;
        uint cb = blk_idx * 64u;
        uint qv = (codes[((cb + 8u * ib) >> 2u) + (j4 >> 1u)] >> (16u * (j4 & 1u))) & 0xFFFFu;
        uint gidx = qv & 511u;
        uint signs = tab[8u + (qv >> 9u)] & 0xFFu;
        uint g = (part == 0u) ? tab[648u + gidx] : tab[1160u + gidx];
        return grid4_signed_h4(g, (part == 0u) ? (signs & 0xFu) : (signs >> 4u));
    } else if (FMT == 16u) { // IQ2_XXS
        uint blk_idx = total_row * pc.n_blocks + (k32 >> 3u);
        uint ib = k32 & 7u;
        uint cb = blk_idx * 64u;
        uint ux = codes[(cb + 8u * ib) >> 2u];
        uint uy = codes[((cb + 8u * ib) >> 2u) + 1u];
        uint gidx = (ux >> (8u * j4)) & 0xFFu;
        uint signs = tab[8u + ((uy >> (7u * j4)) & 127u)] & 0xFFu;
        uint g = (part == 0u) ? tab[136u + gidx] : tab[392u + gidx];
        return grid4_signed_h4(g, (part == 0u) ? (signs & 0xFu) : (signs >> 4u));
    } else if (FMT == 17u || FMT == 18u) { // IQ1_S / IQ1_M
        uint blk_idx = total_row * pc.n_blocks + (k32 >> 3u);
        uint ib = k32 & 7u;
        uint cb = blk_idx * 32u;
        uint qs_b = (codes[(cb + 4u * ib) >> 2u] >> (8u * j4)) & 0xFFu;
        uint gidx;
        int sgn;
        if (FMT == 17u) {
            uint pb = blk_idx * 18u;
            uint qh_ib = u16_p(params, pb + 2u + 2u * ib);
            sgn = ((qh_ib & 0x8000u) != 0u) ? -1 : 1;
            gidx = qs_b | (((qh_ib >> (3u * j4)) & 7u) << 8u);
        } else {
            uint pb = blk_idx * 24u;
            uint qhb = p8(params, pb + 2u * ib + (j4 >> 1u));
            sgn = ((qhb & (((j4 & 1u) == 0u) ? 0x08u : 0x80u)) != 0u) ? -1 : 1;
            gidx = qs_b | ((((j4 & 1u) == 0u) ? (qhb << 8u) : (qhb << 4u)) & 0x700u);
        }
        uint g = tab[((part == 0u) ? 4488u : 6536u) + gidx];
        return iq1_grid4_h4(g, sgn);
    }
    return half4(0.0h);
}

// Per-row scale for the 16-element half `half_idx` (0 = first 16, 1 = second 16) of chunk `k32`.
inline float misc_scale(
    uint total_row,
    uint k32,
    uint half_idx,
    device const uint* codes,
    device const uint* params,
    constant Pc& pc
) {
    if (FMT == 8u) { // IQ3_S
        uint blk_idx = total_row * pc.n_blocks + (k32 >> 3u);
        uint ib = k32 & 7u;
        uint pbase = blk_idx * 46u;
        float d = h16_p(params, pbase);
        uint sc_b = p8(params, pbase + 42u + (ib >> 1u));
        return d * float(1u + 2u * (((ib & 1u) == 0u) ? (sc_b & 0xFu) : (sc_b >> 4u)));
    } else if (FMT == 9u) { // Q3_K
        uint blk_idx = total_row * pc.n_blocks + (k32 >> 3u);
        uint ib = k32 & 7u;
        uint pb = blk_idx * 14u;
        float d_all = h16_p(params, pb + 12u);
        uint sc0 = u32_p(params, pb), sc1 = u32_p(params, pb + 4u), tmp = u32_p(params, pb + 8u);
        uint km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
        uint aux[4] = {
            (sc0 & km2) | ((tmp & km1) << 4u),
            (sc1 & km2) | (((tmp >> 2u) & km1) << 4u),
            ((sc0 >> 4u) & km2) | (((tmp >> 4u) & km1) << 4u),
            ((sc1 >> 4u) & km2) | (((tmp >> 6u) & km1) << 4u)
        };
        uint is_idx = ib * 2u + half_idx;
        return d_all * float(int((aux[is_idx >> 2u] >> ((is_idx & 3u) * 8u)) & 0xFFu) - 32);
    } else if (FMT == 10u) { // Q4_0
        uint blk32 = total_row * pc.n_blocks + k32;
        return h16_p(params, blk32 * 2u);
    } else if (FMT == 11u || FMT == 12u) { // Q4_1 / Q5_1
        uint blk32 = total_row * pc.n_blocks + k32;
        uint pb = blk32 * ((FMT == 11u) ? 4u : 8u);
        return (half_idx == 0u) ? h16_p(params, pb) : h16_p(params, pb + 2u);
    } else if (FMT == 13u) { // IQ3_XXS
        uint blk_idx = total_row * pc.n_blocks + (k32 >> 3u);
        uint ib = k32 & 7u;
        uint cb = blk_idx * 96u;
        uint aux = codes[(cb + 64u + 4u * ib) >> 2u];
        float d = h16_p(params, blk_idx * 2u);
        return d * (0.5f + float(aux >> 28u)) * 0.5f;
    } else if (FMT == 14u) { // IQ2_S
        uint blk_idx = total_row * pc.n_blocks + (k32 >> 3u);
        uint ib = k32 & 7u;
        uint pbase = blk_idx * 18u;
        float d = h16_p(params, pbase);
        uint scb = p8(params, pbase + 10u + ib);
        return d * (0.5f + float((half_idx == 0u) ? (scb & 0xFu) : (scb >> 4u))) * 0.25f;
    } else if (FMT == 15u) { // IQ2_XS
        uint blk_idx = total_row * pc.n_blocks + (k32 >> 3u);
        uint ib = k32 & 7u;
        uint pbase = blk_idx * 10u;
        float d = h16_p(params, pbase);
        uint scb = p8(params, pbase + 2u + ib);
        return d * (0.5f + float((half_idx == 0u) ? (scb & 0xFu) : (scb >> 4u))) * 0.25f;
    } else if (FMT == 16u) { // IQ2_XXS
        uint blk_idx = total_row * pc.n_blocks + (k32 >> 3u);
        uint ib = k32 & 7u;
        uint cb = blk_idx * 64u;
        uint uy = codes[((cb + 8u * ib) >> 2u) + 1u];
        float d = h16_p(params, blk_idx * 2u);
        return d * (0.5f + float(uy >> 28u)) * 0.25f;
    } else if (FMT == 17u) { // IQ1_S
        uint blk_idx = total_row * pc.n_blocks + (k32 >> 3u);
        uint ib = k32 & 7u;
        uint pb = blk_idx * 18u;
        float d = h16_p(params, pb);
        uint qh_ib = u16_p(params, pb + 2u + 2u * ib);
        return d * (2.0f * float((qh_ib >> 12u) & 7u) + 1.0f) * 0.125f;
    } else if (FMT == 18u) { // IQ1_M
        uint blk_idx = total_row * pc.n_blocks + (k32 >> 3u);
        uint ib = k32 & 7u;
        uint pb = blk_idx * 24u;
        uint sc0 = u16_p(params, pb + 16u), sc1 = u16_p(params, pb + 18u);
        uint sc2 = u16_p(params, pb + 20u), sc3 = u16_p(params, pb + 22u);
        uint d_bits = (sc0 >> 12u) | ((sc1 >> 8u) & 0x00F0u) | ((sc2 >> 4u) & 0x0F00u) | (sc3 & 0xF000u);
        float d = float(as_type<half2>(d_bits).x);
        uint sw = ((ib >> 1u) == 0u) ? sc0 : (((ib >> 1u) == 1u) ? sc1 : (((ib >> 1u) == 2u) ? sc2 : sc3));
        uint sh = 6u * (ib & 1u) + 3u * half_idx;
        return d * (2.0f * float((sw >> sh) & 7u) + 1.0f) * 0.125f;
    }
    return 0.0f;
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
    device const uint*  tab    [[buffer(8)]],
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
    uint n_k32        = (FMT == 0u || FMT == 1u || FMT == 5u || FMT == 10u || FMT == 11u || FMT == 12u)
        ? pc.n_blocks : (pc.n_blocks * 8u);
    bool has_asum     = (FMT == 0u || FMT == 3u || FMT == 4u || FMT == 11u || FMT == 12u);
    bool split_halves = (FMT == 9u || FMT == 14u || FMT == 15u || FMT == 18u);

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
            if (FMT <= 5u) {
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
                for (uint grp = 0u; grp < 2u; ++grp) {
                    uint j4 = lh * 2u + grp;
                    half4 lo = misc_decode4(total_row, k32, j4, 0u, codes, params, tab, pc);
                    half4 hi = misc_decode4(total_row, k32, j4, 1u, codes, params, tab, pc);
                    uint base = dst_w + grp * 4u;
                    sh_w[base + 0u] = half2(lo.x, lo.y);
                    sh_w[base + 1u] = half2(lo.z, lo.w);
                    sh_w[base + 2u] = half2(hi.x, hi.y);
                    sh_w[base + 3u] = half2(hi.z, hi.w);
                }
                if (split_halves) {
                    float s = misc_scale(total_row, k32, lh, codes, params, pc);
                    if (lh == 0u) { sh_dw[lr] = s; } else { sh_mw[lr] = s; }
                } else if (lh == 0u) {
                    sh_dw[lr] = misc_scale(total_row, k32, 0u, codes, params, pc);
                    sh_mw[lr] = has_asum ? misc_scale(total_row, k32, 1u, codes, params, pc) : 0.0f;
                }
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh_w[dst_w + j] = half2(0.0h);
            if (split_halves) {
                if (lh == 0u) { sh_dw[lr] = 0.0f; } else { sh_mw[lr] = 0.0f; }
            } else if (lh == 0u) { sh_dw[lr] = 0.0f; sh_mw[lr] = 0.0f; }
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

        #pragma unroll
        for (uint pass = 0u; pass < 2u; ++pass) {
            if (!split_halves && pass == 1u) break;
            simdgroup_float8x8 dp[4][2];
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                dp[r][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                dp[r][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
            uint ks0 = split_halves ? (pass * 2u) : 0u;
            uint nks = split_halves ? 2u : 4u;
            for (uint kk = 0u; kk < nks; ++kk) {
                uint ks = ks0 + kk;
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
                    float dw0, dw1;
                    if (split_halves) {
                        dw0 = (pass == 0u) ? sh_dw[r_off + r * 8u + tc0] : sh_mw[r_off + r * 8u + tc0];
                        dw1 = (pass == 0u) ? sh_dw[r_off + r * 8u + tc1] : sh_mw[r_off + r * 8u + tc1];
                    } else {
                        dw0 = sh_dw[r_off + r * 8u + tc0];
                        dw1 = sh_dw[r_off + r * 8u + tc1];
                    }
                    float mw0 = has_asum ? sh_mw[r_off + r * 8u + tc0] : 0.0f;
                    float mw1 = has_asum ? sh_mw[r_off + r * 8u + tc1] : 0.0f;
                    acc0[r][c] = fma(dp[r][c].thread_elements()[0], dw0 * sa0, fma(mw0, as0, acc0[r][c]));
                    acc1[r][c] = fma(dp[r][c].thread_elements()[1], dw1 * sa1, fma(mw1, as1, acc1[r][c]));
                }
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
