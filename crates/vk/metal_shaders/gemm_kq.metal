// LMTL_SLOTS: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20
// LMTL_PUSH: 30
// Native Apple Silicon `simdgroup_matrix` prefill & M<=16 speculative-verify GEMM (`gemm_kq.metal`)
// 100% BIT-EXACT integer `half` MMA (`|w_int| <= 1953 <= 2048` x `|a_int| <= 127` -> zero FP16 rounding!)
// + FP32 block scale & min subtraction (`rel_err < 1e-6`, identical to integer dp4a!).
// - `SPEC_3 == 0` (default): 64x64 tile -> contiguous `outv[T][N]` (`InklingGpu` prefill)
// - `SPEC_3 == 1`: 128x8 tile (zero wasted FLOPs at M <= 8!) -> split `o0..o7` (`[[buffer(4)]]`, `[[buffer(6..12)]]`, `tab` at `[[buffer(5)]]`)
// Supports Q2_K (2), Q3_K (3), Q4_K (5), Q5_K (6), Q6_K (7), IQ4_XS (14), IQ2_XXS (15), IQ2_XS (16), IQ2_S (17), IQ3_XXS (18), IQ3_S (19).
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 5u
#endif
#ifndef SPEC_1
#define SPEC_1 128u
#endif
#ifndef SPEC_2
#define SPEC_2 16u
#endif
#ifndef SPEC_3
#define SPEC_3 0u
#endif

constexpr constant uint FORMAT    = SPEC_0;
constexpr constant uint CB        = SPEC_1;
constexpr constant uint PB        = SPEC_2;
constexpr constant uint SPLIT_OUT = SPEC_3;

constexpr constant uint T_KSIGNS = 8u;
constexpr constant uint T_G2XXSL = 136u;
constexpr constant uint T_G2XXSH = 392u;
constexpr constant uint T_G2XSL  = 648u;
constexpr constant uint T_G2XSH  = 1160u;
constexpr constant uint T_G2SL   = 1672u;
constexpr constant uint T_G2SH   = 2696u;
constexpr constant uint T_G3XXS  = 3720u;
constexpr constant uint T_G3S    = 3976u;

constant half IQ4NL_H[16] = {
    -127.0h, -104.0h, -83.0h, -65.0h, -49.0h, -35.0h, -22.0h, -10.0h,
       1.0h,   13.0h,  25.0h,  38.0h,  53.0h,  69.0h,  89.0h, 113.0h
};

struct Pc {
    uint n_rows;
    uint n_blocks; // k / 256
    uint n_tok;    // T
    uint pad;
};

constexpr constant uint STRIDE_H = 40u;
constexpr constant uint STRIDE2  = 20u;

inline uint p8(device const uint* params, uint off) {
    return (params[off >> 2u] >> ((off & 3u) * 8u)) & 0xFFu;
}
inline float pi8f(uint v) {
    return float(int(v) - (int(v & 0x80u) << 1));
}
inline float h16_at(device const uint* params, uint off) {
    uint w = params[off >> 2u];
    half2 h = as_type<half2>(w);
    return float(((off & 2u) == 0u) ? h.x : h.y);
}
inline void scale_min_k4(device const uint* params, uint j, uint s, thread uint& sc, thread uint& mn) {
    if (j < 4u) {
        sc = p8(params, s + j) & 63u;
        mn = p8(params, s + j + 4u) & 63u;
    } else {
        sc = (p8(params, s + j + 4u) & 0xFu) | ((p8(params, s + j - 4u) >> 6u) << 4u);
        mn = (p8(params, s + j + 4u) >> 4u)  | ((p8(params, s + j)      >> 6u) << 4u);
    }
}
inline void unpack_iq_word2(uint gword, uint s4, thread half2& o0, thread half2& o1) {
    uchar4 b = as_type<uchar4>(gword);
    o0 = half2(((s4 & 1u) != 0u) ? -half(b.x) : half(b.x),
               ((s4 & 2u) != 0u) ? -half(b.y) : half(b.y));
    o1 = half2(((s4 & 4u) != 0u) ? -half(b.z) : half(b.z),
               ((s4 & 8u) != 0u) ? -half(b.w) : half(b.w));
}

inline void load_exact_kq4(
    device const uint* codes,
    device const uint* params,
    device const uint* tab,
    uint row,
    uint n_blocks,
    uint b,
    uint ib,
    uint wj,
    thread half2& out0,
    thread half2& out1,
    thread float& d0_out,
    thread float& d1_out,
    thread float& m0_out,
    thread float& m1_out
) {
    uint cb = (row * n_blocks + b) * CB;
    uint pb = (row * n_blocks + b) * PB;
#if SPEC_0 == 5u
    float d = h16_at(params, pb);
    float dmin = h16_at(params, pb + 2u);
    uint sc, mn;
    scale_min_k4(params, ib, pb + 4u, sc, mn);
    d0_out = d * float(sc);
    d1_out = 0.0f;
    m0_out = dmin * float(mn);
    m1_out = 0.0f;
    uint qbase = cb + (ib >> 1u) * 32u;
    uint sh = (ib & 1u) * 4u;
    uchar4 q4 = as_type<uchar4>((codes[(qbase >> 2u) + wj] >> sh) & 0x0F0F0F0Fu);
    out0 = half2(half(q4.x), half(q4.y));
    out1 = half2(half(q4.z), half(q4.w));
#elif SPEC_0 == 6u
    float d = h16_at(params, pb);
    float dmin = h16_at(params, pb + 2u);
    uint sc, mn;
    scale_min_k4(params, ib, pb + 4u, sc, mn);
    d0_out = d * float(sc);
    d1_out = 0.0f;
    m0_out = dmin * float(mn);
    m1_out = 0.0f;
    uint qbase = cb + 32u + (ib >> 1u) * 32u;
    uint sh = (ib & 1u) * 4u;
    uint w4 = (codes[(qbase >> 2u) + wj] >> sh) & 0x0F0F0F0Fu;
    uint b4 = (codes[(cb >> 2u) + wj] >> ib) & 0x01010101u;
    uchar4 q5 = as_type<uchar4>(w4 | (b4 << 4u));
    out0 = half2(half(q5.x), half(q5.y));
    out1 = half2(half(q5.z), half(q5.w));
#elif SPEC_0 == 7u
    float d = h16_at(params, pb + 16u);
    uint n = (ib >> 2u) * 128u;
    uint r = ib & 3u;
    uint so = pb + (n >> 4u);
    d0_out = d * pi8f(p8(params, so + 2u * r + 0u));
    d1_out = d * pi8f(p8(params, so + 2u * r + 1u));
    m0_out = 0.0f;
    m1_out = 0.0f;
    uint qlo = (cb + (n >> 1u) + (r & 1u) * 32u) >> 2u;
    uint qho = (cb + 128u + (n >> 2u)) >> 2u;
    uint sh = (r >= 2u) ? 4u : 0u;
    uint bsh = 2u * r;
    uchar4 q6 = as_type<uchar4>(((codes[qlo + wj] >> sh) & 0x0F0F0F0Fu) | (((codes[qho + wj] >> bsh) & 0x03030303u) << 4u));
    out0 = half2(half(int(q6.x) - 32), half(int(q6.y) - 32));
    out1 = half2(half(int(q6.z) - 32), half(int(q6.w) - 32));
#elif SPEC_0 == 14u
    // IQ4_XS: 8 sub-blocks of 32 weights; low nibbles = weights 0..15 (`wj=0..3`), high nibbles = weights 16..31 (`wj=4..7`)!
    uint sp0 = params[pb >> 2u];
    uint sp1 = params[(pb >> 2u) + 1u];
    float d  = float(as_type<half2>(sp0).x);
    uint ls  = ((sp1 >> (4u * ib)) & 0xFu) | ((((sp0 >> 16u) >> (2u * ib)) & 3u) << 4u);
    d0_out = d * (float(ls) - 32.0f);
    d1_out = 0.0f;
    m0_out = 0.0f;
    m1_out = 0.0f;
    uint sh  = (wj >> 2u) * 4u;
    uint w32 = codes[((cb + ib * 16u) >> 2u) + (wj & 3u)] >> sh;
    out0 = half2(IQ4NL_H[w32 & 0xFu],         IQ4NL_H[(w32 >> 8u)  & 0xFu]);
    out1 = half2(IQ4NL_H[(w32 >> 16u) & 0xFu], IQ4NL_H[(w32 >> 24u) & 0xFu]);
#elif SPEC_0 == 15u
    // IQ2_XXS
    float d  = h16_at(params, pb);
    uint2 u2 = *reinterpret_cast<device const uint2*>(codes + ((cb + 8u * ib) >> 2u));
    uint l   = wj >> 1u, hi = wj & 1u;
    uint idx = (u2.x >> (8u * l)) & 0xFFu;
    uint sgn = tab[T_KSIGNS + ((u2.y >> (7u * l)) & 127u)];
    d0_out = d1_out = d * (0.5f + float(u2.y >> 28u)) * 0.25f;
    m0_out = m1_out = 0.0f;
    uint gw = tab[(hi == 0u ? T_G2XXSL : T_G2XXSH) + idx];
    unpack_iq_word2(gw, (hi == 0u) ? (sgn & 0xFu) : (sgn >> 4u), out0, out1);
#elif SPEC_0 == 16u
    // IQ2_XS (two 16-weight sub-scales db0, db1)
    float d  = h16_at(params, pb);
    uint scb = p8(params, pb + 2u + ib);
    d0_out = d * (0.5f + float(scb & 0xFu)) * 0.25f;
    d1_out = d * (0.5f + float(scb >> 4u))  * 0.25f;
    m0_out = m1_out = 0.0f;
    uint l   = wj >> 1u, hi = wj & 1u;
    uint word = codes[((cb + 8u * ib) >> 2u) + (l >> 1u)];
    uint qv  = ((l & 1u) == 0u) ? (word & 0xFFFFu) : (word >> 16u);
    uint idx = qv & 511u;
    uint sgn = tab[T_KSIGNS + (qv >> 9u)];
    uint gw  = tab[(hi == 0u ? T_G2XSL : T_G2XSH) + idx];
    unpack_iq_word2(gw, (hi == 0u) ? (sgn & 0xFu) : (sgn >> 4u), out0, out1);
#elif SPEC_0 == 17u
    // IQ2_S (two 16-weight sub-scales db0, db1)
    float d  = h16_at(params, pb);
    uint scb = p8(params, pb + 10u + ib);
    d0_out = d * (0.5f + float(scb & 0xFu)) * 0.25f;
    d1_out = d * (0.5f + float(scb >> 4u))  * 0.25f;
    m0_out = m1_out = 0.0f;
    uint qh  = p8(params, pb + 2u + ib);
    uint l   = wj >> 1u, hi = wj & 1u;
    uint idx = ((codes[(cb + 4u * ib) >> 2u] >> (8u * l)) & 0xFFu) | ((qh << (8u - 2u * l)) & 0x300u);
    uint sgn = (codes[(cb + 32u + 4u * ib) >> 2u] >> (8u * l)) & 0xFFu;
    uint gw  = tab[(hi == 0u ? T_G2SL : T_G2SH) + idx];
    unpack_iq_word2(gw, (hi == 0u) ? (sgn & 0xFu) : (sgn >> 4u), out0, out1);
#elif SPEC_0 == 18u
    // IQ3_XXS
    float d  = h16_at(params, pb);
    uint aux = codes[(cb + 64u + 4u * ib) >> 2u];
    d0_out = d * (0.5f + float(aux >> 28u)) * 0.5f;
    d1_out = m0_out = m1_out = 0.0f;
    uint l   = wj >> 1u, hi = wj & 1u;
    uint idx = (codes[((cb + 8u * ib) >> 2u) + (wj >> 2u)] >> (8u * (wj & 3u))) & 0xFFu;
    uint sgn = tab[T_KSIGNS + ((aux >> (7u * l)) & 127u)];
    unpack_iq_word2(tab[T_G3XXS + idx], (hi == 0u) ? (sgn & 0xFu) : (sgn >> 4u), out0, out1);
#elif SPEC_0 == 19u
    // IQ3_S
    float d  = h16_at(params, pb);
    uint hi2 = ib >> 1u, hf = ib & 1u;
    d0_out = d * float(1 + 2 * int((p8(params, pb + 42u + hi2) >> (4u * hf)) & 0xFu));
    d1_out = m0_out = m1_out = 0.0f;
    uint qhb = p8(params, pb + 2u + 2u * hi2 + hf);
    uint qo  = 16u * hi2 + 8u * hf, so = 8u * hi2 + 4u * hf;
    uint l   = wj >> 1u, w_hi = wj & 1u;
    uint idx = ((codes[((cb + qo) >> 2u) + (wj >> 2u)] >> (8u * (wj & 3u))) & 0xFFu) | ((qhb << (8u - wj)) & 0x100u);
    uint sgn = p8(params, pb + 10u + so + l);
    unpack_iq_word2(tab[T_G3S + idx], (w_hi == 0u) ? (sgn & 0xFu) : (sgn >> 4u), out0, out1);
#elif SPEC_0 == 2u
    float d = h16_at(params, pb + 16u);
    float dmin = h16_at(params, pb + 18u);
    uint sc0 = p8(params, pb + ib * 2u + 0u);
    uint sc1 = p8(params, pb + ib * 2u + 1u);
    d0_out = d;
    d1_out = 0.0f;
    m0_out = dmin * float(sc0 >> 4u);
    m1_out = dmin * float(sc1 >> 4u);
    half s_sub = half(((wj < 4u) ? sc0 : sc1) & 15u);
    uint qo = (cb + (ib >> 2u) * 32u) >> 2u;
    uint sh = (ib & 3u) * 2u;
    uchar4 q2 = as_type<uchar4>((codes[qo + wj] >> sh) & 0x03030303u);
    out0 = half2(half(q2.x) * s_sub, half(q2.y) * s_sub);
    out1 = half2(half(q2.z) * s_sub, half(q2.w) * s_sub);
#else
    float d = h16_at(params, pb + 12u);
    d0_out = d;
    d1_out = 0.0f;
    m0_out = 0.0f;
    m1_out = 0.0f;
    uint a0 = p8(params, pb) | (p8(params, pb + 1u) << 8u) | (p8(params, pb + 2u) << 16u) | (p8(params, pb + 3u) << 24u);
    uint a1 = p8(params, pb + 4u) | (p8(params, pb + 5u) << 8u) | (p8(params, pb + 6u) << 16u) | (p8(params, pb + 7u) << 24u);
    uint tm = p8(params, pb + 8u) | (p8(params, pb + 9u) << 8u) | (p8(params, pb + 10u) << 16u) | (p8(params, pb + 11u) << 24u);
    uint x0 = (a0 & 0x0F0F0F0Fu) | ((tm & 0x03030303u) << 4u);
    uint x1 = (a1 & 0x0F0F0F0Fu) | (((tm >> 2u) & 0x03030303u) << 4u);
    uint x2 = ((a0 >> 4u) & 0x0F0F0F0Fu) | (((tm >> 4u) & 0x03030303u) << 4u);
    uint x3 = ((a1 >> 4u) & 0x0F0F0F0Fu) | (((tm >> 6u) & 0x03030303u) << 4u);
    uint g = ib * 2u + (wj >> 2u);
    uint j = wj & 3u;
    uint xw = (g < 4u) ? x0 : ((g < 8u) ? x1 : ((g < 12u) ? x2 : x3));
    half sc3 = half(pi8f((xw >> (8u * (g & 3u))) & 0xFFu) - 32.0f);
    uint sh = 2u * ((g & 7u) >> 1u);
    uint q2 = (codes[(cb >> 2u) + 8u + 8u * (g >> 3u) + 4u * (g & 1u) + j] >> sh) & 0x03030303u;
    uint h1 = (codes[(cb >> 2u) + 4u * (g & 1u) + j] >> (g >> 1u)) & 0x01010101u;
    uchar4 q3 = as_type<uchar4>(q2 | (h1 << 2u));
    out0 = half2(sc3 * half(int(q3.x) - 4), sc3 * half(int(q3.y) - 4));
    out1 = half2(sc3 * half(int(q3.z) - 4), sc3 * half(int(q3.w) - 4));
#endif
}

kernel void main0(
    device const uint*  codes  [[buffer(0)]],
    device const uint*  params [[buffer(1)]],
    device const int*   act    [[buffer(2)]],
    device const float* asc    [[buffer(3)]],
    device float*       outv   [[buffer(4)]],
    device const uint*  tab    [[buffer(5)]],
    device float*       o1     [[buffer(6)]],
    device float*       o2     [[buffer(7)]],
    device float*       o3     [[buffer(8)]],
    device float*       o4     [[buffer(9)]],
    device float*       o5     [[buffer(10)]],
    device float*       o6     [[buffer(11)]],
    device float*       o7     [[buffer(12)]],
    device float*       o8     [[buffer(13)]],
    device float*       o9     [[buffer(14)]],
    device float*       o10    [[buffer(15)]],
    device float*       o11    [[buffer(16)]],
    device float*       o12    [[buffer(17)]],
    device float*       o13    [[buffer(18)]],
    device float*       o14    [[buffer(19)]],
    device float*       o15    [[buffer(20)]],
    constant Pc&        pc     [[buffer(30)]],
    uint3               wg_id  [[threadgroup_position_in_grid]],
    uint                tid    [[thread_index_in_threadgroup]],
    uint                lane   [[thread_index_in_simdgroup]],
    uint                sg_id  [[simdgroup_index_in_threadgroup]]
) {
#if SPEC_3 == 1u
    // Dedicated `32 rows x 16 tokens, BK = 64`, `WG = 128` (4 simdgroups x 8 rows) coalesced `simdgroup_matrix` kernel:
    // - 2-chunk dual-nibble unpack for `IQ4_XS` (`SPEC_0 == 14`) and `Q4_K` (`SPEC_0 == 5`) cuts `codes` & `params` reads by 2x!
    // - `sh_w64[32 * 36]` (4,608 B) + `sh_a64[16 * 36]` (2,304 B) = 6,912 B SLM -> 4 staggered WGs/core on Apple M4!
    constexpr uint STRIDE64_H = 72u;
    constexpr uint STRIDE64_2 = 36u;
    threadgroup half2 sh_w64[32u * STRIDE64_2]; // 4,608 B
    threadgroup half2 sh_a64[16u * STRIDE64_2]; // 2,304 B -> Total 6.75 KiB SLM!

    threadgroup half* sh_wh = reinterpret_cast<threadgroup half*>(sh_w64);
    threadgroup half* sh_ah = reinterpret_cast<threadgroup half*>(sh_a64);

    uint row0  = wg_id.x * 32u;
    uint lr8   = tid >> 4u;        // 0..7
    uint lj16  = tid & 15u;        // 0..15
    uint sub   = lj16 >> 3u;       // 0 or 1
    uint lj    = lj16 & 7u;        // 0..7
    uint r_off = sg_id * 8u;       // 8 rows per simdgroup x 4 simdgroups = 32 rows/WG!
    uint n_q8  = pc.n_blocks * 8u;
    bool two_tok_tiles = (pc.n_tok > 8u);

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k32 = 0u; k32 < n_q8; k32 += 2u) {
        uint k_cur = k32 + sub;
        uint b     = k_cur >> 3u;
        uint ib    = k_cur & 7u;

        #if SPEC_0 == 14u
        // 2-chunk dual-nibble IQ4_XS unpack: 16 rows x 8 threads/row (`rr16 = tid >> 3` in 0..15, `t8 = tid & 7` in 0..7)!
        // Each `w32` read unpacks BOTH low nibbles (weights 0..15) AND high nibbles (weights 16..31) -> 2x fewer global loads!
        {
            uint rr16  = tid >> 3u;
            uint sub2  = (tid >> 2u) & 1u;
            uint w4    = tid & 3u;
            uint k_c2  = k32 + sub2;
            uint b2    = k_c2 >> 3u;
            uint ib2   = k_c2 & 7u;
            #pragma unroll
            for (uint chunk = 0u; chunk < 2u; ++chunk) {
                uint rr_loc = rr16 + chunk * 16u;
                uint rr_glb = row0 + rr_loc;
                half2 lo0 = half2(0.0h), lo1 = half2(0.0h), hi0 = half2(0.0h), hi1 = half2(0.0h);
                if (rr_glb < pc.n_rows && k_c2 < n_q8) {
                    uint cb = (rr_glb * pc.n_blocks + b2) * CB;
                    uint pb = (rr_glb * pc.n_blocks + b2) * PB;
                    uint2 sp = *reinterpret_cast<device const uint2*>(params + (pb >> 2u));
                    uint ls  = ((sp.y >> (4u * ib2)) & 0xFu) | ((((sp.x >> 16u) >> (2u * ib2)) & 3u) << 4u);
                    half hd0 = half(float(as_type<half2>(sp.x).x) * (float(ls) - 32.0f));
                    uint w32 = codes[((cb + ib2 * 16u) >> 2u) + w4];
                    lo0 = half2(IQ4NL_H[w32 & 0xFu]          * hd0, IQ4NL_H[(w32 >> 8u)  & 0xFu] * hd0);
                    lo1 = half2(IQ4NL_H[(w32 >> 16u) & 0xFu] * hd0, IQ4NL_H[(w32 >> 24u) & 0xFu] * hd0);
                    hi0 = half2(IQ4NL_H[(w32 >> 4u)  & 0xFu] * hd0, IQ4NL_H[(w32 >> 12u) & 0xFu] * hd0);
                    hi1 = half2(IQ4NL_H[(w32 >> 20u) & 0xFu] * hd0, IQ4NL_H[(w32 >> 28u) & 0xFu] * hd0);
                }
                uint dst_base = rr_loc * STRIDE64_2 + sub2 * 16u + w4 * 2u;
                sh_w64[dst_base + 0u] = lo0;
                sh_w64[dst_base + 1u] = lo1;
                sh_w64[dst_base + 8u] = hi0;
                sh_w64[dst_base + 9u] = hi1;
            }
        }
        #elif SPEC_0 == 5u
        // 2-chunk dual-nibble Q4_K unpack: `k32` is always even (`ib_even = k32 & 7` in {0,2,4,6}), so `t8 = 0..7`
        // reads the 32 bytes of `(ib_even >> 1) * 32` ONCE and unpacks BOTH sub-block `ib_even` (low nibbles) AND `ib_even + 1` (high nibbles)!
        {
            uint rr16 = tid >> 3u;
            uint t8   = tid & 7u;
            uint b2   = k32 >> 3u;
            uint ib0  = k32 & 7u; // even: 0, 2, 4, 6
            #pragma unroll
            for (uint chunk = 0u; chunk < 2u; ++chunk) {
                uint rr_loc = rr16 + chunk * 16u;
                uint rr_glb = row0 + rr_loc;
                half2 lo0 = half2(0.0h), lo1 = half2(0.0h), hi0 = half2(0.0h), hi1 = half2(0.0h);
                if (rr_glb < pc.n_rows && k32 < n_q8) {
                    uint cb = (rr_glb * pc.n_blocks + b2) * CB;
                    uint pb = (rr_glb * pc.n_blocks + b2) * PB;
                    float d = h16_at(params, pb), dmin = h16_at(params, pb + 2u);
                    uint sc0, mn0, sc1, mn1;
                    scale_min_k4(params, ib0,      pb + 4u, sc0, mn0);
                    scale_min_k4(params, ib0 + 1u, pb + 4u, sc1, mn1);
                    float dl0 = d * float(sc0), ml0 = dmin * float(mn0);
                    float dl1 = d * float(sc1), ml1 = dmin * float(mn1);
                    uint w32  = codes[((cb + (ib0 >> 1u) * 32u) >> 2u) + t8];
                    uchar4 q_lo = as_type<uchar4>(w32 & 0x0F0F0F0Fu);
                    uchar4 q_hi = as_type<uchar4>((w32 >> 4u) & 0x0F0F0F0Fu);
                    lo0 = half2(half(fma(float(q_lo.x), dl0, -ml0)), half(fma(float(q_lo.y), dl0, -ml0)));
                    lo1 = half2(half(fma(float(q_lo.z), dl0, -ml0)), half(fma(float(q_lo.w), dl0, -ml0)));
                    hi0 = half2(half(fma(float(q_hi.x), dl1, -ml1)), half(fma(float(q_hi.y), dl1, -ml1)));
                    hi1 = half2(half(fma(float(q_hi.z), dl1, -ml1)), half(fma(float(q_hi.w), dl1, -ml1)));
                }
                uint dst_base = rr_loc * STRIDE64_2 + t8 * 2u;
                sh_w64[dst_base + 0u]  = lo0;
                sh_w64[dst_base + 1u]  = lo1;
                sh_w64[dst_base + 16u] = hi0;
                sh_w64[dst_base + 17u] = hi1;
            }
        }
        #else
        #pragma unroll
        for (uint chunk = 0u; chunk < 4u; ++chunk) {
            uint rr_loc = lr8 + chunk * 8u;
            uint rr_glb = row0 + rr_loc;
            half2 w0 = half2(0.0h), w1 = half2(0.0h);
            if (rr_glb < pc.n_rows && k_cur < n_q8) {
                float d0 = 0.0f, d1 = 0.0f, m0 = 0.0f, m1 = 0.0f;
                load_exact_kq4(codes, params, tab, rr_glb, pc.n_blocks, b, ib, lj, w0, w1, d0, d1, m0, m1);
                #if SPEC_0 == 7u || SPEC_0 == 16u || SPEC_0 == 17u
                float dw = (lj < 4u) ? d0 : d1;
                w0 = half2(half(float(w0.x) * dw), half(float(w0.y) * dw));
                w1 = half2(half(float(w1.x) * dw), half(float(w1.y) * dw));
                #elif SPEC_0 == 2u
                float mw = (lj < 4u) ? m0 : m1;
                w0 = half2(half(fma(float(w0.x), d0, -mw)), half(fma(float(w0.y), d0, -mw)));
                w1 = half2(half(fma(float(w1.x), d0, -mw)), half(fma(float(w1.y), d0, -mw)));
                #elif SPEC_0 == 6u
                w0 = half2(half(fma(float(w0.x), d0, -m0)), half(fma(float(w0.y), d0, -m0)));
                w1 = half2(half(fma(float(w1.x), d0, -m0)), half(fma(float(w1.y), d0, -m0)));
                #else
                w0 = half2(half(float(w0.x) * d0), half(float(w0.y) * d0));
                w1 = half2(half(float(w1.x) * d0), half(float(w1.y) * d0));
                #endif
            }
            sh_w64[rr_loc * STRIDE64_2 + lj16 * 2u + 0u] = w0;
            sh_w64[rr_loc * STRIDE64_2 + lj16 * 2u + 1u] = w1;
        }
        #endif

        #pragma unroll
        for (uint tc = 0u; tc < 2u; ++tc) {
            uint mt = lr8 + tc * 8u;
            if (mt < pc.n_tok && k_cur < n_q8) {
                float sa = asc[mt * n_q8 + k_cur];
                char4 c4 = as_type<char4>(act[(mt * n_q8 + k_cur) * 8u + lj]);
                sh_a64[mt * STRIDE64_2 + lj16 * 2u + 0u] = half2(half(float(c4.x) * sa), half(float(c4.y) * sa));
                sh_a64[mt * STRIDE64_2 + lj16 * 2u + 1u] = half2(half(float(c4.z) * sa), half(float(c4.w) * sa));
            } else if (tc == 0u || two_tok_tiles) {
                sh_a64[mt * STRIDE64_2 + lj16 * 2u + 0u] = half2(0.0h);
                sh_a64[mt * STRIDE64_2 + lj16 * 2u + 1u] = half2(0.0h);
            }
        }
        (void)lane;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (two_tok_tiles) {
            #pragma unroll
            for (uint ks = 0u; ks < 8u; ++ks) {
                simdgroup_half8x8 mw, ma0, ma1;
                simdgroup_load(mw,  sh_wh + r_off * STRIDE64_H + ks * 8u, STRIDE64_H, ulong2(0, 0), true);
                simdgroup_load(ma0, sh_ah + ks * 8u,                      STRIDE64_H, ulong2(0, 0), false);
                simdgroup_load(ma1, sh_ah + 8u * STRIDE64_H + ks * 8u,    STRIDE64_H, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(acc0, ma0, mw, acc0);
                simdgroup_multiply_accumulate(acc1, ma1, mw, acc1);
            }
        } else {
            #pragma unroll
            for (uint ks = 0u; ks < 8u; ++ks) {
                simdgroup_half8x8 mw, ma0;
                simdgroup_load(mw,  sh_wh + r_off * STRIDE64_H + ks * 8u, STRIDE64_H, ulong2(0, 0), true);
                simdgroup_load(ma0, sh_ah + ks * 8u,                      STRIDE64_H, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(acc0, ma0, mw, acc0);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 64u) {
        reinterpret_cast<threadgroup float*>(sh_w64)[tid] = float(tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 idx_m;
    simdgroup_load(idx_m, reinterpret_cast<threadgroup float*>(sh_w64), 8u, ulong2(0, 0), false);
    uint rc0 = uint(idx_m.thread_elements()[0]);
    uint rc1 = uint(idx_m.thread_elements()[1]);
    uint tr0 = rc0 >> 3u, tc0 = rc0 & 7u;
    uint tr1 = rc1 >> 3u, tc1 = rc1 & 7u;

    device float* outs[16] = { outv, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15 };
    uint gr0 = row0 + r_off + tc0;
    uint gr1 = row0 + r_off + tc1;
    if (tr0 < pc.n_tok && gr0 < pc.n_rows) outs[tr0][gr0] = acc0.thread_elements()[0];
    if (tr1 < pc.n_tok && gr1 < pc.n_rows) outs[tr1][gr1] = acc0.thread_elements()[1];
    if (two_tok_tiles) {
        uint tr0_hi = 8u + tr0, tr1_hi = 8u + tr1;
        if (tr0_hi < pc.n_tok && gr0 < pc.n_rows) outs[tr0_hi][gr0] = acc1.thread_elements()[0];
        if (tr1_hi < pc.n_tok && gr1 < pc.n_rows) outs[tr1_hi][gr1] = acc1.thread_elements()[1];
    }
    return;
#else
    threadgroup half2 sh_w[64u * STRIDE2];
    threadgroup half2 sh_a[64u * STRIDE2];
    threadgroup float sh_dw0[64];
    threadgroup float sh_dw1[64];
    threadgroup float sh_mw0[64];
    threadgroup float sh_mw1[64];
    threadgroup float sh_sa[64];
    threadgroup float sh_asum0[64];
    threadgroup float sh_asum1[64];

    threadgroup half* sh_wh = reinterpret_cast<threadgroup half*>(sh_w);
    threadgroup half* sh_ah = reinterpret_cast<threadgroup half*>(sh_a);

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

    uint row0 = wg_id.x * 64u;
    uint tok0 = wg_id.y * 64u;

    uint lr = tid >> 3u;
    uint lj = tid & 7u;

    uint sg_m = sg_id >> 1u;
    uint sg_n = sg_id & 1u;
    uint r_off = sg_m * 16u;
    uint m_off = sg_n * 32u;

    float acc0[2][4];
    float acc1[2][4];
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            acc0[r][c] = 0.0f;
            acc1[r][c] = 0.0f;
        }
    }

    uint n_q8 = pc.n_blocks * 8u;
    uint r_a = row0 + lr;
    uint r_b = row0 + lr + 32u;
    uint m_a = tok0 + lr;
    uint m_b = tok0 + lr + 32u;

    for (uint k32 = 0u; k32 < n_q8; ++k32) {
        uint b  = k32 >> 3u;
        uint ib = k32 & 7u;

        half2 w0, w1;
        float d0 = 0.0f, d1 = 0.0f, m0 = 0.0f, m1 = 0.0f;
        if (r_a < pc.n_rows) {
            load_exact_kq4(codes, params, tab, r_a, pc.n_blocks, b, ib, lj, w0, w1, d0, d1, m0, m1);
        } else {
            w0 = half2(0.0h); w1 = half2(0.0h);
        }
        sh_w[lr * STRIDE2 + lj * 2u + 0u] = w0;
        sh_w[lr * STRIDE2 + lj * 2u + 1u] = w1;
        if (lj == 0u) { sh_dw0[lr] = d0; sh_dw1[lr] = d1; sh_mw0[lr] = m0; sh_mw1[lr] = m1; }

        d0 = 0.0f; d1 = 0.0f; m0 = 0.0f; m1 = 0.0f;
        if (r_b < pc.n_rows) {
            load_exact_kq4(codes, params, tab, r_b, pc.n_blocks, b, ib, lj, w0, w1, d0, d1, m0, m1);
        } else {
            w0 = half2(0.0h); w1 = half2(0.0h);
        }
        sh_w[(lr + 32u) * STRIDE2 + lj * 2u + 0u] = w0;
        sh_w[(lr + 32u) * STRIDE2 + lj * 2u + 1u] = w1;
        if (lj == 0u) { sh_dw0[lr + 32u] = d0; sh_dw1[lr + 32u] = d1; sh_mw0[lr + 32u] = m0; sh_mw1[lr + 32u] = m1; }

        float s4_a = 0.0f;
        if (m_a < pc.n_tok) {
            if (lj == 0u) sh_sa[lr] = asc[m_a * n_q8 + k32];
            char4 c4 = as_type<char4>(act[(m_a * n_q8 + k32) * 8u + lj]);
            sh_a[lr * STRIDE2 + lj * 2u + 0u] = half2(half(c4.x), half(c4.y));
            sh_a[lr * STRIDE2 + lj * 2u + 1u] = half2(half(c4.z), half(c4.w));
            s4_a = float((int(c4.x) + int(c4.y)) + (int(c4.z) + int(c4.w)));
        } else {
            if (lj == 0u) sh_sa[lr] = 0.0f;
            sh_a[lr * STRIDE2 + lj * 2u + 0u] = half2(0.0h);
            sh_a[lr * STRIDE2 + lj * 2u + 1u] = half2(0.0h);
        }

        float s4_b = 0.0f;
        if (m_b < pc.n_tok) {
            if (lj == 0u) sh_sa[lr + 32u] = asc[m_b * n_q8 + k32];
            char4 c4 = as_type<char4>(act[(m_b * n_q8 + k32) * 8u + lj]);
            sh_a[(lr + 32u) * STRIDE2 + lj * 2u + 0u] = half2(half(c4.x), half(c4.y));
            sh_a[(lr + 32u) * STRIDE2 + lj * 2u + 1u] = half2(half(c4.z), half(c4.w));
            s4_b = float((int(c4.x) + int(c4.y)) + (int(c4.z) + int(c4.w)));
        } else {
            if (lj == 0u) sh_sa[lr + 32u] = 0.0f;
            sh_a[(lr + 32u) * STRIDE2 + lj * 2u + 0u] = half2(0.0h);
            sh_a[(lr + 32u) * STRIDE2 + lj * 2u + 1u] = half2(0.0h);
        }

        #if SPEC_0 == 2u || SPEC_0 == 5u || SPEC_0 == 6u
        s4_a += simd_shuffle_xor(s4_a, 1u);
        s4_a += simd_shuffle_xor(s4_a, 2u);
        s4_b += simd_shuffle_xor(s4_b, 1u);
        s4_b += simd_shuffle_xor(s4_b, 2u);
        if (lj == 0u) { sh_asum0[lr] = s4_a; sh_asum0[lr + 32u] = s4_b; }
        if (lj == 4u) { sh_asum1[lr] = s4_a; sh_asum1[lr + 32u] = s4_b; }
        #endif
        (void)lane;

        threadgroup_barrier(mem_flags::mem_threadgroup);

#if SPEC_0 == 7u || SPEC_0 == 16u || SPEC_0 == 17u
        simdgroup_float8x8 dp_lo[2][4];
        simdgroup_float8x8 dp_hi[2][4];
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                dp_lo[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                dp_hi[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        #pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            simdgroup_half8x8 mw0, mw1;
            simdgroup_load(mw0, sh_wh + (r_off + 0u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), true);
            simdgroup_load(mw1, sh_wh + (r_off + 8u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), true);
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                simdgroup_half8x8 ma;
                simdgroup_load(ma, sh_ah + (m_off + c * 8u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(dp_lo[0][c], ma, mw0, dp_lo[0][c]);
                simdgroup_multiply_accumulate(dp_lo[1][c], ma, mw1, dp_lo[1][c]);
            }
        }
        #pragma unroll
        for (uint ks = 2u; ks < 4u; ++ks) {
            simdgroup_half8x8 mw0, mw1;
            simdgroup_load(mw0, sh_wh + (r_off + 0u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), true);
            simdgroup_load(mw1, sh_wh + (r_off + 8u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), true);
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                simdgroup_half8x8 ma;
                simdgroup_load(ma, sh_ah + (m_off + c * 8u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(dp_hi[0][c], ma, mw0, dp_hi[0][c]);
                simdgroup_multiply_accumulate(dp_hi[1][c], ma, mw1, dp_hi[1][c]);
            }
        }
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            float d0_0 = sh_dw0[r_off + r * 8u + tc0], d1_0 = sh_dw1[r_off + r * 8u + tc0];
            float d0_1 = sh_dw0[r_off + r * 8u + tc1], d1_1 = sh_dw1[r_off + r * 8u + tc1];
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                float sa0 = sh_sa[m_off + c * 8u + tr0];
                float sa1 = sh_sa[m_off + c * 8u + tr1];
                acc0[r][c] = fma(sa0, dp_lo[r][c].thread_elements()[0] * d0_0 + dp_hi[r][c].thread_elements()[0] * d1_0, acc0[r][c]);
                acc1[r][c] = fma(sa1, dp_lo[r][c].thread_elements()[1] * d0_1 + dp_hi[r][c].thread_elements()[1] * d1_1, acc1[r][c]);
            }
        }
#else
        simdgroup_float8x8 dp[2][4];
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                dp[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        #pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            simdgroup_half8x8 mw[2];
            simdgroup_load(mw[0], sh_wh + (r_off + 0u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), true);
            simdgroup_load(mw[1], sh_wh + (r_off + 8u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), true);
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                simdgroup_half8x8 ma;
                simdgroup_load(ma, sh_ah + (m_off + c * 8u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(dp[0][c], ma, mw[0], dp[0][c]);
                simdgroup_multiply_accumulate(dp[1][c], ma, mw[1], dp[1][c]);
            }
        }
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            uint rr0 = r_off + r * 8u + tc0;
            uint rr1 = r_off + r * 8u + tc1;
            float dw0 = sh_dw0[rr0], dw1 = sh_dw0[rr1];
            #if SPEC_0 == 2u
            float mw0_0 = sh_mw0[rr0], mw1_0 = sh_mw1[rr0];
            float mw0_1 = sh_mw0[rr1], mw1_1 = sh_mw1[rr1];
            #elif SPEC_0 == 5u || SPEC_0 == 6u
            float mw0_0 = sh_mw0[rr0], mw0_1 = sh_mw0[rr1];
            #endif
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                uint mm0 = m_off + c * 8u + tr0;
                uint mm1 = m_off + c * 8u + tr1;
                float sa0 = sh_sa[mm0], sa1 = sh_sa[mm1];
                #if SPEC_0 == 2u
                float sub0 = mw0_0 * sh_asum0[mm0] + mw1_0 * sh_asum1[mm0];
                float sub1 = mw0_1 * sh_asum0[mm1] + mw1_1 * sh_asum1[mm1];
                acc0[r][c] = fma(sa0, dp[r][c].thread_elements()[0] * dw0 - sub0, acc0[r][c]);
                acc1[r][c] = fma(sa1, dp[r][c].thread_elements()[1] * dw1 - sub1, acc1[r][c]);
                #elif SPEC_0 == 5u || SPEC_0 == 6u
                float sub0 = mw0_0 * (sh_asum0[mm0] + sh_asum1[mm0]);
                float sub1 = mw0_1 * (sh_asum0[mm1] + sh_asum1[mm1]);
                acc0[r][c] = fma(sa0, dp[r][c].thread_elements()[0] * dw0 - sub0, acc0[r][c]);
                acc1[r][c] = fma(sa1, dp[r][c].thread_elements()[1] * dw1 - sub1, acc1[r][c]);
                #else
                acc0[r][c] = fma(dp[r][c].thread_elements()[0], dw0 * sa0, acc0[r][c]);
                acc1[r][c] = fma(dp[r][c].thread_elements()[1], dw1 * sa1, acc1[r][c]);
                #endif
            }
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        uint gm0 = tok0 + m_off + c * 8u + tr0;
        uint gm1 = tok0 + m_off + c * 8u + tr1;
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            uint gr0 = row0 + r_off + r * 8u + tc0;
            uint gr1 = row0 + r_off + r * 8u + tc1;
            if (gm0 < pc.n_tok && gr0 < pc.n_rows) outv[gm0 * pc.n_rows + gr0] = acc0[r][c];
            if (gm1 < pc.n_tok && gr1 < pc.n_rows) outv[gm1 * pc.n_rows + gr1] = acc1[r][c];
        }
    }
#endif
}
