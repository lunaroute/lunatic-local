// LMTL_SLOTS: 0,1,2,3,4,5,6,7,8
// LMTL_PUSH: 30
// Native Apple Silicon `simdgroup_matrix` Grouped MoE GEMM (`qwen4_moe_mm.metal`).
// Optimized for 2 staggered threadgroups/core on Apple M4 (`BK = 32`: 13.56 KiB SLM @ BN=32,
// 14.56 KiB SLM @ BN=64 = 1,024 threads/core 100% occupancy!).
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#if (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define HAS_MPP_MATMUL 1
#else
#define HAS_MPP_MATMUL 0
#endif
#if defined(LUNATIC_HAS_NAX) && LUNATIC_HAS_NAX && HAS_MPP_MATMUL
#define USE_M5_NAX 1
#else
#define USE_M5_NAX 0
#endif
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 0u
#endif
#ifndef SPEC_1
#define SPEC_1 0u
#endif
#ifndef SPEC_2
#define SPEC_2 32u
#endif
#ifndef SPEC_3
#define SPEC_3 0u
#endif
#ifndef SPEC_4
#define SPEC_4 0u
#endif
#ifndef SPEC_5
#define SPEC_5 0u
#endif
#ifndef SPEC_6
#define SPEC_6 0u
#endif
#ifndef SPEC_7
#define SPEC_7 0u
#endif

constexpr constant uint MODE    = SPEC_0;
constexpr constant uint FMT     = SPEC_1;
constexpr constant uint BN      = SPEC_2;
constexpr constant uint OUT_F16 = SPEC_3;
constexpr constant uint F16_ACC = SPEC_4;
constexpr constant uint EXP_C_BYTES   = SPEC_5;
constexpr constant uint EXP_P_BYTES   = SPEC_6;
constexpr constant uint PINNED_PARAMS = SPEC_7;

struct Pc {
    uint M;
    uint K;
    uint k_exp;
};

// Small verify tiles (BN=8) use BM=64 so total SLM fits <= 10,788 B (unlocking 3 WGs/core across all IQ1/IQ2/K formats on Apple M4!).
// In MODE == 4 (fused gate + up + SwiGLU), rows [0..BM_OUT) hold gate and [BM_OUT..BM) hold up.
// Small verify tiles (BN=8) use BM=64 so total SLM fits <= 10,788 B (unlocking 3 WGs/core across all IQ1/IQ2/K formats on Apple M4!).
// In MODE == 4 (fused gate + up + SwiGLU), rows [0..BM_OUT) hold gate and [BM_OUT..BM) hold up.
constexpr constant bool USE_SG1_MPP = (HAS_MPP_MATMUL != 0) && (USE_M5_NAX == 0) && (BN == 32u || BN == 64u) && (MODE == 2u || MODE == 4u) && (F16_ACC == 0u) && (FMT != 3u);
constexpr constant uint BM       = (BN == 8u) ? 64u : 128u;
constexpr constant uint BM_OUT   = (MODE == 4u) ? (BM >> 1u) : BM;
constexpr constant uint BK       = 32u;
constexpr constant uint STRIDE_H = USE_SG1_MPP ? 32u : ((BN <= 32u) ? 36u : 32u);
constexpr constant uint STRIDE2  = STRIDE_H >> 1u;

// Preload small per-256-block params for IQ MoE formats into shared memory once per b256
// (prevents every thread/ib from re-reading the same device bytes via pr8_moe/pr_h16_moe).
constexpr constant bool MOE_PRELOAD = !USE_SG1_MPP && (FMT == 10u || FMT == 11u || FMT == 12u || FMT == 13u || FMT == 14u);
constexpr constant uint MOE_PB    = (FMT == 10u) ? 18u : ((FMT == 11u) ? 10u : ((FMT == 12u) ? 2u : ((FMT == 13u) ? 18u : ((FMT == 14u) ? 24u : 0u))));
constexpr constant uint MOE_PU    = MOE_PRELOAD ? ((MOE_PB + 3u) >> 2u) : 0u;
constexpr constant uint MOE_ROW_W = MOE_PRELOAD ? (MOE_PU + 1u) : 1u;
constexpr constant uint SH_P_WORDS = (FMT <= 5u) ? (USE_SG1_MPP ? 4u : ((BM * 4u > 512u) ? (BM * 4u) : 512u))
                                   : ((FMT == 6u) ? 512u : ((FMT == 9u) ? 256u : ((FMT == 11u || FMT == 12u) ? 512u : 4u)));

#if USE_M5_NAX
constexpr constant uint WG_MOE = (BN == 64u) ? 512u : ((BN == 32u) ? 256u : ((BN == 16u) ? 128u : 64u));
#else
// USE_SG1_MPP (BN=32|64 MODE 2/4): 64 threads (2 autonomous simdgroups, 10.5 KiB SLM -> 3 WGs/core!).
// BN=8 verify: 128 threads (4 simdgroups, <= 10.7 KiB SLM -> 3 WGs/core).
constexpr constant uint WG_MOE = USE_SG1_MPP ? 64u : ((BN == 64u) ? 512u : ((BN == 32u) ? 256u : 128u));
#endif
constexpr constant uint N_SG   = WG_MOE >> 5u;
#if USE_M5_NAX
constexpr constant uint SG_M   = (BN == 8u) ? 2u : 4u;
#else
constexpr constant uint SG_M   = USE_SG1_MPP ? 2u : 4u;
#endif
constexpr constant uint SG_N   = N_SG / SG_M;
constexpr constant uint SUB_M  = BM / SG_M;
constexpr constant uint SUB_N  = BN / SG_N;
constexpr constant uint RM8    = SUB_M >> 3u;
constexpr constant uint CN8    = SUB_N >> 3u;
constexpr constant bool HAS_COL_GEMV = !USE_M5_NAX && (BN == 8u) && (FMT != 3u);
constexpr constant bool ALIAS_SH_PARAMS = HAS_COL_GEMV && (BN == 8u);
constexpr constant uint DOWN_ROW_MUL = (HAS_COL_GEMV && MODE == 3u && BN == 8u) ? 2u : 1u;
constexpr constant uint MAX_COL = 2u;
constexpr constant uint SH_A_H2 = USE_SG1_MPP ? 2048u : ((HAS_COL_GEMV && (BM * STRIDE2 < 2048u)) ? 2048u : (BM * STRIDE2));
constexpr constant uint SH_B_H2 = USE_SG1_MPP ? 1u : (BN * STRIDE2);

constant float IQ4NL_F[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
};

inline float e2m1_f(uint nib) {
    uint mag = nib & 7u;
    uint e = mag >> 1u;
    int iv = (e == 0u) ? int(mag) : ((2 + int(mag & 1u)) << (e - 1u));
    return float(((nib & 8u) != 0u) ? -iv : iv);
}

inline float ue4m3_half(uint u) {
    if (u == 0u || u == 0x7Fu) { return 0.0f; }
    uint e = (u >> 3u) & 15u;
    uint m = u & 7u;
    if (e == 0u) { return float(m) * (1.0f / 1024.0f); }
    return as_type<float>(((e + 119u) << 23u) | (m << 20u));
}

inline uint sp8(threadgroup const uint* sh_p, uint r_loc, uint byte_off) {
    uint w = sh_p[r_loc * 4u + (byte_off >> 2u)];
    return (w >> ((byte_off & 3u) * 8u)) & 0xFFu;
}
inline float sh16(threadgroup const uint* sh_p, uint r_loc, uint byte_off) {
    uint lo = sp8(sh_p, r_loc, byte_off) | (sp8(sh_p, r_loc, byte_off + 1u) << 8u);
    return float(as_type<half2>(lo).x);
}
inline void scale_min_k4_s(threadgroup const uint* sh_p, uint r_loc, uint j, uint s, thread uint& sc, thread uint& mn) {
    if (j < 4u) {
        sc = sp8(sh_p, r_loc, s + j) & 63u;
        mn = sp8(sh_p, r_loc, s + j + 4u) & 63u;
    } else {
        sc = (sp8(sh_p, r_loc, s + j + 4u) & 0xFu) | ((sp8(sh_p, r_loc, s + j - 4u) >> 6u) << 4u);
        mn = (sp8(sh_p, r_loc, s + j + 4u) >> 4u) | ((sp8(sh_p, r_loc, s + j) >> 6u) << 4u);
    }
}

inline uint pack_bf16x2_rne(float2 mv) {
    uint u0 = as_type<uint>(mv.x);
    uint u1 = as_type<uint>(mv.y);
    uint b0 = (u0 + 0x7FFFu + ((u0 >> 16u) & 1u)) >> 16u;
    uint b1 = (u1 + 0x7FFFu + ((u1 >> 16u) & 1u)) >> 16u;
    return (b0 & 0xFFFFu) | (b1 << 16u);
}

inline uint pr8_moe(device const uint* params, uint byte_off) {
    return (params[byte_off >> 2u] >> ((byte_off & 3u) * 8u)) & 0xFFu;
}
inline float pr_i8_moe(uint v) {
    return float(int(v) - (int(v & 0x80u) << 1));
}
inline float pr_h16_moe(device const uint* params, uint byte_off) {
    uint lo = pr8_moe(params, byte_off) | (pr8_moe(params, byte_off + 1u) << 8u);
    return float(as_type<half2>(lo).x);
}
inline half2 signed_u8_pair_h2(uchar x, uchar y, uint db_bits, uint signs, uint b0) {
    float f0 = float(x) * as_type<float>(db_bits ^ (((signs >> b0) & 1u) << 31u));
    float f1 = float(y) * as_type<float>(db_bits ^ (((signs >> (b0 + 1u)) & 1u) << 31u));
    return half2(half(f0), half(f1));
}
inline uint shb(threadgroup const uint* a, uint row_u, uint off) {
    return (a[row_u + (off >> 2u)] >> ((off & 3u) * 8u)) & 0xFFu;
}
// Vectorized signed 8-element grid decode: g1/g2 hold 8 unsigned magnitudes, signs bit i negates
// element i, and s is the common scale (d * (1 + 2*scale) / 8 or /4).
inline void signed_u8_octet_h2(
    uint g1w, uint g2w, uint signs, float s,
    threadgroup half2* out
) {
    // Grid magnitudes are 1..127, so two's-complement negation per byte cannot carry across bytes.
    uint m1 = ((signs & 15u) * 0x204081u) & 0x01010101u;
    uint m2 = (((signs >> 4u) * 0x204081u) & 0x01010101u);
    uint n1 = (g1w ^ (m1 * 255u)) + m1;
    uint n2 = (g2w ^ (m2 * 255u)) + m2;
    float4 v1 = float4(as_type<char4>(n1)) * s;
    float4 v2 = float4(as_type<char4>(n2)) * s;
    out[0] = half2(float2(v1.x, v1.y));
    out[1] = half2(float2(v1.z, v1.w));
    out[2] = half2(float2(v2.x, v2.y));
    out[3] = half2(float2(v2.z, v2.w));
}
inline void iq1_octet_h2(
    char4 g1, char4 g2, float scale, float dv,
    threadgroup half2* out
) {
    float4 v1 = fma(float4(float(g1.x), float(g1.y), float(g1.z), float(g1.w)), float4(scale), float4(dv * scale));
    float4 v2 = fma(float4(float(g2.x), float(g2.y), float(g2.z), float(g2.w)), float4(scale), float4(dv * scale));
    out[0] = half2(float2(v1.x, v1.y));
    out[1] = half2(float2(v1.z, v1.w));
    out[2] = half2(float2(v2.x, v2.y));
    out[3] = half2(float2(v2.z, v2.w));
}
inline void signed_u8_octet_reg(
    uint g1w, uint g2w, uint signs, float s,
    thread half2& w0, thread half2& w1, thread half2& w2, thread half2& w3
) {
    uint m1 = ((signs & 15u) * 0x204081u) & 0x01010101u;
    uint m2 = (((signs >> 4u) * 0x204081u) & 0x01010101u);
    uint n1 = (g1w ^ (m1 * 255u)) + m1;
    uint n2 = (g2w ^ (m2 * 255u)) + m2;
    float4 v1 = float4(as_type<char4>(n1)) * s;
    float4 v2 = float4(as_type<char4>(n2)) * s;
    w0 = half2(float2(v1.x, v1.y));
    w1 = half2(float2(v1.z, v1.w));
    w2 = half2(float2(v2.x, v2.y));
    w3 = half2(float2(v2.z, v2.w));
}
inline void iq1_octet_reg(
    char4 g1, char4 g2, float scale, float dv,
    thread half2& w0, thread half2& w1, thread half2& w2, thread half2& w3
) {
    float4 v1 = fma(float4(float(g1.x), float(g1.y), float(g1.z), float(g1.w)), float4(scale), float4(dv * scale));
    float4 v2 = fma(float4(float(g2.x), float(g2.y), float(g2.z), float(g2.w)), float4(scale), float4(dv * scale));
    w0 = half2(float2(v1.x, v1.y));
    w1 = half2(float2(v1.z, v1.w));
    w2 = half2(float2(v2.x, v2.y));
    w3 = half2(float2(v2.z, v2.w));
}
inline void scale_min_k4_u4(uint4 pv, uint j, thread uint& sc, thread uint& mn) {
    if (j < 4u) {
        uint s8 = j * 8u;
        sc = (pv.y >> s8) & 63u;
        mn = (pv.z >> s8) & 63u;
    } else {
        uint s8 = (j - 4u) * 8u;
        uint pw = (pv.w >> s8) & 0xFFu;
        sc = (pw & 0xFu) | (((pv.y >> (s8 + 6u)) & 3u) << 4u);
        mn = (pw >> 4u)  | (((pv.z >> (s8 + 6u)) & 3u) << 4u);
    }
}

inline void decode_w8_direct(
    uint total_row,
    uint b256,
    uint ib,
    uint j4,
    uint K,
    device const uint* codes,
    device const uint* params,
    device const uint* tab,
    threadgroup const uint* sh_p,
    threadgroup const uchar* sh_ksigns,
    threadgroup const float* iq4_lut,
    thread half2& w0,
    thread half2& w1,
    thread half2& w2,
    thread half2& w3
) {
    const uint n_blk32  = K >> 5u; // 32-element steps per row; K need not be a multiple of 256
    const uint n_blk256 = K >> 8u; // row stride of the 256-superblock formats (their K is a multiple of 256)
    (void)tab; (void)sh_p; (void)sh_ksigns; (void)iq4_lut;
#if SPEC_1 == 0u
    uint2 p2 = *reinterpret_cast<device const uint2*>(params + (total_row * n_blk256 + b256) * 2u);
    float d = float(as_type<half2>(p2.x & 0xFFFFu).x);
    uint ls = ((p2.y >> (8u * (ib >> 1u) + 4u * (ib & 1u))) & 0xFu)
            | ((((p2.x >> 16u) >> (2u * ib)) & 3u) << 4u);
    float dl = d * float(int(ls) - 32);
    uint vui = codes[(total_row * n_blk256 + b256) * 32u + ib * 4u + j4];
    uint nlo = vui & 0x0F0F0F0Fu;
    uint nhi = (vui >> 4u) & 0x0F0F0F0Fu;
    w0 = half2(float2(iq4_lut[nlo & 15u],         iq4_lut[(nlo >>  8u) & 15u]) * dl);
    w1 = half2(float2(iq4_lut[(nlo >> 16u) & 15u], iq4_lut[(nlo >> 24u) & 15u]) * dl);
    w2 = half2(float2(iq4_lut[nhi & 15u],         iq4_lut[(nhi >>  8u) & 15u]) * dl);
    w3 = half2(float2(iq4_lut[(nhi >> 16u) & 15u], iq4_lut[(nhi >> 24u) & 15u]) * dl);
#elif SPEC_1 == 1u
    uint4 pv = *reinterpret_cast<device const uint4*>(params + (total_row * n_blk256 + b256) * 4u);
    half2 d_dm = as_type<half2>(pv.x);
    uint sc, mn;
    scale_min_k4_u4(pv, ib, sc, mn);
    float2 ds2 = float2(float(d_dm.x) * float(sc) * 0x1p24f);
    float2 dm2 = float2(-float(d_dm.y) * float(mn));
    uint cb   = (total_row * n_blk256 + b256) * 128u;
    uint qoff = ((cb + (ib >> 1u) * 32u) >> 2u) + j4 * 2u;
    uint sh   = (ib & 1u) * 4u;
    uint2 qw  = *reinterpret_cast<device const uint2*>(codes + qoff) >> sh;
    uint p0 = (qw.x & 0x000Fu) | ((qw.x & 0x0F00u) << 8u);
    uint p1 = ((qw.x >> 16u) & 0x000Fu) | (((qw.x >> 16u) & 0x0F00u) << 8u);
    uint p2 = (qw.y & 0x000Fu) | ((qw.y & 0x0F00u) << 8u);
    uint p3 = ((qw.y >> 16u) & 0x000Fu) | (((qw.y >> 16u) & 0x0F00u) << 8u);
    w0 = half2(fma(float2(as_type<half2>(p0)), ds2, dm2));
    w1 = half2(fma(float2(as_type<half2>(p1)), ds2, dm2));
    w2 = half2(fma(float2(as_type<half2>(p2)), ds2, dm2));
    w3 = half2(fma(float2(as_type<half2>(p3)), ds2, dm2));
#elif SPEC_1 == 2u
    uint4 pv = *reinterpret_cast<device const uint4*>(params + (total_row * n_blk256 + b256) * 4u);
    half2 d_dm = as_type<half2>(pv.x);
    uint sc, mn;
    scale_min_k4_u4(pv, ib, sc, mn);
    float ds = float(d_dm.x) * float(sc);
    float dm = float(d_dm.y) * float(mn);
    uint cb   = (total_row * n_blk256 + b256) * 160u;
    uint qoff = ((cb + 32u + (ib >> 1u) * 32u) >> 2u) + j4 * 2u;
    uint hoff = (cb >> 2u) + j4 * 2u;
    uint sh   = (ib & 1u) * 4u;
    uint2 qw  = (*reinterpret_cast<device const uint2*>(codes + qoff) >> sh) & 0x0F0F0F0Fu;
    uint2 hw  = ((*reinterpret_cast<device const uint2*>(codes + hoff) >> ib) & 0x01010101u) << 4u;
    uchar4 u0 = as_type<uchar4>(qw.x | hw.x), u1 = as_type<uchar4>(qw.y | hw.y);
    w0 = half2(fma(float2(u0.xy), ds, -dm));
    w1 = half2(fma(float2(u0.zw), ds, -dm));
    w2 = half2(fma(float2(u1.xy), ds, -dm));
    w3 = half2(fma(float2(u1.zw), ds, -dm));
#elif SPEC_1 == 4u
    uint n = (ib >> 2u) * 128u;
    uint r = ib & 3u;
    uint pb = (total_row * n_blk256 + b256) * 18u;
    float d = pr_h16_moe(params, pb + 16u);
    uint so = pb + (n >> 4u);
    float sc_half = d * pr_i8_moe(pr8_moe(params, so + 2u * r + (j4 >> 1u)));
    uint cb = (total_row * n_blk256 + b256) * 192u;
    uint qlo = ((cb + (n >> 1u) + (r & 1u) * 32u) >> 2u) + j4 * 2u;
    uint qho = ((cb + 128u + (n >> 2u)) >> 2u) + j4 * 2u;
    uint sh = (r >= 2u) ? 4u : 0u;
    uint bsh = 2u * r;
    uint q0 = ((codes[qlo] >> sh) & 0x0F0F0F0Fu) | (((codes[qho] >> bsh) & 0x03030303u) << 4u);
    uint q1 = ((codes[qlo + 1u] >> sh) & 0x0F0F0F0Fu) | (((codes[qho + 1u] >> bsh) & 0x03030303u) << 4u);
    w0 = half2(float2(float(int(q0 & 63u) - 32),         float(int((q0 >>  8u) & 63u) - 32)) * sc_half);
    w1 = half2(float2(float(int((q0 >> 16u) & 63u) - 32), float(int((q0 >> 24u) & 63u) - 32)) * sc_half);
    w2 = half2(float2(float(int(q1 & 63u) - 32),         float(int((q1 >>  8u) & 63u) - 32)) * sc_half);
    w3 = half2(float2(float(int((q1 >> 16u) & 63u) - 32), float(int((q1 >> 24u) & 63u) - 32)) * sc_half);
#elif SPEC_1 == 5u
    // One f16 scale per 32-element block; a params word packs blocks (2n, 2n + 1) of the *global* block
    // index, so a row whose length in blocks is odd does not start on a word boundary (partial 256-group).
    uint blk32 = total_row * (K >> 5u) + b256 * 8u + ib;
    half2 sp = as_type<half2>(params[blk32 >> 1u]);
    float d = float(((blk32 & 1u) != 0u) ? sp.y : sp.x);
    uint cb = total_row * (K >> 2u) + b256 * 64u + ib * 8u + j4 * 2u;
    char4 c0 = as_type<char4>(codes[cb]);
    char4 c1 = as_type<char4>(codes[cb + 1u]);
    w0 = half2(float2(float(c0.x), float(c0.y)) * d);
    w1 = half2(float2(float(c0.z), float(c0.w)) * d);
    w2 = half2(float2(float(c1.x), float(c1.y)) * d);
    w3 = half2(float2(float(c1.z), float(c1.w)) * d);
#elif SPEC_1 == 6u
    device const uchar* pb8 = reinterpret_cast<device const uchar*>(params) + (total_row * n_blk256 + b256) * 46u;
    float d = float(*reinterpret_cast<device const half*>(pb8));
    uint sc_b = uint(pb8[42u + (ib >> 1u)]);
    uint db_u = as_type<uint>(d * float(1 + 2 * int(((ib & 1u) == 0u) ? (sc_b & 0xFu) : (sc_b >> 4u))));
    uint qhb = uint(pb8[2u + ib]);
    uint cb = (total_row * n_blk256 + b256) * 64u;
    uint cw = codes[(cb + ib * 8u + j4 * 2u) >> 2u];
    uint b_pair = ((j4 & 1u) == 0u) ? (cw & 0xFFFFu) : (cw >> 16u);
    uint i1 = (b_pair & 0xFFu) | ((qhb << (8u - 2u * j4)) & 0x100u);
    uint i2 = (b_pair >> 8u)   | ((qhb << (7u - 2u * j4)) & 0x100u);
    uint signs = uint(pb8[10u + ib * 4u + j4]);
    uchar4 g1 = as_type<uchar4>(sh_p[i1]);
    uchar4 g2 = as_type<uchar4>(sh_p[i2]);
    w0 = signed_u8_pair_h2(g1.x, g1.y, db_u, signs, 0u);
    w1 = signed_u8_pair_h2(g1.z, g1.w, db_u, signs, 2u);
    w2 = signed_u8_pair_h2(g2.x, g2.y, db_u, signs, 4u);
    w3 = signed_u8_pair_h2(g2.z, g2.w, db_u, signs, 6u);
#elif SPEC_1 == 7u
    uint pb = (total_row * n_blk256 + b256) * 14u;
    float d_all = pr_h16_moe(params, pb + 12u);
    uint sc0 = pr8_moe(params, pb) | (pr8_moe(params, pb+1u)<<8u) | (pr8_moe(params, pb+2u)<<16u) | (pr8_moe(params, pb+3u)<<24u);
    uint sc1 = pr8_moe(params, pb+4u) | (pr8_moe(params, pb+5u)<<8u) | (pr8_moe(params, pb+6u)<<16u) | (pr8_moe(params, pb+7u)<<24u);
    uint tmp = pr8_moe(params, pb+8u) | (pr8_moe(params, pb+9u)<<8u) | (pr8_moe(params, pb+10u)<<16u) | (pr8_moe(params, pb+11u)<<24u);
    uint km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
    uint aux[4] = {
        (sc0 & km2) | ((tmp & km1) << 4u),
        (sc1 & km2) | (((tmp >> 2u) & km1) << 4u),
        ((sc0 >> 4u) & km2) | (((tmp >> 4u) & km1) << 4u),
        ((sc1 >> 4u) & km2) | (((tmp >> 6u) & km1) << 4u)
    };
    uint is_idx = ib * 2u + (j4 >> 1u);
    float dl = d_all * float(int((aux[is_idx >> 2u] >> ((is_idx & 3u) * 8u)) & 0xFFu) - 32);
    uint cb = (total_row * n_blk256 + b256) * 96u;
    uint half_i = ib >> 2u;
    uint shift = (ib & 3u) * 2u;
    uint hb = (cb >> 2u) + j4 * 2u;
    uint qb = ((cb + 32u + half_i * 32u) >> 2u) + j4 * 2u;
    uint q0 = ((codes[qb]      >> shift) & 0x03030303u) | (((codes[hb]      >> ib) & 0x01010101u) << 2u);
    uint q1 = ((codes[qb + 1u] >> shift) & 0x03030303u) | (((codes[hb + 1u] >> ib) & 0x01010101u) << 2u);
    w0 = half2(float2(float(int(q0 & 7u) - 4),         float(int((q0 >>  8u) & 7u) - 4)) * dl);
    w1 = half2(float2(float(int((q0 >> 16u) & 7u) - 4), float(int((q0 >> 24u) & 7u) - 4)) * dl);
    w2 = half2(float2(float(int(q1 & 7u) - 4),         float(int((q1 >>  8u) & 7u) - 4)) * dl);
    w3 = half2(float2(float(int((q1 >> 16u) & 7u) - 4), float(int((q1 >> 24u) & 7u) - 4)) * dl);
#elif SPEC_1 == 8u
    uint pb = (total_row * n_blk256 + b256) * 20u;
    float d = pr_h16_moe(params, pb + 16u), dmin = pr_h16_moe(params, pb + 18u);
    uint sc = pr8_moe(params, pb + ib * 2u + (j4 >> 1u));
    float dl = d * float(sc & 15u), ml = dmin * float(sc >> 4u);
    uint cb = (total_row * n_blk256 + b256) * 64u;
    uint qo = ((cb + (ib >> 2u) * 32u) >> 2u) + j4 * 2u;
    uint sh = (ib & 3u) * 2u;
    uint q0 = (codes[qo]      >> sh) & 0x03030303u;
    uint q1 = (codes[qo + 1u] >> sh) & 0x03030303u;
    w0 = half2(fma(float2(float(q0 & 3u),         float((q0 >>  8u) & 3u)), dl, -ml));
    w1 = half2(fma(float2(float((q0 >> 16u) & 3u), float((q0 >> 24u) & 3u)), dl, -ml));
    w2 = half2(fma(float2(float(q1 & 3u),         float((q1 >>  8u) & 3u)), dl, -ml));
    w3 = half2(fma(float2(float((q1 >> 16u) & 3u), float((q1 >> 24u) & 3u)), dl, -ml));
#elif SPEC_1 == 9u
    uint blk_idx = total_row * n_blk256 + b256;
    uint cb = blk_idx * 96u;
    uint aux = codes[(cb + 64u + 4u * ib) >> 2u];
    float d = float(*reinterpret_cast<device const half*>(reinterpret_cast<device const uchar*>(params) + blk_idx * 2u));
    uint db_u = as_type<uint>(d * (0.5f + float(aux >> 28u)) * 0.5f);
    uint bp = (codes[((cb + 8u * ib) >> 2u) + (j4 >> 1u)] >> (16u * (j4 & 1u))) & 0xFFFFu;
    uint s7 = (aux >> (7u * j4)) & 127u;
    uint signs = s7 | ((popcount(s7) & 1u) << 7u);
    uchar4 g1 = as_type<uchar4>(sh_p[bp & 0xFFu]), g2 = as_type<uchar4>(sh_p[bp >> 8u]);
    w0 = signed_u8_pair_h2(g1.x, g1.y, db_u, signs, 0u);
    w1 = signed_u8_pair_h2(g1.z, g1.w, db_u, signs, 2u);
    w2 = signed_u8_pair_h2(g2.x, g2.y, db_u, signs, 4u);
    w3 = signed_u8_pair_h2(g2.z, g2.w, db_u, signs, 6u);
#elif SPEC_1 == 10u || SPEC_1 == 11u || SPEC_1 == 12u
    constexpr uint PB = (FMT == 10u) ? 18u : ((FMT == 11u) ? 10u : 2u);
    uint blk_idx = total_row * n_blk256 + b256;
    uint cb = blk_idx * 64u;
    device const uchar* pb8 = reinterpret_cast<device const uchar*>(params) + blk_idx * PB;
    float d = float(*reinterpret_cast<device const half*>(pb8)), db;
    uint g1_u, g2_u, signs;
    if (FMT == 10u) {
        uint scb = uint(pb8[10u + ib]), qh = uint(pb8[2u + ib]);
        db = d * (0.5f + float((j4 < 2u) ? (scb & 0xFu) : (scb >> 4u))) * 0.25f;
        uint gidx = ((codes[(cb + 4u * ib) >> 2u] >> (8u * j4)) & 0xFFu) | ((qh << (8u - 2u * j4)) & 0x300u);
        signs = (codes[(cb + 32u + 4u * ib) >> 2u] >> (8u * j4)) & 0xFFu;
        g1_u = tab[1672u + gidx];
        g2_u = tab[2696u + gidx];
    } else if (FMT == 11u) {
        uint scb = uint(pb8[2u + ib]);
        db = d * (0.5f + float((j4 < 2u) ? (scb & 0xFu) : (scb >> 4u))) * 0.25f;
        uint qv = (codes[((cb + 8u * ib) >> 2u) + (j4 >> 1u)] >> (16u * (j4 & 1u))) & 0xFFFFu;
        uint gidx = qv & 511u;
        uint s7 = qv >> 9u;
        signs = s7 | ((popcount(s7) & 1u) << 7u);
        g1_u = sh_p[gidx];
        g2_u = tab[1160u + gidx];
    } else {
        uint2 u2 = *reinterpret_cast<device const uint2*>(codes + ((cb + 8u * ib) >> 2u));
        db = d * (0.5f + float(u2.y >> 28u)) * 0.25f;
        uint gidx = (u2.x >> (8u * j4)) & 0xFFu;
        uint s7 = (u2.y >> (7u * j4)) & 127u;
        signs = s7 | ((popcount(s7) & 1u) << 7u);
        g1_u = sh_p[gidx];
        g2_u = sh_p[256u + gidx];
    }
    signed_u8_octet_reg(g1_u, g2_u, signs, db, w0, w1, w2, w3);
#elif SPEC_1 == 13u || SPEC_1 == 14u
    constexpr uint PB = (FMT == 13u) ? 18u : 24u;
    uint blk_idx = total_row * n_blk256 + b256;
    uint cb = blk_idx * 32u, pb = blk_idx * PB;
    uint qs_b = (codes[(cb + 4u * ib) >> 2u] >> (8u * j4)) & 0xFFu;
    float dl, dv;
    uint gidx;
    if (FMT == 13u) {
        float d = pr_h16_moe(params, pb);
        uint qh_ib = pr8_moe(params, pb + 2u + 2u * ib) | (pr8_moe(params, pb + 3u + 2u * ib) << 8u);
        dl = d * float(2u * ((qh_ib >> 12u) & 7u) + 1u);
        dv = ((qh_ib & 0x8000u) != 0u) ? -0.125f : 0.125f;
        gidx = qs_b | (((qh_ib >> (3u * j4)) & 7u) << 8u);
    } else {
        device const ushort* sc16 = reinterpret_cast<device const ushort*>(reinterpret_cast<device const uchar*>(params) + pb + 16u);
        uint sc0 = uint(sc16[0]), sc1 = uint(sc16[1]), sc2 = uint(sc16[2]), sc3 = uint(sc16[3]);
        uint d_bits = (sc0 >> 12u) | ((sc1 >> 8u) & 0x00F0u) | ((sc2 >> 4u) & 0x0F00u) | (sc3 & 0xF000u);
        float d = float(as_type<half2>(d_bits).x);
        uint sw = uint(sc16[ib >> 1u]);
        uint sh = 6u * (ib & 1u) + ((j4 < 2u) ? 0u : 3u);
        dl = d * float(2u * ((sw >> sh) & 7u) + 1u);
        uint qhb = pr8_moe(params, pb + 2u * ib + (j4 >> 1u));
        gidx = qs_b | (((j4 & 1u) == 0u) ? ((qhb << 8u) & 0x700u) : ((qhb << 4u) & 0x700u));
        uint sbit = ((j4 & 1u) == 0u) ? 0x08u : 0x80u;
        dv = ((qhb & sbit) != 0u) ? -0.125f : 0.125f;
    }
    char4 g1 = as_type<char4>(tab[4488u + gidx]), g2 = as_type<char4>(tab[6536u + gidx]);
    iq1_octet_reg(g1, g2, dl, dv, w0, w1, w2, w3);
#elif SPEC_1 >= 15u && SPEC_1 <= 19u
    constexpr uint PB = (FMT == 15u || FMT == 19u) ? 2u : ((FMT == 16u) ? 4u : ((FMT == 17u) ? 6u : 8u));
    uint blk32 = total_row * (K >> 5u) + b256 * 8u + ib;
    uint pb = blk32 * PB;
    float d = pr_h16_moe(params, pb);
    float m_val = (FMT == 15u) ? (-8.0f * d) : ((FMT == 17u) ? (-16.0f * d) : ((FMT == 19u) ? 0.0f : pr_h16_moe(params, pb + 2u)));
    uint qh = (FMT == 17u) ? (pr8_moe(params, pb+2u)|(pr8_moe(params, pb+3u)<<8u)|(pr8_moe(params, pb+4u)<<16u)|(pr8_moe(params, pb+5u)<<24u))
            : ((FMT == 18u) ? (pr8_moe(params, pb+4u)|(pr8_moe(params, pb+5u)<<8u)|(pr8_moe(params, pb+6u)<<16u)|(pr8_moe(params, pb+7u)<<24u)) : 0u);
    uint sh = (j4 >> 1u) * 4u;
    uint2 qw = (*reinterpret_cast<device const uint2*>(codes + blk32 * 4u + (j4 & 1u) * 2u) >> sh) & 0x0F0F0F0Fu;
    if (FMT == 19u) {
        w0 = half2(iq4_lut[qw.x & 15u] * d,         iq4_lut[(qw.x >> 8u) & 15u] * d);
        w1 = half2(iq4_lut[(qw.x >> 16u) & 15u] * d, iq4_lut[(qw.x >> 24u) & 15u] * d);
        w2 = half2(iq4_lut[qw.y & 15u] * d,         iq4_lut[(qw.y >> 8u) & 15u] * d);
        w3 = half2(iq4_lut[(qw.y >> 16u) & 15u] * d, iq4_lut[(qw.y >> 24u) & 15u] * d);
    } else {
        uint hbyte = (qh >> (j4 * 8u)) & 0xFFu;
        uchar4 u0 = as_type<uchar4>(qw.x), u1 = as_type<uchar4>(qw.y);
        w0 = half2(fma(float(uint(u0.x) | (((hbyte >> 0u) & 1u) << 4u)), d, m_val), fma(float(uint(u0.y) | (((hbyte >> 1u) & 1u) << 4u)), d, m_val));
        w1 = half2(fma(float(uint(u0.z) | (((hbyte >> 2u) & 1u) << 4u)), d, m_val), fma(float(uint(u0.w) | (((hbyte >> 3u) & 1u) << 4u)), d, m_val));
        w2 = half2(fma(float(uint(u1.x) | (((hbyte >> 4u) & 1u) << 4u)), d, m_val), fma(float(uint(u1.y) | (((hbyte >> 5u) & 1u) << 4u)), d, m_val));
        w3 = half2(fma(float(uint(u1.z) | (((hbyte >> 6u) & 1u) << 4u)), d, m_val), fma(float(uint(u1.w) | (((hbyte >> 7u) & 1u) << 4u)), d, m_val));
    }
#elif SPEC_1 == 20u || SPEC_1 == 21u
    uint co = total_row * (K >> 1u) + b256 * 128u + ib * 16u + j4 * 4u;
    uint4 wu = *reinterpret_cast<device const uint4*>(codes + co);
    if (FMT == 20u) {
        w0 = half2(as_type<float>((wu.x & 0xFFFFu) << 16u), as_type<float>(wu.x & 0xFFFF0000u));
        w1 = half2(as_type<float>((wu.y & 0xFFFFu) << 16u), as_type<float>(wu.y & 0xFFFF0000u));
        w2 = half2(as_type<float>((wu.z & 0xFFFFu) << 16u), as_type<float>(wu.z & 0xFFFF0000u));
        w3 = half2(as_type<float>((wu.w & 0xFFFFu) << 16u), as_type<float>(wu.w & 0xFFFF0000u));
    } else {
        w0 = as_type<half2>(wu.x);
        w1 = as_type<half2>(wu.y);
        w2 = as_type<half2>(wu.z);
        w3 = as_type<half2>(wu.w);
    }
#elif SPEC_1 == 23u
    uint blk32 = total_row * (K >> 5u) + b256 * 8u + ib;
    uint ex = pr8_moe(params, blk32);
    float d = as_type<float>((ex < 2u) ? (0x00200000u << ex) : ((ex - 1u) << 23u));
    uint sh = (j4 >> 1u) * 4u;
    uint2 qw = (*reinterpret_cast<device const uint2*>(codes + blk32 * 4u + (j4 & 1u) * 2u) >> sh) & 0x0F0F0F0Fu;
    w0 = half2(float2(e2m1_f(qw.x & 15u),          e2m1_f((qw.x >>  8u) & 15u)) * d);
    w1 = half2(float2(e2m1_f((qw.x >> 16u) & 15u), e2m1_f((qw.x >> 24u) & 15u)) * d);
    w2 = half2(float2(e2m1_f(qw.y & 15u),          e2m1_f((qw.y >>  8u) & 15u)) * d);
    w3 = half2(float2(e2m1_f((qw.y >> 16u) & 15u), e2m1_f((qw.y >> 24u) & 15u)) * d);
#else
    uint co = total_row * K + b256 * 256u + ib * 32u + j4 * 8u;
    w0 = half2(as_type<float>(codes[co + 0u]), as_type<float>(codes[co + 1u]));
    w1 = half2(as_type<float>(codes[co + 2u]), as_type<float>(codes[co + 3u]));
    w2 = half2(as_type<float>(codes[co + 4u]), as_type<float>(codes[co + 5u]));
    w3 = half2(as_type<float>(codes[co + 6u]), as_type<float>(codes[co + 7u]));
#endif
}

inline void load_b256_params(
    uint tid,
    uint eid,
    uint r_base,
    uint b256,
    uint M,
    uint K,
    device const uint* gate_params,
    device const uint* up_params,
    threadgroup uint* sh_p,
    threadgroup uint* sh_params
) {
    const uint n_blk32  = K >> 5u; // 32-element steps per row; K need not be a multiple of 256
    const uint n_blk256 = K >> 8u; // row stride of the 256-superblock formats (their K is a multiple of 256)
    bool is_up = (MODE == 4u) && (tid >= BM_OUT);
    device const uint* params = is_up ? up_params : gate_params;
    uint row_off = is_up ? (tid - BM_OUT) : tid;
    if (MOE_PRELOAD) {
        if (tid >= BM) { return; }
        uint row = r_base + row_off;
        uint row_u = tid * MOE_ROW_W;
        if (row >= M) {
            for (uint j = 0u; j < MOE_ROW_W; ++j) { sh_params[row_u + j] = 0u; }
            return;
        }
        uint blk = (eid * M + row) * n_blk256 + b256;
        uint base_byte = blk * MOE_PB;
        uint base_word = base_byte >> 2u;
        uint shf = (base_byte & 3u) * 8u;
        for (uint j = 0u; j < MOE_PU; ++j) {
            uint boff = shf + j * 32u;
            uint iw = base_word + (boff >> 5u);
            uint sh2 = boff & 31u;
            uint w = params[iw] >> sh2;
            if (sh2 != 0u && (j * 4u + 4u - (sh2 >> 3u)) < MOE_PB) {
                w |= params[iw + 1u] << (32u - sh2);
            }
            sh_params[row_u + j] = w;
        }
        float d;
        if (FMT == 14u) {
            uint w4 = sh_params[row_u + 4u];
            uint w5 = sh_params[row_u + 5u];
            uint sc0 = w4 & 0xFFFFu, sc1 = w4 >> 16u;
            uint sc2 = w5 & 0xFFFFu, sc3 = w5 >> 16u;
            uint d_bits = (sc0 >> 12u) | ((sc1 >> 8u) & 0x00F0u) | ((sc2 >> 4u) & 0x0F00u) | (sc3 & 0xF000u);
            d = float(as_type<half2>(d_bits).x);
        } else {
            d = float(as_type<half2>(sh_params[row_u] & 0xFFFFu).x);
        }
        sh_params[row_u + MOE_PU] = as_type<uint>(d);
        return;
    }
    if (FMT >= 4u && FMT != 5u) {
        // Formats >= 4 (except Q8_0 FMT==5) read params directly inside load_w32.
        return;
    }
    if (tid >= BM) { return; }
    uint row = r_base + row_off;
    if (row >= M) {
        sh_p[tid * 4u + 0u] = 0u;
        sh_p[tid * 4u + 1u] = 0u;
        sh_p[tid * 4u + 2u] = 0u;
        sh_p[tid * 4u + 3u] = 0u;
        return;
    }
    uint total_row = eid * M + row;
    if (FMT == 0u) {
        uint2 p2 = *reinterpret_cast<device const uint2*>(params + (total_row * n_blk256 + b256) * 2u);
        sh_p[tid * 4u + 0u] = p2.x;
        sh_p[tid * 4u + 1u] = p2.y;
    } else if (FMT == 5u) {
        // One f16 scale per 32 elems. Rows are `K / 32` scales long and `K` need not be a multiple of 256.
        device const ushort* ps = reinterpret_cast<device const ushort*>(params) + total_row * (K >> 5u) + b256 * 8u;
        uint n32 = min(8u, (K >> 5u) - b256 * 8u);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            uint lo = (2u * i < n32) ? uint(ps[2u * i]) : 0u;
            uint hi = (2u * i + 1u < n32) ? uint(ps[2u * i + 1u]) : 0u;
            sh_p[tid * 4u + i] = lo | (hi << 16u);
        }
    } else {
        *reinterpret_cast<threadgroup uint4*>(sh_p + tid * 4u) =
            *reinterpret_cast<device const uint4*>(params + (total_row * n_blk256 + b256) * 4u);
    }
}

inline void load_w32(
    uint tid,
    uint eid,
    uint r_base,
    uint b256,
    uint ib, // 0..7
    uint M,
    uint K,
    device const uint* gate_codes,
    device const uint* gate_params,
    device const uint* up_codes,
    device const uint* up_params,
    device const uint* tab,
    threadgroup const uint* sh_p,
    threadgroup const uchar* sh_ksigns,
    threadgroup const float* iq4_lut,
    threadgroup const uint* sh_params,
    threadgroup half2* sh_a
) {
    const uint n_blk32  = K >> 5u; // 32-element steps per row; K need not be a multiple of 256
    const uint n_blk256 = K >> 8u; // row stride of the 256-superblock formats (their K is a multiple of 256)
    // 4 threads per row -> R_PER_ITER = 64 for WG=256 (2 iters), 128 for WG=512 (1 iter!)
    constexpr uint R_PER_ITER = WG_MOE >> 2u;
    constexpr uint N_W_ITERS  = BM / R_PER_ITER;
    uint r_grp = tid >> 2u;
    uint j4    = tid & 3u; // 0..3

    #pragma unroll
    for (uint it = 0u; it < N_W_ITERS; ++it) {
        uint r_loc = r_grp + it * R_PER_ITER;
        bool is_up = (MODE == 4u) && (r_loc >= BM_OUT);
        device const uint* codes  = is_up ? up_codes  : gate_codes;
        device const uint* params = is_up ? up_params : gate_params;
        uint row = r_base + (is_up ? (r_loc - BM_OUT) : r_loc);
        uint dst_row = r_loc * STRIDE2;
        if (row >= M) {
            sh_a[dst_row + j4 * 4u + 0u] = half2(0.0h);
            sh_a[dst_row + j4 * 4u + 1u] = half2(0.0h);
            sh_a[dst_row + j4 * 4u + 2u] = half2(0.0h);
            sh_a[dst_row + j4 * 4u + 3u] = half2(0.0h);
            continue;
        }
        uint total_row = eid * M + row;

#if SPEC_1 == 0u
        uint u0 = sh_p[r_loc * 4u + 0u];
        uint u1 = sh_p[r_loc * 4u + 1u];
        float d = float(as_type<half2>(u0 & 0xFFFFu).x);
        uint ls = ((u1 >> (8u * (ib >> 1u) + 4u * (ib & 1u))) & 0xFu)
                | ((((u0 >> 16u) >> (2u * ib)) & 3u) << 4u);
        float dl = d * float(int(ls) - 32);
        uint vui = codes[(total_row * n_blk256 + b256) * 32u + ib * 4u + j4];
        uint nlo = vui & 0x0F0F0F0Fu;
        uint nhi = (vui >> 4u) & 0x0F0F0F0Fu;
        sh_a[dst_row + j4 * 2u + 0u]      = half2(float2(iq4_lut[nlo & 15u],         iq4_lut[(nlo >>  8u) & 15u]) * dl);
        sh_a[dst_row + j4 * 2u + 1u]      = half2(float2(iq4_lut[(nlo >> 16u) & 15u], iq4_lut[(nlo >> 24u) & 15u]) * dl);
        sh_a[dst_row + 8u + j4 * 2u + 0u] = half2(float2(iq4_lut[nhi & 15u],         iq4_lut[(nhi >>  8u) & 15u]) * dl);
        sh_a[dst_row + 8u + j4 * 2u + 1u] = half2(float2(iq4_lut[(nhi >> 16u) & 15u], iq4_lut[(nhi >> 24u) & 15u]) * dl);
#elif SPEC_1 == 1u
        float d    = sh16(sh_p, r_loc, 0u);
        float dmin = sh16(sh_p, r_loc, 2u);
        uint sc, mn;
        scale_min_k4_s(sh_p, r_loc, ib, 4u, sc, mn);
        float2 ds2 = float2(d * float(sc) * 0x1p24f);
        float2 dm2 = float2(-dmin * float(mn));
        uint cb   = (total_row * n_blk256 + b256) * 128u;
        uint qoff = ((cb + (ib >> 1u) * 32u) >> 2u) + j4 * 2u;
        uint sh   = (ib & 1u) * 4u;
        uint2 qw  = *reinterpret_cast<device const uint2*>(codes + qoff) >> sh;
        uint p0 = (qw.x & 0x000Fu) | ((qw.x & 0x0F00u) << 8u);
        uint p1 = ((qw.x >> 16u) & 0x000Fu) | (((qw.x >> 16u) & 0x0F00u) << 8u);
        uint p2 = (qw.y & 0x000Fu) | ((qw.y & 0x0F00u) << 8u);
        uint p3 = ((qw.y >> 16u) & 0x000Fu) | (((qw.y >> 16u) & 0x0F00u) << 8u);
        sh_a[dst_row + j4 * 4u + 0u] = half2(fma(float2(as_type<half2>(p0)), ds2, dm2));
        sh_a[dst_row + j4 * 4u + 1u] = half2(fma(float2(as_type<half2>(p1)), ds2, dm2));
        sh_a[dst_row + j4 * 4u + 2u] = half2(fma(float2(as_type<half2>(p2)), ds2, dm2));
        sh_a[dst_row + j4 * 4u + 3u] = half2(fma(float2(as_type<half2>(p3)), ds2, dm2));
#elif SPEC_1 == 2u
        float d    = sh16(sh_p, r_loc, 0u);
        float dmin = sh16(sh_p, r_loc, 2u);
        uint sc, mn;
        scale_min_k4_s(sh_p, r_loc, ib, 4u, sc, mn);
        float ds = d * float(sc);
        float dm = dmin * float(mn);
        uint cb   = (total_row * n_blk256 + b256) * 160u;
        uint qoff = ((cb + 32u + (ib >> 1u) * 32u) >> 2u) + j4 * 2u;
        uint hoff = (cb >> 2u) + j4 * 2u;
        uint sh   = (ib & 1u) * 4u;
        uint2 qw  = (*reinterpret_cast<device const uint2*>(codes + qoff) >> sh) & 0x0F0F0F0Fu;
        uint2 hw  = ((*reinterpret_cast<device const uint2*>(codes + hoff) >> ib) & 0x01010101u) << 4u;
        uchar4 u0 = as_type<uchar4>(qw.x | hw.x), u1 = as_type<uchar4>(qw.y | hw.y);
        sh_a[dst_row + j4 * 4u + 0u] = half2(fma(float2(u0.xy), ds, -dm));
        sh_a[dst_row + j4 * 4u + 1u] = half2(fma(float2(u0.zw), ds, -dm));
        sh_a[dst_row + j4 * 4u + 2u] = half2(fma(float2(u1.xy), ds, -dm));
        sh_a[dst_row + j4 * 4u + 3u] = half2(fma(float2(u1.zw), ds, -dm));
#elif SPEC_1 == 3u
        // FMT == 3 (NVFP4): ib (0..7) = q64*2 + half_b; each 32-weight half has 2 scales of 16 weights!
        uint q64    = ib >> 1u;
        uint half_b = ib & 1u;
        uint sb_in_64 = half_b * 2u + (j4 >> 1u);
        uint hsub     = j4 & 1u;
        uint dbyte = (sh_p[r_loc * 4u + q64] >> (sb_in_64 * 8u)) & 0xFFu;
        float d = ue4m3_half(dbyte);
        uint raw = codes[(total_row * n_blk256 + b256) * 32u + ib * 4u + j4];
        uint nlo = raw & 0x0F0F0F0Fu;
        uint nhi = (raw >> 4u) & 0x0F0F0F0Fu;
        uint sb_dst = dst_row + (j4 >> 1u) * 8u;
        sh_a[sb_dst + hsub * 2u + 0u]      = half2(float2(e2m1_f(nlo & 15u),         e2m1_f((nlo >>  8u) & 15u)) * d);
        sh_a[sb_dst + hsub * 2u + 1u]      = half2(float2(e2m1_f((nlo >> 16u) & 15u), e2m1_f((nlo >> 24u) & 15u)) * d);
        sh_a[sb_dst + 4u + hsub * 2u + 0u] = half2(float2(e2m1_f(nhi & 15u),         e2m1_f((nhi >>  8u) & 15u)) * d);
        sh_a[sb_dst + 4u + hsub * 2u + 1u] = half2(float2(e2m1_f((nhi >> 16u) & 15u), e2m1_f((nhi >> 24u) & 15u)) * d);
#elif SPEC_1 == 4u
        // FMT == 4 (Q6_K): 192B codes + 18B params per 256-elem superblock; j4 = 0..3 -> 8 elems/lane.
        uint n = (ib >> 2u) * 128u;
        uint r = ib & 3u;
        uint pb = (total_row * n_blk256 + b256) * 18u;
        float d = pr_h16_moe(params, pb + 16u);
        uint so = pb + (n >> 4u);
        float sc_half = d * pr_i8_moe(pr8_moe(params, so + 2u * r + (j4 >> 1u)));
        uint cb = (total_row * n_blk256 + b256) * 192u;
        uint qlo = ((cb + (n >> 1u) + (r & 1u) * 32u) >> 2u) + j4 * 2u;
        uint qho = ((cb + 128u + (n >> 2u)) >> 2u) + j4 * 2u;
        uint sh = (r >= 2u) ? 4u : 0u;
        uint bsh = 2u * r;
        uint w0 = ((codes[qlo] >> sh) & 0x0F0F0F0Fu) | (((codes[qho] >> bsh) & 0x03030303u) << 4u);
        uint w1 = ((codes[qlo + 1u] >> sh) & 0x0F0F0F0Fu) | (((codes[qho + 1u] >> bsh) & 0x03030303u) << 4u);
        uint dst = dst_row + j4 * 4u;
        sh_a[dst + 0u] = half2(float2(float(int(w0 & 63u) - 32),         float(int((w0 >>  8u) & 63u) - 32)) * sc_half);
        sh_a[dst + 1u] = half2(float2(float(int((w0 >> 16u) & 63u) - 32), float(int((w0 >> 24u) & 63u) - 32)) * sc_half);
        sh_a[dst + 2u] = half2(float2(float(int(w1 & 63u) - 32),         float(int((w1 >>  8u) & 63u) - 32)) * sc_half);
        sh_a[dst + 3u] = half2(float2(float(int((w1 >> 16u) & 63u) - 32), float(int((w1 >> 24u) & 63u) - 32)) * sc_half);
#elif SPEC_1 == 5u
        // FMT == 5 (Q8_0): 8 sub-blocks of 32 per 256 elems; 4 u32 f16 scales in sh_p[r_loc*4..+4].
        uint pw = sh_p[r_loc * 4u + (ib >> 1u)];
        half2 sp = as_type<half2>(pw);
        float d = float(((ib & 1u) != 0u) ? sp.y : sp.x);
        uint cb = total_row * (K >> 2u) + b256 * 64u + ib * 8u + j4 * 2u;
        char4 c0 = as_type<char4>(codes[cb]);
        char4 c1 = as_type<char4>(codes[cb + 1u]);
        uint dst = dst_row + j4 * 4u;
        sh_a[dst + 0u] = half2(float2(float(c0.x), float(c0.y)) * d);
        sh_a[dst + 1u] = half2(float2(float(c0.z), float(c0.w)) * d);
        sh_a[dst + 2u] = half2(float2(float(c1.x), float(c1.y)) * d);
        sh_a[dst + 3u] = half2(float2(float(c1.z), float(c1.w)) * d);
#elif SPEC_1 == 6u
        // FMT == 6 (IQ3_S): 64B codes + 46B params/block; 512-entry grid cached in sh_p[0..511] (zero global tab reads!).
        device const uchar* pb8 = reinterpret_cast<device const uchar*>(params) + (total_row * n_blk256 + b256) * 46u;
        float d = float(*reinterpret_cast<device const half*>(pb8));
        uint sc_b = uint(pb8[42u + (ib >> 1u)]);
        uint db_u = as_type<uint>(d * float(1 + 2 * int(((ib & 1u) == 0u) ? (sc_b & 0xFu) : (sc_b >> 4u))));
        uint qhb = uint(pb8[2u + ib]);
        uint cb = (total_row * n_blk256 + b256) * 64u;
        uint cw = codes[(cb + ib * 8u + j4 * 2u) >> 2u];
        uint b_pair = ((j4 & 1u) == 0u) ? (cw & 0xFFFFu) : (cw >> 16u);
        uint i1 = (b_pair & 0xFFu) | ((qhb << (8u - 2u * j4)) & 0x100u);
        uint i2 = (b_pair >> 8u)   | ((qhb << (7u - 2u * j4)) & 0x100u);
        uint signs = uint(pb8[10u + ib * 4u + j4]);
        uchar4 g1 = as_type<uchar4>(sh_p[i1]);
        uchar4 g2 = as_type<uchar4>(sh_p[i2]);
        uint dst = dst_row + j4 * 4u;
        sh_a[dst + 0u] = signed_u8_pair_h2(g1.x, g1.y, db_u, signs, 0u);
        sh_a[dst + 1u] = signed_u8_pair_h2(g1.z, g1.w, db_u, signs, 2u);
        sh_a[dst + 2u] = signed_u8_pair_h2(g2.x, g2.y, db_u, signs, 4u);
        sh_a[dst + 3u] = signed_u8_pair_h2(g2.z, g2.w, db_u, signs, 6u);
#elif SPEC_1 == 7u
        // FMT == 7 (Q3_K): 96B codes (hmask[32] + qs[64]) + 14B params (scales[12] + d[2]) per 256-elem block.
        uint pb = (total_row * n_blk256 + b256) * 14u;
        float d_all = pr_h16_moe(params, pb + 12u);
        uint sc0 = pr8_moe(params, pb) | (pr8_moe(params, pb+1u)<<8u) | (pr8_moe(params, pb+2u)<<16u) | (pr8_moe(params, pb+3u)<<24u);
        uint sc1 = pr8_moe(params, pb+4u) | (pr8_moe(params, pb+5u)<<8u) | (pr8_moe(params, pb+6u)<<16u) | (pr8_moe(params, pb+7u)<<24u);
        uint tmp = pr8_moe(params, pb+8u) | (pr8_moe(params, pb+9u)<<8u) | (pr8_moe(params, pb+10u)<<16u) | (pr8_moe(params, pb+11u)<<24u);
        uint km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
        uint aux[4] = {
            (sc0 & km2) | ((tmp & km1) << 4u),
            (sc1 & km2) | (((tmp >> 2u) & km1) << 4u),
            ((sc0 >> 4u) & km2) | (((tmp >> 4u) & km1) << 4u),
            ((sc1 >> 4u) & km2) | (((tmp >> 6u) & km1) << 4u)
        };
        uint is_idx = ib * 2u + (j4 >> 1u);
        float dl = d_all * float(int((aux[is_idx >> 2u] >> ((is_idx & 3u) * 8u)) & 0xFFu) - 32);
        uint cb = (total_row * n_blk256 + b256) * 96u;
        uint half_i = ib >> 2u;
        uint shift = (ib & 3u) * 2u;
        uint hb = (cb >> 2u) + j4 * 2u;
        uint qb = ((cb + 32u + half_i * 32u) >> 2u) + j4 * 2u;
        uint w0 = ((codes[qb]      >> shift) & 0x03030303u) | (((codes[hb]      >> ib) & 0x01010101u) << 2u);
        uint w1 = ((codes[qb + 1u] >> shift) & 0x03030303u) | (((codes[hb + 1u] >> ib) & 0x01010101u) << 2u);
        uint dst = dst_row + j4 * 4u;
        sh_a[dst + 0u] = half2(float2(float(int(w0 & 7u) - 4),         float(int((w0 >>  8u) & 7u) - 4)) * dl);
        sh_a[dst + 1u] = half2(float2(float(int((w0 >> 16u) & 7u) - 4), float(int((w0 >> 24u) & 7u) - 4)) * dl);
        sh_a[dst + 2u] = half2(float2(float(int(w1 & 7u) - 4),         float(int((w1 >>  8u) & 7u) - 4)) * dl);
        sh_a[dst + 3u] = half2(float2(float(int((w1 >> 16u) & 7u) - 4), float(int((w1 >> 24u) & 7u) - 4)) * dl);
#elif SPEC_1 == 8u
        // FMT == 8 (Q2_K): 64B codes + 20B params per 256-elem block.
        uint pb = (total_row * n_blk256 + b256) * 20u;
        float d = pr_h16_moe(params, pb + 16u), dmin = pr_h16_moe(params, pb + 18u);
        uint sc = pr8_moe(params, pb + ib * 2u + (j4 >> 1u));
        float dl = d * float(sc & 15u), ml = dmin * float(sc >> 4u);
        uint cb = (total_row * n_blk256 + b256) * 64u;
        uint qo = ((cb + (ib >> 2u) * 32u) >> 2u) + j4 * 2u;
        uint sh = (ib & 3u) * 2u;
        uint w0 = (codes[qo]      >> sh) & 0x03030303u;
        uint w1 = (codes[qo + 1u] >> sh) & 0x03030303u;
        uint dst = dst_row + j4 * 4u;
        sh_a[dst + 0u] = half2(fma(float2(float(w0 & 3u),         float((w0 >>  8u) & 3u)), dl, -ml));
        sh_a[dst + 1u] = half2(fma(float2(float((w0 >> 16u) & 3u), float((w0 >> 24u) & 3u)), dl, -ml));
        sh_a[dst + 2u] = half2(fma(float2(float(w1 & 3u),         float((w1 >>  8u) & 3u)), dl, -ml));
        sh_a[dst + 3u] = half2(fma(float2(float((w1 >> 16u) & 3u), float((w1 >> 24u) & 3u)), dl, -ml));
#elif SPEC_1 == 9u
        // FMT == 9 (IQ3_XXS): 96B codes + 2B params/block; grid in sh_p[0..255], ksigns in sh_ksigns[0..127]!
        uint blk_idx = total_row * n_blk256 + b256;
        uint cb = blk_idx * 96u;
        uint aux = codes[(cb + 64u + 4u * ib) >> 2u];
        float d = float(*reinterpret_cast<device const half*>(reinterpret_cast<device const uchar*>(params) + blk_idx * 2u));
        uint db_u = as_type<uint>(d * (0.5f + float(aux >> 28u)) * 0.5f);
        uint bp = (codes[((cb + 8u * ib) >> 2u) + (j4 >> 1u)] >> (16u * (j4 & 1u))) & 0xFFFFu;
        uint s7 = (aux >> (7u * j4)) & 127u;
#if SPEC_2 == 8u
        uint signs = s7 | ((popcount(s7) & 1u) << 7u);
#else
        uint signs = uint(sh_ksigns[s7]);
#endif
        uchar4 g1 = as_type<uchar4>(sh_p[bp & 0xFFu]), g2 = as_type<uchar4>(sh_p[bp >> 8u]);
        uint dst = dst_row + j4 * 4u;
        sh_a[dst + 0u] = signed_u8_pair_h2(g1.x, g1.y, db_u, signs, 0u);
        sh_a[dst + 1u] = signed_u8_pair_h2(g1.z, g1.w, db_u, signs, 2u);
        sh_a[dst + 2u] = signed_u8_pair_h2(g2.x, g2.y, db_u, signs, 4u);
        sh_a[dst + 3u] = signed_u8_pair_h2(g2.z, g2.w, db_u, signs, 6u);
#elif SPEC_1 == 10u || SPEC_1 == 11u || SPEC_1 == 12u
        // FMT == 10 (IQ2_S), 11 (IQ2_XS: GL in sh_p[0..511]), 12 (IQ2_XXS: GL+GH in sh_p[0..511])
        uint row_u = r_loc * MOE_ROW_W;
        float d = as_type<float>(sh_params[row_u + MOE_PU]);
        uint blk_idx = total_row * n_blk256 + b256;
        uint cb = blk_idx * 64u;
        float db;
        uint g1_u, g2_u, signs;
        if (FMT == 10u) {
            uint scb = shb(sh_params, row_u, 10u + ib);
            uint qh  = shb(sh_params, row_u, 2u + ib);
            db = d * (0.5f + float((j4 < 2u) ? (scb & 0xFu) : (scb >> 4u))) * 0.25f;
            uint gidx = ((codes[(cb + 4u * ib) >> 2u] >> (8u * j4)) & 0xFFu) | ((qh << (8u - 2u * j4)) & 0x300u);
            signs = (codes[(cb + 32u + 4u * ib) >> 2u] >> (8u * j4)) & 0xFFu;
            g1_u = tab[1672u + gidx];
            g2_u = tab[2696u + gidx];
        } else if (FMT == 11u) {
            uint scb = shb(sh_params, row_u, 2u + ib);
            db = d * (0.5f + float((j4 < 2u) ? (scb & 0xFu) : (scb >> 4u))) * 0.25f;
            uint qv = (codes[((cb + 8u * ib) >> 2u) + (j4 >> 1u)] >> (16u * (j4 & 1u))) & 0xFFFFu;
            uint gidx = qv & 511u;
            uint s7 = qv >> 9u;
#if SPEC_2 == 8u
            signs = s7 | ((popcount(s7) & 1u) << 7u);
#else
            signs = uint(sh_ksigns[s7]);
#endif
            g1_u = sh_p[gidx];
            g2_u = tab[1160u + gidx];
        } else {
            uint2 u2 = *reinterpret_cast<device const uint2*>(codes + ((cb + 8u * ib) >> 2u));
            db = d * (0.5f + float(u2.y >> 28u)) * 0.25f;
            uint gidx = (u2.x >> (8u * j4)) & 0xFFu;
            uint s7 = (u2.y >> (7u * j4)) & 127u;
#if SPEC_2 == 8u
            signs = s7 | ((popcount(s7) & 1u) << 7u);
#else
            signs = uint(sh_ksigns[s7]);
#endif
            g1_u = sh_p[gidx];
            g2_u = sh_p[256u + gidx];
        }
        uint dst = dst_row + j4 * 4u;
        signed_u8_octet_h2(g1_u, g2_u, signs, db, sh_a + dst);
#elif SPEC_1 == 13u || SPEC_1 == 14u
        // FMT == 13 (IQ1_S), 14 (IQ1_M)
        uint row_u = r_loc * MOE_ROW_W;
        float d = as_type<float>(sh_params[row_u + MOE_PU]);
        uint blk_idx = total_row * n_blk256 + b256;
        uint cb = blk_idx * 32u;
        uint qs_b = (codes[(cb + 4u * ib) >> 2u] >> (8u * j4)) & 0xFFu;
        float dl, dv;
        uint gidx;
        if (FMT == 13u) {
            uint qh_ib = shb(sh_params, row_u, 2u + 2u * ib) | (shb(sh_params, row_u, 3u + 2u * ib) << 8u);
            dl = d * float(2u * ((qh_ib >> 12u) & 7u) + 1u);
            dv = ((qh_ib & 0x8000u) != 0u) ? -0.125f : 0.125f;
            gidx = qs_b | (((qh_ib >> (3u * j4)) & 7u) << 8u);
        } else {
            uint w4 = sh_params[row_u + 4u];
            uint w5 = sh_params[row_u + 5u];
            uint sc0 = w4 & 0xFFFFu, sc1 = w4 >> 16u;
            uint sc2 = w5 & 0xFFFFu, sc3 = w5 >> 16u;
            uint sw = ((ib >> 1u) == 0u) ? sc0 : (((ib >> 1u) == 1u) ? sc1 : (((ib >> 1u) == 2u) ? sc2 : sc3));
            uint sh = 6u * (ib & 1u) + ((j4 < 2u) ? 0u : 3u);
            dl = d * float(2u * ((sw >> sh) & 7u) + 1u);
            uint qhb = shb(sh_params, row_u, 2u * ib + (j4 >> 1u));
            gidx = qs_b | (((j4 & 1u) == 0u) ? ((qhb << 8u) & 0x700u) : ((qhb << 4u) & 0x700u));
            uint sbit = ((j4 & 1u) == 0u) ? 0x08u : 0x80u;
            dv = ((qhb & sbit) != 0u) ? -0.125f : 0.125f;
        }
        char4 g1 = as_type<char4>(tab[4488u + gidx]);
        char4 g2 = as_type<char4>(tab[6536u + gidx]);
        uint dst = dst_row + j4 * 4u;
        iq1_octet_h2(g1, g2, dl, dv, sh_a + dst);
#elif SPEC_1 >= 15u && SPEC_1 <= 19u
        // FMT == 15 (Q4_0), 16 (Q4_1), 17 (Q5_0), 18 (Q5_1), 19 (IQ4_NL): 8 x 32-elem blocks per 256.
        constexpr uint PB = (FMT == 15u || FMT == 19u) ? 2u : ((FMT == 16u) ? 4u : ((FMT == 17u) ? 6u : 8u));
        uint blk32 = total_row * (K >> 5u) + b256 * 8u + ib;
        uint pb = blk32 * PB;
        float d = pr_h16_moe(params, pb);
        float m_val = (FMT == 15u) ? (-8.0f * d) : ((FMT == 17u) ? (-16.0f * d) : ((FMT == 19u) ? 0.0f : pr_h16_moe(params, pb + 2u)));
        uint qh = (FMT == 17u) ? (pr8_moe(params, pb+2u)|(pr8_moe(params, pb+3u)<<8u)|(pr8_moe(params, pb+4u)<<16u)|(pr8_moe(params, pb+5u)<<24u))
                : ((FMT == 18u) ? (pr8_moe(params, pb+4u)|(pr8_moe(params, pb+5u)<<8u)|(pr8_moe(params, pb+6u)<<16u)|(pr8_moe(params, pb+7u)<<24u)) : 0u);
        uint sh = (j4 >> 1u) * 4u;
        uint2 qw = (*reinterpret_cast<device const uint2*>(codes + blk32 * 4u + (j4 & 1u) * 2u) >> sh) & 0x0F0F0F0Fu;
        uint dst = dst_row + j4 * 4u;
        if (FMT == 19u) {
            sh_a[dst + 0u] = half2(iq4_lut[qw.x & 15u] * d,         iq4_lut[(qw.x >> 8u) & 15u] * d);
            sh_a[dst + 1u] = half2(iq4_lut[(qw.x >> 16u) & 15u] * d, iq4_lut[(qw.x >> 24u) & 15u] * d);
            sh_a[dst + 2u] = half2(iq4_lut[qw.y & 15u] * d,         iq4_lut[(qw.y >> 8u) & 15u] * d);
            sh_a[dst + 3u] = half2(iq4_lut[(qw.y >> 16u) & 15u] * d, iq4_lut[(qw.y >> 24u) & 15u] * d);
        } else {
            uint e0 = j4 * 8u;
            uint hbyte = (qh >> e0) & 0xFFu;
            uchar4 u0 = as_type<uchar4>(qw.x), u1 = as_type<uchar4>(qw.y);
            float f0 = float(uint(u0.x) | (((hbyte >> 0u) & 1u) << 4u));
            float f1 = float(uint(u0.y) | (((hbyte >> 1u) & 1u) << 4u));
            float f2 = float(uint(u0.z) | (((hbyte >> 2u) & 1u) << 4u));
            float f3 = float(uint(u0.w) | (((hbyte >> 3u) & 1u) << 4u));
            float f4 = float(uint(u1.x) | (((hbyte >> 4u) & 1u) << 4u));
            float f5 = float(uint(u1.y) | (((hbyte >> 5u) & 1u) << 4u));
            float f6 = float(uint(u1.z) | (((hbyte >> 6u) & 1u) << 4u));
            float f7 = float(uint(u1.w) | (((hbyte >> 7u) & 1u) << 4u));
            sh_a[dst + 0u] = half2(fma(f0, d, m_val), fma(f1, d, m_val));
            sh_a[dst + 1u] = half2(fma(f2, d, m_val), fma(f3, d, m_val));
            sh_a[dst + 2u] = half2(fma(f4, d, m_val), fma(f5, d, m_val));
            sh_a[dst + 3u] = half2(fma(f6, d, m_val), fma(f7, d, m_val));
        }
#elif SPEC_1 == 20u || SPEC_1 == 21u
        // FMT == 20 (BF16), 21 (F16): 256 elems = 128 u32 words per b256; ib*16 + j4*4 u32 words (8 elems).
        uint co = total_row * (K >> 1u) + b256 * 128u + ib * 16u + j4 * 4u;
        uint4 wu = *reinterpret_cast<device const uint4*>(codes + co);
        uint dst = dst_row + j4 * 4u;
        if (FMT == 20u) {
            sh_a[dst + 0u] = half2(as_type<float>((wu.x & 0xFFFFu) << 16u), as_type<float>(wu.x & 0xFFFF0000u));
            sh_a[dst + 1u] = half2(as_type<float>((wu.y & 0xFFFFu) << 16u), as_type<float>(wu.y & 0xFFFF0000u));
            sh_a[dst + 2u] = half2(as_type<float>((wu.z & 0xFFFFu) << 16u), as_type<float>(wu.z & 0xFFFF0000u));
            sh_a[dst + 3u] = half2(as_type<float>((wu.w & 0xFFFFu) << 16u), as_type<float>(wu.w & 0xFFFF0000u));
        } else {
            sh_a[dst + 0u] = as_type<half2>(wu.x);
            sh_a[dst + 1u] = as_type<half2>(wu.y);
            sh_a[dst + 2u] = as_type<half2>(wu.z);
            sh_a[dst + 3u] = as_type<half2>(wu.w);
        }
#elif SPEC_1 == 23u
        // FMT == 23 (MXFP4): 8 x 32-elem blocks per 256 (1B E8M0 scale + 16B E2M1 nibbles).
        uint blk32 = total_row * (K >> 5u) + b256 * 8u + ib;
        uint ex = pr8_moe(params, blk32);
        float d = as_type<float>((ex < 2u) ? (0x00200000u << ex) : ((ex - 1u) << 23u));
        uint sh = (j4 >> 1u) * 4u;
        uint2 qw = (*reinterpret_cast<device const uint2*>(codes + blk32 * 4u + (j4 & 1u) * 2u) >> sh) & 0x0F0F0F0Fu;
        uint dst = dst_row + j4 * 4u;
        sh_a[dst + 0u] = half2(float2(e2m1_f(qw.x & 15u),          e2m1_f((qw.x >>  8u) & 15u)) * d);
        sh_a[dst + 1u] = half2(float2(e2m1_f((qw.x >> 16u) & 15u), e2m1_f((qw.x >> 24u) & 15u)) * d);
        sh_a[dst + 2u] = half2(float2(e2m1_f(qw.y & 15u),          e2m1_f((qw.y >>  8u) & 15u)) * d);
        sh_a[dst + 3u] = half2(float2(e2m1_f((qw.y >> 16u) & 15u), e2m1_f((qw.y >> 24u) & 15u)) * d);
#else
        // FMT == 22 (F32): 256 elems = 256 u32 words per b256; ib*32 + j4*8 u32 words (8 floats).
        uint co = total_row * K + b256 * 256u + ib * 32u + j4 * 8u;
        uint dst = dst_row + j4 * 4u;
        sh_a[dst + 0u] = half2(as_type<float>(codes[co + 0u]), as_type<float>(codes[co + 1u]));
        sh_a[dst + 1u] = half2(as_type<float>(codes[co + 2u]), as_type<float>(codes[co + 3u]));
        sh_a[dst + 2u] = half2(as_type<float>(codes[co + 4u]), as_type<float>(codes[co + 5u]));
        sh_a[dst + 3u] = half2(as_type<float>(codes[co + 6u]), as_type<float>(codes[co + 7u]));
#endif
    }
}

inline void load_x32(
    uint tid,
    uint start_idx,
    uint cnt,
    uint cnt_pad8,
    uint k0,
    uint K,
    uint k_exp,
    device const uint* xu,
    threadgroup const uint* sh_tok_or_slot,
    threadgroup const float* sh_inv_xsc,
    threadgroup half2* sh_b
) {
    constexpr uint X_ROWS_PER_ITER = WG_MOE >> 4u; // 16 for WG=256, 32 for WG=512 (exact 2 iters!)
    uint row_g  = tid >> 4u;
    uint lane16 = tid & 15u; // 16 half2s = 32 halfs = 64B coalesced!
    #pragma unroll
    for (uint n_loc = row_g; n_loc < BN; n_loc += X_ROWS_PER_ITER) {
        if (n_loc >= cnt_pad8) { break; }
        uint dst = n_loc * STRIDE2;
        if (n_loc >= cnt) {
            sh_b[dst + lane16] = half2(0.0h);
            continue;
        }
        uint row_idx = (MODE < 2u || MODE == 4u) ? (sh_tok_or_slot[n_loc] / k_exp) : (start_idx + n_loc);
        uint base_u = (row_idx * K + k0) >> 1u;
        uint u = xu[base_u + lane16];
        if (MODE == 2u || MODE == 3u) {
            float inv_sc = sh_inv_xsc[n_loc];
            sh_b[dst + lane16] = half2(
                float2(as_type<float>((u & 0xFFFFu) << 16u), as_type<float>(u & 0xFFFF0000u)) * inv_sc
            );
        } else {
            sh_b[dst + lane16] = as_type<half2>(u);
        }
    }
}

inline ushort pack_bf16_rne(float v) {
    uint u0 = as_type<uint>(v);
    return ushort((u0 + 0x7FFFu + ((u0 >> 16u) & 1u)) >> 16u);
}

#if HAS_MPP_MATMUL && !USE_M5_NAX && (SPEC_2 == 32u || SPEC_2 == 64u) && (SPEC_0 == 2u || SPEC_0 == 4u) && SPEC_4 == 0u && SPEC_1 != 3u
inline void stage_sg1_w32(
    uint lane,
    uint eid,
    uint sg_r_base,
    uint step,
    uint M,
    uint K,
    device const uint* my_codes,
    device const uint* my_params,
    device const uint* tab,
    threadgroup const uint* sh_p,
    threadgroup const uchar* sh_ksigns,
    threadgroup const float* iq4_lut,
    threadgroup half2* dst_h2
) {
    const uint n_blk32  = K >> 5u; // 32-element steps per row; K need not be a multiple of 256
    const uint n_blk256 = K >> 8u; // row stride of the 256-superblock formats (their K is a multiple of 256)
    uint r_in8 = lane >> 2u;
    uint j4    = lane & 3u;
    uint b256  = step >> 3u;
    uint ib    = step & 7u;
    #pragma unroll
    for (uint q = 0u; q < 4u; ++q) {
        uint c_loc = q * 8u + r_in8;
        uint row   = sg_r_base + c_loc;
        #if SPEC_1 == 0u
        uint dst   = c_loc * 16u + j4 * 2u;
        if (row >= M) {
            dst_h2[dst + 0u] = half2(0.0h); dst_h2[dst + 1u] = half2(0.0h);
            dst_h2[dst + 8u] = half2(0.0h); dst_h2[dst + 9u] = half2(0.0h);
        } else {
            half2 w0, w1, w2, w3;
            decode_w8_direct(eid * M + row, b256, ib, j4, K, my_codes, my_params, tab, sh_p, sh_ksigns, iq4_lut, w0, w1, w2, w3);
            dst_h2[dst + 0u] = w0; dst_h2[dst + 1u] = w1;
            dst_h2[dst + 8u] = w2; dst_h2[dst + 9u] = w3;
        }
        #else
        uint dst   = c_loc * 16u + j4 * 4u;
        if (row >= M) {
            dst_h2[dst + 0u] = half2(0.0h); dst_h2[dst + 1u] = half2(0.0h);
            dst_h2[dst + 2u] = half2(0.0h); dst_h2[dst + 3u] = half2(0.0h);
        } else {
            half2 w0, w1, w2, w3;
            decode_w8_direct(eid * M + row, b256, ib, j4, K, my_codes, my_params, tab, sh_p, sh_ksigns, iq4_lut, w0, w1, w2, w3);
            dst_h2[dst + 0u] = w0; dst_h2[dst + 1u] = w1;
            dst_h2[dst + 2u] = w2; dst_h2[dst + 3u] = w3;
        }
        #endif
    }
}

template <uint TROWS>
inline void run_sg1_mpp_pass(
    uint lane,
    uint sg,
    uint eid,
    uint logical_eid,
    uint start_idx,
    uint cnt,
    uint pass_r_base,
    uint K,
    constant Pc& pc,
    device const uint* codes,
    device const uint* params,
    device const uint* up_codes,
    device const uint* up_params,
    device const uint* xu,
    device const float* af,
    device float* of,
    device void* out_raw,
    device const float* ws,
    device const uint* tab,
    threadgroup half2* sh_a,
    threadgroup const uint* sh_p,
    threadgroup const uchar* sh_ksigns,
    threadgroup const float* iq4_lut,
    threadgroup const uint* sh_tok_or_slot
) {
    const uint n_blk32  = K >> 5u; // 32-element steps per row; K need not be a multiple of 256
    const uint n_blk256 = K >> 8u; // row stride of the 256-superblock formats (their K is a multiple of 256)
    bool is_up = (MODE == 4u) && (sg == 1u);
    uint sg_r_base = pass_r_base + ((MODE == 4u) ? 0u : (sg * 32u));
    device const uint* my_codes  = is_up ? up_codes  : codes;
    device const uint* my_params = is_up ? up_params : params;

    threadgroup half*  my_stage = reinterpret_cast<threadgroup half*>(sh_a) + sg * 2048u;
    threadgroup half2* my_h2_0  = reinterpret_cast<threadgroup half2*>(my_stage);
    threadgroup half2* my_h2_1  = reinterpret_cast<threadgroup half2*>(my_stage + 1024u);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        int(TROWS), 32, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt0(
        my_stage, dextents<int32_t, 2>{32, 32}, array<int32_t, 2>{1, 32}
    );
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt1(
        my_stage + 1024u, dextents<int32_t, 2>{32, 32}, array<int32_t, 2>{1, 32}
    );
    auto b0 = bt0.template slice<32, 32>(0, 0);
    auto b1 = bt1.template slice<32, 32>(0, 0);

#if SPEC_0 == 4u
    device half* x_in = reinterpret_cast<device half*>(const_cast<device uint*>(xu)) + ulong(start_idx) * ulong(pc.K);
#else
    device bfloat* x_in = reinterpret_cast<device bfloat*>(const_cast<device uint*>(xu)) + ulong(start_idx) * ulong(pc.K);
#endif
    auto a = tensor(x_in, dextents<int32_t, 2>{int(pc.K), int(TROWS)}, array<int32_t, 2>{1, int(pc.K)});
    auto a0_proto = a.template slice<32, int(TROWS)>(0, 0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(a0_proto), decltype(b0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        cT[i] = 0.0f;
    }

    uint total_steps = K >> 5u;
    if (total_steps == 0u) { return; }
    stage_sg1_w32(lane, eid, sg_r_base, 0u, pc.M, K, my_codes, my_params, tab, sh_p, sh_ksigns, iq4_lut, my_h2_0);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 0u; s < total_steps; ++s) {
        auto a_slice = a.template slice<32, int(TROWS)>(int(s * 32u), 0);
        if ((s & 1u) == 0u) {
            op.run(a_slice, b0, cT);
        } else {
            op.run(a_slice, b1, cT);
        }
        if (s + 1u < total_steps) {
            threadgroup half2* nxt_h2 = ((s & 1u) == 0u) ? my_h2_1 : my_h2_0;
            stage_sg1_w32(lane, eid, sg_r_base, s + 1u, pc.M, K, my_codes, my_params, tab, sh_p, sh_ksigns, iq4_lut, nxt_h2);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    float e_ws = (FMT == 3u) ? ws[logical_eid] : 1.0f;
#if SPEC_0 == 4u
    simdgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup half* sh_gate_h = reinterpret_cast<threadgroup half*>(sh_a);
    if (sg == 0u) {
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto coords = cT.get_multidimensional_index(i);
                uint loc_row = uint(coords[0]);
                uint n_loc   = uint(coords[1]);
                if (n_loc < cnt && (pass_r_base + loc_row) < pc.M) {
                    sh_gate_h[n_loc * 32u + loc_row] = half(clamp(cT[i] * e_ws, -65504.0f, 65504.0f));
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 1u) {
        device ushort* ob = reinterpret_cast<device ushort*>(out_raw);
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto coords = cT.get_multidimensional_index(i);
                uint loc_row = uint(coords[0]);
                uint n_loc   = uint(coords[1]);
                uint row     = pass_r_base + loc_row;
                if (n_loc < cnt && row < pc.M) {
                    float u_v = cT[i] * e_ws;
                    float g_v = float(sh_gate_h[n_loc * 32u + loc_row]);
                    ob[(start_idx + n_loc) * pc.M + row] = pack_bf16_rne((g_v / (1.0f + exp(-g_v))) * u_v);
                }
            }
        }
    }
#else
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device half* oh = reinterpret_cast<device half*>(out_raw);
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coords = cT.get_multidimensional_index(i);
            uint loc_row = uint(coords[0]);
            uint n_loc   = uint(coords[1]);
            uint row     = sg_r_base + loc_row;
            if (n_loc < cnt && row < pc.M) {
                uint sidx = start_idx + n_loc;
                float val = cT[i] * e_ws * af[sh_tok_or_slot[n_loc]];
                if (OUT_F16 == 0u) {
                    of[sidx * pc.M + row] = val;
                } else {
                    oh[sidx * pc.M + row] = half(clamp(val, -65504.0f, 65504.0f));
                }
            }
        }
    }
#endif
}

#if SPEC_2 == 64u
template <uint TROWS1>
inline void run_sg1_mpp_pair(
    uint lane,
    uint sg,
    uint eid,
    uint logical_eid,
    uint start_idx,
    uint cnt,
    uint pass_r_base,
    uint K,
    constant Pc& pc,
    device const uint* codes,
    device const uint* params,
    device const uint* up_codes,
    device const uint* up_params,
    device const uint* xu,
    device const float* af,
    device float* of,
    device void* out_raw,
    device const float* ws,
    device const uint* tab,
    threadgroup half2* sh_a,
    threadgroup const uint* sh_p,
    threadgroup const uchar* sh_ksigns,
    threadgroup const float* iq4_lut,
    threadgroup const uint* sh_tok_or_slot
) {
    const uint n_blk32  = K >> 5u; // 32-element steps per row; K need not be a multiple of 256
    const uint n_blk256 = K >> 8u; // row stride of the 256-superblock formats (their K is a multiple of 256)
    bool is_up = (MODE == 4u) && (sg == 1u);
    uint sg_r_base = pass_r_base + ((MODE == 4u) ? 0u : (sg * 32u));
    device const uint* my_codes  = is_up ? up_codes  : codes;
    device const uint* my_params = is_up ? up_params : params;

    threadgroup half*  my_stage = reinterpret_cast<threadgroup half*>(sh_a) + sg * 2048u;
    threadgroup half2* my_h2_0  = reinterpret_cast<threadgroup half2*>(my_stage);
    threadgroup half2* my_h2_1  = reinterpret_cast<threadgroup half2*>(my_stage + 1024u);

    constexpr auto desc0 = mpp::tensor_ops::matmul2d_descriptor(
        32, 32, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    constexpr auto desc1 = mpp::tensor_ops::matmul2d_descriptor(
        int(TROWS1), 32, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc0, execution_simdgroup> op0;
    mpp::tensor_ops::matmul2d<desc1, execution_simdgroup> op1;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt0(
        my_stage, dextents<int32_t, 2>{32, 32}, array<int32_t, 2>{1, 32}
    );
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt1(
        my_stage + 1024u, dextents<int32_t, 2>{32, 32}, array<int32_t, 2>{1, 32}
    );
    auto b0 = bt0.template slice<32, 32>(0, 0);
    auto b1 = bt1.template slice<32, 32>(0, 0);

#if SPEC_0 == 4u
    device half* x_in0 = reinterpret_cast<device half*>(const_cast<device uint*>(xu)) + ulong(start_idx) * ulong(pc.K);
    device half* x_in1 = x_in0 + 32ul * ulong(pc.K);
#else
    device bfloat* x_in0 = reinterpret_cast<device bfloat*>(const_cast<device uint*>(xu)) + ulong(start_idx) * ulong(pc.K);
    device bfloat* x_in1 = x_in0 + 32ul * ulong(pc.K);
#endif
    auto a0 = tensor(x_in0, dextents<int32_t, 2>{int(pc.K), 32}, array<int32_t, 2>{1, int(pc.K)});
    auto a1 = tensor(x_in1, dextents<int32_t, 2>{int(pc.K), int(TROWS1)}, array<int32_t, 2>{1, int(pc.K)});
    auto a0_p = a0.template slice<32, 32>(0, 0);
    auto a1_p = a1.template slice<32, int(TROWS1)>(0, 0);
    auto cT0 = op0.template get_destination_cooperative_tensor<decltype(a0_p), decltype(b0), float>();
    auto cT1 = op1.template get_destination_cooperative_tensor<decltype(a1_p), decltype(b0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT0.get_capacity(); ++i) { cT0[i] = 0.0f; }
    #pragma unroll
    for (uint16_t i = 0; i < cT1.get_capacity(); ++i) { cT1[i] = 0.0f; }

    uint total_steps = K >> 5u;
    if (total_steps == 0u) { return; }
    stage_sg1_w32(lane, eid, sg_r_base, 0u, pc.M, K, my_codes, my_params, tab, sh_p, sh_ksigns, iq4_lut, my_h2_0);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 0u; s < total_steps; ++s) {
        auto s0 = a0.template slice<32, 32>(int(s * 32u), 0);
        auto s1 = a1.template slice<32, int(TROWS1)>(int(s * 32u), 0);
        if ((s & 1u) == 0u) {
            op0.run(s0, b0, cT0);
            op1.run(s1, b0, cT1);
        } else {
            op0.run(s0, b1, cT0);
            op1.run(s1, b1, cT1);
        }
        if (s + 1u < total_steps) {
            threadgroup half2* nxt_h2 = ((s & 1u) == 0u) ? my_h2_1 : my_h2_0;
            stage_sg1_w32(lane, eid, sg_r_base, s + 1u, pc.M, K, my_codes, my_params, tab, sh_p, sh_ksigns, iq4_lut, nxt_h2);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    float e_ws = (FMT == 3u) ? ws[logical_eid] : 1.0f;
#if SPEC_0 == 4u
    simdgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup half* sh_gate_h = reinterpret_cast<threadgroup half*>(sh_a);
    device ushort* ob = reinterpret_cast<device ushort*>(out_raw);
    if (sg == 0u) {
        #pragma unroll
        for (uint16_t i = 0; i < cT0.get_capacity(); ++i) {
            if (cT0.is_valid_element(i)) {
                auto coords = cT0.get_multidimensional_index(i);
                uint loc_row = uint(coords[0]), n_loc = uint(coords[1]);
                if (n_loc < 32u && (pass_r_base + loc_row) < pc.M) {
                    sh_gate_h[n_loc * 32u + loc_row] = half(clamp(cT0[i] * e_ws, -65504.0f, 65504.0f));
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 1u) {
        #pragma unroll
        for (uint16_t i = 0; i < cT0.get_capacity(); ++i) {
            if (cT0.is_valid_element(i)) {
                auto coords = cT0.get_multidimensional_index(i);
                uint loc_row = uint(coords[0]), n_loc = uint(coords[1]);
                uint row = pass_r_base + loc_row;
                if (n_loc < 32u && row < pc.M) {
                    float u_v = cT0[i] * e_ws;
                    float g_v = float(sh_gate_h[n_loc * 32u + loc_row]);
                    ob[(start_idx + n_loc) * pc.M + row] = pack_bf16_rne((g_v / (1.0f + exp(-g_v))) * u_v);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cnt1 = cnt - 32u;
    if (sg == 0u) {
        #pragma unroll
        for (uint16_t i = 0; i < cT1.get_capacity(); ++i) {
            if (cT1.is_valid_element(i)) {
                auto coords = cT1.get_multidimensional_index(i);
                uint loc_row = uint(coords[0]), n_loc = uint(coords[1]);
                if (n_loc < cnt1 && (pass_r_base + loc_row) < pc.M) {
                    sh_gate_h[n_loc * 32u + loc_row] = half(clamp(cT1[i] * e_ws, -65504.0f, 65504.0f));
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 1u) {
        #pragma unroll
        for (uint16_t i = 0; i < cT1.get_capacity(); ++i) {
            if (cT1.is_valid_element(i)) {
                auto coords = cT1.get_multidimensional_index(i);
                uint loc_row = uint(coords[0]), n_loc = uint(coords[1]);
                uint row = pass_r_base + loc_row;
                if (n_loc < cnt1 && row < pc.M) {
                    float u_v = cT1[i] * e_ws;
                    float g_v = float(sh_gate_h[n_loc * 32u + loc_row]);
                    ob[(start_idx + 32u + n_loc) * pc.M + row] = pack_bf16_rne((g_v / (1.0f + exp(-g_v))) * u_v);
                }
            }
        }
    }
#else
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device half* oh = reinterpret_cast<device half*>(out_raw);
    #pragma unroll
    for (uint16_t i = 0; i < cT0.get_capacity(); ++i) {
        if (cT0.is_valid_element(i)) {
            auto coords = cT0.get_multidimensional_index(i);
            uint loc_row = uint(coords[0]), n_loc = uint(coords[1]);
            uint row = sg_r_base + loc_row;
            if (n_loc < 32u && row < pc.M) {
                uint sidx = start_idx + n_loc;
                float val = cT0[i] * e_ws * af[sh_tok_or_slot[n_loc]];
                if (OUT_F16 == 0u) of[sidx * pc.M + row] = val;
                else oh[sidx * pc.M + row] = half(clamp(val, -65504.0f, 65504.0f));
            }
        }
    }
    uint cnt1 = cnt - 32u;
    #pragma unroll
    for (uint16_t i = 0; i < cT1.get_capacity(); ++i) {
        if (cT1.is_valid_element(i)) {
            auto coords = cT1.get_multidimensional_index(i);
            uint loc_row = uint(coords[0]), n_loc = uint(coords[1]);
            uint row = sg_r_base + loc_row;
            if (n_loc < cnt1 && row < pc.M) {
                uint sidx = start_idx + 32u + n_loc;
                float val = cT1[i] * e_ws * af[sh_tok_or_slot[32u + n_loc]];
                if (OUT_F16 == 0u) of[sidx * pc.M + row] = val;
                else oh[sidx * pc.M + row] = half(clamp(val, -65504.0f, 65504.0f));
            }
        }
    }
#endif
}
#endif
#endif

#if HAS_MPP_MATMUL && SPEC_2 >= 16u && SPEC_4 == 0u
template <uint TSUB_M, uint TSUB_N, uint THALF_SG_M>
inline void run_moe_mpp_tile(
    uint tid, uint sg_m, uint m_off, uint n_off, bool sg_active,
    uint eid, uint logical_eid, uint start_idx, uint cnt, uint cnt_pad8,
    uint r_base, uint K,
    constant Pc& pc,
    device const uint* codes,
    device const uint* params,
    device const uint* up_codes,
    device const uint* up_params,
    device const uint* xu,
    device const float* af,
    device const void* aux_raw,
    device float* of,
    device void* out_raw,
    device const float* ws,
    device const uint* tab,
    threadgroup half2* sh_a,
    threadgroup half2* sh_b,
    threadgroup uint* sh_p,
    threadgroup uchar* sh_ksigns,
    threadgroup float* iq4_lut,
    threadgroup uint* sh_params,
    threadgroup const uint* sh_tok_or_slot,
    threadgroup const float* sh_xsc,
    threadgroup const float* sh_inv_xsc
) {
    const uint n_blk32  = K >> 5u; // 32-element steps per row; K need not be a multiple of 256
    const uint n_blk256 = K >> 8u; // row stride of the 256-superblock formats (their K is a multiple of 256)
    threadgroup half* sh_ah = reinterpret_cast<threadgroup half*>(sh_a);
    threadgroup half* sh_bh = reinterpret_cast<threadgroup half*>(sh_b);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        int(TSUB_M), int(TSUB_N), int(BK), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto tA_proto = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        sh_ah, dextents<int32_t, 2>(int(BK), int(TSUB_M)), array<int32_t, 2>{1, int(STRIDE_H)}
    );
    auto tB_proto = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        sh_bh, dextents<int32_t, 2>(int(BK), int(TSUB_N)), array<int32_t, 2>{1, int(STRIDE_H)}
    );
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA_proto), decltype(tB_proto), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) { cT[i] = 0.0f; }
    }

    constexpr bool CAN_PF_MOE = (SPEC_2 == 32u) && (WG_MOE == 256u) && (BM == 128u) && (SPEC_1 == 11u || SPEC_1 == 12u || SPEC_1 == 14u);
    uint xn_pf = tid >> 3u;
    uint xp_pf = tid & 7u;
    uint r_grp = tid >> 2u;
    uint j4    = tid & 3u;

    for (uint b256 = 0u; b256 * 8u < n_blk32; ++b256) {
        if (FMT <= 3u || FMT == 5u || MOE_PRELOAD) {
            load_b256_params(tid, eid, r_base, b256, pc.M, K, params, up_params, sh_p, sh_params);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if constexpr (CAN_PF_MOE && WG_MOE == 256u) {
            load_w32(tid, eid, r_base, b256, 0u, pc.M, K, codes, params, up_codes, up_params, tab, sh_p, sh_ksigns, iq4_lut, sh_params, sh_a);
            load_x32(tid, start_idx, cnt, cnt_pad8, b256 * 256u, pc.K, pc.k_exp, xu, sh_tok_or_slot, sh_inv_xsc, sh_b);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            device const uint* c1_ptr = (MODE == 4u) ? up_codes : codes;
            uint r0_m = r_base + r_grp;
            uint r1_m = r_base + ((MODE == 4u) ? r_grp : (r_grp + 64u));
            uint blk0 = (eid * pc.M + r0_m) * n_blk256 + b256;
            uint blk1 = (eid * pc.M + r1_m) * n_blk256 + b256;

            for (uint ib = 0u; ib < 8u && b256 * 8u + ib < n_blk32; ++ib) {
                bool has_next = (ib + 1u < 8u);
                uint nib = ib + 1u;
                uint k_next = b256 * 256u + nib * 32u;

                uint2 x_pf = uint2(0u);
                if (has_next && xn_pf < cnt && (k_next + xp_pf * 4u) < pc.K) {
                    uint r_idx = (MODE < 2u || MODE == 4u) ? (sh_tok_or_slot[xn_pf] / pc.k_exp) : (start_idx + xn_pf);
                    x_pf = *reinterpret_cast<device const uint2*>(xu + r_idx * (pc.K >> 1u) + (k_next >> 1u) + xp_pf * 2u);
                }
                uint2 w_pf0 = uint2(0u), w_pf1 = uint2(0u);
                if (has_next) {
                    #if SPEC_1 == 12u
                    if (r0_m < pc.M) w_pf0 = *reinterpret_cast<device const uint2*>(codes  + ((blk0 * 64u + 8u * nib) >> 2u));
                    if (r1_m < pc.M) w_pf1 = *reinterpret_cast<device const uint2*>(c1_ptr + ((blk1 * 64u + 8u * nib) >> 2u));
                    #elif SPEC_1 == 11u
                    if (r0_m < pc.M) w_pf0.x = (codes [((blk0 * 64u + 8u * nib) >> 2u) + (j4 >> 1u)] >> (16u * (j4 & 1u))) & 0xFFFFu;
                    if (r1_m < pc.M) w_pf1.x = (c1_ptr[((blk1 * 64u + 8u * nib) >> 2u) + (j4 >> 1u)] >> (16u * (j4 & 1u))) & 0xFFFFu;
                    #elif SPEC_1 == 14u
                    if (r0_m < pc.M) w_pf0.x = (codes [(blk0 * 32u + 4u * nib) >> 2u] >> (8u * j4)) & 0xFFu;
                    if (r1_m < pc.M) w_pf1.x = (c1_ptr[(blk1 * 32u + 4u * nib) >> 2u] >> (8u * j4)) & 0xFFu;
                    #endif
                }

                if (sg_active) {
                    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
                        sh_ah + m_off * STRIDE_H, dextents<int32_t, 2>(int(BK), int(TSUB_M)), array<int32_t, 2>{1, int(STRIDE_H)}
                    );
                    auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
                        sh_bh + n_off * STRIDE_H, dextents<int32_t, 2>(int(BK), int(TSUB_N)), array<int32_t, 2>{1, int(STRIDE_H)}
                    );
                    op.run(tA, tB, cT);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (has_next) {
                    uint xdst = xn_pf * STRIDE2 + xp_pf * 2u;
                    if (xn_pf < cnt && (k_next + xp_pf * 4u) < pc.K) {
                        if (MODE == 2u || MODE == 3u) {
                            float inv_sc = sh_inv_xsc[xn_pf];
                            sh_b[xdst + 0u] = half2(float2(as_type<float>((x_pf.x & 0xFFFFu) << 16u), as_type<float>(x_pf.x & 0xFFFF0000u)) * inv_sc);
                            sh_b[xdst + 1u] = half2(float2(as_type<float>((x_pf.y & 0xFFFFu) << 16u), as_type<float>(x_pf.y & 0xFFFF0000u)) * inv_sc);
                        } else {
                            sh_b[xdst + 0u] = as_type<half2>(x_pf.x);
                            sh_b[xdst + 1u] = as_type<half2>(x_pf.y);
                        }
                    } else {
                        sh_b[xdst + 0u] = half2(0.0h);
                        sh_b[xdst + 1u] = half2(0.0h);
                    }

                    #pragma unroll
                    for (uint it = 0u; it < 2u; ++it) {
                        uint r_loc = r_grp + it * 64u;
                        uint rm = (it == 0u) ? r0_m : r1_m;
                        uint dst = r_loc * STRIDE2 + j4 * 4u;
                        if (rm >= pc.M) {
                            sh_a[dst + 0u] = half2(0.0h); sh_a[dst + 1u] = half2(0.0h);
                            sh_a[dst + 2u] = half2(0.0h); sh_a[dst + 3u] = half2(0.0h);
                        } else {
                            uint2 wp = (it == 0u) ? w_pf0 : w_pf1;
                            uint row_u = r_loc * MOE_ROW_W;
                            float d = as_type<float>(sh_params[row_u + MOE_PU]);
                            #if SPEC_1 == 12u
                            float db = d * (0.5f + float(wp.y >> 28u)) * 0.25f;
                            uint gidx = (wp.x >> (8u * j4)) & 0xFFu;
                            uint s7 = (wp.y >> (7u * j4)) & 127u;
                            #if SPEC_2 == 8u
                            uint signs = s7 | ((popcount(s7) & 1u) << 7u);
                            #else
                            uint signs = uint(sh_ksigns[s7]);
                            #endif
                            signed_u8_octet_h2(sh_p[gidx], sh_p[256u + gidx], signs, db, sh_a + dst);
                            #elif SPEC_1 == 11u
                            uint scb = shb(sh_params, row_u, 2u + nib);
                            float db = d * (0.5f + float((j4 < 2u) ? (scb & 0xFu) : (scb >> 4u))) * 0.25f;
                            uint gidx = wp.x & 511u;
                            uint s7 = wp.x >> 9u;
                            #if SPEC_2 == 8u
                            uint signs = s7 | ((popcount(s7) & 1u) << 7u);
                            #else
                            uint signs = uint(sh_ksigns[s7]);
                            #endif
                            signed_u8_octet_h2(sh_p[gidx], tab[1160u + gidx], signs, db, sh_a + dst);
                            #elif SPEC_1 == 14u
                            uint w4 = sh_params[row_u + 4u];
                            uint w5 = sh_params[row_u + 5u];
                            uint sc0 = w4 & 0xFFFFu, sc1 = w4 >> 16u;
                            uint sc2 = w5 & 0xFFFFu, sc3 = w5 >> 16u;
                            uint sw = ((nib >> 1u) == 0u) ? sc0 : (((nib >> 1u) == 1u) ? sc1 : (((nib >> 1u) == 2u) ? sc2 : sc3));
                            uint sh = 6u * (nib & 1u) + ((j4 < 2u) ? 0u : 3u);
                            float dl = d * float(2u * ((sw >> sh) & 7u) + 1u);
                            uint qhb = shb(sh_params, row_u, 2u * nib + (j4 >> 1u));
                            uint gidx = wp.x | (((j4 & 1u) == 0u) ? ((qhb << 8u) & 0x700u) : ((qhb << 4u) & 0x700u));
                            uint sbit = ((j4 & 1u) == 0u) ? 0x08u : 0x80u;
                            float dv = ((qhb & sbit) != 0u) ? -0.125f : 0.125f;
                            iq1_octet_h2(as_type<char4>(tab[4488u + gidx]), as_type<char4>(tab[6536u + gidx]), dl, dv, sh_a + dst);
                            #endif
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        } else {
            for (uint ib = 0u; ib < 8u && b256 * 8u + ib < n_blk32; ++ib) {
                uint k0 = b256 * 256u + ib * 32u;
                load_w32(tid, eid, r_base, b256, ib, pc.M, K, codes, params, up_codes, up_params, tab, sh_p, sh_ksigns, iq4_lut, sh_params, sh_a);
                load_x32(tid, start_idx, cnt, cnt_pad8, k0, pc.K, pc.k_exp, xu, sh_tok_or_slot, sh_inv_xsc, sh_b);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg_active) {
                    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
                        sh_ah + m_off * STRIDE_H, dextents<int32_t, 2>(int(BK), int(TSUB_M)), array<int32_t, 2>{1, int(STRIDE_H)}
                    );
                    auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
                        sh_bh + n_off * STRIDE_H, dextents<int32_t, 2>(int(BK), int(TSUB_N)), array<int32_t, 2>{1, int(STRIDE_H)}
                    );
                    op.run(tA, tB, cT);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    float e_ws = (FMT == 3u) ? ws[logical_eid] : 1.0f;
    device half*   oh = reinterpret_cast<device half*>(out_raw);
    device ushort* ob = reinterpret_cast<device ushort*>(out_raw);
    device const half* ah = reinterpret_cast<device const half*>(aux_raw);

    if (MODE == 4u) {
        threadgroup half* sh_gate_h = reinterpret_cast<threadgroup half*>(sh_a);
        if (sg_active && sg_m < THALF_SG_M) {
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto coords = cT.get_multidimensional_index(i);
                    uint n_loc   = n_off + uint(coords[0]);
                    uint loc_row = m_off + uint(coords[1]);
                    if (n_loc < cnt && (r_base + loc_row) < pc.M) {
                        sh_gate_h[n_loc * BM_OUT + loc_row] = half(clamp(cT[i] * e_ws, -65504.0f, 65504.0f));
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_active && sg_m >= THALF_SG_M) {
            uint up_m_off = m_off - BM_OUT;
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto coords = cT.get_multidimensional_index(i);
                    uint n_loc   = n_off + uint(coords[0]);
                    uint loc_row = up_m_off + uint(coords[1]);
                    uint row     = r_base + loc_row;
                    if (n_loc < cnt && row < pc.M) {
                        float u_v = cT[i] * e_ws;
                        float g_v = float(sh_gate_h[n_loc * BM_OUT + loc_row]);
                        float mv  = (g_v / (1.0f + exp(-g_v))) * u_v;
                        ob[(start_idx + n_loc) * pc.M + row] = pack_bf16_rne(mv);
                    }
                }
            }
        }
        return;
    }

    if (!sg_active) { return; }
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coords = cT.get_multidimensional_index(i);
            uint n_loc = n_off + uint(coords[0]);
            uint row   = r_base + m_off + uint(coords[1]);
            if (n_loc < cnt && row < pc.M) {
                uint sidx = start_idx + n_loc;
                float val = cT[i] * e_ws;
                if (MODE == 0u) {
                    oh[sidx * pc.M + row] = half(clamp(val, -65504.0f, 65504.0f));
                } else if (MODE == 1u) {
                    float g_v = float(ah[sidx * pc.M + row]);
                    ob[sidx * pc.M + row] = pack_bf16_rne((g_v / (1.0f + exp(-g_v))) * val);
                } else {
                    float w_r = af[sh_tok_or_slot[n_loc]] * sh_xsc[n_loc];
                    uint dst_slot = (MODE == 3u) ? sh_tok_or_slot[n_loc] : sidx;
                    if (OUT_F16 == 0u) {
                        of[dst_slot * pc.M + row] = val * w_r;
                    } else {
                        oh[dst_slot * pc.M + row] = half(clamp(val * w_r, -65504.0f, 65504.0f));
                    }
                }
            }
        }
    }
}
#endif

template <uint TRM, uint TCN, uint THALF_SG_M>
inline void run_moe_sg_tile(
    uint tid, uint lane, uint sg,
    uint sg_m, uint sg_n, uint m_off, uint n_off, bool sg_active,
    uint eid, uint logical_eid, uint start_idx, uint cnt, uint cnt_pad8,
    uint r_base, uint K,
    constant Pc& pc,
    device const uint* codes,
    device const uint* params,
    device const uint* up_codes,
    device const uint* up_params,
    device const uint* xu,
    device const float* af,
    device const uint* au,
    device float* of,
    device uint* ou,
    device const float* ws,
    device const uint* tab,
    threadgroup half2* sh_a,
    threadgroup half2* sh_b,
    threadgroup uint* sh_p,
    threadgroup uchar* sh_ksigns,
    threadgroup float* iq4_lut,
    threadgroup uint* sh_params,
    threadgroup const uint* sh_tok_or_slot,
    threadgroup const float* sh_xsc,
    threadgroup const float* sh_inv_xsc
) {
    const uint n_blk32  = K >> 5u; // 32-element steps per row; K need not be a multiple of 256
    const uint n_blk256 = K >> 8u; // row stride of the 256-superblock formats (their K is a multiple of 256)
    threadgroup half* sh_ah = reinterpret_cast<threadgroup half*>(sh_a);
    threadgroup half* sh_bh = reinterpret_cast<threadgroup half*>(sh_b);
    simdgroup_float8x8 acc[TRM][TCN];
    #pragma unroll
    for (uint r = 0u; r < TRM; ++r) {
        #pragma unroll
        for (uint c = 0u; c < TCN; ++c) {
            acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint b256 = 0u; b256 * 8u < n_blk32; ++b256) {
        if (FMT <= 3u || FMT == 5u || MOE_PRELOAD) {
            load_b256_params(tid, eid, r_base, b256, pc.M, K, params, up_params, sh_p, sh_params);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint ib = 0u; ib < 8u && b256 * 8u + ib < n_blk32; ++ib) {
            uint k0 = b256 * 256u + ib * 32u;
            load_w32(tid, eid, r_base, b256, ib, pc.M, K, codes, params, up_codes, up_params, tab, sh_p, sh_ksigns, iq4_lut, sh_params, sh_a);
            load_x32(tid, start_idx, cnt, cnt_pad8, k0, pc.K, pc.k_exp, xu, sh_tok_or_slot, sh_inv_xsc, sh_b);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 4u; ++ks) {
                simdgroup_half8x8 ma[TRM];
                #pragma unroll
                for (uint r = 0u; r < TRM; ++r) {
                    simdgroup_load(ma[r], sh_ah + (m_off + r * 8u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), false);
                }
                #pragma unroll
                for (uint c = 0u; c < TCN; ++c) {
                    simdgroup_half8x8 mb;
                    simdgroup_load(mb, sh_bh + (n_off + c * 8u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), true);
                    #pragma unroll
                    for (uint r = 0u; r < TRM; ++r) {
                        simdgroup_multiply_accumulate(acc[r][c], ma[r], mb, acc[r][c]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    float e_ws = (FMT == 3u) ? ws[logical_eid] : 1.0f;
    uint sub_col = lane >> 2u;
    uint sub_p2  = lane & 3u;

    if (MODE == 4u) {
        threadgroup uint* sh_gate_u = reinterpret_cast<threadgroup uint*>(sh_a);
        threadgroup float* sg_stg_base = (BN >= 32u)
            ? reinterpret_cast<threadgroup float*>(sh_b)
            : (reinterpret_cast<threadgroup float*>(sh_a) + ((BN * BM_OUT) >> 1u));
        if (sg_active && sg_m < THALF_SG_M) {
            threadgroup float* my_stg = sg_stg_base + (sg_n * THALF_SG_M + sg_m) * 64u;
            #pragma unroll
            for (uint c = 0u; c < TCN; ++c) {
                uint n_loc = n_off + c * 8u + sub_col;
                #pragma unroll
                for (uint r = 0u; r < TRM; ++r) {
                    simdgroup_store(acc[r][c], my_stg, 8u, ulong2(0, 0), true);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    if (n_loc < cnt) {
                        uint loc_row = m_off + r * 8u + sub_p2 * 2u;
                        if (r_base + loc_row < pc.M) {
                            float2 v2 = float2(
                                my_stg[sub_col * 8u + sub_p2 * 2u + 0u],
                                my_stg[sub_col * 8u + sub_p2 * 2u + 1u]
                            ) * e_ws;
                            float2 cv = clamp(v2, float2(-65504.0f), float2(65504.0f));
                            sh_gate_u[(n_loc * BM_OUT + loc_row) >> 1u] = as_type<uint>(half2(half(cv.x), half(cv.y)));
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_active && sg_m >= THALF_SG_M) {
            threadgroup float* my_stg = sg_stg_base + (sg_n * THALF_SG_M + (sg_m - THALF_SG_M)) * 64u;
            uint up_m_off = m_off - BM_OUT;
            #pragma unroll
            for (uint c = 0u; c < TCN; ++c) {
                uint n_loc = n_off + c * 8u + sub_col;
                #pragma unroll
                for (uint r = 0u; r < TRM; ++r) {
                    simdgroup_store(acc[r][c], my_stg, 8u, ulong2(0, 0), true);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    if (n_loc < cnt) {
                        uint loc_row = up_m_off + r * 8u + sub_p2 * 2u;
                        uint row0 = r_base + loc_row;
                        if (row0 < pc.M) {
                            uint sidx = start_idx + n_loc;
                            float2 v2 = float2(
                                my_stg[sub_col * 8u + sub_p2 * 2u + 0u],
                                my_stg[sub_col * 8u + sub_p2 * 2u + 1u]
                            ) * e_ws;
                            half2 gh = as_type<half2>(sh_gate_u[(n_loc * BM_OUT + loc_row) >> 1u]);
                            float2 g_v = float2(float(gh.x), float(gh.y));
                            float2 mv = (g_v / (1.0f + exp(-g_v))) * v2;
                            ou[(sidx * pc.M + row0) >> 1u] = pack_bf16x2_rne(mv);
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        return;
    }

    if (!sg_active) { return; }
    threadgroup float* sg_stg = reinterpret_cast<threadgroup float*>(sh_a) + sg * 64u;

    #pragma unroll
    for (uint c = 0u; c < TCN; ++c) {
        uint n_loc = n_off + c * 8u + sub_col;
        #pragma unroll
        for (uint r = 0u; r < TRM; ++r) {
            simdgroup_store(acc[r][c], sg_stg, 8u, ulong2(0, 0), true);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (n_loc < cnt) {
                uint row0 = r_base + m_off + r * 8u;
                uint r_idx = sub_p2 * 2u;
                if (row0 + r_idx < pc.M) {
                    uint sidx = start_idx + n_loc;
                    float2 v2 = float2(
                        sg_stg[sub_col * 8u + r_idx + 0u],
                        sg_stg[sub_col * 8u + r_idx + 1u]
                    ) * e_ws;
                    if (MODE == 0u) {
                        uint op = (sidx * pc.M + row0 + r_idx) >> 1u;
                        float2 cv = clamp(v2, float2(-65504.0f), float2(65504.0f));
                        ou[op] = as_type<uint>(half2(half(cv.x), half(cv.y)));
                    } else if (MODE == 1u) {
                        uint op = (sidx * pc.M + row0 + r_idx) >> 1u;
                        half2 gh = as_type<half2>(au[op]);
                        float2 g_v = float2(float(gh.x), float(gh.y));
                        float2 mv = (g_v / (1.0f + exp(-g_v))) * v2;
                        ou[op] = pack_bf16x2_rne(mv);
                    } else {
                        float w_r = af[sh_tok_or_slot[n_loc]] * sh_xsc[n_loc];
                        uint dst_slot = (MODE == 3u) ? sh_tok_or_slot[n_loc] : sidx;
                        if (OUT_F16 == 0u) {
                            uint ob = dst_slot * pc.M + row0 + r_idx;
                            of[ob + 0u] = v2.x * w_r;
                            if (row0 + r_idx + 1u < pc.M) { of[ob + 1u] = v2.y * w_r; }
                        } else if (row0 + r_idx + 1u < pc.M) {
                            uint op = (dst_slot * pc.M + row0 + r_idx) >> 1u;
                            float2 cv = clamp(v2 * w_r, float2(-65504.0f), float2(65504.0f));
                            ou[op] = as_type<uint>(half2(half(cv.x), half(cv.y)));
                        }
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void main0(
    device const uint* codes [[buffer(0)]],
    device const uint* params [[buffer(1)]],
    device const uint* xu [[buffer(2)]],
    device const uint* sslots [[buffer(3)]],
    device const uint* ttab [[buffer(4)]],
    device const void* aux_raw [[buffer(5)]],
    device void* out_raw [[buffer(6)]],
    device const void* ws_raw [[buffer(7)]],
    device const uint* up_params [[buffer(8)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint tile_id = tgid.y;
    if (tile_id >= ttab[0]) { return; }

    threadgroup float iq4_lut[(FMT == 0u || FMT == 19u) ? 16u : 1u];
    threadgroup half2 sh_a[SH_A_H2];
    threadgroup half2 sh_b[SH_B_H2];
    threadgroup uint  sh_p[SH_P_WORDS];
#if SPEC_2 == 8u && !USE_M5_NAX && SPEC_1 != 3u
    threadgroup uint* sh_params = reinterpret_cast<threadgroup uint*>(sh_a + BM * STRIDE2);
    threadgroup uchar sh_ksigns[1];
#else
    threadgroup uint  sh_params[MOE_PRELOAD ? (BM * MOE_ROW_W) : 1u];
    threadgroup uchar sh_ksigns[(FMT == 9u || FMT == 11u || FMT == 12u) ? 128u : 4u];
#endif
    threadgroup uint  sh_tok_or_slot[BN];
    threadgroup float sh_xsc[USE_SG1_MPP ? 1u : BN];
    threadgroup float sh_inv_xsc[USE_SG1_MPP ? 1u : BN];

    threadgroup half* sh_ah = reinterpret_cast<threadgroup half*>(sh_a);
    threadgroup half* sh_bh = reinterpret_cast<threadgroup half*>(sh_b);
    device const float* af = static_cast<device const float*>(aux_raw);
    device const uint*  au = static_cast<device const uint*>(aux_raw);
    device const uint*  up_codes = static_cast<device const uint*>(aux_raw);
    device float* of = static_cast<device float*>(out_raw);
    device uint*  ou = static_cast<device uint*>(out_raw);
    device const float* ws  = static_cast<device const float*>(ws_raw);
    device const uint*  tab = static_cast<device const uint*>(ws_raw);

    if ((FMT == 0u || FMT == 19u) && tid < 16u) {
        iq4_lut[tid] = IQ4NL_F[tid];
    } else if (FMT == 6u) {
        for (uint i = tid; i < 512u; i += WG_MOE) sh_p[i] = tab[3976u + i];
    } else if (FMT == 9u) {
        for (uint i = tid; i < 256u; i += WG_MOE) sh_p[i] = tab[3720u + i];
#if SPEC_2 != 8u
        for (uint i = tid; i < 128u; i += WG_MOE) sh_ksigns[i] = uchar(tab[8u + i]);
#endif
    } else if (FMT == 11u) {
        for (uint i = tid; i < 512u; i += WG_MOE) sh_p[i] = tab[648u + i];
#if SPEC_2 != 8u
        for (uint i = tid; i < 128u; i += WG_MOE) sh_ksigns[i] = uchar(tab[8u + i]);
#endif
    } else if (FMT == 12u) {
        for (uint i = tid; i < 256u; i += WG_MOE) {
            sh_p[i]        = tab[136u + i];
            sh_p[256u + i] = tab[392u + i];
        }
#if SPEC_2 != 8u
        for (uint i = tid; i < 128u; i += WG_MOE) sh_ksigns[i] = uchar(tab[8u + i]);
#endif
    }

    uint tb = 1u + tile_id * 3u;
    uint eid = ttab[tb];
    uint logical_eid = eid;
    if (EXP_C_BYTES != 0u) {
        uint slot_id  = (PINNED_PARAMS != 0u) ? (eid & 0xFFFFu) : eid;
        uint param_id = (PINNED_PARAMS != 0u) ? (eid >> 16u)    : eid;
        logical_eid = param_id;
        codes = reinterpret_cast<device const uint*>(
            reinterpret_cast<device const uchar*>(codes) + ulong(slot_id) * ulong(EXP_C_BYTES)
        );
        params = reinterpret_cast<device const uint*>(
            reinterpret_cast<device const uchar*>(params) + ulong(param_id) * ulong(EXP_P_BYTES)
        );
        if (MODE == 4u) {
            up_codes = reinterpret_cast<device const uint*>(
                reinterpret_cast<device const uchar*>(up_codes) + ulong(slot_id) * ulong(EXP_C_BYTES)
            );
            up_params = reinterpret_cast<device const uint*>(
                reinterpret_cast<device const uchar*>(up_params) + ulong(param_id) * ulong(EXP_P_BYTES)
            );
        }
        eid = 0u;
    }
    uint start_idx = ttab[tb + 1u];
    uint cnt = ttab[tb + 2u];
    uint cnt_pad8 = min(BN, (cnt + 7u) & ~7u);
    if (tid < BN) {
        sh_tok_or_slot[tid] = (tid < cnt) ? sslots[start_idx + tid] : 0u;
        if (!USE_SG1_MPP) {
            sh_xsc[tid] = 1.0f;
            sh_inv_xsc[tid] = 1.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#if HAS_MPP_MATMUL && !USE_M5_NAX && (SPEC_2 == 32u || SPEC_2 == 64u) && (SPEC_0 == 2u || SPEC_0 == 4u) && SPEC_4 == 0u && SPEC_1 != 3u
    if (cnt == 0u) { return; }
    uint r_base_sg1   = tgid.x * BM_OUT;
    constexpr uint PASS_STEP = (MODE == 4u) ? 32u : 64u;
    for (uint pass_m = 0u; pass_m < 2u; ++pass_m) {
        uint pass_r_base = r_base_sg1 + pass_m * PASS_STEP;
        if (pass_r_base >= pc.M) { break; }
        if (MODE == 4u && pass_m > 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (cnt <= 8u) {
            run_sg1_mpp_pass<8u>(
                lane, sg, eid, logical_eid, start_idx, cnt, pass_r_base, pc.K, pc,
                codes, params, up_codes, up_params, xu, af, of, out_raw, ws, tab,
                sh_a, sh_p, sh_ksigns, iq4_lut, sh_tok_or_slot
            );
        } else if (cnt <= 16u) {
            run_sg1_mpp_pass<16u>(
                lane, sg, eid, logical_eid, start_idx, cnt, pass_r_base, pc.K, pc,
                codes, params, up_codes, up_params, xu, af, of, out_raw, ws, tab,
                sh_a, sh_p, sh_ksigns, iq4_lut, sh_tok_or_slot
            );
        } else if (cnt <= 24u) {
            run_sg1_mpp_pass<24u>(
                lane, sg, eid, logical_eid, start_idx, cnt, pass_r_base, pc.K, pc,
                codes, params, up_codes, up_params, xu, af, of, out_raw, ws, tab,
                sh_a, sh_p, sh_ksigns, iq4_lut, sh_tok_or_slot
            );
        } else if (cnt <= 32u) {
            run_sg1_mpp_pass<32u>(
                lane, sg, eid, logical_eid, start_idx, cnt, pass_r_base, pc.K, pc,
                codes, params, up_codes, up_params, xu, af, of, out_raw, ws, tab,
                sh_a, sh_p, sh_ksigns, iq4_lut, sh_tok_or_slot
            );
        }
        #if SPEC_2 == 64u
        else if (cnt <= 40u) {
            run_sg1_mpp_pair<8u>(
                lane, sg, eid, logical_eid, start_idx, cnt, pass_r_base, pc.K, pc,
                codes, params, up_codes, up_params, xu, af, of, out_raw, ws, tab,
                sh_a, sh_p, sh_ksigns, iq4_lut, sh_tok_or_slot
            );
        } else if (cnt <= 48u) {
            run_sg1_mpp_pair<16u>(
                lane, sg, eid, logical_eid, start_idx, cnt, pass_r_base, pc.K, pc,
                codes, params, up_codes, up_params, xu, af, of, out_raw, ws, tab,
                sh_a, sh_p, sh_ksigns, iq4_lut, sh_tok_or_slot
            );
        } else if (cnt <= 56u) {
            run_sg1_mpp_pair<24u>(
                lane, sg, eid, logical_eid, start_idx, cnt, pass_r_base, pc.K, pc,
                codes, params, up_codes, up_params, xu, af, of, out_raw, ws, tab,
                sh_a, sh_p, sh_ksigns, iq4_lut, sh_tok_or_slot
            );
        } else {
            run_sg1_mpp_pair<32u>(
                lane, sg, eid, logical_eid, start_idx, cnt, pass_r_base, pc.K, pc,
                codes, params, up_codes, up_params, xu, af, of, out_raw, ws, tab,
                sh_a, sh_p, sh_ksigns, iq4_lut, sh_tok_or_slot
            );
        }
        #endif
    }
    return;
#endif

    uint k2_col = pc.K >> 1u;
    uint eff_max_col = (k2_col <= 512u) ? MAX_COL : min(MAX_COL, 2u);
    bool use_col_gemv = HAS_COL_GEMV && cnt > 0u && cnt <= eff_max_col && k2_col <= 1024u;

    if (!use_col_gemv && (MODE == 2u || MODE == 3u)) {
        uint k2 = pc.K >> 1u;
        for (uint n_loc = sg; n_loc < cnt; n_loc += N_SG) {
            uint row_base = (start_idx + n_loc) * k2;
            float am = 0.0f;
            for (uint p = lane; p < k2; p += 32u) {
                uint u = xu[row_base + p];
                am = max(am, max(abs(as_type<float>((u & 0xFFFFu) << 16u)), abs(as_type<float>(u & 0xFFFF0000u))));
            }
            am = simd_max(am);
            if (lane == 0u) {
                sh_xsc[n_loc]     = (am > 0.0f) ? (am * (1.0f / 256.0f)) : 1.0f;
                sh_inv_xsc[n_loc] = (am > 0.0f) ? (256.0f / am)          : 1.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint r_base0 = tgid.x * (BM_OUT * DOWN_ROW_MUL);
    uint sg_m = sg % SG_M;
    uint sg_n = sg / SG_M;
    uint m_off = sg_m * SUB_M;
    uint n_off = sg_n * SUB_N;
    uint n_blk32  = pc.K >> 5u;
    bool sg_active = (n_off < cnt);

    if (use_col_gemv) {
        threadgroup uint* sh_au = reinterpret_cast<threadgroup uint*>(sh_a);
        for (uint nl = 0u; nl < cnt; ++nl) {
            uint row_idx = (MODE < 2u || MODE == 4u) ? (sh_tok_or_slot[nl] / pc.k_exp) : (start_idx + nl);
            uint base_u = row_idx * k2_col;
            for (uint p = tid; p < k2_col; p += WG_MOE) {
                sh_au[nl * k2_col + p] = xu[base_u + p];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint ib = lane >> 2u;
        uint j4 = lane & 3u;
        bool is_up_sg = (MODE == 4u) && (m_off >= BM_OUT);
        uint sg_row0 = is_up_sg ? (m_off - BM_OUT) : m_off;
        device const uint* g_codes  = is_up_sg ? up_codes  : codes;
        device const uint* g_params = is_up_sg ? up_params : params;
        threadgroup float* sh_up_f   = reinterpret_cast<threadgroup float*>(sh_b);
        threadgroup half*  sh_gate_h = reinterpret_cast<threadgroup half*>(sh_up_f + MAX_COL * BM_OUT);

        for (uint dm = 0u; dm < DOWN_ROW_MUL; ++dm) {
        uint r_base = r_base0 + dm * BM_OUT;
        if (r_base >= pc.M) { break; }
        for (uint r_sub = 0u; r_sub < SUB_M; r_sub += 2u) {
            uint loc_r0 = sg_row0 + r_sub;
            uint row0 = r_base + loc_r0;
            if (row0 >= pc.M) { break; }
            bool has_r1 = (row0 + 1u < pc.M);
            uint tr0 = eid * pc.M + row0;
            uint tr1 = has_r1 ? (tr0 + 1u) : tr0;
            float acc0[MAX_COL], acc1[MAX_COL];
            #pragma unroll
            for (uint nl = 0u; nl < MAX_COL; ++nl) {
                acc0[nl] = 0.0f;
                acc1[nl] = 0.0f;
            }

            for (uint b256 = 0u; b256 * 8u + ib < n_blk32; ++b256) {
                uint xbase = b256 * 128u + ib * 16u;
                half2 w0, w1, w2, w3;
                decode_w8_direct(tr0, b256, ib, j4, pc.K, g_codes, g_params, tab, sh_p, sh_ksigns, iq4_lut, w0, w1, w2, w3);
                float4 wf0 = float4(float(w0.x), float(w0.y), float(w1.x), float(w1.y));
                float4 wf1 = float4(float(w2.x), float(w2.y), float(w3.x), float(w3.y));

                float4 uf0 = float4(0.0f), uf1 = float4(0.0f);
                if (has_r1) {
                    half2 u0, u1, u2, u3;
                    decode_w8_direct(tr1, b256, ib, j4, pc.K, g_codes, g_params, tab, sh_p, sh_ksigns, iq4_lut, u0, u1, u2, u3);
                    uf0 = float4(float(u0.x), float(u0.y), float(u1.x), float(u1.y));
                    uf1 = float4(float(u2.x), float(u2.y), float(u3.x), float(u3.y));
                }

                #pragma unroll
                for (uint nl = 0u; nl < MAX_COL; ++nl) {
                    if (nl < cnt) {
                        float4 xf0, xf1;
                        #if SPEC_0 == 2u || SPEC_0 == 3u
                        #if SPEC_1 == 0u
                        uint xo = nl * k2_col + xbase + j4 * 2u;
                        uint u00 = sh_au[xo + 0u], u01 = sh_au[xo + 1u], u02 = sh_au[xo + 8u], u03 = sh_au[xo + 9u];
                        #else
                        uint xo = nl * k2_col + xbase + j4 * 4u;
                        uint u00 = sh_au[xo + 0u], u01 = sh_au[xo + 1u], u02 = sh_au[xo + 2u], u03 = sh_au[xo + 3u];
                        #endif
                        xf0 = float4(as_type<float>((u00 & 0xFFFFu) << 16u), as_type<float>(u00 & 0xFFFF0000u), as_type<float>((u01 & 0xFFFFu) << 16u), as_type<float>(u01 & 0xFFFF0000u));
                        xf1 = float4(as_type<float>((u02 & 0xFFFFu) << 16u), as_type<float>(u02 & 0xFFFF0000u), as_type<float>((u03 & 0xFFFFu) << 16u), as_type<float>(u03 & 0xFFFF0000u));
                        #else
                        half2 x00, x01, x02, x03;
                        #if SPEC_1 == 0u
                        uint xo = nl * k2_col + xbase + j4 * 2u;
                        x00 = sh_a[xo + 0u]; x01 = sh_a[xo + 1u]; x02 = sh_a[xo + 8u]; x03 = sh_a[xo + 9u];
                        #else
                        uint xo = nl * k2_col + xbase + j4 * 4u;
                        x00 = sh_a[xo + 0u]; x01 = sh_a[xo + 1u]; x02 = sh_a[xo + 2u]; x03 = sh_a[xo + 3u];
                        #endif
                        xf0 = float4(float(x00.x), float(x00.y), float(x01.x), float(x01.y));
                        xf1 = float4(float(x02.x), float(x02.y), float(x03.x), float(x03.y));
                        #endif
                        acc0[nl] += dot(wf0, xf0) + dot(wf1, xf1);
                        if (has_r1) {
                            acc1[nl] += dot(uf0, xf0) + dot(uf1, xf1);
                        }
                    }
                }
            }

            #pragma unroll
            for (uint nl = 0u; nl < MAX_COL; ++nl) {
                if (nl < cnt) {
                    float s0 = simd_sum(acc0[nl]);
                    float s1 = has_r1 ? simd_sum(acc1[nl]) : 0.0f;
                    if (lane == 0u) {
                        if (MODE == 4u) {
                            if (!is_up_sg) {
                                sh_gate_h[nl * BM_OUT + loc_r0] = half(clamp(s0, -65504.0f, 65504.0f));
                                if (has_r1) { sh_gate_h[nl * BM_OUT + loc_r0 + 1u] = half(clamp(s1, -65504.0f, 65504.0f)); }
                            } else {
                                sh_up_f[nl * BM_OUT + loc_r0] = s0;
                                if (has_r1) { sh_up_f[nl * BM_OUT + loc_r0 + 1u] = s1; }
                            }
                        } else if (MODE == 0u) {
                            float2 cv = clamp(float2(s0, s1), float2(-65504.0f), float2(65504.0f));
                            ou[((start_idx + nl) * pc.M + row0) >> 1u] = as_type<uint>(half2(half(cv.x), half(cv.y)));
                        } else if (MODE == 1u) {
                            uint op = ((start_idx + nl) * pc.M + row0) >> 1u;
                            half2 gh = as_type<half2>(au[op]);
                            float2 gv = float2(float(gh.x), float(gh.y));
                            ou[op] = pack_bf16x2_rne((gv / (1.0f + exp(-gv))) * float2(s0, s1));
                        } else {
                            float w_r = af[sh_tok_or_slot[nl]] * sh_xsc[nl];
                            uint dst_slot = (MODE == 3u) ? sh_tok_or_slot[nl] : (start_idx + nl);
                            if (OUT_F16 == 0u) {
                                uint ob = dst_slot * pc.M + row0;
                                of[ob + 0u] = s0 * w_r;
                                if (has_r1) { of[ob + 1u] = s1 * w_r; }
                            } else if (has_r1) {
                                float2 cv = clamp(float2(s0, s1) * w_r, float2(-65504.0f), float2(65504.0f));
                                ou[(dst_slot * pc.M + row0) >> 1u] = as_type<uint>(half2(half(cv.x), half(cv.y)));
                            }
                        }
                    }
                }
            }
        }

        if (MODE == 4u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint pairs_per_tok = BM_OUT >> 1u;
            for (uint idx = tid; idx < cnt * pairs_per_tok; idx += WG_MOE) {
                uint nl = idx / pairs_per_tok;
                uint loc_r0 = (idx - nl * pairs_per_tok) * 2u;
                uint row0 = r_base + loc_r0;
                if (row0 < pc.M) {
                    uint sidx = start_idx + nl;
                    float2 g_v = float2(
                        float(sh_gate_h[nl * BM_OUT + loc_r0 + 0u]),
                        float(sh_gate_h[nl * BM_OUT + loc_r0 + 1u])
                    );
                    float2 u_v = float2(
                        sh_up_f[nl * BM_OUT + loc_r0 + 0u],
                        sh_up_f[nl * BM_OUT + loc_r0 + 1u]
                    );
                    float2 mv = (g_v / (1.0f + exp(-g_v))) * u_v;
                    ou[(sidx * pc.M + row0) >> 1u] = pack_bf16x2_rne(mv);
                }
            }
        }
        }
        return;
    }

    for (uint dm = 0u; dm < DOWN_ROW_MUL; ++dm) {
    uint r_base = r_base0 + dm * BM_OUT;
    if (r_base >= pc.M) { break; }
    if (dm > 0u) { threadgroup_barrier(mem_flags::mem_threadgroup); }

#if HAS_MPP_MATMUL && SPEC_2 == 32u && SPEC_4 == 0u
    if (cnt <= 8u) {
        run_moe_mpp_tile<16u, 8u, 4u>(
            tid, sg, sg * 16u, 0u, cnt > 0u,
            eid, logical_eid, start_idx, cnt, cnt_pad8, r_base, pc.K, pc,
            codes, params, up_codes, up_params, xu, af, aux_raw, of, out_raw, ws, tab,
            sh_a, sh_b, sh_p, sh_ksigns, iq4_lut, sh_params, sh_tok_or_slot, sh_xsc, sh_inv_xsc
        );
    } else if (cnt <= 16u) {
        run_moe_mpp_tile<16u, 16u, 4u>(
            tid, sg, sg * 16u, 0u, true,
            eid, logical_eid, start_idx, cnt, cnt_pad8, r_base, pc.K, pc,
            codes, params, up_codes, up_params, xu, af, aux_raw, of, out_raw, ws, tab,
            sh_a, sh_b, sh_p, sh_ksigns, iq4_lut, sh_params, sh_tok_or_slot, sh_xsc, sh_inv_xsc
        );
    } else {
        run_moe_mpp_tile<SUB_M, SUB_N, (SG_M >> 1u)>(
            tid, sg_m, m_off, n_off, sg_active,
            eid, logical_eid, start_idx, cnt, cnt_pad8, r_base, pc.K, pc,
            codes, params, up_codes, up_params, xu, af, aux_raw, of, out_raw, ws, tab,
            sh_a, sh_b, sh_p, sh_ksigns, iq4_lut, sh_params, sh_tok_or_slot, sh_xsc, sh_inv_xsc
        );
    }
    continue;
#elif HAS_MPP_MATMUL && SPEC_2 >= 16u && SPEC_4 == 0u
    run_moe_mpp_tile<SUB_M, SUB_N, (SG_M >> 1u)>(
        tid, sg_m, m_off, n_off, sg_active,
        eid, logical_eid, start_idx, cnt, cnt_pad8, r_base, pc.K, pc,
        codes, params, up_codes, up_params, xu, af, aux_raw, of, out_raw, ws, tab,
        sh_a, sh_b, sh_p, sh_ksigns, iq4_lut, sh_params, sh_tok_or_slot, sh_xsc, sh_inv_xsc
    );
    continue;
#endif
#if USE_M5_NAX && SPEC_4 == 0u && SPEC_0 != 4u
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        int(SUB_M), int(SUB_N), int(BK), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto tA_proto = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        sh_ah, dextents<int32_t, 2>(int(BK), int(SUB_M)), array<int32_t, 2>{1, int(STRIDE_H)}
    );
    auto tB_proto = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        sh_bh, dextents<int32_t, 2>(int(BK), int(SUB_N)), array<int32_t, 2>{1, int(STRIDE_H)}
    );
    auto cT = op.get_destination_cooperative_tensor<decltype(tA_proto), decltype(tB_proto), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) { cT[i] = 0.0f; }
    }
    for (uint b256 = 0u; b256 * 8u < n_blk32; ++b256) {
        if (FMT <= 3u || FMT == 5u || MOE_PRELOAD) {
            load_b256_params(tid, eid, r_base, b256, pc.M, pc.K, params, up_params, sh_p, sh_params);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint ib = 0u; ib < 8u && b256 * 8u + ib < n_blk32; ++ib) {
            uint k0 = b256 * 256u + ib * 32u;
            load_w32(tid, eid, r_base, b256, ib, pc.M, pc.K, codes, params, up_codes, up_params, tab, sh_p, sh_ksigns, iq4_lut, sh_params, sh_a);
            load_x32(tid, start_idx, cnt, cnt_pad8, k0, pc.K, pc.k_exp, xu, sh_tok_or_slot, sh_inv_xsc, sh_b);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_active) {
                auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
                    sh_ah + m_off * STRIDE_H, dextents<int32_t, 2>(int(BK), int(SUB_M)), array<int32_t, 2>{1, int(STRIDE_H)}
                );
                auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
                    sh_bh + n_off * STRIDE_H, dextents<int32_t, 2>(int(BK), int(SUB_N)), array<int32_t, 2>{1, int(STRIDE_H)}
                );
                op.run(tA, tB, cT);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (!sg_active) { return; }
    float e_ws_nax = (FMT == 3u) ? ws[logical_eid] : 1.0f;
    device half*       oh_nax = reinterpret_cast<device half*>(out_raw);
    device ushort*     ob_nax = reinterpret_cast<device ushort*>(out_raw);
    device const half* ah_nax = reinterpret_cast<device const half*>(aux_raw);
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coords = cT.get_multidimensional_index(i);
            uint n_loc = n_off + uint(coords[0]);
            uint row   = r_base + m_off + uint(coords[1]);
            if (n_loc < cnt && row < pc.M) {
                uint sidx = start_idx + n_loc;
                float val = cT[i] * e_ws_nax;
                if (MODE == 0u) {
                    oh_nax[sidx * pc.M + row] = half(clamp(val, -65504.0f, 65504.0f));
                } else if (MODE == 1u) {
                    float g_v = float(ah_nax[sidx * pc.M + row]);
                    float mv = (g_v / (1.0f + exp(-g_v))) * val;
                    uint u0 = as_type<uint>(mv);
                    ob_nax[sidx * pc.M + row] = ushort((u0 + 0x7FFFu + ((u0 >> 16u) & 1u)) >> 16u);
                } else {
                    float w_r = af[sh_tok_or_slot[n_loc]] * sh_xsc[n_loc];
                    uint dst_slot = (MODE == 3u) ? sh_tok_or_slot[n_loc] : sidx;
                    if (OUT_F16 == 0u) {
                        of[dst_slot * pc.M + row] = val * w_r;
                    } else {
                        oh_nax[dst_slot * pc.M + row] = half(clamp(val * w_r, -65504.0f, 65504.0f));
                    }
                }
            }
        }
    }
    return;
#endif

#if !USE_M5_NAX && SPEC_2 == 32u
    if (cnt <= 8u) {
        run_moe_sg_tile<2u, 1u, 4u>(
            tid, lane, sg, sg, 0u, sg * 16u, 0u, cnt > 0u,
            eid, logical_eid, start_idx, cnt, cnt_pad8, r_base, pc.K, pc,
            codes, params, up_codes, up_params, xu, af, au, of, ou, ws, tab,
            sh_a, sh_b, sh_p, sh_ksigns, iq4_lut, sh_params, sh_tok_or_slot, sh_xsc, sh_inv_xsc
        );
    } else if (cnt <= 16u) {
        run_moe_sg_tile<2u, 2u, 4u>(
            tid, lane, sg, sg, 0u, sg * 16u, 0u, true,
            eid, logical_eid, start_idx, cnt, cnt_pad8, r_base, pc.K, pc,
            codes, params, up_codes, up_params, xu, af, au, of, ou, ws, tab,
            sh_a, sh_b, sh_p, sh_ksigns, iq4_lut, sh_params, sh_tok_or_slot, sh_xsc, sh_inv_xsc
        );
    } else {
        run_moe_sg_tile<RM8, CN8, (SG_M >> 1u)>(
            tid, lane, sg, sg_m, sg_n, m_off, n_off, sg_active,
            eid, logical_eid, start_idx, cnt, cnt_pad8, r_base, pc.K, pc,
            codes, params, up_codes, up_params, xu, af, au, of, ou, ws, tab,
            sh_a, sh_b, sh_p, sh_ksigns, iq4_lut, sh_params, sh_tok_or_slot, sh_xsc, sh_inv_xsc
        );
    }
#else
    run_moe_sg_tile<RM8, CN8, (SG_M >> 1u)>(
        tid, lane, sg, sg_m, sg_n, m_off, n_off, sg_active,
        eid, logical_eid, start_idx, cnt, cnt_pad8, r_base, pc.K, pc,
        codes, params, up_codes, up_params, xu, af, au, of, ou, ws, tab,
        sh_a, sh_b, sh_p, sh_ksigns, iq4_lut, sh_params, sh_tok_or_slot, sh_xsc, sh_inv_xsc
    );
#endif
    }
}
