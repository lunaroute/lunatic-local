// LMTL_SLOTS: 0,1,2,3,4,5
// LMTL_PUSH: 30
// Native Apple Silicon Metal Hardware-Matrix Prefill GEMM (`qwen4_mm.metal`).
// - M1–M4 (Apple7..9): 32-lane `simdgroup_matrix<half/float, 8, 8>` (`simdgroup_multiply_accumulate`)
// - M5+   (Apple10+):  Metal 4 `MetalPerformancePrimitives` `mpp::tensor_ops::matmul2d` on GPU Neural Accelerators (NAX)
// Supports all 24 `.qsc` canonical formats (`FMT = 0..25`)
// Plus X_F16={0=F32, 1=F16, 2=Q8_0+sa}, OUT_MODE={0=F32, 1=F16, 2=Fused HC_UP_MIX, 3=Fused per-WG Greedy Argmax}, split_k, and F16_ACC={0,1}.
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
#define SPEC_2 0u
#endif
#ifndef SPEC_3
#define SPEC_3 64u
#endif
#ifndef SPEC_4
#define SPEC_4 64u
#endif
#ifndef SPEC_5
#define SPEC_5 128u
#endif
#ifndef SPEC_6
#define SPEC_6 0u
#endif
#ifndef SPEC_7
#define SPEC_7 0u
#endif

constexpr constant uint FMT      = SPEC_0;
constexpr constant uint X_F16    = SPEC_1;
constexpr constant uint OUT_MODE = SPEC_2;
constexpr constant uint BM       = SPEC_3;
constexpr constant uint BN       = SPEC_4;
constexpr constant uint WG_SIZE  = SPEC_5;
constexpr constant uint F16_ACC  = SPEC_6;

struct Pc {
    uint M;
    uint N;
    uint K;
    uint split_k;
    uint hc;
};

#define USE_DIRECT_MPP (HAS_MPP_MATMUL && SPEC_1 == 1u && (SPEC_2 == 0u || SPEC_2 == 1u) && (SPEC_3 == 64u && SPEC_4 == 64u && SPEC_5 == 128u))

constexpr constant uint BK       = ((BM == 16u && BN == 16u && WG_SIZE == 128u) || ((BM == 32u || BM == 64u) && BN <= 16u && (WG_SIZE == 128u || WG_SIZE == 64u))) ? 64u : 32u;
// Pad `BK = 32` tiles with `BM + BN <= 192` or `USE_DIRECT_MPP` from 32 -> 36 halfs
// to eliminate 4-way Apple GPU SLM bank conflicts while keeping 3 WGs/core (`64x64`/`64x128`: 9 KiB)
// inside the 32 KiB per-core threadgroup budget.
constexpr constant uint STRIDE_H = (BK == 64u && BM <= 32u) ? 66u : ((BK == 32u) ? 36u : BK);
constexpr constant uint STRIDE2  = STRIDE_H >> 1u;

// Native 32-lane Apple simdgroup tiling:
// WG=1024 -> 32 simdgroups (4x8)
// WG=512  -> 16 simdgroups (4x4 -> 32x32 on 128x128)
// WG=256  ->  8 simdgroups (2x4 on 64x128, 4x2 on 128x64 -> 32x32)
// WG=128  ->  4 simdgroups (2x2 -> 32x32 on 64x64, 4x1 -> 16x16 on 64x16, 2x2 -> 16x8 on 32x16, 4x1 -> 8x8 on 32x8)
// Macros so the NAX `#if` below can test the sub-tile shape; the constants come from them.
#define QMM_N_SG  (SPEC_5 >> 5u)
#define QMM_SG_M  ((SPEC_7 != 0u && SPEC_7 <= QMM_N_SG && (QMM_N_SG % SPEC_7 == 0u) && (SPEC_3 % SPEC_7 == 0u) && (SPEC_4 % (QMM_N_SG / SPEC_7) == 0u)) ? SPEC_7 : ((QMM_N_SG >= 16u || SPEC_3 == 128u || (SPEC_3 == 64u && SPEC_4 == 16u && QMM_N_SG == 4u) || (SPEC_4 == 8u && QMM_N_SG == 4u)) ? 4u : 2u))
#define QMM_SUB_M (SPEC_3 / QMM_SG_M)
#define QMM_SUB_N (SPEC_4 / (QMM_N_SG / QMM_SG_M))
constexpr constant uint N_SG  = QMM_N_SG;
constexpr constant uint SG_M  = QMM_SG_M;
constexpr constant uint SG_N  = N_SG / SG_M;
constexpr constant uint SUB_M = QMM_SUB_M;
constexpr constant uint SUB_N = QMM_SUB_N;
constexpr constant uint RM8   = SUB_M >> 3u;
constexpr constant uint CN8   = SUB_N >> 3u;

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
inline float h16_idx(device const uint* params, uint idx) {
    half2 hp = as_type<half2>(params[idx >> 1u]);
    return float(((idx & 1u) == 0u) ? hp.x : hp.y);
}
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
inline void scale_min_k4(device const uint* params, uint j, uint s, thread uint& sc, thread uint& mn) {
    if (j < 4u) {
        sc = p8(params, s + j) & 63u;
        mn = p8(params, s + j + 4u) & 63u;
    } else {
        sc = (p8(params, s + j + 4u) & 0xFu) | ((p8(params, s + j - 4u) >> 6u) << 4u);
        mn = (p8(params, s + j + 4u) >> 4u) | ((p8(params, s + j) >> 6u) << 4u);
    }
}

constant half IQ4NL_MM[16] = {
    -127.0h, -104.0h, -83.0h, -65.0h, -49.0h, -35.0h, -22.0h, -10.0h,
       1.0h,   13.0h,  25.0h,  38.0h,  53.0h,  69.0h,  89.0h, 113.0h
};

inline void unpack_iq_scaled(uint gword, uint s4, float sc, thread half2& o0, thread half2& o1) {
    uchar4 b = as_type<uchar4>(gword);
    float f0 = ((s4 & 1u) != 0u) ? -float(b.x) : float(b.x);
    float f1 = ((s4 & 2u) != 0u) ? -float(b.y) : float(b.y);
    float f2 = ((s4 & 4u) != 0u) ? -float(b.z) : float(b.z);
    float f3 = ((s4 & 8u) != 0u) ? -float(b.w) : float(b.w);
    o0 = half2(half(f0 * sc), half(f1 * sc));
    o1 = half2(half(f2 * sc), half(f3 * sc));
}

#if SPEC_0 != 7u
inline void decode_w8_sub(
    uint sub,
    ushort leader,
    uint row,
    uint k0,
    uint K,
    device const uint* codes,
    device const uint* params,
    device const float* aux_in_f,
    thread half2& w0,
    thread half2& w1,
    thread half2& w2,
    thread half2& w3
) {
    uint k2_loc  = sub * 4u;
    uint n_blk32 = K >> 5u;
    uint blk32   = k0 >> 5u;
    (void)k2_loc; (void)n_blk32; (void)blk32; (void)leader; (void)params; (void)aux_in_f;
#if SPEC_0 == 0u
    half d = half(h16_idx(params, row * n_blk32 + blk32));
    uint2 qw = *reinterpret_cast<device const uint2*>(codes + (row * n_blk32 + blk32) * 8u + sub * 2u);
    char4 c0 = as_type<char4>(qw.x);
    char4 c1 = as_type<char4>(qw.y);
    w0 = half2(half(c0.x), half(c0.y)) * d;
    w1 = half2(half(c0.z), half(c0.w)) * d;
    w2 = half2(half(c1.x), half(c1.y)) * d;
    w3 = half2(half(c1.z), half(c1.w)) * d;
#elif SPEC_0 == 1u
    uint n_blk256 = K >> 8u;
    uint b256 = blk32 >> 3u;
    uint ib = blk32 & 7u;
    uint blk_idx = row * n_blk256 + b256;
    uint4 pv = *reinterpret_cast<device const uint4*>(params + blk_idx * 4u);
    half2 d_dm = as_type<half2>(pv.x);
    uint sc, mn;
    if (ib < 4u) {
        uint s8 = ib * 8u;
        sc = (pv.y >> s8) & 63u;
        mn = (pv.z >> s8) & 63u;
    } else {
        uint s8 = (ib - 4u) * 8u;
        uint pw = (pv.w >> s8) & 0xFFu;
        sc = (pw & 0xFu) | (((pv.y >> (s8 + 6u)) & 3u) << 4u);
        mn = (pw >> 4u)  | (((pv.z >> (s8 + 6u)) & 3u) << 4u);
    }
    float2 dsh  = float2(float(d_dm.x) * float(sc) * 0x1p24f);
    float2 mdmh = float2(-float(d_dm.y) * float(mn));
    uint qoff = blk_idx * 32u + (ib >> 1u) * 8u + sub * 2u;
    uint sh = (ib & 1u) * 4u;
    uint2 qw = *reinterpret_cast<device const uint2*>(codes + qoff) >> sh;
    uint p0 = (qw.x & 0x000Fu) | ((qw.x & 0x0F00u) << 8u);
    uint p1 = ((qw.x >> 16u) & 0x000Fu) | (((qw.x >> 16u) & 0x0F00u) << 8u);
    uint p2 = (qw.y & 0x000Fu) | ((qw.y & 0x0F00u) << 8u);
    uint p3 = ((qw.y >> 16u) & 0x000Fu) | (((qw.y >> 16u) & 0x0F00u) << 8u);
    w0 = half2(fma(float2(as_type<half2>(p0)), dsh, mdmh));
    w1 = half2(fma(float2(as_type<half2>(p1)), dsh, mdmh));
    w2 = half2(fma(float2(as_type<half2>(p2)), dsh, mdmh));
    w3 = half2(fma(float2(as_type<half2>(p3)), dsh, mdmh));
#elif SPEC_0 == 2u
    uint n_blk256 = K >> 8u;
    uint b256 = blk32 >> 3u;
    uint ib = blk32 & 7u;
    uint blk_idx = row * n_blk256 + b256;
    uint4 pv = *reinterpret_cast<device const uint4*>(params + blk_idx * 4u);
    half2 d_dm = as_type<half2>(pv.x);
    uint sc, mn;
    if (ib < 4u) {
        uint s8 = ib * 8u;
        sc = (pv.y >> s8) & 63u;
        mn = (pv.z >> s8) & 63u;
    } else {
        uint s8 = (ib - 4u) * 8u;
        uint pw = (pv.w >> s8) & 0xFFu;
        sc = (pw & 0xFu) | (((pv.y >> (s8 + 6u)) & 3u) << 4u);
        mn = (pw >> 4u)  | (((pv.z >> (s8 + 6u)) & 3u) << 4u);
    }
    half2 dsh  = half2(half(float(d_dm.x) * float(sc)));
    half2 mdmh = half2(half(-float(d_dm.y) * float(mn)));
    uint c_u32 = blk_idx * 40u;
    uint sh = (ib & 1u) * 4u;
    uint2 qw = (*reinterpret_cast<device const uint2*>(codes + c_u32 + 8u + (ib >> 1u) * 8u + sub * 2u) >> sh) & 0x0F0F0F0Fu;
    uint2 hw = ((*reinterpret_cast<device const uint2*>(codes + c_u32 + sub * 2u) >> ib) & 0x01010101u) << 4u;
    uchar4 u0 = as_type<uchar4>(qw.x | hw.x);
    uchar4 u1 = as_type<uchar4>(qw.y | hw.y);
    w0 = fma(half2(half(u0.x), half(u0.y)), dsh, mdmh);
    w1 = fma(half2(half(u0.z), half(u0.w)), dsh, mdmh);
    w2 = fma(half2(half(u1.x), half(u1.y)), dsh, mdmh);
    w3 = fma(half2(half(u1.z), half(u1.w)), dsh, mdmh);
#elif SPEC_0 == 3u
    uint n_blk256 = K >> 8u;
    uint b256 = blk32 >> 3u;
    uint ib = blk32 & 7u;
    uint n = (ib >> 2u) * 128u;
    uint r = ib & 3u;
    uint blk_idx = row * n_blk256 + b256;
    device const uchar* p_bytes = reinterpret_cast<device const uchar*>(params) + blk_idx * 18u;
    float d = float(*reinterpret_cast<device const half*>(p_bytes + 16u));
    int sc_i = int(reinterpret_cast<device const char*>(p_bytes)[(n >> 4u) + 2u * r + (sub >> 1u)]);
    float ds = d * float(sc_i);
    uint cb = blk_idx * 192u;
    uint qlo = ((cb + (n >> 1u) + (r & 1u) * 32u) >> 2u) + sub * 2u;
    uint qho = ((cb + 128u + (n >> 2u)) >> 2u) + sub * 2u;
    uint sh = (r >= 2u) ? 4u : 0u;
    uint bsh = 2u * r;
    uint2 qlo2 = *reinterpret_cast<device const uint2*>(codes + qlo);
    uint2 qho2 = *reinterpret_cast<device const uint2*>(codes + qho);
    uchar4 u0 = as_type<uchar4>(((qlo2.x >> sh) & 0x0F0F0F0Fu) | (((qho2.x >> bsh) & 0x03030303u) << 4u));
    uchar4 u1 = as_type<uchar4>(((qlo2.y >> sh) & 0x0F0F0F0Fu) | (((qho2.y >> bsh) & 0x03030303u) << 4u));
    w0 = half2(float2(float(int(u0.x) - 32), float(int(u0.y) - 32)) * ds);
    w1 = half2(float2(float(int(u0.z) - 32), float(int(u0.w) - 32)) * ds);
    w2 = half2(float2(float(int(u1.x) - 32), float(int(u1.y) - 32)) * ds);
    w3 = half2(float2(float(int(u1.z) - 32), float(int(u1.w) - 32)) * ds);
#elif SPEC_0 == 4u
    uint off = ((row * K + k0) >> 1u) + k2_loc;
    uint4 u4 = *reinterpret_cast<device const uint4*>(codes + off);
    w0 = half2(as_type<float>((u4.x & 0xFFFFu) << 16u), as_type<float>(u4.x & 0xFFFF0000u));
    w1 = half2(as_type<float>((u4.y & 0xFFFFu) << 16u), as_type<float>(u4.y & 0xFFFF0000u));
    w2 = half2(as_type<float>((u4.z & 0xFFFFu) << 16u), as_type<float>(u4.z & 0xFFFF0000u));
    w3 = half2(as_type<float>((u4.w & 0xFFFFu) << 16u), as_type<float>(u4.w & 0xFFFF0000u));
#elif SPEC_0 == 6u
    uint off = ((row * K + k0) >> 1u) + k2_loc;
    uint4 u4 = *reinterpret_cast<device const uint4*>(codes + off);
    w0 = as_type<half2>(u4.x);
    w1 = as_type<half2>(u4.y);
    w2 = as_type<half2>(u4.z);
    w3 = as_type<half2>(u4.w);
#elif SPEC_0 == 8u
    uint n_blk256 = K >> 8u;
    uint b256 = blk32 >> 3u;
    uint ib   = blk32 & 7u;
    uint blk_idx = row * n_blk256 + b256;
    uint2 sp = *reinterpret_cast<device const uint2*>(params + blk_idx * 2u);
    uint ls  = ((sp.y >> (4u * ib)) & 0xFu) | ((((sp.x >> 16u) >> (2u * ib)) & 3u) << 4u);
    half hd0 = half(float(as_type<half2>(sp.x).x) * (float(ls) - 32.0f));
    uint sh  = (sub >> 1u) * 4u;
    uint2 qw = *reinterpret_cast<device const uint2*>(codes + blk_idx * 32u + ib * 4u + (sub & 1u) * 2u) >> sh;
    w0 = half2(IQ4NL_MM[qw.x & 0xFu]          * hd0, IQ4NL_MM[(qw.x >> 8u)  & 0xFu] * hd0);
    w1 = half2(IQ4NL_MM[(qw.x >> 16u) & 0xFu] * hd0, IQ4NL_MM[(qw.x >> 24u) & 0xFu] * hd0);
    w2 = half2(IQ4NL_MM[qw.y & 0xFu]          * hd0, IQ4NL_MM[(qw.y >> 8u)  & 0xFu] * hd0);
    w3 = half2(IQ4NL_MM[(qw.y >> 16u) & 0xFu] * hd0, IQ4NL_MM[(qw.y >> 24u) & 0xFu] * hd0);
#elif SPEC_0 == 9u
    device const uint* tab = reinterpret_cast<device const uint*>(aux_in_f);
    uint n_blk256 = K >> 8u;
    uint blk_idx  = row * n_blk256 + (blk32 >> 3u);
    uint ib  = blk32 & 7u;
    uint cb  = blk_idx * 64u, pb = blk_idx * 18u;
    float d  = h16_p(params, pb);
    uint scb = p8(params, pb + 10u + ib);
    float dl = d * (0.5f + float((sub < 2u) ? (scb & 0xFu) : (scb >> 4u))) * 0.25f;
    uint qh  = p8(params, pb + 2u + ib);
    uint idx = ((codes[(cb + 4u * ib) >> 2u] >> (8u * sub)) & 0xFFu) | ((qh << (8u - 2u * sub)) & 0x300u);
    uint sgn = (codes[(cb + 32u + 4u * ib) >> 2u] >> (8u * sub)) & 0xFFu;
    unpack_iq_scaled(tab[1672u + idx], sgn & 0xFu, dl, w0, w1);
    unpack_iq_scaled(tab[2696u + idx], sgn >> 4u,  dl, w2, w3);
#elif SPEC_0 == 10u
    device const uint* tab = reinterpret_cast<device const uint*>(aux_in_f);
    uint n_blk256 = K >> 8u;
    uint blk_idx  = row * n_blk256 + (blk32 >> 3u);
    uint ib  = blk32 & 7u;
    uint cb  = blk_idx * 96u, pb = blk_idx * 2u;
    uint aux = codes[(cb + 64u + 4u * ib) >> 2u];
    float db = h16_p(params, pb) * (0.5f + float(aux >> 28u)) * 0.5f;
    uint idx_pair = (codes[((cb + 8u * ib) >> 2u) + (sub >> 1u)] >> (16u * (sub & 1u))) & 0xFFFFu;
    uint sgn = tab[8u + ((aux >> (7u * sub)) & 127u)];
    unpack_iq_scaled(tab[3720u + (idx_pair & 0xFFu)], sgn & 0xFu, db, w0, w1);
    unpack_iq_scaled(tab[3720u + (idx_pair >> 8u)],   sgn >> 4u,  db, w2, w3);
#elif SPEC_0 == 11u
    device const uint* tab = reinterpret_cast<device const uint*>(aux_in_f);
    uint n_blk256 = K >> 8u;
    uint blk_idx  = row * n_blk256 + (blk32 >> 3u);
    uint ib  = blk32 & 7u;
    uint cb  = blk_idx * 64u, pb = blk_idx * 46u;
    uint hi2 = ib >> 1u, hf = ib & 1u;
    float db = h16_p(params, pb) * float(1 + 2 * int((p8(params, pb + 42u + hi2) >> (4u * hf)) & 0xFu));
    uint qhb = p8(params, pb + 2u + 2u * hi2 + hf);
    uint qo  = 16u * hi2 + 8u * hf, so = 8u * hi2 + 4u * hf;
    uint idx_pair = (codes[((cb + qo) >> 2u) + (sub >> 1u)] >> (16u * (sub & 1u))) & 0xFFFFu;
    uint i1  = (idx_pair & 0xFFu) | ((qhb << (8u - 2u * sub)) & 0x100u);
    uint i2  = (idx_pair >> 8u)   | ((qhb << (7u - 2u * sub)) & 0x100u);
    uint sgn = p8(params, pb + 10u + so + sub);
    unpack_iq_scaled(tab[3976u + i1], sgn & 0xFu, db, w0, w1);
    unpack_iq_scaled(tab[3976u + i2], sgn >> 4u,  db, w2, w3);
#elif SPEC_0 == 12u
    // Q2_K (64B codes + 20B params per 256-elem block)
    uint n_blk256 = K >> 8u;
    uint blk_idx  = row * n_blk256 + (blk32 >> 3u);
    uint ib  = blk32 & 7u;
    uint pb  = blk_idx * 20u;
    float d  = h16_p(params, pb + 16u), dmin = h16_p(params, pb + 18u);
    uint sc  = p8(params, pb + ib * 2u + (sub >> 1u));
    float dl = d * float(sc & 15u), ml = dmin * float(sc >> 4u);
    uint qo  = ((blk_idx * 64u + (ib >> 2u) * 32u) >> 2u) + sub * 2u;
    uint sh  = (ib & 3u) * 2u;
    uint q0  = (codes[qo]      >> sh) & 0x03030303u;
    uint q1  = (codes[qo + 1u] >> sh) & 0x03030303u;
    w0 = half2(fma(float2(float(q0 & 3u),         float((q0 >>  8u) & 3u)), dl, -ml));
    w1 = half2(fma(float2(float((q0 >> 16u) & 3u), float((q0 >> 24u) & 3u)), dl, -ml));
    w2 = half2(fma(float2(float(q1 & 3u),         float((q1 >>  8u) & 3u)), dl, -ml));
    w3 = half2(fma(float2(float((q1 >> 16u) & 3u), float((q1 >> 24u) & 3u)), dl, -ml));
#elif SPEC_0 == 13u
    // Q3_K (96B codes + 14B params per 256-elem block)
    uint n_blk256 = K >> 8u;
    uint blk_idx  = row * n_blk256 + (blk32 >> 3u);
    uint ib  = blk32 & 7u;
    uint pb  = blk_idx * 14u;
    float d_all = h16_p(params, pb + 12u);
    uint sc0 = p8(params, pb)    | (p8(params, pb+1u)<<8u) | (p8(params, pb+2u)<<16u)  | (p8(params, pb+3u)<<24u);
    uint sc1 = p8(params, pb+4u) | (p8(params, pb+5u)<<8u) | (p8(params, pb+6u)<<16u)  | (p8(params, pb+7u)<<24u);
    uint tmp = p8(params, pb+8u) | (p8(params, pb+9u)<<8u) | (p8(params, pb+10u)<<16u) | (p8(params, pb+11u)<<24u);
    uint km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
    uint aux[4] = {
        (sc0 & km2) | ((tmp & km1) << 4u),
        (sc1 & km2) | (((tmp >> 2u) & km1) << 4u),
        ((sc0 >> 4u) & km2) | (((tmp >> 4u) & km1) << 4u),
        ((sc1 >> 4u) & km2) | (((tmp >> 6u) & km1) << 4u)
    };
    uint is_idx = ib * 2u + (sub >> 1u);
    float dl = d_all * float(int((aux[is_idx >> 2u] >> ((is_idx & 3u) * 8u)) & 0xFFu) - 32);
    uint cb = blk_idx * 96u, shift = (ib & 3u) * 2u;
    uint hb = (cb >> 2u) + sub * 2u, qb = ((cb + 32u + (ib >> 2u) * 32u) >> 2u) + sub * 2u;
    uint q0 = ((codes[qb]      >> shift) & 0x03030303u) | (((codes[hb]      >> ib) & 0x01010101u) << 2u);
    uint q1 = ((codes[qb + 1u] >> shift) & 0x03030303u) | (((codes[hb + 1u] >> ib) & 0x01010101u) << 2u);
    w0 = half2(float2(float(int(q0 & 7u) - 4),         float(int((q0 >>  8u) & 7u) - 4)) * dl);
    w1 = half2(float2(float(int((q0 >> 16u) & 7u) - 4), float(int((q0 >> 24u) & 7u) - 4)) * dl);
    w2 = half2(float2(float(int(q1 & 7u) - 4),         float(int((q1 >>  8u) & 7u) - 4)) * dl);
    w3 = half2(float2(float(int((q1 >> 16u) & 7u) - 4), float(int((q1 >> 24u) & 7u) - 4)) * dl);
#elif SPEC_0 == 14u || SPEC_0 == 15u
    // 14=IQ2_XS (64B+10B), 15=IQ2_XXS (64B+2B)
    device const uint* tab = reinterpret_cast<device const uint*>(aux_in_f);
    uint n_blk256 = K >> 8u;
    uint blk_idx  = row * n_blk256 + (blk32 >> 3u);
    uint ib  = blk32 & 7u;
    uint cb  = blk_idx * 64u;
    float dl;
    uint idx, sgn;
    if (FMT == 14u) {
        uint pb  = blk_idx * 10u;
        uint scb = p8(params, pb + 2u + ib);
        dl = h16_p(params, pb) * (0.5f + float((sub < 2u) ? (scb & 0xFu) : (scb >> 4u))) * 0.25f;
        uint qv = (codes[((cb + 8u * ib) >> 2u) + (sub >> 1u)] >> (16u * (sub & 1u))) & 0xFFFFu;
        idx = qv & 511u;
        sgn = tab[8u + (qv >> 9u)];
    } else {
        uint pb = blk_idx * 2u;
        uint2 u2 = *reinterpret_cast<device const uint2*>(codes + ((cb + 8u * ib) >> 2u));
        dl  = h16_p(params, pb) * (0.5f + float(u2.y >> 28u)) * 0.25f;
        idx = (u2.x >> (8u * sub)) & 0xFFu;
        sgn = tab[8u + ((u2.y >> (7u * sub)) & 127u)];
    }
    constexpr uint GL = (FMT == 14u) ? 648u : 136u;
    constexpr uint GH = (FMT == 14u) ? 1160u : 392u;
    unpack_iq_scaled(tab[GL + idx], sgn & 0xFu, dl, w0, w1);
    unpack_iq_scaled(tab[GH + idx], sgn >> 4u,  dl, w2, w3);
#elif SPEC_0 == 16u || SPEC_0 == 17u
    // 16=IQ1_S (32B+18B), 17=IQ1_M (32B+24B)
    device const uint* tab = reinterpret_cast<device const uint*>(aux_in_f);
    constexpr uint PB = (FMT == 16u) ? 18u : 24u;
    uint n_blk256 = K >> 8u;
    uint blk_idx  = row * n_blk256 + (blk32 >> 3u);
    uint ib   = blk32 & 7u;
    uint cb   = blk_idx * 32u, pb = blk_idx * PB;
    uint qs_b = (codes[(cb + 4u * ib) >> 2u] >> (8u * sub)) & 0xFFu;
    float dl, dv;
    uint gidx;
    if (FMT == 16u) {
        uint qh_ib = p8(params, pb + 2u + 2u * ib) | (p8(params, pb + 3u + 2u * ib) << 8u);
        dl   = h16_p(params, pb) * float(2u * ((qh_ib >> 12u) & 7u) + 1u);
        dv   = ((qh_ib & 0x8000u) != 0u) ? -0.125f : 0.125f;
        gidx = qs_b | (((qh_ib >> (3u * sub)) & 7u) << 8u);
    } else {
        uint sc0 = p8(params, pb + 16u) | (p8(params, pb + 17u) << 8u);
        uint sc1 = p8(params, pb + 18u) | (p8(params, pb + 19u) << 8u);
        uint sc2 = p8(params, pb + 20u) | (p8(params, pb + 21u) << 8u);
        uint sc3 = p8(params, pb + 22u) | (p8(params, pb + 23u) << 8u);
        uint d_bits = (sc0 >> 12u) | ((sc1 >> 8u) & 0x00F0u) | ((sc2 >> 4u) & 0x0F00u) | (sc3 & 0xF000u);
        float d = float(as_type<half2>(d_bits).x);
        uint sw = ((ib >> 1u) == 0u) ? sc0 : (((ib >> 1u) == 1u) ? sc1 : (((ib >> 1u) == 2u) ? sc2 : sc3));
        uint sh = 6u * (ib & 1u) + ((sub < 2u) ? 0u : 3u);
        dl = d * float(2u * ((sw >> sh) & 7u) + 1u);
        uint qhb = p8(params, pb + 2u * ib + (sub >> 1u));
        gidx = qs_b | (((sub & 1u) == 0u) ? ((qhb << 8u) & 0x700u) : ((qhb << 4u) & 0x700u));
        dv   = ((qhb & (((sub & 1u) == 0u) ? 0x08u : 0x80u)) != 0u) ? -0.125f : 0.125f;
    }
    char4 g1 = as_type<char4>(tab[4488u + gidx]), g2 = as_type<char4>(tab[6536u + gidx]);
    w0 = half2((float(g1.x) + dv) * dl, (float(g1.y) + dv) * dl);
    w1 = half2((float(g1.z) + dv) * dl, (float(g1.w) + dv) * dl);
    w2 = half2((float(g2.x) + dv) * dl, (float(g2.y) + dv) * dl);
    w3 = half2((float(g2.z) + dv) * dl, (float(g2.w) + dv) * dl);
#elif SPEC_0 >= 18u && SPEC_0 <= 22u
    // 18=Q4_0, 19=Q4_1, 20=Q5_0, 21=Q5_1, 22=IQ4_NL (32-elem blocks)
    constexpr uint PB = (FMT == 18u || FMT == 22u) ? 2u : ((FMT == 19u) ? 4u : ((FMT == 20u) ? 6u : 8u));
    uint b32 = row * n_blk32 + blk32;
    float d;
    float mv;
    uint qh = 0u;
    if (FMT == 20u) {
        device const ushort* p16 = reinterpret_cast<device const ushort*>(params) + b32 * 3u;
        d  = float(as_type<half>(p16[0]));
        mv = -16.0f * d;
        qh = uint(p16[1]) | (uint(p16[2]) << 16u);
    } else {
        uint pb = b32 * PB;
        d  = h16_p(params, pb);
        mv = (FMT == 18u) ? (-8.0f * d) : ((FMT == 22u) ? 0.0f : h16_p(params, pb + 2u));
        if (FMT == 21u) {
            qh = p8(params, pb+4u)|(p8(params, pb+5u)<<8u)|(p8(params, pb+6u)<<16u)|(p8(params, pb+7u)<<24u);
        }
    }
    uint sh  = (sub >> 1u) * 4u;
    uint2 qw = (*reinterpret_cast<device const uint2*>(codes + b32 * 4u + (sub & 1u) * 2u) >> sh) & 0x0F0F0F0Fu;
    if (FMT == 22u) {
        half hd = half(d);
        w0 = half2(IQ4NL_MM[qw.x & 0xFu]          * hd, IQ4NL_MM[(qw.x >> 8u)  & 0xFu] * hd);
        w1 = half2(IQ4NL_MM[(qw.x >> 16u) & 0xFu] * hd, IQ4NL_MM[(qw.x >> 24u) & 0xFu] * hd);
        w2 = half2(IQ4NL_MM[qw.y & 0xFu]          * hd, IQ4NL_MM[(qw.y >> 8u)  & 0xFu] * hd);
        w3 = half2(IQ4NL_MM[(qw.y >> 16u) & 0xFu] * hd, IQ4NL_MM[(qw.y >> 24u) & 0xFu] * hd);
    } else {
        uint hb = (qh >> (sub * 8u)) & 0xFFu;
        uint h0 = ((hb & 0xFu) * 0x02040810u) & 0x10101010u;
        uint h1 = ((hb >> 4u)  * 0x02040810u) & 0x10101010u;
        uchar4 u0 = as_type<uchar4>(qw.x | h0), u1 = as_type<uchar4>(qw.y | h1);
        w0 = half2(fma(float(u0.x), d, mv), fma(float(u0.y), d, mv));
        w1 = half2(fma(float(u0.z), d, mv), fma(float(u0.w), d, mv));
        w2 = half2(fma(float(u1.x), d, mv), fma(float(u1.y), d, mv));
        w3 = half2(fma(float(u1.z), d, mv), fma(float(u1.w), d, mv));
    }
#elif SPEC_0 == 25u
    // 25=MXFP4 (32-elem blocks: 1B E8M0 scale + 16B E2M1 nibbles)
    uint b32 = row * n_blk32 + blk32;
    uint ex = p8(params, b32);
    float d = as_type<float>((ex < 2u) ? (0x00200000u << ex) : ((ex - 1u) << 23u));
    uint sh = (sub >> 1u) * 4u;
    uint2 qw = (*reinterpret_cast<device const uint2*>(codes + b32 * 4u + (sub & 1u) * 2u) >> sh) & 0x0F0F0F0Fu;
    w0 = half2(float2(e2m1_f(qw.x & 15u),          e2m1_f((qw.x >>  8u) & 15u)) * d);
    w1 = half2(float2(e2m1_f((qw.x >> 16u) & 15u), e2m1_f((qw.x >> 24u) & 15u)) * d);
    w2 = half2(float2(e2m1_f(qw.y & 15u),          e2m1_f((qw.y >>  8u) & 15u)) * d);
    w3 = half2(float2(e2m1_f((qw.y >> 16u) & 15u), e2m1_f((qw.y >> 24u) & 15u)) * d);
#else
    uint off = row * K + k0 + sub * 8u;
    w0 = half2(as_type<float>(codes[off + 0u]), as_type<float>(codes[off + 1u]));
    w1 = half2(as_type<float>(codes[off + 2u]), as_type<float>(codes[off + 3u]));
    w2 = half2(as_type<float>(codes[off + 4u]), as_type<float>(codes[off + 5u]));
    w3 = half2(as_type<float>(codes[off + 6u]), as_type<float>(codes[off + 7u]));
#endif
}
#endif

inline void decode_nvfp4_32(
    uint sub,
    uint row,
    uint k_cur,
    uint K,
    device const uint* codes,
    device const uint* params,
    threadgroup half2* sb_base
) {
    uint n_b64  = K >> 6u;
    uint b64    = k_cur >> 6u;
    uint half64 = (k_cur >> 5u) & 1u;
    uint sb_loc = sub >> 1u;
    uint hsub   = sub & 1u;
    uint sb     = half64 * 2u + sb_loc;
    uint dbyte  = (params[row * n_b64 + b64] >> (sb * 8u)) & 0xFFu;
    float d     = ue4m3_half(dbyte);
    uint raw    = codes[(row * n_b64 + b64) * 8u + sb * 2u + hsub];
    uint nlo    = raw & 0x0F0F0F0Fu;
    uint nhi    = (raw >> 4u) & 0x0F0F0F0Fu;
    threadgroup half2* sb_dst = sb_base + sb_loc * 8u;
    sb_dst[hsub * 2u + 0u]      = half2(float2(e2m1_f(nlo & 15u),         e2m1_f((nlo >>  8u) & 15u)) * d);
    sb_dst[hsub * 2u + 1u]      = half2(float2(e2m1_f((nlo >> 16u) & 15u), e2m1_f((nlo >> 24u) & 15u)) * d);
    sb_dst[4u + hsub * 2u + 0u] = half2(float2(e2m1_f(nhi & 15u),         e2m1_f((nhi >>  8u) & 15u)) * d);
    sb_dst[4u + hsub * 2u + 1u] = half2(float2(e2m1_f((nhi >> 16u) & 15u), e2m1_f((nhi >> 24u) & 15u)) * d);
}

inline void load_w_tile(
    uint tid,
    uint lane,
    uint r_base,
    uint k0,
    uint total_rows,
    uint K,
    device const uint* codes,
    device const uint* params,
    device const float* aux_in_f,
    threadgroup half2* sh_a
) {
    uint sub = tid & 3u;
    ushort leader = ushort(lane & ~3u);
    if (BK == 64u && BM == 16u && WG_SIZE == 128u) {
        uint r_loc  = tid >> 3u;
        uint half_k = (tid >> 2u) & 1u;
        uint k_cur  = k0 + half_k * 32u;
        uint row    = r_base + r_loc;
        uint dst    = r_loc * STRIDE2 + half_k * 16u + sub * 4u;
        if (row >= total_rows || k_cur >= K) {
            sh_a[dst + 0u] = half2(0.0h); sh_a[dst + 1u] = half2(0.0h);
            sh_a[dst + 2u] = half2(0.0h); sh_a[dst + 3u] = half2(0.0h);
            return;
        }
#if SPEC_0 == 7u
        decode_nvfp4_32(sub, row, k_cur, K, codes, params, sh_a + r_loc * STRIDE2 + half_k * 16u);
        return;
#else
        half2 w0, w1, w2, w3;
        decode_w8_sub(sub, leader, row, k_cur, K, codes, params, aux_in_f, w0, w1, w2, w3);
        sh_a[dst + 0u] = w0; sh_a[dst + 1u] = w1; sh_a[dst + 2u] = w2; sh_a[dst + 3u] = w3;
        return;
#endif
    }
    if (BK == 64u) {
        // `WG_SIZE / 4` rows/pass x 4 lanes/row: each thread unpacks TWO adjacent 32-weight sub-blocks (`64` weights/row!)
        constexpr uint r_step64 = WG_SIZE >> 2u;
        for (uint r_loc = tid >> 2u; r_loc < BM; r_loc += r_step64) {
            uint row  = r_base + r_loc;
            uint dst0 = r_loc * STRIDE2 + sub * 4u;
            uint dst1 = dst0 + 16u;
            if (row >= total_rows) {
                sh_a[dst0 + 0u] = half2(0.0h); sh_a[dst0 + 1u] = half2(0.0h);
                sh_a[dst0 + 2u] = half2(0.0h); sh_a[dst0 + 3u] = half2(0.0h);
                sh_a[dst1 + 0u] = half2(0.0h); sh_a[dst1 + 1u] = half2(0.0h);
                sh_a[dst1 + 2u] = half2(0.0h); sh_a[dst1 + 3u] = half2(0.0h);
                continue;
            }
#if SPEC_0 == 0u
            if (k0 + 32u < K) {
                uint n_blk32 = K >> 5u;
                uint b32 = row * n_blk32 + (k0 >> 5u);
                half2 d01 = ((b32 & 1u) == 0u)
                    ? as_type<half2>(params[b32 >> 1u])
                    : half2(half(h16_idx(params, b32)), half(h16_idx(params, b32 + 1u)));
                uint cbase = b32 * 8u + sub * 2u;
                uint2 qw0 = *reinterpret_cast<device const uint2*>(codes + cbase);
                uint2 qw1 = *reinterpret_cast<device const uint2*>(codes + cbase + 8u);
                char4 a0 = as_type<char4>(qw0.x), a1 = as_type<char4>(qw0.y);
                char4 b0 = as_type<char4>(qw1.x), b1 = as_type<char4>(qw1.y);
                sh_a[dst0 + 0u] = half2(half(a0.x), half(a0.y)) * d01.x;
                sh_a[dst0 + 1u] = half2(half(a0.z), half(a0.w)) * d01.x;
                sh_a[dst0 + 2u] = half2(half(a1.x), half(a1.y)) * d01.x;
                sh_a[dst0 + 3u] = half2(half(a1.z), half(a1.w)) * d01.x;
                sh_a[dst1 + 0u] = half2(half(b0.x), half(b0.y)) * d01.y;
                sh_a[dst1 + 1u] = half2(half(b0.z), half(b0.w)) * d01.y;
                sh_a[dst1 + 2u] = half2(half(b1.x), half(b1.y)) * d01.y;
                sh_a[dst1 + 3u] = half2(half(b1.z), half(b1.w)) * d01.y;
                continue;
            }
#elif SPEC_0 == 1u
            if (k0 + 32u < K) {
                uint n_blk256 = K >> 8u;
                uint b256 = k0 >> 8u;
                uint pair = (k0 >> 6u) & 3u;
                uint ib0  = pair * 2u, ib1 = ib0 + 1u;
                uint blk_idx = row * n_blk256 + b256;
                uint4 pv = *reinterpret_cast<device const uint4*>(params + blk_idx * 4u);
                half2 d_dm = as_type<half2>(pv.x);
                uint sc0, mn0, sc1, mn1;
                if (ib0 < 4u) {
                    uint s0 = ib0 * 8u, s1 = ib1 * 8u;
                    sc0 = (pv.y >> s0) & 63u; mn0 = (pv.z >> s0) & 63u;
                    sc1 = (pv.y >> s1) & 63u; mn1 = (pv.z >> s1) & 63u;
                } else {
                    uint s0 = (ib0 - 4u) * 8u, s1 = (ib1 - 4u) * 8u;
                    uint pw0 = (pv.w >> s0) & 0xFFu, pw1 = (pv.w >> s1) & 0xFFu;
                    sc0 = (pw0 & 0xFu) | (((pv.y >> (s0 + 6u)) & 3u) << 4u);
                    mn0 = (pw0 >> 4u)  | (((pv.z >> (s0 + 6u)) & 3u) << 4u);
                    sc1 = (pw1 & 0xFu) | (((pv.y >> (s1 + 6u)) & 3u) << 4u);
                    mn1 = (pw1 >> 4u)  | (((pv.z >> (s1 + 6u)) & 3u) << 4u);
                }
                uint2 qw = *reinterpret_cast<device const uint2*>(codes + blk_idx * 32u + pair * 8u + sub * 2u);
                uint2 qhi = qw >> 4u;
                float2 dsh0 = float2(float(d_dm.x) * float(sc0) * 0x1p24f), mdm0 = float2(-float(d_dm.y) * float(mn0));
                float2 dsh1 = float2(float(d_dm.x) * float(sc1) * 0x1p24f), mdm1 = float2(-float(d_dm.y) * float(mn1));
                uint a0 = (qw.x & 0x000Fu) | ((qw.x & 0x0F00u) << 8u);
                uint a1 = ((qw.x >> 16u) & 0x000Fu) | (((qw.x >> 16u) & 0x0F00u) << 8u);
                uint a2 = (qw.y & 0x000Fu) | ((qw.y & 0x0F00u) << 8u);
                uint a3 = ((qw.y >> 16u) & 0x000Fu) | (((qw.y >> 16u) & 0x0F00u) << 8u);
                uint b0 = (qhi.x & 0x000Fu) | ((qhi.x & 0x0F00u) << 8u);
                uint b1 = ((qhi.x >> 16u) & 0x000Fu) | (((qhi.x >> 16u) & 0x0F00u) << 8u);
                uint b2 = (qhi.y & 0x000Fu) | ((qhi.y & 0x0F00u) << 8u);
                uint b3 = ((qhi.y >> 16u) & 0x000Fu) | (((qhi.y >> 16u) & 0x0F00u) << 8u);
                sh_a[dst0 + 0u] = half2(fma(float2(as_type<half2>(a0)), dsh0, mdm0));
                sh_a[dst0 + 1u] = half2(fma(float2(as_type<half2>(a1)), dsh0, mdm0));
                sh_a[dst0 + 2u] = half2(fma(float2(as_type<half2>(a2)), dsh0, mdm0));
                sh_a[dst0 + 3u] = half2(fma(float2(as_type<half2>(a3)), dsh0, mdm0));
                sh_a[dst1 + 0u] = half2(fma(float2(as_type<half2>(b0)), dsh1, mdm1));
                sh_a[dst1 + 1u] = half2(fma(float2(as_type<half2>(b1)), dsh1, mdm1));
                sh_a[dst1 + 2u] = half2(fma(float2(as_type<half2>(b2)), dsh1, mdm1));
                sh_a[dst1 + 3u] = half2(fma(float2(as_type<half2>(b3)), dsh1, mdm1));
                continue;
            }
#elif SPEC_0 == 2u
            if (k0 + 32u < K) {
                uint n_blk256 = K >> 8u;
                uint b256 = k0 >> 8u;
                uint pair = (k0 >> 6u) & 3u;
                uint ib0  = pair * 2u, ib1 = ib0 + 1u;
                uint blk_idx = row * n_blk256 + b256;
                uint4 pv = *reinterpret_cast<device const uint4*>(params + blk_idx * 4u);
                half2 d_dm = as_type<half2>(pv.x);
                uint sc0, mn0, sc1, mn1;
                if (ib0 < 4u) {
                    uint s0 = ib0 * 8u, s1 = ib1 * 8u;
                    sc0 = (pv.y >> s0) & 63u; mn0 = (pv.z >> s0) & 63u;
                    sc1 = (pv.y >> s1) & 63u; mn1 = (pv.z >> s1) & 63u;
                } else {
                    uint s0 = (ib0 - 4u) * 8u, s1 = (ib1 - 4u) * 8u;
                    uint pw0 = (pv.w >> s0) & 0xFFu, pw1 = (pv.w >> s1) & 0xFFu;
                    sc0 = (pw0 & 0xFu) | (((pv.y >> (s0 + 6u)) & 3u) << 4u);
                    mn0 = (pw0 >> 4u)  | (((pv.z >> (s0 + 6u)) & 3u) << 4u);
                    sc1 = (pw1 & 0xFu) | (((pv.y >> (s1 + 6u)) & 3u) << 4u);
                    mn1 = (pw1 >> 4u)  | (((pv.z >> (s1 + 6u)) & 3u) << 4u);
                }
                uint c_u32 = blk_idx * 40u;
                uint2 qw = *reinterpret_cast<device const uint2*>(codes + c_u32 + 8u + pair * 8u + sub * 2u);
                uint2 hw = *reinterpret_cast<device const uint2*>(codes + c_u32 + sub * 2u);
                uint2 qlo = (qw & 0x0F0F0F0Fu) | (((hw >> ib0) & 0x01010101u) << 4u);
                uint2 qhi = ((qw >> 4u) & 0x0F0F0F0Fu) | (((hw >> ib1) & 0x01010101u) << 4u);
                half2 dsh0 = half2(half(float(d_dm.x) * float(sc0))), mdm0 = half2(half(-float(d_dm.y) * float(mn0)));
                half2 dsh1 = half2(half(float(d_dm.x) * float(sc1))), mdm1 = half2(half(-float(d_dm.y) * float(mn1)));
                uchar4 a0 = as_type<uchar4>(qlo.x), a1 = as_type<uchar4>(qlo.y);
                uchar4 b0 = as_type<uchar4>(qhi.x), b1 = as_type<uchar4>(qhi.y);
                sh_a[dst0 + 0u] = fma(half2(half(a0.x), half(a0.y)), dsh0, mdm0);
                sh_a[dst0 + 1u] = fma(half2(half(a0.z), half(a0.w)), dsh0, mdm0);
                sh_a[dst0 + 2u] = fma(half2(half(a1.x), half(a1.y)), dsh0, mdm0);
                sh_a[dst0 + 3u] = fma(half2(half(a1.z), half(a1.w)), dsh0, mdm0);
                sh_a[dst1 + 0u] = fma(half2(half(b0.x), half(b0.y)), dsh1, mdm1);
                sh_a[dst1 + 1u] = fma(half2(half(b0.z), half(b0.w)), dsh1, mdm1);
                sh_a[dst1 + 2u] = fma(half2(half(b1.x), half(b1.y)), dsh1, mdm1);
                sh_a[dst1 + 3u] = fma(half2(half(b1.z), half(b1.w)), dsh1, mdm1);
                continue;
            }
#elif SPEC_0 == 3u
            if (k0 + 32u < K) {
                // Q6_K: ONE `params` header read + ONE `qho` high-bit load unpacks BOTH `r0 = 0/2` AND `r1 = 1/3` (`64` weights)!
                uint n_blk256 = K >> 8u;
                uint b256 = k0 >> 8u;
                uint ib0  = (k0 >> 5u) & 6u;
                uint n    = (ib0 >> 2u) * 128u;
                uint r0   = ib0 & 3u; // 0 or 2
                uint r1   = r0 + 1u;  // 1 or 3
                uint blk_idx = row * n_blk256 + b256;
                device const uchar* p_bytes = reinterpret_cast<device const uchar*>(params) + blk_idx * 18u;
                float d = float(*reinterpret_cast<device const half*>(p_bytes + 16u));
                uint sc_base = (n >> 4u) + 2u * r0 + (sub >> 1u);
                float ds0 = d * float(int(reinterpret_cast<device const char*>(p_bytes)[sc_base]));
                float ds1 = d * float(int(reinterpret_cast<device const char*>(p_bytes)[sc_base + 2u]));
                uint cb   = blk_idx * 192u;
                uint qlo0 = ((cb + (n >> 1u)) >> 2u) + sub * 2u;
                uint qho  = ((cb + 128u + (n >> 2u)) >> 2u) + sub * 2u;
                uint sh   = (r0 >= 2u) ? 4u : 0u;
                uint bsh0 = 2u * r0, bsh1 = 2u * r1;
                uint2 qlo_a = *reinterpret_cast<device const uint2*>(codes + qlo0);
                uint2 qlo_b = *reinterpret_cast<device const uint2*>(codes + qlo0 + 8u);
                uint2 qho2  = *reinterpret_cast<device const uint2*>(codes + qho);
                uchar4 a0 = as_type<uchar4>(((qlo_a.x >> sh) & 0x0F0F0F0Fu) | (((qho2.x >> bsh0) & 0x03030303u) << 4u));
                uchar4 a1 = as_type<uchar4>(((qlo_a.y >> sh) & 0x0F0F0F0Fu) | (((qho2.y >> bsh0) & 0x03030303u) << 4u));
                uchar4 b0 = as_type<uchar4>(((qlo_b.x >> sh) & 0x0F0F0F0Fu) | (((qho2.x >> bsh1) & 0x03030303u) << 4u));
                uchar4 b1 = as_type<uchar4>(((qlo_b.y >> sh) & 0x0F0F0F0Fu) | (((qho2.y >> bsh1) & 0x03030303u) << 4u));
                sh_a[dst0 + 0u] = half2(float2(float(int(a0.x) - 32), float(int(a0.y) - 32)) * ds0);
                sh_a[dst0 + 1u] = half2(float2(float(int(a0.z) - 32), float(int(a0.w) - 32)) * ds0);
                sh_a[dst0 + 2u] = half2(float2(float(int(a1.x) - 32), float(int(a1.y) - 32)) * ds0);
                sh_a[dst0 + 3u] = half2(float2(float(int(a1.z) - 32), float(int(a1.w) - 32)) * ds0);
                sh_a[dst1 + 0u] = half2(float2(float(int(b0.x) - 32), float(int(b0.y) - 32)) * ds1);
                sh_a[dst1 + 1u] = half2(float2(float(int(b0.z) - 32), float(int(b0.w) - 32)) * ds1);
                sh_a[dst1 + 2u] = half2(float2(float(int(b1.x) - 32), float(int(b1.y) - 32)) * ds1);
                sh_a[dst1 + 3u] = half2(float2(float(int(b1.z) - 32), float(int(b1.w) - 32)) * ds1);
                continue;
            }
#elif SPEC_0 == 8u
            if (k0 + 32u < K) {
                uint n_blk256 = K >> 8u;
                uint b256 = k0 >> 8u;
                uint ib0  = (k0 >> 5u) & 6u, ib1 = ib0 + 1u;
                uint blk_idx = row * n_blk256 + b256;
                uint2 sp = *reinterpret_cast<device const uint2*>(params + blk_idx * 2u);
                float d_sup = float(as_type<half2>(sp.x).x);
                uint ls0 = ((sp.y >> (4u * ib0)) & 0xFu) | ((((sp.x >> 16u) >> (2u * ib0)) & 3u) << 4u);
                uint ls1 = ((sp.y >> (4u * ib1)) & 0xFu) | ((((sp.x >> 16u) >> (2u * ib1)) & 3u) << 4u);
                half2 hd0 = half2(half(d_sup * (float(ls0) - 32.0f)));
                half2 hd1 = half2(half(d_sup * (float(ls1) - 32.0f)));
                uint sh  = (sub >> 1u) * 4u;
                uint cbase = blk_idx * 32u + ib0 * 4u + (sub & 1u) * 2u;
                uint2 qw0 = *reinterpret_cast<device const uint2*>(codes + cbase) >> sh;
                uint2 qw1 = *reinterpret_cast<device const uint2*>(codes + cbase + 4u) >> sh;
                sh_a[dst0 + 0u] = half2(IQ4NL_MM[qw0.x & 0xFu],          IQ4NL_MM[(qw0.x >> 8u)  & 0xFu]) * hd0;
                sh_a[dst0 + 1u] = half2(IQ4NL_MM[(qw0.x >> 16u) & 0xFu], IQ4NL_MM[(qw0.x >> 24u) & 0xFu]) * hd0;
                sh_a[dst0 + 2u] = half2(IQ4NL_MM[qw0.y & 0xFu],          IQ4NL_MM[(qw0.y >> 8u)  & 0xFu]) * hd0;
                sh_a[dst0 + 3u] = half2(IQ4NL_MM[(qw0.y >> 16u) & 0xFu], IQ4NL_MM[(qw0.y >> 24u) & 0xFu]) * hd0;
                sh_a[dst1 + 0u] = half2(IQ4NL_MM[qw1.x & 0xFu],          IQ4NL_MM[(qw1.x >> 8u)  & 0xFu]) * hd1;
                sh_a[dst1 + 1u] = half2(IQ4NL_MM[(qw1.x >> 16u) & 0xFu], IQ4NL_MM[(qw1.x >> 24u) & 0xFu]) * hd1;
                sh_a[dst1 + 2u] = half2(IQ4NL_MM[qw1.y & 0xFu],          IQ4NL_MM[(qw1.y >> 8u)  & 0xFu]) * hd1;
                sh_a[dst1 + 3u] = half2(IQ4NL_MM[(qw1.y >> 16u) & 0xFu], IQ4NL_MM[(qw1.y >> 24u) & 0xFu]) * hd1;
                continue;
            }
#elif SPEC_0 == 22u
            {
                uint n_blk32 = K >> 5u;
                uint b0 = row * n_blk32 + (k0 >> 5u);
                device const half* params_h = reinterpret_cast<device const half*>(params);
                uint dr = r_loc * STRIDE2;
                half2 hd0 = half2(params_h[b0]);
                uint v0 = codes[b0 * 4u + sub], v0h = v0 >> 4u;
                sh_a[dr + sub * 2u + 0u]      = half2(IQ4NL_MM[v0  & 15u],         IQ4NL_MM[(v0  >>  8u) & 15u]) * hd0;
                sh_a[dr + sub * 2u + 1u]      = half2(IQ4NL_MM[(v0  >> 16u) & 15u], IQ4NL_MM[(v0  >> 24u) & 15u]) * hd0;
                sh_a[dr + 8u + sub * 2u + 0u] = half2(IQ4NL_MM[v0h & 15u],         IQ4NL_MM[(v0h >>  8u) & 15u]) * hd0;
                sh_a[dr + 8u + sub * 2u + 1u] = half2(IQ4NL_MM[(v0h >> 16u) & 15u], IQ4NL_MM[(v0h >> 24u) & 15u]) * hd0;
                if (k0 + 32u < K) {
                    uint b1 = b0 + 1u;
                    half2 hd1 = half2(params_h[b1]);
                    uint v1 = codes[b1 * 4u + sub], v1h = v1 >> 4u;
                    sh_a[dr + 16u + sub * 2u + 0u] = half2(IQ4NL_MM[v1  & 15u],         IQ4NL_MM[(v1  >>  8u) & 15u]) * hd1;
                    sh_a[dr + 16u + sub * 2u + 1u] = half2(IQ4NL_MM[(v1  >> 16u) & 15u], IQ4NL_MM[(v1  >> 24u) & 15u]) * hd1;
                    sh_a[dr + 24u + sub * 2u + 0u] = half2(IQ4NL_MM[v1h & 15u],         IQ4NL_MM[(v1h >>  8u) & 15u]) * hd1;
                    sh_a[dr + 24u + sub * 2u + 1u] = half2(IQ4NL_MM[(v1h >> 16u) & 15u], IQ4NL_MM[(v1h >> 24u) & 15u]) * hd1;
                } else {
                    sh_a[dst1 + 0u] = half2(0.0h); sh_a[dst1 + 1u] = half2(0.0h);
                    sh_a[dst1 + 2u] = half2(0.0h); sh_a[dst1 + 3u] = half2(0.0h);
                }
                continue;
            }
#endif
#if SPEC_0 == 7u
            decode_nvfp4_32(sub, row, k0, K, codes, params, sh_a + r_loc * STRIDE2);
            if (k0 + 32u < K) {
                decode_nvfp4_32(sub, row, k0 + 32u, K, codes, params, sh_a + r_loc * STRIDE2 + 16u);
            } else {
                sh_a[dst1 + 0u] = half2(0.0h); sh_a[dst1 + 1u] = half2(0.0h);
                sh_a[dst1 + 2u] = half2(0.0h); sh_a[dst1 + 3u] = half2(0.0h);
            }
            continue;
#else
            half2 w0, w1, w2, w3;
            decode_w8_sub(sub, leader, row, k0, K, codes, params, aux_in_f, w0, w1, w2, w3);
            sh_a[dst0 + 0u] = w0; sh_a[dst0 + 1u] = w1; sh_a[dst0 + 2u] = w2; sh_a[dst0 + 3u] = w3;
            if (k0 + 32u < K) {
                decode_w8_sub(sub, leader, row, k0 + 32u, K, codes, params, aux_in_f, w0, w1, w2, w3);
                sh_a[dst1 + 0u] = w0; sh_a[dst1 + 1u] = w1; sh_a[dst1 + 2u] = w2; sh_a[dst1 + 3u] = w3;
            } else {
                sh_a[dst1 + 0u] = half2(0.0h); sh_a[dst1 + 1u] = half2(0.0h);
                sh_a[dst1 + 2u] = half2(0.0h); sh_a[dst1 + 3u] = half2(0.0h);
            }
            continue;
#endif
        }
        return;
    }
    uint k_sub = (BK == 128u) ? ((tid >> 2u) & 3u) : 0u;
    uint r_grp = (BK == 128u) ? (tid >> 4u) : (tid >> 2u);
    constexpr uint r_step = (BK == 128u) ? (WG_SIZE >> 4u) : (WG_SIZE >> 2u);
    uint k_cur = k0 + k_sub * 32u;
    uint k2_loc = k_sub * 16u + sub * 4u;

    for (uint r_loc = r_grp; r_loc < BM; r_loc += r_step) {
        uint row = r_base + r_loc;
        uint dst = r_loc * STRIDE2 + k2_loc;
        if (row >= total_rows || k_cur >= K) {
            sh_a[dst + 0u] = half2(0.0h);
            sh_a[dst + 1u] = half2(0.0h);
            sh_a[dst + 2u] = half2(0.0h);
            sh_a[dst + 3u] = half2(0.0h);
            continue;
        }
#if SPEC_0 == 7u
        decode_nvfp4_32(sub, row, k_cur, K, codes, params, sh_a + r_loc * STRIDE2 + k_sub * 16u);
#else
        half2 w0, w1, w2, w3;
        decode_w8_sub(sub, leader, row, k_cur, K, codes, params, aux_in_f, w0, w1, w2, w3);
        sh_a[dst + 0u] = w0;
        sh_a[dst + 1u] = w1;
        sh_a[dst + 2u] = w2;
        sh_a[dst + 3u] = w3;
#endif
    }
}

inline void load_x_tile(
    uint tid,
    uint n_base,
    uint k0,
    uint N,
    uint K,
    device const void* x_raw,
    device const float* x_sa,
    threadgroup half2* sh_b
) {
    if (BK == 64u) {
        // 8 threads per token (`sub8 = tid & 7`) load 64 halfs (`WG_SIZE >> 3` tokens per pass!)
        uint sub8 = tid & 7u;
        constexpr uint n_step64 = WG_SIZE >> 3u;
        for (uint n_loc = tid >> 3u; n_loc < BN; n_loc += n_step64) {
            uint tok   = n_base + n_loc;
            uint k_cur = k0 + sub8 * 8u;
            uint dst   = n_loc * STRIDE2 + sub8 * 4u;
            if (tok >= N || k_cur >= K) {
                sh_b[dst + 0u] = half2(0.0h); sh_b[dst + 1u] = half2(0.0h);
                sh_b[dst + 2u] = half2(0.0h); sh_b[dst + 3u] = half2(0.0h);
            } else if (X_F16 == 1u) {
                device const uint* xu = static_cast<device const uint*>(x_raw);
                uint4 u4 = *reinterpret_cast<device const uint4*>(xu + ((tok * K + k_cur) >> 1u));
                sh_b[dst + 0u] = as_type<half2>(u4.x); sh_b[dst + 1u] = as_type<half2>(u4.y);
                sh_b[dst + 2u] = as_type<half2>(u4.z); sh_b[dst + 3u] = as_type<half2>(u4.w);
            } else if (X_F16 == 2u) {
                device const int* xi = static_cast<device const int*>(x_raw);
                uint off = tok * K + k_cur;
                int2 q2 = *reinterpret_cast<device const int2*>(xi + (off >> 2u));
                char4 c0 = as_type<char4>(q2.x), c1 = as_type<char4>(q2.y);
                half sc = half(x_sa[tok * (K >> 5u) + (k_cur >> 5u)]);
                sh_b[dst + 0u] = half2(half(c0.x), half(c0.y)) * sc;
                sh_b[dst + 1u] = half2(half(c0.z), half(c0.w)) * sc;
                sh_b[dst + 2u] = half2(half(c1.x), half(c1.y)) * sc;
                sh_b[dst + 3u] = half2(half(c1.z), half(c1.w)) * sc;
            } else {
                device const float* xf = static_cast<device const float*>(x_raw);
                uint off = tok * K + k_cur;
                sh_b[dst + 0u] = half2(xf[off + 0u], xf[off + 1u]);
                sh_b[dst + 1u] = half2(xf[off + 2u], xf[off + 3u]);
                sh_b[dst + 2u] = half2(xf[off + 4u], xf[off + 5u]);
                sh_b[dst + 3u] = half2(xf[off + 6u], xf[off + 7u]);
            }
        }
        return;
    }
    uint sub = tid & 3u;
    uint k_sub = (BK == 128u) ? ((tid >> 2u) & 3u) : 0u;
    uint n_grp = (BK == 128u) ? (tid >> 4u) : (tid >> 2u);
    constexpr uint n_step = (BK == 128u) ? (WG_SIZE >> 4u) : (WG_SIZE >> 2u);
    uint k_cur = k0 + k_sub * 32u;
    uint k2_loc = k_sub * 16u + sub * 4u;

    for (uint n_loc = n_grp; n_loc < BN; n_loc += n_step) {
        uint tok = n_base + n_loc;
        uint dst = n_loc * STRIDE2 + k2_loc;
        if (tok >= N || k_cur >= K) {
            sh_b[dst + 0u] = half2(0.0h);
            sh_b[dst + 1u] = half2(0.0h);
            sh_b[dst + 2u] = half2(0.0h);
            sh_b[dst + 3u] = half2(0.0h);
            continue;
        }
        if (X_F16 == 1u) {
            device const uint* xu = static_cast<device const uint*>(x_raw);
            uint off = ((tok * K + k_cur) >> 1u) + sub * 4u;
            uint4 u4 = *reinterpret_cast<device const uint4*>(xu + off);
            sh_b[dst + 0u] = as_type<half2>(u4.x);
            sh_b[dst + 1u] = as_type<half2>(u4.y);
            sh_b[dst + 2u] = as_type<half2>(u4.z);
            sh_b[dst + 3u] = as_type<half2>(u4.w);
        } else if (X_F16 == 2u) {
            device const int* xi = static_cast<device const int*>(x_raw);
            uint off = tok * K + k_cur + sub * 8u;
            int2 q2 = *reinterpret_cast<device const int2*>(xi + (off >> 2u));
            char4 c0 = as_type<char4>(q2.x), c1 = as_type<char4>(q2.y);
            half sc = half(x_sa[tok * (K >> 5u) + ((k_cur + sub * 8u) >> 5u)]);
            sh_b[dst + 0u] = half2(half(c0.x), half(c0.y)) * sc;
            sh_b[dst + 1u] = half2(half(c0.z), half(c0.w)) * sc;
            sh_b[dst + 2u] = half2(half(c1.x), half(c1.y)) * sc;
            sh_b[dst + 3u] = half2(half(c1.z), half(c1.w)) * sc;
        } else {
            device const float* xf = static_cast<device const float*>(x_raw);
            uint off = tok * K + k_cur + sub * 8u;
            sh_b[dst + 0u] = half2(xf[off + 0u], xf[off + 1u]);
            sh_b[dst + 1u] = half2(xf[off + 2u], xf[off + 3u]);
            sh_b[dst + 2u] = half2(xf[off + 4u], xf[off + 5u]);
            sh_b[dst + 3u] = half2(xf[off + 6u], xf[off + 7u]);
        }
    }
}

kernel void main0(
    device const uint* codes [[buffer(0)]],
    device const uint* params [[buffer(1)]],
    device const void* x_raw [[buffer(2)]],
    device void* y_raw [[buffer(3)]],
    device const void* aux_in_raw [[buffer(4)]],
    device uint* aux_out [[buffer(5)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 grid_size [[threads_per_grid]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    device float* yf = static_cast<device float*>(y_raw);
    device uint*  yu = static_cast<device uint*>(y_raw);
    device const uint*  aux_in_u = static_cast<device const uint*>(aux_in_raw);
    device const float* aux_in_f = static_cast<device const float*>(aux_in_raw);
    device const float* x_sa_f   = reinterpret_cast<device const float*>(aux_out);

#if SPEC_3 == 4u && SPEC_4 <= 16u && SPEC_2 != 2u && SPEC_0 != 7u
    // Superblock-coalesced (`256`-weight = 128B cache line per 32-lane simdgroup!) `N = 1..BN` (`BN=4` -> 2.0 KiB SLM, 15 WGs/core!) GEMV!
    constexpr uint SX2 = 129u;
    threadgroup half2 sh_x[BN * SX2];

    uint row   = tgid.x * 4u + sg;
    uint n_tok = min(pc.N, BN);
    uint sub   = lane & 3u;
    uint ib    = lane >> 2u; // 0..7
    ushort leader = ushort(lane & ~3u);
    uint x_col2 = ib * 16u + sub * 4u;

    float acc_n[BN];
    #pragma unroll
    for (uint t = 0u; t < BN; ++t) acc_n[t] = 0.0f;

    device const uint*  xu = static_cast<device const uint*>(x_raw);
    device const float* xf = static_cast<device const float*>(x_raw);

    for (uint k256 = 0u; k256 < pc.K; k256 += 256u) {
        for (uint t = sg; t < n_tok; t += 4u) {
            uint c2    = lane * 4u;
            uint k_abs = k256 + c2 * 2u;
            if (k_abs < pc.K) {
                if (X_F16 != 0u) {
                    uint4 u4 = *reinterpret_cast<device const uint4*>(xu + ((t * pc.K + k_abs) >> 1u));
                    sh_x[t * SX2 + c2 + 0u] = as_type<half2>(u4.x);
                    sh_x[t * SX2 + c2 + 1u] = as_type<half2>(u4.y);
                    sh_x[t * SX2 + c2 + 2u] = as_type<half2>(u4.z);
                    sh_x[t * SX2 + c2 + 3u] = as_type<half2>(u4.w);
                } else {
                    uint fo = t * pc.K + k_abs;
                    sh_x[t * SX2 + c2 + 0u] = half2(xf[fo + 0u], xf[fo + 1u]);
                    sh_x[t * SX2 + c2 + 1u] = half2(xf[fo + 2u], xf[fo + 3u]);
                    sh_x[t * SX2 + c2 + 2u] = half2(xf[fo + 4u], xf[fo + 5u]);
                    sh_x[t * SX2 + c2 + 3u] = half2(xf[fo + 6u], xf[fo + 7u]);
                }
            } else {
                sh_x[t * SX2 + c2 + 0u] = half2(0.0h);
                sh_x[t * SX2 + c2 + 1u] = half2(0.0h);
                sh_x[t * SX2 + c2 + 2u] = half2(0.0h);
                sh_x[t * SX2 + c2 + 3u] = half2(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint k_lane = k256 + ib * 32u;
        if (row < pc.M && k_lane < pc.K) {
            half2 w0, w1, w2, w3;
            decode_w8_sub(sub, leader, row, k_lane, pc.K, codes, params, aux_in_f, w0, w1, w2, w3);
            float2 fw0 = float2(w0), fw1 = float2(w1), fw2 = float2(w2), fw3 = float2(w3);
            #pragma unroll
            for (uint t = 0u; t < BN; ++t) {
                if (t < n_tok) {
                    threadgroup const half2* xp = sh_x + t * SX2 + x_col2;
                    float2 s2 = fw0 * float2(xp[0]);
                    s2 = fma(fw1, float2(xp[1]), s2);
                    s2 = fma(fw2, float2(xp[2]), s2);
                    s2 = fma(fw3, float2(xp[3]), s2);
                    acc_n[t] += s2.x + s2.y;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < pc.M) {
        device half* yh = static_cast<device half*>(y_raw);
        #pragma unroll
        for (uint t = 0u; t < BN; ++t) {
            if (t < n_tok) {
                float sum = simd_sum(acc_n[t]);
                if (lane == 0u) {
                    if (OUT_MODE == 1u) {
                        yh[t * pc.M + row] = half(sum);
                    } else {
                        yf[t * pc.M + row] = sum;
                    }
                }
            }
        }
    }
#else
    // 30 KiB max (128x256), 24 KiB (64x256 WG=1024), 6.4 KiB (64x64), 4.8 KiB (32x64) — fits in 32 KiB Apple threadgroup SRAM!
    // Ensure `sh_a` holds at least `N_SG * 64` floats (`N_SG * 64` half2s = 8 KiB @ WG=1024)
    // so `sg_stg = reinterpret_cast<threadgroup float*>(sh_a) + sg * 64u` never overflows on `(BM=64, BN=256, WG=1024)`!
#if USE_DIRECT_MPP && SPEC_0 == 6u
    constexpr uint SH_A_H2    = 1u;
    constexpr uint SH_B_H2_MM = 1u;
#else
    constexpr uint SH_A_H2 = (BM * STRIDE2 >= N_SG * 64u) ? (BM * STRIDE2) : (N_SG * 64u);
    constexpr uint SH_B_H2_MM = (USE_DIRECT_MPP != 0) ? (BM * STRIDE2) : (BN * STRIDE2);
#endif
    threadgroup half2 sh_a[SH_A_H2];
    threadgroup half2 sh_b[SH_B_H2_MM];
    threadgroup half* sh_ah = reinterpret_cast<threadgroup half*>(sh_a);
    threadgroup half* sh_bh = reinterpret_cast<threadgroup half*>(sh_b);

    uint r_base = tgid.x * BM;
    uint n_base = tgid.y * BN;
    uint sk_id  = tgid.z;
    uint sk     = max(pc.split_k, 1u);

    uint total_k32 = pc.K >> 5u;
    uint k32_per   = (total_k32 + sk - 1u) / sk;
    uint k_start   = (sk_id * k32_per) << 5u;
    uint k_end     = min(((sk_id + 1u) * k32_per) << 5u, pc.K);

    uint sg_m  = sg % SG_M;
    uint sg_n  = sg / SG_M;
    uint m_off = sg_m * SUB_M;
    uint n_off = sg_n * SUB_N;

#if SPEC_2 == 4u
    // OUT_MODE 4: dequantize into plain 16-bit weights at `y`, row-major `[M][K]`, the layout the
    // F16 weight format reads. Flat: each thread unpacks eight weights of one 32-weight block
    // (four threads per block) over the whole grid, so a tensor is one memory-bound dispatch and
    // a later multiply can read it through the direct path instead of dequantizing per tile.
    {
        device half* w16 = reinterpret_cast<device half*>(y_raw);
        uint n_blk32 = pc.K >> 5u;
        uint total = pc.M * n_blk32 * 4u;
        uint stride = grid_size.x;  // threads per grid: the stride is in threads
        for (uint t = tgid.x * WG_SIZE + tid; t < total; t += stride) {
            uint sub = t & 3u;
            uint blk = t >> 2u;
            uint row = blk / n_blk32;
            uint k_cur = (blk - row * n_blk32) * 32u;
            half2 w0, w1, w2, w3;
            decode_w8_sub(sub, 0u, row, k_cur, pc.K, codes, params, aux_in_f, w0, w1, w2, w3);
            device half2* dst = reinterpret_cast<device half2*>(w16 + ulong(row) * ulong(pc.K) + k_cur + sub * 8u);
            dst[0] = w0; dst[1] = w1; dst[2] = w2; dst[3] = w3;
        }
        return;
    }
#endif

#if SPEC_2 == 2u
    // Fused HC_UP_MIX
    uint n_embd = pc.M;
    uint hc = pc.hc;
    float inv_hc = 1.0f / float(hc);
    // Stage each 8x8 tile into dead sh_a (64 floats = 128 halfs per sg -> N_SG * 64 floats)
    // Wait: N_SG=4 for 64x64 HC_UP_MIX, 4 * 64 * 4B = 1024 B <= 64*40*2 = 5120 B in sh_a!
    float cur_acc[RM8 * CN8 * 2u];
    #pragma unroll
    for (uint i = 0u; i < RM8 * CN8 * 2u; ++i) { cur_acc[i] = 0.0f; }

    for (uint s = 0u; s < hc; ++s) {
        simdgroup_float8x8 acc[RM8][CN8];
        #pragma unroll
        for (uint r = 0u; r < RM8; ++r) {
            #pragma unroll
            for (uint c = 0u; c < CN8; ++c) {
                acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        uint s_r_base = s * n_embd + r_base;
        uint total_rows = (s + 1u) * n_embd;
        for (uint k0 = k_start; k0 < k_end; k0 += BK) {
            load_w_tile(tid, lane, s_r_base, k0, total_rows, pc.K, codes, params, aux_in_f, sh_a);
            load_x_tile(tid, n_base, k0, pc.N, pc.K, x_raw, x_sa_f, sh_b);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < (BK >> 3u); ++ks) {
                simdgroup_half8x8 ma[RM8];
                #pragma unroll
                for (uint r = 0u; r < RM8; ++r) {
                    simdgroup_load(ma[r], sh_ah + (m_off + r * 8u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), false);
                }
                #pragma unroll
                for (uint c = 0u; c < CN8; ++c) {
                    simdgroup_half8x8 mb;
                    simdgroup_load(mb, sh_bh + (n_off + c * 8u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), true);
                    #pragma unroll
                    for (uint r = 0u; r < RM8; ++r) {
                        simdgroup_multiply_accumulate(acc[r][c], ma[r], mb, acc[r][c]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Stage each 8x8 tile column-major into this simdgroup's 64-float slice of dead sh_a
        threadgroup float* sg_stg = reinterpret_cast<threadgroup float*>(sh_a) + sg * 64u;
        uint sub_col = lane >> 2u;   // 0..7 (8 cols)
        uint sub_p2  = lane & 3u;    // 0..3 (4 half2 pairs = 8 rows!)
        #pragma unroll
        for (uint c = 0u; c < CN8; ++c) {
            uint tok = n_base + n_off + c * 8u + sub_col;
            #pragma unroll
            for (uint r = 0u; r < RM8; ++r) {
                simdgroup_store(acc[r][c], sg_stg, 8u, ulong2(0, 0), true);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (tok < pc.N) {
                    uint row0 = r_base + m_off + r * 8u;
                    uint xn_pair = ((tok * hc + s) * n_embd + row0) >> 1u;
                    half2 xv = as_type<half2>(aux_in_u[xn_pair + sub_p2]);
                    float g0 = sg_stg[sub_col * 8u + sub_p2 * 2u + 0u];
                    float g1 = sg_stg[sub_col * 8u + sub_p2 * 2u + 1u];
                    uint idx = (c * RM8 + r) * 2u;
                    cur_acc[idx + 0u] += float(xv.x) / (1.0f + exp(-g0));
                    cur_acc[idx + 1u] += float(xv.y) / (1.0f + exp(-g1));
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint sub_col = lane >> 2u;
    uint sub_p2  = lane & 3u;
    #pragma unroll
    for (uint c = 0u; c < CN8; ++c) {
        uint tok = n_base + n_off + c * 8u + sub_col;
        if (tok < pc.N) {
            #pragma unroll
            for (uint r = 0u; r < RM8; ++r) {
                uint row0 = r_base + m_off + r * 8u;
                if (row0 + 8u <= n_embd) {
                    uint idx = (c * RM8 + r) * 2u;
                    float v0 = cur_acc[idx + 0u] * inv_hc;
                    float v1 = cur_acc[idx + 1u] * inv_hc;
                    uint f_base = tok * n_embd + row0 + sub_p2 * 2u;
                    yf[f_base + 0u] = v0;
                    yf[f_base + 1u] = v1;
                    float2 cv = clamp(float2(v0, v1), float2(-65504.0f), float2(65504.0f));
                    aux_out[f_base >> 1u] = as_type<uint>(half2(half(cv.x), half(cv.y)));
                }
            }
        }
    }
    return;
#else
// matmul2d needs M or N to be a multiple of 16 (MPPTensorOpsMatMul2dImpl.h static_assert); smaller
// sub-tiles (8x8 for 32x8 at WG=128) take the simdgroup path below.
#if USE_M5_NAX && !USE_DIRECT_MPP && (SPEC_2 == 0u || SPEC_2 == 1u || SPEC_2 == 3u) && SPEC_6 == 0u && (QMM_SUB_M % 16u == 0u || QMM_SUB_N % 16u == 0u)
#define QMM_NAX_RETURNS 1
    // Metal 4 M5 GPU Neural Accelerator (NAX) `matmul2d` cooperative_tensor path (F32, F16 & Fused Argmax outputs)!
    // Scoped: the `simdgroup_matrix` code after it, which also compiles here, reuses the argmax names.
    {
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
    for (uint k0 = k_start; k0 < k_end; k0 += BK) {
        load_w_tile(tid, lane, r_base, k0, pc.M, pc.K, codes, params, aux_in_f, sh_a);
        load_x_tile(tid, n_base, k0, pc.N, pc.K, x_raw, x_sa_f, sh_b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
            sh_ah + m_off * STRIDE_H, dextents<int32_t, 2>(int(BK), int(SUB_M)), array<int32_t, 2>{1, int(STRIDE_H)}
        );
        auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
            sh_bh + n_off * STRIDE_H, dextents<int32_t, 2>(int(BK), int(SUB_N)), array<int32_t, 2>{1, int(STRIDE_H)}
        );
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float ws_nax = (FMT == 7u) ? aux_in_f[0] : 1.0f;
#if SPEC_2 == 3u && SPEC_4 == 8u
    threadgroup float* all_f = reinterpret_cast<threadgroup float*>(sh_a);
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coords = cT.get_multidimensional_index(i);
            uint tok_c = uint(coords[0]);
            uint row_c = m_off + uint(coords[1]);
            if (tok_c < 8u && row_c < BM) {
                all_f[tok_c * BM + row_c] = cT[i] * ws_nax;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_tgs = (pc.M + BM - 1u) / BM;
    device uint* out_idx = yu + pc.N * n_tgs;
    for (uint m = sg; m < pc.N; m += N_SG) {
        float best_v = -3.4e38f;
        uint  best_i = min(r_base, pc.M - 1u);
        for (uint r_loc = lane; r_loc < BM; r_loc += 32u) {
            uint row = r_base + r_loc;
            if (row < pc.M) {
                float v = all_f[m * BM + r_loc];
                if (v > best_v) { best_v = v; best_i = row; }
            }
        }
        float gm  = simd_max(best_v);
        uint  win = simd_min((best_v == gm) ? best_i : 0xFFFFFFFFu);
        if (win == 0xFFFFFFFFu) { win = min(r_base, pc.M - 1u); }
        if (lane == 0u) {
            uint ob = m * n_tgs + tgid.x;
            yf[ob]      = gm;
            out_idx[ob] = win;
        }
    }
    return;
#else
    uint sk_off_nax = sk_id * pc.N * pc.M;
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coords = cT.get_multidimensional_index(i);
            // Destination extents are (N, M), innermost first (MPPTensorOpsMatMul2d.h example:
            // C.static_slice<32, 64>(n, m) for a 64x32 M x N tile), so coords[0] = token, coords[1] = row.
            uint row = r_base + m_off + uint(coords[1]);
            uint tok = n_base + n_off + uint(coords[0]);
            if (row < pc.M && tok < pc.N) {
                float val = cT[i] * ws_nax;
#if SPEC_2 == 1u
                reinterpret_cast<device half*>(y_raw)[sk_off_nax + tok * pc.M + row] = half(clamp(val, -65504.0f, 65504.0f));
#else
                yf[sk_off_nax + tok * pc.M + row] = val;
#endif
            }
        }
    }
    return;
#endif
    }
#elif USE_DIRECT_MPP
#define QMM_NAX_RETURNS 1
#if SPEC_0 == 6u
    // Zero-SLM direct `device half x device half` Metal 4 `matmul2d` over the full K slice (no barriers!).
    if (r_base < pc.M && n_base < pc.N) {
        uint valid_m_u = min(uint(BM), pc.M - r_base);
        uint valid_n_u = min(uint(BN), pc.N - n_base);
        uint sk_off_mpp = sk_id * pc.N * pc.M;
        if (k_start >= k_end) {
            uint total_el = valid_m_u * valid_n_u;
            for (uint i = tid; i < total_el; i += WG_SIZE) {
                uint tok = n_base + (i / valid_m_u);
                uint row = r_base + (i % valid_m_u);
                #if SPEC_2 == 1u
                reinterpret_cast<device half*>(y_raw)[sk_off_mpp + tok * pc.M + row] = 0.0h;
                #else
                yf[sk_off_mpp + tok * pc.M + row] = 0.0f;
                #endif
            }
            return;
        }
        int valid_m = int(valid_m_u);
        int valid_n = int(valid_n_u);
        int k_len   = int(k_end - k_start);
        device half* w_h = reinterpret_cast<device half*>(const_cast<device uint*>(codes))
            + ulong(r_base) * ulong(pc.K) + ulong(k_start);
        device half* x_h = reinterpret_cast<device half*>(const_cast<device void*>(x_raw))
            + ulong(n_base) * ulong(pc.K) + ulong(k_start);
        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
            int(BM), int(BN), static_cast<int>(metal::dynamic_extent),
            false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply
        );
        mpp::tensor_ops::matmul2d<desc, execution_simdgroups<N_SG>> op;
        auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            w_h, dextents<int32_t, 2>(k_len, valid_m), array<int32_t, 2>{1, int(pc.K)}
        );
        auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            x_h, dextents<int32_t, 2>(k_len, valid_n), array<int32_t, 2>{1, int(pc.K)}
        );
        auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        op.run(tA, tB, cT);
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto coords = cT.get_multidimensional_index(i);
                uint row = r_base + uint(coords[1]);
                uint tok = n_base + uint(coords[0]);
                if (row < pc.M && tok < pc.N) {
                    float val = cT[i];
                    #if SPEC_2 == 1u
                    reinterpret_cast<device half*>(y_raw)[sk_off_mpp + tok * pc.M + row] = half(clamp(val, -65504.0f, 65504.0f));
                    #else
                    yf[sk_off_mpp + tok * pc.M + row] = val;
                    #endif
                }
            }
        }
    }
    return;
#else
    if (n_base < pc.N && k_start < k_end) {
        bool sg_tok_active = (n_base + n_off < pc.N);
        device half* x_h_base = reinterpret_cast<device half*>(const_cast<device void*>(x_raw)) + ulong(sg_tok_active ? (n_base + n_off) : n_base) * ulong(pc.K);
        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
            int(SUB_M), int(SUB_N), int(BK), false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
        );
        mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
        auto tA_proto = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
            sh_ah, dextents<int32_t, 2>(int(BK), int(SUB_M)), array<int32_t, 2>{1, int(STRIDE_H)}
        );
        auto tB_proto = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            x_h_base, dextents<int32_t, 2>(int(BK), int(SUB_N)), array<int32_t, 2>{1, int(pc.K)}
        );
        auto cT = op.get_destination_cooperative_tensor<decltype(tA_proto), decltype(tB_proto), float>();
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) { cT[i] = 0.0f; }
        }

        load_w_tile(tid, lane, r_base, k_start, pc.M, pc.K, codes, params, aux_in_f, sh_a);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        constexpr uint W_ITERS = (WG_SIZE >= BM * 4u) ? 1u : 2u;
        constexpr uint R_STEP  = WG_SIZE >> 2u;
        bool w_loader = (tid < BM * 4u);
        uint sub4   = tid & 3u;
        uint r_loc0 = tid >> 2u;
        uint row0   = r_base + r_loc0;
        uint row1   = row0 + R_STEP;
        uint n_blk256 = pc.K >> 8u;

        for (uint k0 = k_start, step = 0u; k0 < k_end; k0 += 32u, ++step) {
            uint k_next = k0 + 32u;
            bool has_next = (k_next < k_end);
            threadgroup half*  cur_ah = ((step & 1u) == 0u) ? sh_ah : sh_bh;
            threadgroup half2* nxt_a2 = ((step & 1u) == 0u) ? sh_b  : sh_a;

            #if SPEC_0 == 0u
            half d0_pf = 0.0h, d1_pf = 0.0h;
            uint2 qw0_pf = uint2(0u), qw1_pf = uint2(0u);
            if (has_next && w_loader && k_next < pc.K) {
                uint nb32 = pc.K >> 5u, kb = k_next >> 5u;
                if (row0 < pc.M) { uint b = row0 * nb32 + kb; d0_pf = half(h16_idx(params, b)); qw0_pf = *reinterpret_cast<device const uint2*>(codes + b * 8u + sub4 * 2u); }
                if (W_ITERS == 2u && row1 < pc.M) { uint b = row1 * nb32 + kb; d1_pf = half(h16_idx(params, b)); qw1_pf = *reinterpret_cast<device const uint2*>(codes + b * 8u + sub4 * 2u); }
            }
            #elif SPEC_0 == 2u
            uint4 pv0_pf = uint4(0u), pv1_pf = uint4(0u);
            uint2 qw0_pf = uint2(0u), hw0_pf = uint2(0u), qw1_pf = uint2(0u), hw1_pf = uint2(0u);
            if (has_next && w_loader && k_next < pc.K) {
                uint b256 = k_next >> 8u, ib = (k_next >> 5u) & 7u;
                if (row0 < pc.M) {
                    uint bi = row0 * n_blk256 + b256, cu = bi * 40u;
                    pv0_pf = *reinterpret_cast<device const uint4*>(params + bi * 4u);
                    qw0_pf = *reinterpret_cast<device const uint2*>(codes + cu + 8u + (ib >> 1u) * 8u + sub4 * 2u);
                    hw0_pf = *reinterpret_cast<device const uint2*>(codes + cu + sub4 * 2u);
                }
                if (W_ITERS == 2u && row1 < pc.M) {
                    uint bi = row1 * n_blk256 + b256, cu = bi * 40u;
                    pv1_pf = *reinterpret_cast<device const uint4*>(params + bi * 4u);
                    qw1_pf = *reinterpret_cast<device const uint2*>(codes + cu + 8u + (ib >> 1u) * 8u + sub4 * 2u);
                    hw1_pf = *reinterpret_cast<device const uint2*>(codes + cu + sub4 * 2u);
                }
            }
            #elif SPEC_0 == 4u
            uint4 u4_0_pf = uint4(0u), u4_1_pf = uint4(0u);
            if (has_next && w_loader && k_next < pc.K) {
                if (row0 < pc.M) u4_0_pf = *reinterpret_cast<device const uint4*>(codes + ((row0 * pc.K + k_next) >> 1u) + sub4 * 4u);
                if (W_ITERS == 2u && row1 < pc.M) u4_1_pf = *reinterpret_cast<device const uint4*>(codes + ((row1 * pc.K + k_next) >> 1u) + sub4 * 4u);
            }
            #endif

            if (sg_tok_active) {
                int valid_n = int(min(uint(SUB_N), pc.N - (n_base + n_off)));
                auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
                    cur_ah + m_off * STRIDE_H, dextents<int32_t, 2>(int(BK), int(SUB_M)), array<int32_t, 2>{1, int(STRIDE_H)}
                );
                auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                    x_h_base + k0, dextents<int32_t, 2>(int(BK), valid_n), array<int32_t, 2>{1, int(pc.K)}
                );
                op.run(tA, tB, cT);
            }

            if (has_next) {
                #if SPEC_0 == 0u || SPEC_0 == 2u || SPEC_0 == 4u
                if (w_loader) {
                #pragma unroll
                for (uint it = 0u; it < W_ITERS; ++it) {
                    uint rl  = r_loc0 + it * R_STEP;
                    uint rm  = (it == 0u) ? row0 : row1;
                    uint dst = rl * STRIDE2 + sub4 * 4u;
                    if (rm >= pc.M || k_next >= pc.K) {
                        nxt_a2[dst + 0u] = half2(0.0h); nxt_a2[dst + 1u] = half2(0.0h);
                        nxt_a2[dst + 2u] = half2(0.0h); nxt_a2[dst + 3u] = half2(0.0h);
                    } else {
                        #if SPEC_0 == 0u
                        uint2 qwp = (it == 0u) ? qw0_pf : qw1_pf;
                        half  dp  = (it == 0u) ? d0_pf  : d1_pf;
                        char4 a0 = as_type<char4>(qwp.x), a1 = as_type<char4>(qwp.y);
                        nxt_a2[dst + 0u] = half2(half(a0.x), half(a0.y)) * dp;
                        nxt_a2[dst + 1u] = half2(half(a0.z), half(a0.w)) * dp;
                        nxt_a2[dst + 2u] = half2(half(a1.x), half(a1.y)) * dp;
                        nxt_a2[dst + 3u] = half2(half(a1.z), half(a1.w)) * dp;
                        #elif SPEC_0 == 2u
                        uint ib = (k_next >> 5u) & 7u;
                        uint4 pvp = (it == 0u) ? pv0_pf : pv1_pf;
                        uint2 qwp = (it == 0u) ? qw0_pf : qw1_pf;
                        uint2 hwp = (it == 0u) ? hw0_pf : hw1_pf;
                        half2 d_dm = as_type<half2>(pvp.x);
                        uint sc, mn;
                        if (ib < 4u) {
                            uint s8 = ib * 8u;
                            sc = (pvp.y >> s8) & 63u; mn = (pvp.z >> s8) & 63u;
                        } else {
                            uint s8 = (ib - 4u) * 8u;
                            uint pw = (pvp.w >> s8) & 0xFFu;
                            sc = (pw & 0xFu) | (((pvp.y >> (s8 + 6u)) & 3u) << 4u);
                            mn = (pw >> 4u)  | (((pvp.z >> (s8 + 6u)) & 3u) << 4u);
                        }
                        uint2 qn = ((qwp >> ((ib & 1u) * 4u)) & 0x0F0F0F0Fu) | (((hwp >> ib) & 0x01010101u) << 4u);
                        half2 dsh = half2(half(float(d_dm.x) * float(sc))), mdm = half2(half(-float(d_dm.y) * float(mn)));
                        uchar4 a0 = as_type<uchar4>(qn.x), a1 = as_type<uchar4>(qn.y);
                        nxt_a2[dst + 0u] = fma(half2(half(a0.x), half(a0.y)), dsh, mdm);
                        nxt_a2[dst + 1u] = fma(half2(half(a0.z), half(a0.w)), dsh, mdm);
                        nxt_a2[dst + 2u] = fma(half2(half(a1.x), half(a1.y)), dsh, mdm);
                        nxt_a2[dst + 3u] = fma(half2(half(a1.z), half(a1.w)), dsh, mdm);
                        #elif SPEC_0 == 4u
                        uint4 u4p = (it == 0u) ? u4_0_pf : u4_1_pf;
                        nxt_a2[dst + 0u] = half2(as_type<float>((u4p.x & 0xFFFFu) << 16u), as_type<float>(u4p.x & 0xFFFF0000u));
                        nxt_a2[dst + 1u] = half2(as_type<float>((u4p.y & 0xFFFFu) << 16u), as_type<float>(u4p.y & 0xFFFF0000u));
                        nxt_a2[dst + 2u] = half2(as_type<float>((u4p.z & 0xFFFFu) << 16u), as_type<float>(u4p.z & 0xFFFF0000u));
                        nxt_a2[dst + 3u] = half2(as_type<float>((u4p.w & 0xFFFFu) << 16u), as_type<float>(u4p.w & 0xFFFF0000u));
                        #endif
                    }
                }
                }
                #else
                load_w_tile(tid, lane, r_base, k_next, pc.M, pc.K, codes, params, aux_in_f, nxt_a2);
                #endif
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (sg_tok_active) {
            float ws_mpp = (FMT == 7u) ? aux_in_f[0] : 1.0f;
            uint sk_off_mpp = sk_id * pc.N * pc.M;
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto coords = cT.get_multidimensional_index(i);
                    uint row = r_base + m_off + uint(coords[1]);
                    uint tok = n_base + n_off + uint(coords[0]);
                    if (row < pc.M && tok < pc.N) {
                        float val = cT[i] * ws_mpp;
                        #if SPEC_2 == 1u
                        reinterpret_cast<device half*>(y_raw)[sk_off_mpp + tok * pc.M + row] = half(clamp(val, -65504.0f, 65504.0f));
                        #else
                        yf[sk_off_mpp + tok * pc.M + row] = val;
                        #endif
                    }
                }
            }
        }
    }
    return;
#endif
#endif
#if defined(QMM_NAX_RETURNS)
    // The NAX block above already returned; compiling the simdgroup path too would redeclare its locals.
#elif 0
    // Note: on Apple M4 (`Apple9`), `simdgroup_float8x8` is 2x faster than `simdgroup_half8x8`!
    simdgroup_half8x8 acc16[RM8][CN8];
    #pragma unroll
    for (uint r = 0u; r < RM8; ++r) {
        #pragma unroll
        for (uint c = 0u; c < CN8; ++c) {
            acc16[r][c] = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
        }
    }
    for (uint k0 = k_start; k0 < k_end; k0 += BK) {
        load_w_tile(tid, lane, r_base, k0, pc.M, pc.K, codes, params, aux_in_f, sh_a);
        load_x_tile(tid, n_base, k0, pc.N, pc.K, x_raw, x_sa_f, sh_b);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            simdgroup_half8x8 ma[RM8];
            #pragma unroll
            for (uint r = 0u; r < RM8; ++r) {
                simdgroup_load(ma[r], sh_ah + (m_off + r * 8u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), false);
            }
            #pragma unroll
            for (uint c = 0u; c < CN8; ++c) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, sh_bh + (n_off + c * 8u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), true);
                #pragma unroll
                for (uint r = 0u; r < RM8; ++r) {
                    simdgroup_multiply_accumulate(acc16[r][c], ma[r], mb, acc16[r][c]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint sk_off = sk_id * pc.N * pc.M;
    if (OUT_MODE == 1u && FMT != 7u && (r_base + BM <= pc.M) && (n_base + BN <= pc.N)) {
        device half* yh = reinterpret_cast<device half*>(y_raw);
        #pragma unroll
        for (uint c = 0u; c < CN8; ++c) {
            uint tok0 = n_base + n_off + c * 8u;
            #pragma unroll
            for (uint r = 0u; r < RM8; ++r) {
                uint row0 = r_base + m_off + r * 8u;
                simdgroup_store(acc16[r][c], yh + sk_off + tok0 * pc.M + row0, pc.M, ulong2(0, 0), true);
            }
        }
        return;
    }
    float post_sc = (FMT == 7u) ? (1.0f / 32.0f) : 1.0f;
    threadgroup half* sg_stg16 = sh_ah + sg * 64u;
    uint sub_col = lane >> 2u;
    uint sub_p2  = lane & 3u;
    #pragma unroll
    for (uint c = 0u; c < CN8; ++c) {
        uint tok = n_base + n_off + c * 8u + sub_col;
        #pragma unroll
        for (uint r = 0u; r < RM8; ++r) {
            simdgroup_store(acc16[r][c], sg_stg16, 8u, ulong2(0, 0), true);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (tok < pc.N) {
                uint row0 = r_base + m_off + r * 8u;
                uint r_idx = sub_p2 * 2u;
                float v0 = float(sg_stg16[sub_col * 8u + r_idx + 0u]) * post_sc;
                float v1 = float(sg_stg16[sub_col * 8u + r_idx + 1u]) * post_sc;
                if (OUT_MODE == 0u) {
                    uint obase = sk_off + tok * pc.M + row0;
                    if (row0 + r_idx + 0u < pc.M) { yf[obase + r_idx + 0u] = v0; }
                    if (row0 + r_idx + 1u < pc.M) { yf[obase + r_idx + 1u] = v1; }
                } else {
                    if (row0 + r_idx + 1u < pc.M) {
                        uint out_p = (sk_off + tok * pc.M + row0 + r_idx) >> 1u;
                        yu[out_p] = as_type<uint>(half2(half(v0), half(v1)));
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    return;
#else
    // Hardware FP32 accumulator path (3 staggered WGs/core @ 64x64 WG=128!)
    simdgroup_float8x8 acc[RM8][CN8];
    #pragma unroll
    for (uint r = 0u; r < RM8; ++r) {
        #pragma unroll
        for (uint c = 0u; c < CN8; ++c) {
            acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

#if SPEC_3 == 32u && (SPEC_4 == 16u || SPEC_4 == 8u) && SPEC_5 == 128u && (SPEC_1 == 1u || SPEC_1 == 2u) && (SPEC_0 == 0u || SPEC_0 == 1u || SPEC_0 == 2u || SPEC_0 == 3u || SPEC_0 == 4u || SPEC_0 == 6u || SPEC_0 == 8u)
    // Low-VGPR (`acc` is only 2 tiles = 4 VGPRs -> stays well under 48-VGPR ceiling for 4 WGs/core!)
    // software-pipelined register prefetch for `BK = 64` (`BM = 32, BN = 8/16`): overlaps global DRAM loads of `k_next` with 8 K-steps of `simdgroup_multiply_accumulate`!
    if (k_start < k_end) {
        load_w_tile(tid, lane, r_base, k_start, pc.M, pc.K, codes, params, aux_in_f, sh_a);
        load_x_tile(tid, n_base, k_start, pc.N, pc.K, x_raw, x_sa_f, sh_b);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sub4  = tid & 3u;
        uint r_loc = tid >> 2u; // 0..31 == BM!
        uint row   = r_base + r_loc;
        uint sub8  = tid & 7u;
        uint n_loc = tid >> 3u; // 0..15 == BN!
        uint tok   = n_base + n_loc;
        uint n_blk256 = pc.K >> 8u;
        device const uint* xu = static_cast<device const uint*>(x_raw);
        device const int*  xi = static_cast<device const int*>(x_raw);

        for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
            uint k_next = k0 + 64u;
            bool has_next = (k_next < k_end);

            uint4 x_pf = uint4(0u);
            half  x_sc_pf = 0.0h;
            if (has_next && n_loc < BN && tok < pc.N && (k_next + sub8 * 8u) < pc.K) {
                #if SPEC_1 == 2u
                uint x_off = tok * pc.K + k_next + sub8 * 8u;
                int2 q2_pf = *reinterpret_cast<device const int2*>(xi + (x_off >> 2u));
                x_pf.x = uint(q2_pf.x);
                x_pf.y = uint(q2_pf.y);
                x_sc_pf = half(x_sa_f[tok * (pc.K >> 5u) + ((k_next + sub8 * 8u) >> 5u)]);
                #else
                x_pf = *reinterpret_cast<device const uint4*>(xu + ((tok * pc.K + k_next + sub8 * 8u) >> 1u));
                #endif
            }
            #if SPEC_0 == 0u
            half2 d01_pf = half2(0.0h);
            uint2 qw0_pf = uint2(0u), qw1_pf = uint2(0u);
            if (has_next && row < pc.M && (k_next + 32u) < pc.K) {
                uint n_blk32 = pc.K >> 5u;
                uint b32 = row * n_blk32 + (k_next >> 5u);
                d01_pf = ((b32 & 1u) == 0u)
                    ? as_type<half2>(params[b32 >> 1u])
                    : half2(half(h16_idx(params, b32)), half(h16_idx(params, b32 + 1u)));
                uint cbase = b32 * 8u + sub4 * 2u;
                qw0_pf = *reinterpret_cast<device const uint2*>(codes + cbase);
                qw1_pf = *reinterpret_cast<device const uint2*>(codes + cbase + 8u);
            }
            #elif SPEC_0 == 1u
            uint4 pv_pf = uint4(0u);
            uint2 qw_pf = uint2(0u);
            if (has_next && row < pc.M && (k_next + 32u) < pc.K) {
                uint bi = row * n_blk256 + (k_next >> 8u);
                uint pair = (k_next >> 6u) & 3u;
                pv_pf = *reinterpret_cast<device const uint4*>(params + bi * 4u);
                qw_pf = *reinterpret_cast<device const uint2*>(codes + bi * 32u + pair * 8u + sub4 * 2u);
            }
            #elif SPEC_0 == 2u
            uint4 pv_pf = uint4(0u);
            uint2 qw_pf = uint2(0u), hw_pf = uint2(0u);
            if (has_next && row < pc.M && (k_next + 32u) < pc.K) {
                uint bi = row * n_blk256 + (k_next >> 8u);
                uint pair = (k_next >> 6u) & 3u;
                pv_pf = *reinterpret_cast<device const uint4*>(params + bi * 4u);
                uint c_u32 = bi * 40u;
                qw_pf = *reinterpret_cast<device const uint2*>(codes + c_u32 + 8u + pair * 8u + sub4 * 2u);
                hw_pf = *reinterpret_cast<device const uint2*>(codes + c_u32 + sub4 * 2u);
            }
            #elif SPEC_0 == 8u
            uint2 sp_pf = uint2(0u);
            uint2 qw0_pf = uint2(0u), qw1_pf = uint2(0u);
            if (has_next && row < pc.M && (k_next + 32u) < pc.K) {
                uint bi = row * n_blk256 + (k_next >> 8u);
                uint ib0 = (k_next >> 5u) & 6u;
                sp_pf = *reinterpret_cast<device const uint2*>(params + bi * 2u);
                uint cbase = bi * 32u + ib0 * 4u + (sub4 & 1u) * 2u;
                qw0_pf = *reinterpret_cast<device const uint2*>(codes + cbase);
                qw1_pf = *reinterpret_cast<device const uint2*>(codes + cbase + 4u);
            }
            #elif SPEC_0 == 3u
            uint2 qla_pf = uint2(0u), qlb_pf = uint2(0u), qho_pf = uint2(0u);
            float ds0_pf = 0.0f, ds1_pf = 0.0f;
            if (has_next && row < pc.M && (k_next + 32u) < pc.K) {
                uint bi  = row * n_blk256 + (k_next >> 8u);
                uint ib0 = (k_next >> 5u) & 6u;
                uint n   = (ib0 >> 2u) * 128u;
                uint r0  = ib0 & 3u;
                device const uchar* p_bytes = reinterpret_cast<device const uchar*>(params) + bi * 18u;
                float d = float(*reinterpret_cast<device const half*>(p_bytes + 16u));
                uint sc_base = (n >> 4u) + 2u * r0 + (sub4 >> 1u);
                ds0_pf = d * float(int(reinterpret_cast<device const char*>(p_bytes)[sc_base]));
                ds1_pf = d * float(int(reinterpret_cast<device const char*>(p_bytes)[sc_base + 2u]));
                uint cb   = bi * 192u;
                uint qlo0 = ((cb + (n >> 1u)) >> 2u) + sub4 * 2u;
                uint qho  = ((cb + 128u + (n >> 2u)) >> 2u) + sub4 * 2u;
                qla_pf = *reinterpret_cast<device const uint2*>(codes + qlo0);
                qlb_pf = *reinterpret_cast<device const uint2*>(codes + qlo0 + 8u);
                qho_pf = *reinterpret_cast<device const uint2*>(codes + qho);
            }
            #elif SPEC_0 == 4u || SPEC_0 == 6u
            uint4 u4_0_pf = uint4(0u), u4_1_pf = uint4(0u);
            if (has_next && row < pc.M && (k_next + 32u) < pc.K) {
                uint off = ((row * pc.K + k_next) >> 1u) + sub4 * 4u;
                u4_0_pf = *reinterpret_cast<device const uint4*>(codes + off);
                u4_1_pf = *reinterpret_cast<device const uint4*>(codes + off + 16u);
            }
            #endif

            // Run 8 K-steps of hardware `simdgroup_multiply_accumulate` while `k_next` DRAM loads are in flight!
            #pragma unroll
            for (uint ks = 0u; ks < 8u; ++ks) {
                simdgroup_half8x8 ma[RM8];
                #pragma unroll
                for (uint r = 0u; r < RM8; ++r) {
                    simdgroup_load(ma[r], sh_ah + (m_off + r * 8u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), false);
                }
                #pragma unroll
                for (uint c = 0u; c < CN8; ++c) {
                    simdgroup_half8x8 mb;
                    simdgroup_load(mb, sh_bh + (n_off + c * 8u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), true);
                    #pragma unroll
                    for (uint r = 0u; r < RM8; ++r) {
                        simdgroup_multiply_accumulate(acc[r][c], ma[r], mb, acc[r][c]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (has_next) {
                if (n_loc < BN) {
                    uint xdst = n_loc * STRIDE2 + sub8 * 4u;
                    #if SPEC_1 == 2u
                    char4 c0 = as_type<char4>(x_pf.x), c1 = as_type<char4>(x_pf.y);
                    sh_b[xdst + 0u] = half2(half(c0.x), half(c0.y)) * x_sc_pf;
                    sh_b[xdst + 1u] = half2(half(c0.z), half(c0.w)) * x_sc_pf;
                    sh_b[xdst + 2u] = half2(half(c1.x), half(c1.y)) * x_sc_pf;
                    sh_b[xdst + 3u] = half2(half(c1.z), half(c1.w)) * x_sc_pf;
                    #else
                    sh_b[xdst + 0u] = as_type<half2>(x_pf.x); sh_b[xdst + 1u] = as_type<half2>(x_pf.y);
                    sh_b[xdst + 2u] = as_type<half2>(x_pf.z); sh_b[xdst + 3u] = as_type<half2>(x_pf.w);
                    #endif
                }
                uint dst0 = r_loc * STRIDE2 + sub4 * 4u, dst1 = dst0 + 16u;
                if (row >= pc.M || (k_next + 32u) >= pc.K) {
                    load_w_tile(tid, lane, r_base, k_next, pc.M, pc.K, codes, params, aux_in_f, sh_a);
                } else {
                    #if SPEC_0 == 0u
                    char4 a0 = as_type<char4>(qw0_pf.x), a1 = as_type<char4>(qw0_pf.y);
                    char4 b0 = as_type<char4>(qw1_pf.x), b1 = as_type<char4>(qw1_pf.y);
                    sh_a[dst0 + 0u] = half2(half(a0.x), half(a0.y)) * d01_pf.x;
                    sh_a[dst0 + 1u] = half2(half(a0.z), half(a0.w)) * d01_pf.x;
                    sh_a[dst0 + 2u] = half2(half(a1.x), half(a1.y)) * d01_pf.x;
                    sh_a[dst0 + 3u] = half2(half(a1.z), half(a1.w)) * d01_pf.x;
                    sh_a[dst1 + 0u] = half2(half(b0.x), half(b0.y)) * d01_pf.y;
                    sh_a[dst1 + 1u] = half2(half(b0.z), half(b0.w)) * d01_pf.y;
                    sh_a[dst1 + 2u] = half2(half(b1.x), half(b1.y)) * d01_pf.y;
                    sh_a[dst1 + 3u] = half2(half(b1.z), half(b1.w)) * d01_pf.y;
                    #elif SPEC_0 == 1u
                    uint pair = (k_next >> 6u) & 3u;
                    uint ib0 = pair * 2u, ib1 = ib0 + 1u;
                    half2 d_dm = as_type<half2>(pv_pf.x);
                    uint sc0, mn0, sc1, mn1;
                    if (ib0 < 4u) {
                        uint s0 = ib0 * 8u, s1 = ib1 * 8u;
                        sc0 = (pv_pf.y >> s0) & 63u; mn0 = (pv_pf.z >> s0) & 63u;
                        sc1 = (pv_pf.y >> s1) & 63u; mn1 = (pv_pf.z >> s1) & 63u;
                    } else {
                        uint s0 = (ib0 - 4u) * 8u, s1 = (ib1 - 4u) * 8u;
                        uint pw0 = (pv_pf.w >> s0) & 0xFFu, pw1 = (pv_pf.w >> s1) & 0xFFu;
                        sc0 = (pw0 & 0xFu) | (((pv_pf.y >> (s0 + 6u)) & 3u) << 4u);
                        mn0 = (pw0 >> 4u)  | (((pv_pf.z >> (s0 + 6u)) & 3u) << 4u);
                        sc1 = (pw1 & 0xFu) | (((pv_pf.y >> (s1 + 6u)) & 3u) << 4u);
                        mn1 = (pw1 >> 4u)  | (((pv_pf.z >> (s1 + 6u)) & 3u) << 4u);
                    }
                    uint2 qhi = qw_pf >> 4u;
                    float2 dsh0 = float2(float(d_dm.x) * float(sc0) * 0x1p24f), mdm0 = float2(-float(d_dm.y) * float(mn0));
                    float2 dsh1 = float2(float(d_dm.x) * float(sc1) * 0x1p24f), mdm1 = float2(-float(d_dm.y) * float(mn1));
                    uint a0 = (qw_pf.x & 0x000Fu) | ((qw_pf.x & 0x0F00u) << 8u);
                    uint a1 = ((qw_pf.x >> 16u) & 0x000Fu) | (((qw_pf.x >> 16u) & 0x0F00u) << 8u);
                    uint a2 = (qw_pf.y & 0x000Fu) | ((qw_pf.y & 0x0F00u) << 8u);
                    uint a3 = ((qw_pf.y >> 16u) & 0x000Fu) | (((qw_pf.y >> 16u) & 0x0F00u) << 8u);
                    uint b0 = (qhi.x & 0x000Fu) | ((qhi.x & 0x0F00u) << 8u);
                    uint b1 = ((qhi.x >> 16u) & 0x000Fu) | (((qhi.x >> 16u) & 0x0F00u) << 8u);
                    uint b2 = (qhi.y & 0x000Fu) | ((qhi.y & 0x0F00u) << 8u);
                    uint b3 = ((qhi.y >> 16u) & 0x000Fu) | (((qhi.y >> 16u) & 0x0F00u) << 8u);
                    sh_a[dst0 + 0u] = half2(fma(float2(as_type<half2>(a0)), dsh0, mdm0));
                    sh_a[dst0 + 1u] = half2(fma(float2(as_type<half2>(a1)), dsh0, mdm0));
                    sh_a[dst0 + 2u] = half2(fma(float2(as_type<half2>(a2)), dsh0, mdm0));
                    sh_a[dst0 + 3u] = half2(fma(float2(as_type<half2>(a3)), dsh0, mdm0));
                    sh_a[dst1 + 0u] = half2(fma(float2(as_type<half2>(b0)), dsh1, mdm1));
                    sh_a[dst1 + 1u] = half2(fma(float2(as_type<half2>(b1)), dsh1, mdm1));
                    sh_a[dst1 + 2u] = half2(fma(float2(as_type<half2>(b2)), dsh1, mdm1));
                    sh_a[dst1 + 3u] = half2(fma(float2(as_type<half2>(b3)), dsh1, mdm1));
                    #elif SPEC_0 == 2u
                    uint pair = (k_next >> 6u) & 3u;
                    uint ib0 = pair * 2u, ib1 = ib0 + 1u;
                    half2 d_dm = as_type<half2>(pv_pf.x);
                    uint sc0, mn0, sc1, mn1;
                    if (ib0 < 4u) {
                        uint s0 = ib0 * 8u, s1 = ib1 * 8u;
                        sc0 = (pv_pf.y >> s0) & 63u; mn0 = (pv_pf.z >> s0) & 63u;
                        sc1 = (pv_pf.y >> s1) & 63u; mn1 = (pv_pf.z >> s1) & 63u;
                    } else {
                        uint s0 = (ib0 - 4u) * 8u, s1 = (ib1 - 4u) * 8u;
                        uint pw0 = (pv_pf.w >> s0) & 0xFFu, pw1 = (pv_pf.w >> s1) & 0xFFu;
                        sc0 = (pw0 & 0xFu) | (((pv_pf.y >> (s0 + 6u)) & 3u) << 4u);
                        mn0 = (pw0 >> 4u)  | (((pv_pf.z >> (s0 + 6u)) & 3u) << 4u);
                        sc1 = (pw1 & 0xFu) | (((pv_pf.y >> (s1 + 6u)) & 3u) << 4u);
                        mn1 = (pw1 >> 4u)  | (((pv_pf.z >> (s1 + 6u)) & 3u) << 4u);
                    }
                    uint2 qlo = (qw_pf & 0x0F0F0F0Fu) | (((hw_pf >> ib0) & 0x01010101u) << 4u);
                    uint2 qhi = ((qw_pf >> 4u) & 0x0F0F0F0Fu) | (((hw_pf >> ib1) & 0x01010101u) << 4u);
                    half2 dsh0 = half2(half(float(d_dm.x) * float(sc0))), mdm0 = half2(half(-float(d_dm.y) * float(mn0)));
                    half2 dsh1 = half2(half(float(d_dm.x) * float(sc1))), mdm1 = half2(half(-float(d_dm.y) * float(mn1)));
                    uchar4 a0 = as_type<uchar4>(qlo.x), a1 = as_type<uchar4>(qlo.y);
                    uchar4 b0 = as_type<uchar4>(qhi.x), b1 = as_type<uchar4>(qhi.y);
                    sh_a[dst0 + 0u] = fma(half2(half(a0.x), half(a0.y)), dsh0, mdm0);
                    sh_a[dst0 + 1u] = fma(half2(half(a0.z), half(a0.w)), dsh0, mdm0);
                    sh_a[dst0 + 2u] = fma(half2(half(a1.x), half(a1.y)), dsh0, mdm0);
                    sh_a[dst0 + 3u] = fma(half2(half(a1.z), half(a1.w)), dsh0, mdm0);
                    sh_a[dst1 + 0u] = fma(half2(half(b0.x), half(b0.y)), dsh1, mdm1);
                    sh_a[dst1 + 1u] = fma(half2(half(b0.z), half(b0.w)), dsh1, mdm1);
                    sh_a[dst1 + 2u] = fma(half2(half(b1.x), half(b1.y)), dsh1, mdm1);
                    sh_a[dst1 + 3u] = fma(half2(half(b1.z), half(b1.w)), dsh1, mdm1);
                    #elif SPEC_0 == 8u
                    uint ib0 = (k_next >> 5u) & 6u, ib1 = ib0 + 1u;
                    float d_sup = float(as_type<half2>(sp_pf.x).x);
                    uint ls0 = ((sp_pf.y >> (4u * ib0)) & 0xFu) | ((((sp_pf.x >> 16u) >> (2u * ib0)) & 3u) << 4u);
                    uint ls1 = ((sp_pf.y >> (4u * ib1)) & 0xFu) | ((((sp_pf.x >> 16u) >> (2u * ib1)) & 3u) << 4u);
                    half2 hd0 = half2(half(d_sup * (float(ls0) - 32.0f)));
                    half2 hd1 = half2(half(d_sup * (float(ls1) - 32.0f)));
                    uint sh = (sub4 >> 1u) * 4u;
                    uint2 qw0 = qw0_pf >> sh, qw1 = qw1_pf >> sh;
                    sh_a[dst0 + 0u] = half2(IQ4NL_MM[qw0.x & 0xFu],          IQ4NL_MM[(qw0.x >> 8u)  & 0xFu]) * hd0;
                    sh_a[dst0 + 1u] = half2(IQ4NL_MM[(qw0.x >> 16u) & 0xFu], IQ4NL_MM[(qw0.x >> 24u) & 0xFu]) * hd0;
                    sh_a[dst0 + 2u] = half2(IQ4NL_MM[qw0.y & 0xFu],          IQ4NL_MM[(qw0.y >> 8u)  & 0xFu]) * hd0;
                    sh_a[dst0 + 3u] = half2(IQ4NL_MM[(qw0.y >> 16u) & 0xFu], IQ4NL_MM[(qw0.y >> 24u) & 0xFu]) * hd0;
                    sh_a[dst1 + 0u] = half2(IQ4NL_MM[qw1.x & 0xFu],          IQ4NL_MM[(qw1.x >> 8u)  & 0xFu]) * hd1;
                    sh_a[dst1 + 1u] = half2(IQ4NL_MM[(qw1.x >> 16u) & 0xFu], IQ4NL_MM[(qw1.x >> 24u) & 0xFu]) * hd1;
                    sh_a[dst1 + 2u] = half2(IQ4NL_MM[qw1.y & 0xFu],          IQ4NL_MM[(qw1.y >> 8u)  & 0xFu]) * hd1;
                    sh_a[dst1 + 3u] = half2(IQ4NL_MM[(qw1.y >> 16u) & 0xFu], IQ4NL_MM[(qw1.y >> 24u) & 0xFu]) * hd1;
                    #elif SPEC_0 == 3u
                    uint r0 = (k_next >> 5u) & 2u, r1 = r0 + 1u;
                    uint sh = (r0 >= 2u) ? 4u : 0u;
                    uint bsh0 = 2u * r0, bsh1 = 2u * r1;
                    uchar4 a0 = as_type<uchar4>(((qla_pf.x >> sh) & 0x0F0F0F0Fu) | (((qho_pf.x >> bsh0) & 0x03030303u) << 4u));
                    uchar4 a1 = as_type<uchar4>(((qla_pf.y >> sh) & 0x0F0F0F0Fu) | (((qho_pf.y >> bsh0) & 0x03030303u) << 4u));
                    uchar4 b0 = as_type<uchar4>(((qlb_pf.x >> sh) & 0x0F0F0F0Fu) | (((qho_pf.x >> bsh1) & 0x03030303u) << 4u));
                    uchar4 b1 = as_type<uchar4>(((qlb_pf.y >> sh) & 0x0F0F0F0Fu) | (((qho_pf.y >> bsh1) & 0x03030303u) << 4u));
                    sh_a[dst0 + 0u] = half2(float2(float(int(a0.x) - 32), float(int(a0.y) - 32)) * ds0_pf);
                    sh_a[dst0 + 1u] = half2(float2(float(int(a0.z) - 32), float(int(a0.w) - 32)) * ds0_pf);
                    sh_a[dst0 + 2u] = half2(float2(float(int(a1.x) - 32), float(int(a1.y) - 32)) * ds0_pf);
                    sh_a[dst0 + 3u] = half2(float2(float(int(a1.z) - 32), float(int(a1.w) - 32)) * ds0_pf);
                    sh_a[dst1 + 0u] = half2(float2(float(int(b0.x) - 32), float(int(b0.y) - 32)) * ds1_pf);
                    sh_a[dst1 + 1u] = half2(float2(float(int(b0.z) - 32), float(int(b0.w) - 32)) * ds1_pf);
                    sh_a[dst1 + 2u] = half2(float2(float(int(b1.x) - 32), float(int(b1.y) - 32)) * ds1_pf);
                    sh_a[dst1 + 3u] = half2(float2(float(int(b1.z) - 32), float(int(b1.w) - 32)) * ds1_pf);
                    #elif SPEC_0 == 4u
                    sh_a[dst0 + 0u] = half2(as_type<float>((u4_0_pf.x & 0xFFFFu) << 16u), as_type<float>(u4_0_pf.x & 0xFFFF0000u));
                    sh_a[dst0 + 1u] = half2(as_type<float>((u4_0_pf.y & 0xFFFFu) << 16u), as_type<float>(u4_0_pf.y & 0xFFFF0000u));
                    sh_a[dst0 + 2u] = half2(as_type<float>((u4_0_pf.z & 0xFFFFu) << 16u), as_type<float>(u4_0_pf.z & 0xFFFF0000u));
                    sh_a[dst0 + 3u] = half2(as_type<float>((u4_0_pf.w & 0xFFFFu) << 16u), as_type<float>(u4_0_pf.w & 0xFFFF0000u));
                    sh_a[dst1 + 0u] = half2(as_type<float>((u4_1_pf.x & 0xFFFFu) << 16u), as_type<float>(u4_1_pf.x & 0xFFFF0000u));
                    sh_a[dst1 + 1u] = half2(as_type<float>((u4_1_pf.y & 0xFFFFu) << 16u), as_type<float>(u4_1_pf.y & 0xFFFF0000u));
                    sh_a[dst1 + 2u] = half2(as_type<float>((u4_1_pf.z & 0xFFFFu) << 16u), as_type<float>(u4_1_pf.z & 0xFFFF0000u));
                    sh_a[dst1 + 3u] = half2(as_type<float>((u4_1_pf.w & 0xFFFFu) << 16u), as_type<float>(u4_1_pf.w & 0xFFFF0000u));
                    #elif SPEC_0 == 6u
                    sh_a[dst0 + 0u] = as_type<half2>(u4_0_pf.x); sh_a[dst0 + 1u] = as_type<half2>(u4_0_pf.y);
                    sh_a[dst0 + 2u] = as_type<half2>(u4_0_pf.z); sh_a[dst0 + 3u] = as_type<half2>(u4_0_pf.w);
                    sh_a[dst1 + 0u] = as_type<half2>(u4_1_pf.x); sh_a[dst1 + 1u] = as_type<half2>(u4_1_pf.y);
                    sh_a[dst1 + 2u] = as_type<half2>(u4_1_pf.z); sh_a[dst1 + 3u] = as_type<half2>(u4_1_pf.w);
                    #endif
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
#else
    for (uint k0 = k_start; k0 < k_end; k0 += BK) {
        load_w_tile(tid, lane, r_base, k0, pc.M, pc.K, codes, params, aux_in_f, sh_a);
        load_x_tile(tid, n_base, k0, pc.N, pc.K, x_raw, x_sa_f, sh_b);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < (BK >> 3u); ++ks) {
            simdgroup_half8x8 ma[RM8];
            #pragma unroll
            for (uint r = 0u; r < RM8; ++r) {
                simdgroup_load(ma[r], sh_ah + (m_off + r * 8u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), false);
            }
            #pragma unroll
            for (uint c = 0u; c < CN8; ++c) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, sh_bh + (n_off + c * 8u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), true);
                #pragma unroll
                for (uint r = 0u; r < RM8; ++r) {
                    simdgroup_multiply_accumulate(acc[r][c], ma[r], mb, acc[r][c]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif

    if (FMT == 7u) {
        float ws = aux_in_f[0];
        #pragma unroll
        for (uint r = 0u; r < RM8; ++r) {
            #pragma unroll
            for (uint c = 0u; c < CN8; ++c) {
                acc[r][c].thread_elements()[0] *= ws;
                acc[r][c].thread_elements()[1] *= ws;
            }
        }
    }

#if SPEC_2 == 3u && SPEC_4 == 8u
    threadgroup float* all_f = reinterpret_cast<threadgroup float*>(sh_a);
    #pragma unroll
    for (uint r = 0u; r < RM8; ++r) {
        simdgroup_store(acc[r][0], all_f + m_off + r * 8u, BM, ulong2(0, 0), true);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_tgs = (pc.M + BM - 1u) / BM;
    device uint* out_idx = yu + pc.N * n_tgs;
    for (uint m = sg; m < pc.N; m += N_SG) {
        float best_v = -3.4e38f;
        uint  best_i = min(r_base, pc.M - 1u);
        for (uint r_loc = lane; r_loc < BM; r_loc += 32u) {
            uint row = r_base + r_loc;
            if (row < pc.M) {
                float v = all_f[m * BM + r_loc];
                if (v > best_v) { best_v = v; best_i = row; }
            }
        }
        float gm  = simd_max(best_v);
        uint  win = simd_min((best_v == gm) ? best_i : 0xFFFFFFFFu);
        if (win == 0xFFFFFFFFu) { win = min(r_base, pc.M - 1u); }
        if (lane == 0u) {
            uint ob = m * n_tgs + tgid.x;
            yf[ob]      = gm;
            out_idx[ob] = win;
        }
    }
    return;
#endif

    uint sk_off = sk_id * pc.N * pc.M;
    // Direct zero-SLM hardware `simdgroup_store` on interior F32 AND F16 tiles!
    if ((OUT_MODE == 0u || OUT_MODE == 1u) && (r_base + BM <= pc.M) && (n_base + BN <= pc.N)) {
        if (OUT_MODE == 0u) {
            #pragma unroll
            for (uint c = 0u; c < CN8; ++c) {
                uint tok0 = n_base + n_off + c * 8u;
                #pragma unroll
                for (uint r = 0u; r < RM8; ++r) {
                    uint row0 = r_base + m_off + r * 8u;
                    simdgroup_store(acc[r][c], yf + sk_off + tok0 * pc.M + row0, pc.M, ulong2(0, 0), true);
                }
            }
        } else {
            device half* yh = reinterpret_cast<device half*>(y_raw);
            #pragma unroll
            for (uint c = 0u; c < CN8; ++c) {
                uint tok0 = n_base + n_off + c * 8u;
                #pragma unroll
                for (uint r = 0u; r < RM8; ++r) {
                    uint row0 = r_base + m_off + r * 8u;
                    simdgroup_half8x8 htile;
                    htile.thread_elements()[0] = half(clamp(acc[r][c].thread_elements()[0], -65504.0f, 65504.0f));
                    htile.thread_elements()[1] = half(clamp(acc[r][c].thread_elements()[1], -65504.0f, 65504.0f));
                    simdgroup_store(htile, yh + sk_off + tok0 * pc.M + row0, pc.M, ulong2(0, 0), true);
                }
            }
        }
        return;
    }

    // Boundary / F16 epilogue via per-simdgroup 64-float slice of dead sh_a (16*64*4 = 4096 B <= 10240 B!)
    threadgroup float* sg_stg = reinterpret_cast<threadgroup float*>(sh_a) + sg * 64u;
    uint sub_col = lane >> 2u;
    uint sub_p2  = lane & 3u;
    #pragma unroll
    for (uint c = 0u; c < CN8; ++c) {
        uint tok = n_base + n_off + c * 8u + sub_col;
        #pragma unroll
        for (uint r = 0u; r < RM8; ++r) {
            simdgroup_store(acc[r][c], sg_stg, 8u, ulong2(0, 0), true);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (tok < pc.N) {
                uint row0 = r_base + m_off + r * 8u;
                uint r_idx = sub_p2 * 2u;
                float v0 = sg_stg[sub_col * 8u + r_idx + 0u];
                float v1 = sg_stg[sub_col * 8u + r_idx + 1u];
                if (OUT_MODE == 0u) {
                    uint obase = sk_off + tok * pc.M + row0;
                    if (row0 + r_idx + 0u < pc.M) { yf[obase + r_idx + 0u] = v0; }
                    if (row0 + r_idx + 1u < pc.M) { yf[obase + r_idx + 1u] = v1; }
                } else {
                    if (row0 + r_idx + 1u < pc.M) {
                        uint out_p = (sk_off + tok * pc.M + row0 + r_idx) >> 1u;
                        float2 cv = clamp(float2(v0, v1), float2(-65504.0f), float2(65504.0f));
                        yu[out_p] = as_type<uint>(half2(half(cv.x), half(cv.y)));
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#endif
#endif
#endif
}
