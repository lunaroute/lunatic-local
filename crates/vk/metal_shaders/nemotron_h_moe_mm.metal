// LMTL_SLOTS: 0,1,2,3,4,5,6,7
// LMTL_PUSH: 30
// Native Apple Silicon Metal Grouped MoE GEMM for Nemotron-H MoE (`nemotron_h_moe_mm.metal`).
// - BK = 32, locked BN = 32 (`BM = 128`, `WG = 256`, bank-conflict-free `STRIDE_H = 36`)
// - Metal 4 (`HAS_MPP_MATMUL`): `mpp::tensor_ops::matmul2d` (Apple9 M4 & Apple10+ M5 NAX) with
//   adaptive `cnt <= 16` (8x1 simdgroups, 16x16 tiles, 100% active) vs `cnt > 16` (4x2, 32x16),
//   software-pipelined IQ4_NL weight/X prefetch, and zero-barrier register epilogue.
// - Metal 3 fallback: `simdgroup_matrix<half/float, 8, 8>`.
// - Supports ANY `K % 32 == 0` for block-32 / raw formats (`NVFP4` requires `K % 64 == 0`), plus block-256 K/IQ formats.
// - MODE == 0: `up_exps` with ReLU² activation -> BF16 (NVFP4) or F16 (others)
// - MODE == 1: `down_exps` weighted by `exp_rw` -> F32 (`OUT_F16 == 0`) or F16 (`OUT_F16 == 1`)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#if (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define HAS_MPP_MATMUL 1
#else
#define HAS_MPP_MATMUL 0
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
#define SPEC_3 0u
#endif

constexpr constant uint MODE    = SPEC_0;
constexpr constant uint FMT     = SPEC_1;
constexpr constant uint OUT_F16 = SPEC_2;
#define USE_SG1_IQ4NL (HAS_MPP_MATMUL && SPEC_1 == 19u && SPEC_3 != 0u)

struct Pc {
    uint M;
    uint K;
    uint k_exp;
};

constexpr constant uint BM       = 128u;
constexpr constant uint BN       = 32u;
constexpr constant uint BK       = 32u;
constexpr constant uint STRIDE_H = 36u;
constexpr constant uint STRIDE2  = STRIDE_H >> 1u; // 18 half2 (36 half) per row — bank-conflict-free

constexpr constant uint WG_MOE = 256u;
constexpr constant uint N_SG   = 8u;
constexpr constant uint SG_M   = 4u;
constexpr constant uint SG_N   = 2u;
constexpr constant uint SUB_M  = BM / SG_M;   // 32
constexpr constant uint SUB_N  = BN / SG_N;   // 16
constexpr constant uint RM8    = SUB_M >> 3u; // 4
constexpr constant uint CN8    = SUB_N >> 3u; // 2

constant float IQ4NL_F[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
};
constant half IQ4NL_H[16] = {
    -127.0h, -104.0h, -83.0h, -65.0h, -49.0h, -35.0h, -22.0h, -10.0h,
       1.0h,   13.0h,  25.0h,  38.0h,  53.0h,  69.0h,  89.0h, 113.0h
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

inline ushort pack_bf16_rne(float v) {
    uint u = as_type<uint>(v);
    return ushort((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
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

inline void load_b256_params(
    uint tid,
    uint eid,
    uint r_base,
    uint b256,
    uint M,
    uint n_blk256,
    device const uint* params,
    threadgroup uint* sh_p
) {
    if (FMT > 2u) { return; }
    if (tid >= BM) { return; }
    uint row = r_base + tid;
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
    } else {
        *reinterpret_cast<threadgroup uint4*>(sh_p + tid * 4u) =
            *reinterpret_cast<device const uint4*>(params + (total_row * n_blk256 + b256) * 4u);
    }
}

inline void load_w32(
    uint tid,
    uint eid,
    uint r_base,
    uint b32,
    uint M,
    uint n_blk32,
    device const uint* codes,
    device const uint* params,
    device const uint* tab,
    threadgroup const uint* sh_p,
    threadgroup const uchar* sh_ksigns,
    threadgroup const float* iq4_lut,
    threadgroup const half2* pair_tab,
    threadgroup half2* sh_a
) {
    constexpr uint R_PER_ITER = WG_MOE >> 2u; // 64
    constexpr uint N_W_ITERS  = BM / R_PER_ITER; // 2
    uint r_grp = tid >> 2u;
    uint j4    = tid & 3u;
    uint b256  = b32 >> 3u;
    uint ib    = b32 & 7u;
    uint n_blk256 = n_blk32 >> 3u;
    uint n_blk64  = n_blk32 >> 1u;

    #pragma unroll
    for (uint it = 0u; it < N_W_ITERS; ++it) {
        uint r_loc = r_grp + it * R_PER_ITER;
        uint row = r_base + r_loc;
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
        float ds = d * float(sc);
        float dm = dmin * float(mn);
        uint cb   = (total_row * n_blk256 + b256) * 128u;
        uint qoff = ((cb + (ib >> 1u) * 32u) >> 2u) + j4 * 2u;
        uint sh   = (ib & 1u) * 4u;
        uint2 qw  = (*reinterpret_cast<device const uint2*>(codes + qoff) >> sh) & 0x0F0F0F0Fu;
        uchar4 u0 = as_type<uchar4>(qw.x), u1 = as_type<uchar4>(qw.y);
        sh_a[dst_row + j4 * 4u + 0u] = half2(fma(float2(u0.xy), ds, -dm));
        sh_a[dst_row + j4 * 4u + 1u] = half2(fma(float2(u0.zw), ds, -dm));
        sh_a[dst_row + j4 * 4u + 2u] = half2(fma(float2(u1.xy), ds, -dm));
        sh_a[dst_row + j4 * 4u + 3u] = half2(fma(float2(u1.zw), ds, -dm));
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
        // FMT == 3 (NVFP4): works for ANY K % 64 == 0!
        uint b64      = b32 >> 1u;
        uint half_b   = b32 & 1u;
        uint sb_in_64 = half_b * 2u + (j4 >> 1u);
        uint hsub     = j4 & 1u;
        uint pword    = params[total_row * n_blk64 + b64];
        uint dbyte    = (pword >> (sb_in_64 * 8u)) & 0xFFu;
        float d       = ue4m3_half(dbyte);
        uint raw      = codes[(total_row * n_blk32 + b32) * 4u + j4];
        uint nlo      = raw & 0x0F0F0F0Fu;
        uint nhi      = (raw >> 4u) & 0x0F0F0F0Fu;
        uint sb_dst   = dst_row + (j4 >> 1u) * 8u;
        sh_a[sb_dst + hsub * 2u + 0u]      = half2(float2(e2m1_f(nlo & 15u),         e2m1_f((nlo >>  8u) & 15u)) * d);
        sh_a[sb_dst + hsub * 2u + 1u]      = half2(float2(e2m1_f((nlo >> 16u) & 15u), e2m1_f((nlo >> 24u) & 15u)) * d);
        sh_a[sb_dst + 4u + hsub * 2u + 0u] = half2(float2(e2m1_f(nhi & 15u),         e2m1_f((nhi >>  8u) & 15u)) * d);
        sh_a[sb_dst + 4u + hsub * 2u + 1u] = half2(float2(e2m1_f((nhi >> 16u) & 15u), e2m1_f((nhi >> 24u) & 15u)) * d);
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
        uint w0 = ((codes[qlo] >> sh) & 0x0F0F0F0Fu) | (((codes[qho] >> bsh) & 0x03030303u) << 4u);
        uint w1 = ((codes[qlo + 1u] >> sh) & 0x0F0F0F0Fu) | (((codes[qho + 1u] >> bsh) & 0x03030303u) << 4u);
        uint dst = dst_row + j4 * 4u;
        sh_a[dst + 0u] = half2(float2(float(int(w0 & 63u) - 32),         float(int((w0 >>  8u) & 63u) - 32)) * sc_half);
        sh_a[dst + 1u] = half2(float2(float(int((w0 >> 16u) & 63u) - 32), float(int((w0 >> 24u) & 63u) - 32)) * sc_half);
        sh_a[dst + 2u] = half2(float2(float(int(w1 & 63u) - 32),         float(int((w1 >>  8u) & 63u) - 32)) * sc_half);
        sh_a[dst + 3u] = half2(float2(float(int((w1 >> 16u) & 63u) - 32), float(int((w1 >> 24u) & 63u) - 32)) * sc_half);
#elif SPEC_1 == 5u
        // FMT == 5 (Q8_0): works for ANY K % 32 == 0!
        uint blk32 = total_row * n_blk32 + b32;
        half hd = reinterpret_cast<device const half*>(params)[blk32];
        uint2 cw = *reinterpret_cast<device const uint2*>(codes + blk32 * 8u + j4 * 2u);
        char4 c0 = as_type<char4>(cw.x);
        char4 c1 = as_type<char4>(cw.y);
        uint dst = dst_row + j4 * 4u;
        sh_a[dst + 0u] = half2(half(c0.x), half(c0.y)) * hd;
        sh_a[dst + 1u] = half2(half(c0.z), half(c0.w)) * hd;
        sh_a[dst + 2u] = half2(half(c1.x), half(c1.y)) * hd;
        sh_a[dst + 3u] = half2(half(c1.z), half(c1.w)) * hd;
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
        uint dst = dst_row + j4 * 4u;
        sh_a[dst + 0u] = signed_u8_pair_h2(g1.x, g1.y, db_u, signs, 0u);
        sh_a[dst + 1u] = signed_u8_pair_h2(g1.z, g1.w, db_u, signs, 2u);
        sh_a[dst + 2u] = signed_u8_pair_h2(g2.x, g2.y, db_u, signs, 4u);
        sh_a[dst + 3u] = signed_u8_pair_h2(g2.z, g2.w, db_u, signs, 6u);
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
        uint w0 = ((codes[qb]      >> shift) & 0x03030303u) | (((codes[hb]      >> ib) & 0x01010101u) << 2u);
        uint w1 = ((codes[qb + 1u] >> shift) & 0x03030303u) | (((codes[hb + 1u] >> ib) & 0x01010101u) << 2u);
        uint dst = dst_row + j4 * 4u;
        sh_a[dst + 0u] = half2(float2(float(int(w0 & 7u) - 4),         float(int((w0 >>  8u) & 7u) - 4)) * dl);
        sh_a[dst + 1u] = half2(float2(float(int((w0 >> 16u) & 7u) - 4), float(int((w0 >> 24u) & 7u) - 4)) * dl);
        sh_a[dst + 2u] = half2(float2(float(int(w1 & 7u) - 4),         float(int((w1 >>  8u) & 7u) - 4)) * dl);
        sh_a[dst + 3u] = half2(float2(float(int((w1 >> 16u) & 7u) - 4), float(int((w1 >> 24u) & 7u) - 4)) * dl);
#elif SPEC_1 == 8u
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
        uint blk_idx = total_row * n_blk256 + b256;
        uint cb = blk_idx * 96u;
        uint aux = codes[(cb + 64u + 4u * ib) >> 2u];
        float d = float(*reinterpret_cast<device const half*>(reinterpret_cast<device const uchar*>(params) + blk_idx * 2u));
        uint db_u = as_type<uint>(d * (0.5f + float(aux >> 28u)) * 0.5f);
        uint bp = (codes[((cb + 8u * ib) >> 2u) + (j4 >> 1u)] >> (16u * (j4 & 1u))) & 0xFFFFu;
        uint signs = uint(sh_ksigns[(aux >> (7u * j4)) & 127u]);
        uchar4 g1 = as_type<uchar4>(sh_p[bp & 0xFFu]), g2 = as_type<uchar4>(sh_p[bp >> 8u]);
        uint dst = dst_row + j4 * 4u;
        sh_a[dst + 0u] = signed_u8_pair_h2(g1.x, g1.y, db_u, signs, 0u);
        sh_a[dst + 1u] = signed_u8_pair_h2(g1.z, g1.w, db_u, signs, 2u);
        sh_a[dst + 2u] = signed_u8_pair_h2(g2.x, g2.y, db_u, signs, 4u);
        sh_a[dst + 3u] = signed_u8_pair_h2(g2.z, g2.w, db_u, signs, 6u);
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
            signs = uint(sh_ksigns[qv >> 9u]);
            g1_u = sh_p[gidx];
            g2_u = tab[1160u + gidx];
        } else {
            uint2 u2 = *reinterpret_cast<device const uint2*>(codes + ((cb + 8u * ib) >> 2u));
            db = d * (0.5f + float(u2.y >> 28u)) * 0.25f;
            uint gidx = (u2.x >> (8u * j4)) & 0xFFu;
            signs = uint(sh_ksigns[(u2.y >> (7u * j4)) & 127u]);
            g1_u = sh_p[gidx];
            g2_u = sh_p[256u + gidx];
        }
        uint db_u = as_type<uint>(db);
        uchar4 g1 = as_type<uchar4>(g1_u), g2 = as_type<uchar4>(g2_u);
        uint dst = dst_row + j4 * 4u;
        sh_a[dst + 0u] = signed_u8_pair_h2(g1.x, g1.y, db_u, signs, 0u);
        sh_a[dst + 1u] = signed_u8_pair_h2(g1.z, g1.w, db_u, signs, 2u);
        sh_a[dst + 2u] = signed_u8_pair_h2(g2.x, g2.y, db_u, signs, 4u);
        sh_a[dst + 3u] = signed_u8_pair_h2(g2.z, g2.w, db_u, signs, 6u);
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
            uint sc0 = pr8_moe(params, pb + 16u) | (pr8_moe(params, pb + 17u) << 8u);
            uint sc1 = pr8_moe(params, pb + 18u) | (pr8_moe(params, pb + 19u) << 8u);
            uint sc2 = pr8_moe(params, pb + 20u) | (pr8_moe(params, pb + 21u) << 8u);
            uint sc3 = pr8_moe(params, pb + 22u) | (pr8_moe(params, pb + 23u) << 8u);
            uint d_bits = (sc0 >> 12u) | ((sc1 >> 8u) & 0x00F0u) | ((sc2 >> 4u) & 0x0F00u) | (sc3 & 0xF000u);
            float d = float(as_type<half2>(d_bits).x);
            uint sw = ((ib >> 1u) == 0u) ? sc0 : (((ib >> 1u) == 1u) ? sc1 : (((ib >> 1u) == 2u) ? sc2 : sc3));
            uint sh = 6u * (ib & 1u) + ((j4 < 2u) ? 0u : 3u);
            dl = d * float(2u * ((sw >> sh) & 7u) + 1u);
            uint qhb = pr8_moe(params, pb + 2u * ib + (j4 >> 1u));
            gidx = qs_b | (((j4 & 1u) == 0u) ? ((qhb << 8u) & 0x700u) : ((qhb << 4u) & 0x700u));
            uint sbit = ((j4 & 1u) == 0u) ? 0x08u : 0x80u;
            dv = ((qhb & sbit) != 0u) ? -0.125f : 0.125f;
        }
        char4 g1 = as_type<char4>(tab[4488u + gidx]), g2 = as_type<char4>(tab[6536u + gidx]);
        uint dst = dst_row + j4 * 4u;
        sh_a[dst + 0u] = half2((float(g1.x) + dv) * dl, (float(g1.y) + dv) * dl);
        sh_a[dst + 1u] = half2((float(g1.z) + dv) * dl, (float(g1.w) + dv) * dl);
        sh_a[dst + 2u] = half2((float(g2.x) + dv) * dl, (float(g2.y) + dv) * dl);
        sh_a[dst + 3u] = half2((float(g2.z) + dv) * dl, (float(g2.w) + dv) * dl);
#elif SPEC_1 == 19u
        // FMT == 19 (IQ4_NL): single 32-bit code load + direct half scale + half2 pair_tab (2x fewer loads!)
        uint blk32 = total_row * n_blk32 + b32;
        half2 hd2 = half2(reinterpret_cast<device const half*>(params)[blk32]);
        uint vui = codes[blk32 * 4u + j4];
        uint vhi = vui >> 4u;
        sh_a[dst_row + j4 * 2u + 0u]      = pair_tab[(vui & 15u) | (((vui >> 8u) & 15u) << 4u)] * hd2;
        sh_a[dst_row + j4 * 2u + 1u]      = pair_tab[((vui >> 16u) & 15u) | (((vui >> 24u) & 15u) << 4u)] * hd2;
        sh_a[dst_row + 8u + j4 * 2u + 0u] = pair_tab[(vhi & 15u) | (((vhi >> 8u) & 15u) << 4u)] * hd2;
        sh_a[dst_row + 8u + j4 * 2u + 1u] = pair_tab[((vhi >> 16u) & 15u) | (((vhi >> 24u) & 15u) << 4u)] * hd2;
#elif SPEC_1 >= 15u && SPEC_1 <= 18u
        // FMT == 15 (Q4_0), 16 (Q4_1), 17 (Q5_0), 18 (Q5_1): works for ANY K % 32 == 0!
        constexpr uint PB = (FMT == 15u) ? 2u : ((FMT == 16u) ? 4u : ((FMT == 17u) ? 6u : 8u));
        uint blk32 = total_row * n_blk32 + b32;
        float d;
        float m_val;
        uint qh = 0u;
        if (FMT == 17u) {
            device const ushort* p16 = reinterpret_cast<device const ushort*>(params) + blk32 * 3u;
            d = float(as_type<half>(p16[0]));
            m_val = -16.0f * d;
            qh = uint(p16[1]) | (uint(p16[2]) << 16u);
        } else {
            uint pb = blk32 * PB;
            d = pr_h16_moe(params, pb);
            m_val = (FMT == 15u) ? (-8.0f * d) : pr_h16_moe(params, pb + 2u);
            if (FMT == 18u) {
                qh = pr8_moe(params, pb+4u)|(pr8_moe(params, pb+5u)<<8u)|(pr8_moe(params, pb+6u)<<16u)|(pr8_moe(params, pb+7u)<<24u);
            }
        }
        uint sh = (j4 >> 1u) * 4u;
        uint2 qw = (*reinterpret_cast<device const uint2*>(codes + blk32 * 4u + (j4 & 1u) * 2u) >> sh) & 0x0F0F0F0Fu;
        uint dst = dst_row + j4 * 4u;
        uint e0 = j4 * 8u;
        uint hbyte = (qh >> e0) & 0xFFu;
        uint h0 = ((hbyte & 0xFu) * 0x02040810u) & 0x10101010u;
        uint h1 = ((hbyte >> 4u)  * 0x02040810u) & 0x10101010u;
        uchar4 u0 = as_type<uchar4>(qw.x | h0), u1 = as_type<uchar4>(qw.y | h1);
        half2 hd2 = half2(half(d));
        half2 hm2 = half2(half(m_val));
        sh_a[dst + 0u] = fma(half2(half(u0.x), half(u0.y)), hd2, hm2);
        sh_a[dst + 1u] = fma(half2(half(u0.z), half(u0.w)), hd2, hm2);
        sh_a[dst + 2u] = fma(half2(half(u1.x), half(u1.y)), hd2, hm2);
        sh_a[dst + 3u] = fma(half2(half(u1.z), half(u1.w)), hd2, hm2);
#elif SPEC_1 == 20u || SPEC_1 == 21u
        // FMT == 20 (BF16), 21 (F16): works for ANY K % 32 == 0!
        uint co = (total_row * n_blk32 + b32) * 16u + j4 * 4u;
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
        // FMT == 23 (MXFP4): works for ANY K % 32 == 0!
        uint blk32 = total_row * n_blk32 + b32;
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
        // FMT == 22 (F32): works for ANY K % 32 == 0!
        uint co = (total_row * n_blk32 + b32) * 32u + j4 * 8u;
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
    uint cnt,
    uint cnt_pad8,
    uint k0,
    uint K,
    device const uint* xu,
    threadgroup const uint* sh_row_idx,
    threadgroup const float* sh_inv_xsc,
    threadgroup half2* sh_b
) {
    // All 256 threads participate: 32 tokens (xn=0..31) x 8 threads/token (xp=0..7), each loading uint2 (4 halfs).
    uint xn = tid >> 3u;
    uint xp = tid & 7u;
    if (xn >= cnt_pad8) { return; }
    uint dst = xn * STRIDE2 + xp * 2u;
    if (xn >= cnt) {
        sh_b[dst + 0u] = half2(0.0h);
        sh_b[dst + 1u] = half2(0.0h);
        return;
    }
    uint row_idx = sh_row_idx[xn];
    uint base_u = ((row_idx * K + k0) >> 1u) + xp * 2u;
    uint2 u2 = *reinterpret_cast<device const uint2*>(xu + base_u);
    if (FMT == 3u && MODE == 1u) {
        float inv_sc = sh_inv_xsc[xn];
        sh_b[dst + 0u] = half2(
            float2(as_type<float>((u2.x & 0xFFFFu) << 16u), as_type<float>(u2.x & 0xFFFF0000u)) * inv_sc
        );
        sh_b[dst + 1u] = half2(
            float2(as_type<float>((u2.y & 0xFFFFu) << 16u), as_type<float>(u2.y & 0xFFFF0000u)) * inv_sc
        );
    } else {
        sh_b[dst + 0u] = as_type<half2>(u2.x);
        sh_b[dst + 1u] = as_type<half2>(u2.y);
    }
}

#if USE_SG1_IQ4NL
// 1 lane = 1 row = 1 entire 32-element IQ4_NL block via one 128-bit `uint4` load + one `half` scale load!
inline void stage_sg1_iq4nl(
    uint lane,
    uint eid,
    uint sg_r_base,
    uint b32,
    uint M,
    uint n_blk32,
    device const uint* codes,
    device const half* params_h,
    threadgroup const half2* pair_tab,
    threadgroup half2* dst_h2
) {
    uint row = sg_r_base + lane;
    uint dst = lane * 16u;
    if (row >= M) {
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) { dst_h2[dst + i] = half2(0.0h); }
        return;
    }
    uint blk32 = (eid * M + row) * n_blk32 + b32;
    half2 hd2 = half2(params_h[blk32]);
    uint4 u4 = *reinterpret_cast<device const uint4*>(codes + blk32 * 4u);
    uint w0 = u4.x, w1 = u4.y, w2 = u4.z, w3 = u4.w;
    dst_h2[dst + 0u]  = pair_tab[(w0 & 15u) | (((w0 >>  8u) & 15u) << 4u)] * hd2;
    dst_h2[dst + 1u]  = pair_tab[((w0 >> 16u) & 15u) | (((w0 >> 24u) & 15u) << 4u)] * hd2;
    dst_h2[dst + 2u]  = pair_tab[(w1 & 15u) | (((w1 >>  8u) & 15u) << 4u)] * hd2;
    dst_h2[dst + 3u]  = pair_tab[((w1 >> 16u) & 15u) | (((w1 >> 24u) & 15u) << 4u)] * hd2;
    dst_h2[dst + 4u]  = pair_tab[(w2 & 15u) | (((w2 >>  8u) & 15u) << 4u)] * hd2;
    dst_h2[dst + 5u]  = pair_tab[((w2 >> 16u) & 15u) | (((w2 >> 24u) & 15u) << 4u)] * hd2;
    dst_h2[dst + 6u]  = pair_tab[(w3 & 15u) | (((w3 >>  8u) & 15u) << 4u)] * hd2;
    dst_h2[dst + 7u]  = pair_tab[((w3 >> 16u) & 15u) | (((w3 >> 24u) & 15u) << 4u)] * hd2;
    w0 >>= 4u; w1 >>= 4u; w2 >>= 4u; w3 >>= 4u;
    dst_h2[dst + 8u]  = pair_tab[(w0 & 15u) | (((w0 >>  8u) & 15u) << 4u)] * hd2;
    dst_h2[dst + 9u]  = pair_tab[((w0 >> 16u) & 15u) | (((w0 >> 24u) & 15u) << 4u)] * hd2;
    dst_h2[dst + 10u] = pair_tab[(w1 & 15u) | (((w1 >>  8u) & 15u) << 4u)] * hd2;
    dst_h2[dst + 11u] = pair_tab[((w1 >> 16u) & 15u) | (((w1 >> 24u) & 15u) << 4u)] * hd2;
    dst_h2[dst + 12u] = pair_tab[(w2 & 15u) | (((w2 >>  8u) & 15u) << 4u)] * hd2;
    dst_h2[dst + 13u] = pair_tab[((w2 >> 16u) & 15u) | (((w2 >> 24u) & 15u) << 4u)] * hd2;
    dst_h2[dst + 14u] = pair_tab[(w3 & 15u) | (((w3 >>  8u) & 15u) << 4u)] * hd2;
    dst_h2[dst + 15u] = pair_tab[((w3 >> 16u) & 15u) | (((w3 >> 24u) & 15u) << 4u)] * hd2;
}

#if SPEC_0 == 1u
// MODE == 1 (moe_down): WG = 64 (2 independent simdgroups x 2 passes = 128 rows),
// ZERO threadgroup_barrier in K-loop, direct `device half` X tensor!
template <uint TROWS>
inline void run_sg1_down_pass(
    uint lane, uint sg,
    uint eid, uint start_idx, uint cnt, uint pass_r_base,
    constant Pc& pc,
    device const uint* codes,
    device const half* params_h,
    device const uint* xu,
    device const float* af,
    device void* out_raw,
    threadgroup half* sh_a_base,
    threadgroup const half2* pair_tab,
    threadgroup const uint* sh_tok_or_slot
) {
    uint sg_r_base = pass_r_base + sg * 32u;
    if (sg_r_base >= pc.M) { return; }
    uint n_blk32 = pc.K >> 5u;
    if (n_blk32 == 0u) { return; }

    threadgroup half*  my_stage = sh_a_base + sg * 2048u;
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

    device half* x_in = reinterpret_cast<device half*>(const_cast<device uint*>(xu)) + ulong(start_idx) * ulong(pc.K);
    auto a = tensor(x_in, dextents<int32_t, 2>{int(pc.K), int(cnt)}, array<int32_t, 2>{1, int(pc.K)});
    auto a0_proto = a.template slice<32, int(TROWS)>(0, 0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(a0_proto), decltype(b0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) { cT[i] = 0.0f; }
    }

    stage_sg1_iq4nl(lane, eid, sg_r_base, 0u, pc.M, n_blk32, codes, params_h, pair_tab, my_h2_0);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint row = sg_r_base + lane;
    bool row_ok = (row < pc.M);
    uint trow = eid * pc.M + row;

    for (uint s = 0u; s < n_blk32; ++s) {
        uint ns = s + 1u;
        bool has_next = (ns < n_blk32);
        uint4 u4_pf = uint4(0u);
        half hd_pf = 0.0h;
        if (has_next && row_ok) {
            uint blk = trow * n_blk32 + ns;
            hd_pf = params_h[blk];
            u4_pf = *reinterpret_cast<device const uint4*>(codes + blk * 4u);
        }

        auto a_slice = a.template slice<32, int(TROWS)>(int(s * 32u), 0);
        if ((s & 1u) == 0u) {
            op.run(a_slice, b0, cT);
        } else {
            op.run(a_slice, b1, cT);
        }

        if (has_next) {
            threadgroup half2* dst_h2 = ((s & 1u) == 0u) ? my_h2_1 : my_h2_0;
            uint dst = lane * 16u;
            if (row_ok) {
                half2 hd2 = half2(hd_pf);
                uint w0 = u4_pf.x, w1 = u4_pf.y, w2 = u4_pf.z, w3 = u4_pf.w;
                dst_h2[dst + 0u]  = pair_tab[(w0 & 15u) | (((w0 >>  8u) & 15u) << 4u)] * hd2;
                dst_h2[dst + 1u]  = pair_tab[((w0 >> 16u) & 15u) | (((w0 >> 24u) & 15u) << 4u)] * hd2;
                dst_h2[dst + 2u]  = pair_tab[(w1 & 15u) | (((w1 >>  8u) & 15u) << 4u)] * hd2;
                dst_h2[dst + 3u]  = pair_tab[((w1 >> 16u) & 15u) | (((w1 >> 24u) & 15u) << 4u)] * hd2;
                dst_h2[dst + 4u]  = pair_tab[(w2 & 15u) | (((w2 >>  8u) & 15u) << 4u)] * hd2;
                dst_h2[dst + 5u]  = pair_tab[((w2 >> 16u) & 15u) | (((w2 >> 24u) & 15u) << 4u)] * hd2;
                dst_h2[dst + 6u]  = pair_tab[(w3 & 15u) | (((w3 >>  8u) & 15u) << 4u)] * hd2;
                dst_h2[dst + 7u]  = pair_tab[((w3 >> 16u) & 15u) | (((w3 >> 24u) & 15u) << 4u)] * hd2;
                w0 >>= 4u; w1 >>= 4u; w2 >>= 4u; w3 >>= 4u;
                dst_h2[dst + 8u]  = pair_tab[(w0 & 15u) | (((w0 >>  8u) & 15u) << 4u)] * hd2;
                dst_h2[dst + 9u]  = pair_tab[((w0 >> 16u) & 15u) | (((w0 >> 24u) & 15u) << 4u)] * hd2;
                dst_h2[dst + 10u] = pair_tab[(w1 & 15u) | (((w1 >>  8u) & 15u) << 4u)] * hd2;
                dst_h2[dst + 11u] = pair_tab[((w1 >> 16u) & 15u) | (((w1 >> 24u) & 15u) << 4u)] * hd2;
                dst_h2[dst + 12u] = pair_tab[(w2 & 15u) | (((w2 >>  8u) & 15u) << 4u)] * hd2;
                dst_h2[dst + 13u] = pair_tab[((w2 >> 16u) & 15u) | (((w2 >> 24u) & 15u) << 4u)] * hd2;
                dst_h2[dst + 14u] = pair_tab[(w3 & 15u) | (((w3 >>  8u) & 15u) << 4u)] * hd2;
                dst_h2[dst + 15u] = pair_tab[((w3 >> 16u) & 15u) | (((w3 >> 24u) & 15u) << 4u)] * hd2;
            } else {
                #pragma unroll
                for (uint i = 0u; i < 16u; ++i) { dst_h2[dst + i] = half2(0.0h); }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    device float* of = static_cast<device float*>(out_raw);
    device half*  oh = reinterpret_cast<device half*>(out_raw);
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coords = cT.get_multidimensional_index(i);
            uint out_row = sg_r_base + uint(coords[0]);
            uint n_loc   = uint(coords[1]);
            if (n_loc < cnt && out_row < pc.M) {
                uint sidx = start_idx + n_loc;
                float val = cT[i] * af[sh_tok_or_slot[n_loc]];
                if (OUT_F16 == 0u) {
                    of[sidx * pc.M + out_row] = val;
                } else {
                    oh[sidx * pc.M + out_row] = half(clamp(val, -65504.0f, 65504.0f));
                }
            }
        }
    }
}
#else
// MODE == 0 (moe_up): WG = 128 (4 simdgroups x 32 rows = 128 rows in 1 pass!),
// double-buffered sh_b (1 barrier/step!), single-buffered per-sg sh_a (128-bit uint4 loads),
// TROWS = 8/16/24/32 -> all 4 simdgroups 100% active for every cnt 1..32!
template <uint TROWS>
inline void run_sg1_up_pass(
    uint tid, uint lane, uint sg,
    uint eid, uint start_idx, uint cnt, uint r_base,
    constant Pc& pc,
    device const uint* codes,
    device const half* params_h,
    device const uint* xu,
    device void* out_raw,
    threadgroup half* sh_a_base,
    threadgroup half2* sh_b0,
    threadgroup half2* sh_b1,
    threadgroup const half2* pair_tab,
    threadgroup const uint* sh_row_idx
) {
    uint sg_r_base = r_base + sg * 32u;
    uint n_blk32 = pc.K >> 5u;
    if (n_blk32 == 0u) { return; }

    threadgroup half*  my_stage = sh_a_base + sg * 1024u;
    threadgroup half2* my_h2    = reinterpret_cast<threadgroup half2*>(my_stage);
    threadgroup half*  sh_bh0   = reinterpret_cast<threadgroup half*>(sh_b0);
    threadgroup half*  sh_bh1   = reinterpret_cast<threadgroup half*>(sh_b1);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        int(TROWS), 32, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> at0(
        sh_bh0, dextents<int32_t, 2>{32, int(TROWS)}, array<int32_t, 2>{1, int(STRIDE_H)}
    );
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> at1(
        sh_bh1, dextents<int32_t, 2>{32, int(TROWS)}, array<int32_t, 2>{1, int(STRIDE_H)}
    );
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt(
        my_stage, dextents<int32_t, 2>{32, 32}, array<int32_t, 2>{1, 32}
    );
    auto a0_sl = at0.template slice<32, int(TROWS)>(0, 0);
    auto a1_sl = at1.template slice<32, int(TROWS)>(0, 0);
    auto b_sl  = bt.template slice<32, 32>(0, 0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(a0_sl), decltype(b_sl), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) { cT[i] = 0.0f; }
    }

    // WG = 128 threads load up to TROWS <= 32 tokens x 32 halfs (4 threads/token, each uint4 = 8 halfs!)
    uint xn = tid >> 2u; // 0..31
    uint xp = tid & 3u;  // 0..3 -> 4 threads/token x uint4 (4 half2 = 8 halfs) = 32 halfs!
    bool x_ok = (xn < cnt);
    uint x_row = x_ok ? sh_row_idx[xn] : 0u;
    uint x_dst = xn * STRIDE2 + xp * 4u;

    if (xn < TROWS) {
        if (x_ok) {
            uint4 u4x = *reinterpret_cast<device const uint4*>(xu + ((x_row * pc.K) >> 1u) + xp * 4u);
            sh_b0[x_dst + 0u] = as_type<half2>(u4x.x);
            sh_b0[x_dst + 1u] = as_type<half2>(u4x.y);
            sh_b0[x_dst + 2u] = as_type<half2>(u4x.z);
            sh_b0[x_dst + 3u] = as_type<half2>(u4x.w);
        } else {
            sh_b0[x_dst + 0u] = half2(0.0h); sh_b0[x_dst + 1u] = half2(0.0h);
            sh_b0[x_dst + 2u] = half2(0.0h); sh_b0[x_dst + 3u] = half2(0.0h);
        }
    }
    stage_sg1_iq4nl(lane, eid, sg_r_base, 0u, pc.M, n_blk32, codes, params_h, pair_tab, my_h2);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = sg_r_base + lane;
    bool row_ok = (row < pc.M);
    uint trow = eid * pc.M + row;

    for (uint s = 0u; s < n_blk32; ++s) {
        uint ns = s + 1u;
        bool has_next = (ns < n_blk32);
        uint4 u4_pf = uint4(0u);
        half hd_pf = 0.0h;
        uint4 u4x_pf = uint4(0u);
        if (has_next) {
            if (row_ok) {
                uint blk = trow * n_blk32 + ns;
                hd_pf = params_h[blk];
                u4_pf = *reinterpret_cast<device const uint4*>(codes + blk * 4u);
            }
            if (x_ok) {
                u4x_pf = *reinterpret_cast<device const uint4*>(xu + ((x_row * pc.K + ns * 32u) >> 1u) + xp * 4u);
            }
        }

        if (sg_r_base < pc.M) {
            if ((s & 1u) == 0u) {
                op.run(a0_sl, b_sl, cT);
            } else {
                op.run(a1_sl, b_sl, cT);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (has_next) {
            uint dst = lane * 16u;
            if (row_ok) {
                half2 hd2 = half2(hd_pf);
                uint w0 = u4_pf.x, w1 = u4_pf.y, w2 = u4_pf.z, w3 = u4_pf.w;
                my_h2[dst + 0u]  = pair_tab[(w0 & 15u) | (((w0 >>  8u) & 15u) << 4u)] * hd2;
                my_h2[dst + 1u]  = pair_tab[((w0 >> 16u) & 15u) | (((w0 >> 24u) & 15u) << 4u)] * hd2;
                my_h2[dst + 2u]  = pair_tab[(w1 & 15u) | (((w1 >>  8u) & 15u) << 4u)] * hd2;
                my_h2[dst + 3u]  = pair_tab[((w1 >> 16u) & 15u) | (((w1 >> 24u) & 15u) << 4u)] * hd2;
                my_h2[dst + 4u]  = pair_tab[(w2 & 15u) | (((w2 >>  8u) & 15u) << 4u)] * hd2;
                my_h2[dst + 5u]  = pair_tab[((w2 >> 16u) & 15u) | (((w2 >> 24u) & 15u) << 4u)] * hd2;
                my_h2[dst + 6u]  = pair_tab[(w3 & 15u) | (((w3 >>  8u) & 15u) << 4u)] * hd2;
                my_h2[dst + 7u]  = pair_tab[((w3 >> 16u) & 15u) | (((w3 >> 24u) & 15u) << 4u)] * hd2;
                w0 >>= 4u; w1 >>= 4u; w2 >>= 4u; w3 >>= 4u;
                my_h2[dst + 8u]  = pair_tab[(w0 & 15u) | (((w0 >>  8u) & 15u) << 4u)] * hd2;
                my_h2[dst + 9u]  = pair_tab[((w0 >> 16u) & 15u) | (((w0 >> 24u) & 15u) << 4u)] * hd2;
                my_h2[dst + 10u] = pair_tab[(w1 & 15u) | (((w1 >>  8u) & 15u) << 4u)] * hd2;
                my_h2[dst + 11u] = pair_tab[((w1 >> 16u) & 15u) | (((w1 >> 24u) & 15u) << 4u)] * hd2;
                my_h2[dst + 12u] = pair_tab[(w2 & 15u) | (((w2 >>  8u) & 15u) << 4u)] * hd2;
                my_h2[dst + 13u] = pair_tab[((w2 >> 16u) & 15u) | (((w2 >> 24u) & 15u) << 4u)] * hd2;
                my_h2[dst + 14u] = pair_tab[(w3 & 15u) | (((w3 >>  8u) & 15u) << 4u)] * hd2;
                my_h2[dst + 15u] = pair_tab[((w3 >> 16u) & 15u) | (((w3 >> 24u) & 15u) << 4u)] * hd2;
            }
            threadgroup half2* nxt_b = ((s & 1u) == 0u) ? sh_b1 : sh_b0;
            if (xn < TROWS) {
                if (x_ok) {
                    nxt_b[x_dst + 0u] = as_type<half2>(u4x_pf.x);
                    nxt_b[x_dst + 1u] = as_type<half2>(u4x_pf.y);
                    nxt_b[x_dst + 2u] = as_type<half2>(u4x_pf.z);
                    nxt_b[x_dst + 3u] = as_type<half2>(u4x_pf.w);
                } else {
                    nxt_b[x_dst + 0u] = half2(0.0h); nxt_b[x_dst + 1u] = half2(0.0h);
                    nxt_b[x_dst + 2u] = half2(0.0h); nxt_b[x_dst + 3u] = half2(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (sg_r_base >= pc.M) { return; }
    device half* oh = reinterpret_cast<device half*>(out_raw);
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coords = cT.get_multidimensional_index(i);
            uint out_row = sg_r_base + uint(coords[0]);
            uint n_loc   = uint(coords[1]);
            if (n_loc < cnt && out_row < pc.M) {
                float rv = max(cT[i], 0.0f);
                oh[(start_idx + n_loc) * pc.M + out_row] = half(clamp(rv * rv, -65504.0f, 65504.0f));
            }
        }
    }
}
#endif
#endif

#if HAS_MPP_MATMUL
template <uint TSUB_M, uint TSUB_N, uint TSG_M>
inline void run_nh_moe_mpp(
    uint tid, uint sg,
    uint eid, uint start_idx, uint cnt, uint cnt_pad8, uint r_base,
    constant Pc& pc,
    device const uint* codes,
    device const uint* params,
    device const uint* xu,
    device const float* af,
    device void* out_raw,
    device const float* ws,
    device const uint* tab,
    threadgroup half2* sh_a0,
    threadgroup half2* sh_a1,
    threadgroup half2* sh_b0,
    threadgroup half2* sh_b1,
    threadgroup uint* sh_p,
    threadgroup uchar* sh_ksigns,
    threadgroup const float* iq4_lut,
    threadgroup const half2* pair_tab,
    threadgroup const uint* sh_tok_or_slot,
    threadgroup const uint* sh_row_idx,
    threadgroup const float* sh_xsc,
    threadgroup const float* sh_inv_xsc
) {
    uint sg_m = sg % TSG_M;
    uint sg_n = sg / TSG_M;
    uint m_off = sg_m * TSUB_M;
    uint n_off = sg_n * TSUB_N;
    bool sg_active = (n_off < cnt);
    uint n_blk32 = pc.K >> 5u;
    threadgroup half* sh_ah0 = reinterpret_cast<threadgroup half*>(sh_a0);
    threadgroup half* sh_ah1 = reinterpret_cast<threadgroup half*>(sh_a1);
    threadgroup half* sh_bh0 = reinterpret_cast<threadgroup half*>(sh_b0);
    threadgroup half* sh_bh1 = reinterpret_cast<threadgroup half*>(sh_b1);

    constexpr bool DIRECT_B = (MODE == 1u && FMT != 3u);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        int(TSUB_M), int(TSUB_N), int(BK), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto tA_proto = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        sh_ah0, dextents<int32_t, 2>(int(BK), int(TSUB_M)), array<int32_t, 2>{1, int(STRIDE_H)}
    );
    device half* x_dev_base = reinterpret_cast<device half*>(const_cast<device uint*>(xu))
        + ulong(start_idx + (sg_active ? n_off : 0u)) * ulong(pc.K);
    #if SPEC_0 == 1u && SPEC_1 != 3u
    auto tB_proto = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        x_dev_base, dextents<int32_t, 2>(int(BK), int(TSUB_N)), array<int32_t, 2>{1, int(pc.K)}
    );
    #else
    auto tB_proto = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        sh_bh0, dextents<int32_t, 2>(int(BK), int(TSUB_N)), array<int32_t, 2>{1, int(STRIDE_H)}
    );
    #endif
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA_proto), decltype(tB_proto), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) { cT[i] = 0.0f; }
    }

    #if SPEC_1 == 19u
    // Double-buffered 1-barrier-per-step software-pipelined IQ4_NL loop (BM=64, W_ITERS=1)!
    if (n_blk32 > 0u) {
        load_w32(tid, eid, r_base, 0u, pc.M, n_blk32, codes, params, tab, sh_p, sh_ksigns, iq4_lut, pair_tab, sh_a0);
        if (!DIRECT_B) {
            load_x32(tid, cnt, cnt_pad8, 0u, pc.K, xu, sh_row_idx, sh_inv_xsc, sh_b0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint r_grp = tid >> 2u; // 0..63 == BM!
        uint j4    = tid & 3u;
        uint row0  = r_base + r_grp;
        uint trow0 = eid * pc.M + row0;
        bool ok0   = (row0 < pc.M);
        uint dst0  = r_grp * STRIDE2;
        uint xn    = tid >> 3u;
        uint xp    = tid & 7u;
        bool x_ok  = (!DIRECT_B) && (xn < cnt);
        uint x_row = x_ok ? sh_row_idx[xn] : 0u;
        device const half* params_h = reinterpret_cast<device const half*>(params);
        int valid_n = sg_active ? int(min(uint(TSUB_N), cnt - n_off)) : 0;

        for (uint b32 = 0u; b32 < n_blk32; ++b32) {
            uint nb = b32 + 1u;
            bool has_next = (nb < n_blk32);
            threadgroup half*  cur_ah = ((b32 & 1u) == 0u) ? sh_ah0 : sh_ah1;
            threadgroup half2* nxt_a2 = ((b32 & 1u) == 0u) ? sh_a1  : sh_a0;
            threadgroup half*  cur_bh = ((b32 & 1u) == 0u) ? sh_bh0 : sh_bh1;
            threadgroup half2* nxt_b2 = ((b32 & 1u) == 0u) ? sh_b1  : sh_b0;

            uint vui0 = 0u;
            half hd0 = 0.0h;
            uint2 x_pf = uint2(0u);
            if (has_next) {
                if (ok0) {
                    uint blk0 = trow0 * n_blk32 + nb;
                    hd0 = params_h[blk0];
                    vui0 = codes[blk0 * 4u + j4];
                }
                if (x_ok) {
                    x_pf = *reinterpret_cast<device const uint2*>(xu + ((x_row * pc.K + nb * 32u) >> 1u) + xp * 2u);
                }
            }

            if (sg_active) {
                auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
                    cur_ah + m_off * STRIDE_H, dextents<int32_t, 2>(int(BK), int(TSUB_M)), array<int32_t, 2>{1, int(STRIDE_H)}
                );
                #if SPEC_0 == 1u && SPEC_1 != 3u
                auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                    x_dev_base + b32 * 32u, dextents<int32_t, 2>(int(BK), valid_n), array<int32_t, 2>{1, int(pc.K)}
                );
                #else
                (void)cur_bh;
                auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
                    cur_bh + n_off * STRIDE_H, dextents<int32_t, 2>(int(BK), valid_n), array<int32_t, 2>{1, int(STRIDE_H)}
                );
                #endif
                op.run(tA, tB, cT);
            }

            if (has_next) {
                if (ok0) {
                    half2 hd2 = half2(hd0);
                    uint vhi = vui0 >> 4u;
                    nxt_a2[dst0 + j4 * 2u + 0u]      = pair_tab[(vui0 & 15u) | (((vui0 >> 8u) & 15u) << 4u)] * hd2;
                    nxt_a2[dst0 + j4 * 2u + 1u]      = pair_tab[((vui0 >> 16u) & 15u) | (((vui0 >> 24u) & 15u) << 4u)] * hd2;
                    nxt_a2[dst0 + 8u + j4 * 2u + 0u] = pair_tab[(vhi & 15u) | (((vhi >> 8u) & 15u) << 4u)] * hd2;
                    nxt_a2[dst0 + 8u + j4 * 2u + 1u] = pair_tab[((vhi >> 16u) & 15u) | (((vhi >> 24u) & 15u) << 4u)] * hd2;
                }
                if (x_ok) {
                    uint xdst = xn * STRIDE2 + xp * 2u;
                    nxt_b2[xdst + 0u] = as_type<half2>(x_pf.x);
                    nxt_b2[xdst + 1u] = as_type<half2>(x_pf.y);
                } else if (!DIRECT_B && xn < cnt_pad8) {
                    uint xdst = xn * STRIDE2 + xp * 2u;
                    nxt_b2[xdst + 0u] = half2(0.0h);
                    nxt_b2[xdst + 1u] = half2(0.0h);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    #else
    (void)sh_a1; (void)sh_b1; (void)sh_ah1; (void)sh_bh1; (void)DIRECT_B;
    int valid_n = sg_active ? int(min(uint(TSUB_N), cnt - n_off)) : 0;
    for (uint b32 = 0u; b32 < n_blk32; ++b32) {
        if (FMT <= 2u && (b32 & 7u) == 0u) {
            load_b256_params(tid, eid, r_base, b32 >> 3u, pc.M, n_blk32 >> 3u, params, sh_p);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        uint k0 = b32 * 32u;
        load_w32(tid, eid, r_base, b32, pc.M, n_blk32, codes, params, tab, sh_p, sh_ksigns, iq4_lut, pair_tab, sh_a0);
        if (!DIRECT_B) {
            load_x32(tid, cnt, cnt_pad8, k0, pc.K, xu, sh_row_idx, sh_inv_xsc, sh_b0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
                sh_ah0 + m_off * STRIDE_H, dextents<int32_t, 2>(int(BK), int(TSUB_M)), array<int32_t, 2>{1, int(STRIDE_H)}
            );
            #if SPEC_0 == 1u && SPEC_1 != 3u
            auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                x_dev_base + k0, dextents<int32_t, 2>(int(BK), valid_n), array<int32_t, 2>{1, int(pc.K)}
            );
            #else
            auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
                sh_bh0 + n_off * STRIDE_H, dextents<int32_t, 2>(int(BK), valid_n), array<int32_t, 2>{1, int(STRIDE_H)}
            );
            #endif
            op.run(tA, tB, cT);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #endif

    if (!sg_active) { return; }
    float e_ws = (FMT == 3u) ? ws[eid] : 1.0f;
    device float*  of = static_cast<device float*>(out_raw);
    device half*   oh = reinterpret_cast<device half*>(out_raw);
    device ushort* ob = reinterpret_cast<device ushort*>(out_raw);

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
                    float rv = max(val, 0.0f);
                    float mv = rv * rv;
                    if (FMT == 3u) {
                        ob[sidx * pc.M + row] = pack_bf16_rne(mv);
                    } else {
                        oh[sidx * pc.M + row] = half(clamp(mv, -65504.0f, 65504.0f));
                    }
                } else {
                    float w_r = af[sh_tok_or_slot[n_loc]] * sh_xsc[n_loc];
                    if (OUT_F16 == 0u) {
                        of[sidx * pc.M + row] = val * w_r;
                    } else {
                        oh[sidx * pc.M + row] = half(clamp(val * w_r, -65504.0f, 65504.0f));
                    }
                }
            }
        }
    }
}
#endif

kernel void main0(
    device const uint* codes [[buffer(0)]],
    device const uint* params [[buffer(1)]],
    device const uint* xu [[buffer(2)]],
    device const uint* sslots [[buffer(3)]],
    device const uint* ttab [[buffer(4)]],
    device const void* aux_raw [[buffer(5)]],
    device void* out_raw [[buffer(6)]],
    device const void* ws_raw [[buffer(7)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint tile_id = tgid.y;
    if (tile_id >= ttab[0]) { return; }

#if USE_SG1_IQ4NL
    threadgroup half2 pair_tab[256];
    threadgroup half  sh_a_sg1[4096]; // 8.0 KiB: MODE 1 = 2 sg x 2x32x32 half; MODE 0 = 4 sg x 32x32 half
    #if SPEC_0 == 0u
    threadgroup half2 sh_b0_sg1[BN * STRIDE2]; // 2.3 KiB
    threadgroup half2 sh_b1_sg1[BN * STRIDE2]; // 2.3 KiB -> total 13.6 KiB!
    #endif
    threadgroup uint  sh_tok_or_slot[BN];
    threadgroup uint  sh_row_idx[BN];
    for (uint i = tid; i < 256u; i += ((MODE == 1u) ? 64u : 128u)) {
        pair_tab[i] = half2(IQ4NL_H[i & 15u], IQ4NL_H[i >> 4u]);
    }
    uint tb = 1u + tile_id * 3u;
    uint eid = ttab[tb];
    uint start_idx = ttab[tb + 1u];
    uint cnt = ttab[tb + 2u];
    if (tid < BN) {
        uint slot_v = (tid < cnt) ? sslots[start_idx + tid] : 0u;
        sh_tok_or_slot[tid] = slot_v;
        sh_row_idx[tid] = (tid < cnt) ? ((MODE == 0u) ? (slot_v / pc.k_exp) : (start_idx + tid)) : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (cnt == 0u) { return; }

    device const half* params_h = reinterpret_cast<device const half*>(params);
    device const float* af = static_cast<device const float*>(aux_raw);
    uint r_base = tgid.x * BM;
    #if SPEC_0 == 1u
    for (uint pass_m = 0u; pass_m < 2u; ++pass_m) {
        uint pass_r = r_base + pass_m * 64u;
        if (pass_r >= pc.M) { break; }
        if (cnt <= 8u) {
            run_sg1_down_pass<8u>(lane, sg, eid, start_idx, cnt, pass_r, pc, codes, params_h, xu, af, out_raw, sh_a_sg1, pair_tab, sh_tok_or_slot);
        } else if (cnt <= 16u) {
            run_sg1_down_pass<16u>(lane, sg, eid, start_idx, cnt, pass_r, pc, codes, params_h, xu, af, out_raw, sh_a_sg1, pair_tab, sh_tok_or_slot);
        } else if (cnt <= 24u) {
            run_sg1_down_pass<24u>(lane, sg, eid, start_idx, cnt, pass_r, pc, codes, params_h, xu, af, out_raw, sh_a_sg1, pair_tab, sh_tok_or_slot);
        } else {
            run_sg1_down_pass<32u>(lane, sg, eid, start_idx, cnt, pass_r, pc, codes, params_h, xu, af, out_raw, sh_a_sg1, pair_tab, sh_tok_or_slot);
        }
    }
    #else
    if (cnt <= 8u) {
        run_sg1_up_pass<8u>(tid, lane, sg, eid, start_idx, cnt, r_base, pc, codes, params_h, xu, out_raw, sh_a_sg1, sh_b0_sg1, sh_b1_sg1, pair_tab, sh_row_idx);
    } else if (cnt <= 16u) {
        run_sg1_up_pass<16u>(tid, lane, sg, eid, start_idx, cnt, r_base, pc, codes, params_h, xu, out_raw, sh_a_sg1, sh_b0_sg1, sh_b1_sg1, pair_tab, sh_row_idx);
    } else if (cnt <= 24u) {
        run_sg1_up_pass<24u>(tid, lane, sg, eid, start_idx, cnt, r_base, pc, codes, params_h, xu, out_raw, sh_a_sg1, sh_b0_sg1, sh_b1_sg1, pair_tab, sh_row_idx);
    } else {
        run_sg1_up_pass<32u>(tid, lane, sg, eid, start_idx, cnt, r_base, pc, codes, params_h, xu, out_raw, sh_a_sg1, sh_b0_sg1, sh_b1_sg1, pair_tab, sh_row_idx);
    }
    #endif
    return;
#else
#if SPEC_1 == 0u
    threadgroup float iq4_lut[16];
#else
    threadgroup float iq4_lut[1];
#endif
#if SPEC_1 == 19u
    threadgroup half2 pair_tab[256];
#else
    threadgroup half2 pair_tab[1];
#endif
    threadgroup half2 sh_a[BM * STRIDE2];
    threadgroup half2 sh_a1[1];
#if HAS_MPP_MATMUL && SPEC_0 == 1u && SPEC_1 != 3u
    threadgroup half2 sh_b[1];
    threadgroup half2 sh_b1[1];
#else
    threadgroup half2 sh_b[BN * STRIDE2];
    threadgroup half2 sh_b1[1];
#endif
#if SPEC_1 <= 2u || SPEC_1 == 6u || SPEC_1 == 9u || SPEC_1 == 11u || SPEC_1 == 12u
    threadgroup uint  sh_p[(BM * 4u > 512u) ? (BM * 4u) : 512u];
#else
    threadgroup uint  sh_p[1];
#endif
#if SPEC_1 == 9u || SPEC_1 == 11u || SPEC_1 == 12u
    threadgroup uchar sh_ksigns[128];
#else
    threadgroup uchar sh_ksigns[1];
#endif
    threadgroup uint  sh_tok_or_slot[BN];
    threadgroup uint  sh_row_idx[BN];
    threadgroup float sh_xsc[BN];
    threadgroup float sh_inv_xsc[BN];

    threadgroup half* sh_ah = reinterpret_cast<threadgroup half*>(sh_a);
    threadgroup half* sh_bh = reinterpret_cast<threadgroup half*>(sh_b);
    device const float* af = static_cast<device const float*>(aux_raw);
    device float* of = static_cast<device float*>(out_raw);
    device uint*  ou = static_cast<device uint*>(out_raw);
    device const float* ws  = static_cast<device const float*>(ws_raw);
    device const uint*  tab = static_cast<device const uint*>(ws_raw);

    if (FMT == 0u && tid < 16u) {
        iq4_lut[tid] = IQ4NL_F[tid];
    } else if (FMT == 19u) {
        pair_tab[tid] = half2(IQ4NL_H[tid & 15u], IQ4NL_H[tid >> 4u]);
    } else if (FMT == 6u) {
        for (uint i = tid; i < 512u; i += WG_MOE) sh_p[i] = tab[3976u + i];
    } else if (FMT == 9u) {
        for (uint i = tid; i < 256u; i += WG_MOE) sh_p[i] = tab[3720u + i];
        if (tid < 128u) sh_ksigns[tid] = uchar(tab[8u + tid]);
    } else if (FMT == 11u) {
        for (uint i = tid; i < 512u; i += WG_MOE) sh_p[i] = tab[648u + i];
        if (tid < 128u) sh_ksigns[tid] = uchar(tab[8u + tid]);
    } else if (FMT == 12u) {
        for (uint i = tid; i < 256u; i += WG_MOE) {
            sh_p[i]        = tab[136u + i];
            sh_p[256u + i] = tab[392u + i];
        }
        if (tid < 128u) sh_ksigns[tid] = uchar(tab[8u + tid]);
    }

    uint tb = 1u + tile_id * 3u;
    uint eid = ttab[tb];
    uint start_idx = ttab[tb + 1u];
    uint cnt = ttab[tb + 2u];
    uint cnt_pad8 = min(BN, (cnt + 7u) & ~7u);
    if (tid < BN) {
        uint slot_v = (tid < cnt) ? sslots[start_idx + tid] : 0u;
        sh_tok_or_slot[tid] = slot_v;
        sh_row_idx[tid] = (tid < cnt) ? ((MODE == 0u) ? (slot_v / pc.k_exp) : (start_idx + tid)) : 0u;
        sh_xsc[tid] = 1.0f;
        sh_inv_xsc[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (FMT == 3u && MODE == 1u) {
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

    uint r_base = tgid.x * BM;

#if HAS_MPP_MATMUL
    // Metal 4 MPP `matmul2d` (BM = 128, WG = 256):
    // - cnt <= 16: 8x1 simdgroups (16x16 tiles, 100% active)
    // - cnt > 16:  4x2 simdgroups (32x16 tiles covering all BN = 32 columns)
    if (cnt <= 16u) {
        run_nh_moe_mpp<16u, 16u, 8u>(
            tid, sg, eid, start_idx, cnt, cnt_pad8, r_base, pc,
            codes, params, xu, af, out_raw, ws, tab,
            sh_a, sh_a1, sh_b, sh_b1, sh_p, sh_ksigns, iq4_lut, pair_tab,
            sh_tok_or_slot, sh_row_idx, sh_xsc, sh_inv_xsc
        );
    } else {
        run_nh_moe_mpp<32u, 16u, 4u>(
            tid, sg, eid, start_idx, cnt, cnt_pad8, r_base, pc,
            codes, params, xu, af, out_raw, ws, tab,
            sh_a, sh_a1, sh_b, sh_b1, sh_p, sh_ksigns, iq4_lut, pair_tab,
            sh_tok_or_slot, sh_row_idx, sh_xsc, sh_inv_xsc
        );
    }
    return;
#endif

    uint sg_m = sg % SG_M;
    uint sg_n = sg / SG_M;
    uint m_off = sg_m * SUB_M;
    uint n_off = sg_n * SUB_N;
    uint n_blk32 = pc.K >> 5u;
    bool sg_active = (n_off < cnt);
    bool sg_has_c1 = (CN8 > 1u) && (n_off + 8u < cnt);

    simdgroup_float8x8 acc[RM8][CN8];
    #pragma unroll
    for (uint r = 0u; r < RM8; ++r) {
        #pragma unroll
        for (uint c = 0u; c < CN8; ++c) {
            acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint b32 = 0u; b32 < n_blk32; ++b32) {
        if (FMT <= 2u && (b32 & 7u) == 0u) {
            load_b256_params(tid, eid, r_base, b32 >> 3u, pc.M, n_blk32 >> 3u, params, sh_p);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        uint k0 = b32 * 32u;
        load_w32(tid, eid, r_base, b32, pc.M, n_blk32, codes, params, tab, sh_p, sh_ksigns, iq4_lut, pair_tab, sh_a);
        load_x32(tid, cnt, cnt_pad8, k0, pc.K, xu, sh_row_idx, sh_inv_xsc, sh_b);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            #pragma unroll
            for (uint ks = 0u; ks < 4u; ++ks) {
                simdgroup_half8x8 ma[RM8];
                #pragma unroll
                for (uint r = 0u; r < RM8; ++r) {
                    simdgroup_load(ma[r], sh_ah + (m_off + r * 8u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), false);
                }
                simdgroup_half8x8 mb0;
                simdgroup_load(mb0, sh_bh + n_off * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), true);
                #pragma unroll
                for (uint r = 0u; r < RM8; ++r) {
                    simdgroup_multiply_accumulate(acc[r][0], ma[r], mb0, acc[r][0]);
                }
                if (sg_has_c1) {
                    simdgroup_half8x8 mb1;
                    simdgroup_load(mb1, sh_bh + (n_off + 8u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), true);
                    #pragma unroll
                    for (uint r = 0u; r < RM8; ++r) {
                        simdgroup_multiply_accumulate(acc[r][1], ma[r], mb1, acc[r][1]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_active) { return; }
    float e_ws = (FMT == 3u) ? ws[eid] : 1.0f;
    threadgroup float* sg_stg = reinterpret_cast<threadgroup float*>(sh_a) + sg * 64u;
    uint sub_col = lane >> 2u;
    uint sub_p2  = lane & 3u;

    for (uint c = 0u; c < CN8; ++c) {
        if (n_off + c * 8u >= cnt) { break; }
        uint n_loc = n_off + c * 8u + sub_col;
        #pragma unroll
        for (uint r = 0u; r < RM8; ++r) {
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
                        float2 rv = max(v2, float2(0.0f));
                        float2 mv = rv * rv;
                        if (row0 + r_idx + 1u < pc.M) {
                            uint op = (sidx * pc.M + row0 + r_idx) >> 1u;
                            if (FMT == 3u) {
                                ou[op] = pack_bf16x2_rne(mv);
                            } else {
                                float2 cv = clamp(mv, float2(-65504.0f), float2(65504.0f));
                                ou[op] = as_type<uint>(half2(half(cv.x), half(cv.y)));
                            }
                        }
                    } else {
                        float w_r = af[sh_tok_or_slot[n_loc]] * sh_xsc[n_loc];
                        if (OUT_F16 == 0u) {
                            uint ob = sidx * pc.M + row0 + r_idx;
                            of[ob + 0u] = v2.x * w_r;
                            if (row0 + r_idx + 1u < pc.M) { of[ob + 1u] = v2.y * w_r; }
                        } else if (row0 + r_idx + 1u < pc.M) {
                            uint op = (sidx * pc.M + row0 + r_idx) >> 1u;
                            float2 cv = clamp(v2 * w_r, float2(-65504.0f), float2(65504.0f));
                            ou[op] = as_type<uint>(half2(half(cv.x), half(cv.y)));
                        }
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#endif
}
