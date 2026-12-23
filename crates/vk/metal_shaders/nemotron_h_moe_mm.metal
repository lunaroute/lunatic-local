// LMTL_SLOTS: 0,1,2,3,4,5,6,7
// LMTL_PUSH: 30
// Native Apple Silicon `simdgroup_matrix` Grouped MoE GEMM for Nemotron-H MoE (`nemotron_h_moe_mm.metal`).
// - BK = 32, locked BN = 32 (`BM = 128`, `WG = 256`, `STRIDE_H = 36`)
// - Supports ANY `K % 32 == 0` for block-32 / raw formats (`NVFP4` requires `K % 64 == 0`), plus block-256 K/IQ formats.
// - MODE == 0: `up_exps` with ReLU² activation -> BF16 (NVFP4) or F16 (others)
// - MODE == 1: `down_exps` weighted by `exp_rw` -> F32 (`OUT_F16 == 0`) or F16 (`OUT_F16 == 1`)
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
#define SPEC_2 0u
#endif

constexpr constant uint MODE    = SPEC_0;
constexpr constant uint FMT     = SPEC_1;
constexpr constant uint OUT_F16 = SPEC_2;

struct Pc {
    uint M;
    uint K;
    uint k_exp;
};

constexpr constant uint BM       = 128u;
constexpr constant uint BN       = 32u;
constexpr constant uint BK       = 32u;
constexpr constant uint STRIDE_H = 32u;
constexpr constant uint STRIDE2  = STRIDE_H >> 1u; // 16 half2 (32 half) per row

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
#elif SPEC_1 >= 15u && SPEC_1 <= 19u
        // FMT == 15 (Q4_0), 16 (Q4_1), 17 (Q5_0), 18 (Q5_1), 19 (IQ4_NL): works for ANY K % 32 == 0!
        constexpr uint PB = (FMT == 15u || FMT == 19u) ? 2u : ((FMT == 16u) ? 4u : ((FMT == 17u) ? 6u : 8u));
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
            m_val = (FMT == 15u) ? (-8.0f * d) : ((FMT == 19u) ? 0.0f : pr_h16_moe(params, pb + 2u));
            if (FMT == 18u) {
                qh = pr8_moe(params, pb+4u)|(pr8_moe(params, pb+5u)<<8u)|(pr8_moe(params, pb+6u)<<16u)|(pr8_moe(params, pb+7u)<<24u);
            }
        }
        uint sh = (j4 >> 1u) * 4u;
        uint2 qw = (*reinterpret_cast<device const uint2*>(codes + blk32 * 4u + (j4 & 1u) * 2u) >> sh) & 0x0F0F0F0Fu;
        uint dst = dst_row + j4 * 4u;
        if (FMT == 19u) {
            half hd = half(d);
            sh_a[dst + 0u] = half2(iq4_lut[qw.x & 15u] * d,         iq4_lut[(qw.x >> 8u) & 15u] * d);
            sh_a[dst + 1u] = half2(iq4_lut[(qw.x >> 16u) & 15u] * d, iq4_lut[(qw.x >> 24u) & 15u] * d);
            sh_a[dst + 2u] = half2(iq4_lut[qw.y & 15u] * d,         iq4_lut[(qw.y >> 8u) & 15u] * d);
            sh_a[dst + 3u] = half2(iq4_lut[(qw.y >> 16u) & 15u] * d, iq4_lut[(qw.y >> 24u) & 15u] * d);
            (void)hd;
        } else {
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
        }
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
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    if (lane >= 16u) { return; }
    uint lane16 = lane;
    for (uint n_loc = sg; n_loc < cnt_pad8; n_loc += N_SG) {
        uint dst = n_loc * STRIDE2;
        if (n_loc >= cnt) {
            sh_b[dst + lane16] = half2(0.0h);
            continue;
        }
        uint row_idx = sh_row_idx[n_loc];
        uint base_u = (row_idx * K + k0) >> 1u;
        uint u = xu[base_u + lane16];
        if (FMT == 3u && MODE == 1u) {
            float inv_sc = sh_inv_xsc[n_loc];
            sh_b[dst + lane16] = half2(
                float2(as_type<float>((u & 0xFFFFu) << 16u), as_type<float>(u & 0xFFFF0000u)) * inv_sc
            );
        } else {
            sh_b[dst + lane16] = as_type<half2>(u);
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
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint tile_id = tgid.y;
    if (tile_id >= ttab[0]) { return; }

#if SPEC_1 == 0u || SPEC_1 == 19u
    threadgroup float iq4_lut[16];
#else
    threadgroup float iq4_lut[1];
#endif
    threadgroup half2 sh_a[BM * STRIDE2];
    threadgroup half2 sh_b[BN * STRIDE2];
#if SPEC_1 <= 2u || SPEC_1 == 6u || SPEC_1 == 9u || SPEC_1 == 11u || SPEC_1 == 12u
    threadgroup uint  sh_p[BM * 4u];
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

    if ((FMT == 0u || FMT == 19u) && tid < 16u) {
        iq4_lut[tid] = IQ4NL_F[tid];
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
        load_w32(tid, eid, r_base, b32, pc.M, n_blk32, codes, params, tab, sh_p, sh_ksigns, iq4_lut, sh_a);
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
}
