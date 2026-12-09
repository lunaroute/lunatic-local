// LMTL_SLOTS: 0,1,2,3,4,5,6,7
// LMTL_PUSH: 30
// Native Apple Silicon `simdgroup_matrix` Grouped MoE GEMM (`qwen4_moe_mm.metal`).
// Optimized for 2 staggered threadgroups/core on Apple M4 (`BK = 32`: 13.56 KiB SLM @ BN=32,
// 14.56 KiB SLM @ BN=64 = 1,024 threads/core 100% occupancy!).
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
#define SPEC_2 32u
#endif
#ifndef SPEC_3
#define SPEC_3 0u
#endif
#ifndef SPEC_4
#define SPEC_4 0u
#endif

constexpr constant uint MODE    = SPEC_0;
constexpr constant uint FMT     = SPEC_1;
constexpr constant uint BN      = SPEC_2;
constexpr constant uint OUT_F16 = SPEC_3;
constexpr constant uint F16_ACC = SPEC_4;

struct Pc {
    uint M;
    uint K;
    uint k_exp;
};

constexpr constant uint BM       = 128u;
constexpr constant uint BK       = 32u;
// BN=32 -> STRIDE_H=36 (13.56 KiB < 16 KiB -> 2 WGs/core!); BN=64 -> STRIDE_H=32 (14.56 KiB < 16 KiB -> 2 x 512 = 1,024 threads/core!)
constexpr constant uint STRIDE_H = (BN == 32u) ? 36u : 32u;
constexpr constant uint STRIDE2  = STRIDE_H >> 1u;

constexpr constant uint WG_MOE = (BN == 64u) ? 512u : 256u;
constexpr constant uint N_SG   = WG_MOE >> 5u;
constexpr constant uint SG_M   = 4u;
constexpr constant uint SG_N   = N_SG / SG_M;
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
    uint b256,
    uint ib, // 0..7
    uint M,
    uint n_blk256,
    device const uint* codes,
    threadgroup const uint* sh_p,
    threadgroup const float* iq4_lut,
    threadgroup half2* sh_a
) {
    // 4 threads per row -> R_PER_ITER = 64 for WG=256 (2 iters), 128 for WG=512 (1 iter!)
    constexpr uint R_PER_ITER = WG_MOE >> 2u;
    constexpr uint N_W_ITERS  = BM / R_PER_ITER;
    uint r_grp = tid >> 2u;
    uint j4    = tid & 3u; // 0..3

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
#else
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
#endif
    }
}

inline void load_x32(
    uint tid,
    uint start_idx,
    uint cnt,
    uint k0,
    uint K,
    uint k_exp,
    device const uint* xu,
    threadgroup const uint* sh_tok_or_slot,
    threadgroup const float* sh_xsc,
    threadgroup half2* sh_b
) {
    constexpr uint X_ROWS_PER_ITER = WG_MOE >> 4u; // 16 for WG=256, 32 for WG=512 (exact 2 iters!)
    uint row_g  = tid >> 4u;
    uint lane16 = tid & 15u; // 16 half2s = 32 halfs = 64B coalesced!
    #pragma unroll
    for (uint n_loc = row_g; n_loc < BN; n_loc += X_ROWS_PER_ITER) {
        uint dst = n_loc * STRIDE2;
        if (n_loc >= cnt) {
            sh_b[dst + lane16] = half2(0.0h);
            continue;
        }
        uint row_idx = (MODE < 2u) ? (sh_tok_or_slot[n_loc] / k_exp) : (start_idx + n_loc);
        uint base_u = (row_idx * K + k0) >> 1u;
        uint u = xu[base_u + lane16];
        if (MODE == 2u) {
            float inv_sc = 1.0f / sh_xsc[n_loc];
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
    device const float* ws [[buffer(7)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint tile_id = tgid.y;
    if (tile_id >= ttab[0]) { return; }

    threadgroup float iq4_lut[16];
    threadgroup half2 sh_a[BM * STRIDE2];
    threadgroup half2 sh_b[BN * STRIDE2];
    threadgroup uint  sh_p[BM * 4u];
    threadgroup uint  sh_tok_or_slot[BN];
    threadgroup float sh_xsc[BN];

    threadgroup half* sh_ah = reinterpret_cast<threadgroup half*>(sh_a);
    threadgroup half* sh_bh = reinterpret_cast<threadgroup half*>(sh_b);
    device const float* af = static_cast<device const float*>(aux_raw);
    device const uint*  au = static_cast<device const uint*>(aux_raw);
    device float* of = static_cast<device float*>(out_raw);
    device uint*  ou = static_cast<device uint*>(out_raw);

    if (FMT == 0u && tid < 16u) { iq4_lut[tid] = IQ4NL_F[tid]; }

    uint tb = 1u + tile_id * 3u;
    uint eid = ttab[tb];
    uint start_idx = ttab[tb + 1u];
    uint cnt = ttab[tb + 2u];
    if (tid < BN) {
        sh_tok_or_slot[tid] = (tid < cnt) ? sslots[start_idx + tid] : 0u;
        sh_xsc[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (MODE == 2u) {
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
                sh_xsc[n_loc] = (am > 0.0f) ? (am * (1.0f / 256.0f)) : 1.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint r_base = tgid.x * BM;
    uint sg_m = sg % SG_M;
    uint sg_n = sg / SG_M;
    uint m_off = sg_m * SUB_M;
    uint n_off = sg_n * SUB_N;
    uint n_blk256 = pc.K >> 8u;

    simdgroup_float8x8 acc[RM8][CN8];
    #pragma unroll
    for (uint r = 0u; r < RM8; ++r) {
        #pragma unroll
        for (uint c = 0u; c < CN8; ++c) {
            acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint b256 = 0u; b256 < n_blk256; ++b256) {
        load_b256_params(tid, eid, r_base, b256, pc.M, n_blk256, params, sh_p);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ib = 0u; ib < 8u; ++ib) {
            uint k0 = b256 * 256u + ib * 32u;
            load_w32(tid, eid, r_base, b256, ib, pc.M, n_blk256, codes, sh_p, iq4_lut, sh_a);
            load_x32(tid, start_idx, cnt, k0, pc.K, pc.k_exp, xu, sh_tok_or_slot, sh_xsc, sh_b);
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
                        simdgroup_multiply_accumulate(acc[r][c], ma[r], mb, acc[r][c]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    float e_ws = (FMT == 3u) ? ws[eid] : 1.0f;
    threadgroup float* sg_stg = reinterpret_cast<threadgroup float*>(sh_a) + sg * 64u;
    uint sub_col = lane >> 2u;
    uint sub_p2  = lane & 3u;

    #pragma unroll
    for (uint c = 0u; c < CN8; ++c) {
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
                        uint op = (sidx * pc.M + row0 + r_idx) >> 1u;
                        if (FMT == 3u) {
                            float2 cv = clamp(v2, float2(-65504.0f), float2(65504.0f));
                            ou[op] = as_type<uint>(half2(half(cv.x), half(cv.y)));
                        } else {
                            ou[op] = as_type<uint>(half2(half(v2.x), half(v2.y)));
                        }
                    } else if (MODE == 1u) {
                        uint op = (sidx * pc.M + row0 + r_idx) >> 1u;
                        half2 gh = as_type<half2>(au[op]);
                        float2 g_v = float2(float(gh.x), float(gh.y));
                        float2 mv = (g_v / (1.0f + exp(-g_v))) * v2;
                        ou[op] = pack_bf16x2_rne(mv);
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
