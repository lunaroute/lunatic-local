// LMTL_SLOTS: 0,1,2,3,4,5,6,7
// LMTL_PUSH: 30
// Native Apple Silicon Metal NVFP4 expert-indexed & dense GEMV (`gemv_nvfp4_id`).
#include <metal_stdlib>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 1u
#endif
#ifndef SPEC_1
#define SPEC_1 0u
#endif
#ifndef SPEC_2
#define SPEC_2 0u
#endif

constexpr constant uint M = SPEC_0;
constexpr constant uint USE_SWAR = SPEC_1;
constexpr constant uint TWO_ROWS = SPEC_2;

struct Pc {
    uint n_rows;
    uint n_blocks64;
    uint act_stride_u32;
    uint sa_stride;
    uint apply_rw;
};

constant half E2M1_H[16] = {
    0.0h,  1.0h,  2.0h,  3.0h,  4.0h,  6.0h,  8.0h,  12.0h,
    0.0h, -1.0h, -2.0h, -3.0h, -4.0h, -6.0h, -8.0h, -12.0h
};

inline float ue4m3_half(uint u) {
    if (u == 0u || u == 0x7Fu) { return 0.0f; }
    uint e = (u >> 3u) & 15u;
    uint m = u & 7u;
    if (e == 0u) { return float(m) * (1.0f / 1024.0f); }
    return as_type<float>(((e + 119u) << 23u) | (m << 20u));
}

inline float4 unpack_i8x4(int packed) {
    char4 c = as_type<char4>(packed);
    return float4(float(c.x), float(c.y), float(c.z), float(c.w));
}

inline float4 e2m1_expand4_lut(uint nibs, threadgroup const half2* pair_tab) {
    uint i01 = (nibs & 15u) | (((nibs >> 8u) & 15u) << 4u);
    uint i23 = ((nibs >> 16u) & 15u) | (((nibs >> 24u) & 15u) << 4u);
    half2 p01 = pair_tab[i01];
    half2 p23 = pair_tab[i23];
    return float4(float(p01.x), float(p01.y), float(p23.x), float(p23.y));
}

inline float4 e2m1_expand4_reg(uint nibs) {
    return float4(
        float(E2M1_H[nibs & 15u]),
        float(E2M1_H[(nibs >> 8u) & 15u]),
        float(E2M1_H[(nibs >> 16u) & 15u]),
        float(E2M1_H[(nibs >> 24u) & 15u])
    );
}

inline float dp16_nvfp4(uint2 v, int4 av, threadgroup const half2* pair_tab) {
    float4 w0, w1, w2, w3;
    if (M == 1u && USE_SWAR != 0u) {
        w0 = e2m1_expand4_reg(v.x);
        w1 = e2m1_expand4_reg(v.y);
        w2 = e2m1_expand4_reg(v.x >> 4u);
        w3 = e2m1_expand4_reg(v.y >> 4u);
    } else {
        w0 = e2m1_expand4_lut(v.x, pair_tab);
        w1 = e2m1_expand4_lut(v.y, pair_tab);
        w2 = e2m1_expand4_lut(v.x >> 4u, pair_tab);
        w3 = e2m1_expand4_lut(v.y >> 4u, pair_tab);
    }
    float4 s = w0 * unpack_i8x4(av.x);
    s = fma(w1, unpack_i8x4(av.y), s);
    s = fma(w2, unpack_i8x4(av.z), s);
    s = fma(w3, unpack_i8x4(av.w), s);
    return (s.x + s.y) + (s.z + s.w);
}

constexpr constant uint SH_ACT_SZ = (M > 1u) ? 144u : 1u;
constexpr constant uint SH_SA_SZ  = (M > 1u) ? 72u  : 1u;
constexpr constant uint UE4_SZ    = (M > 1u) ? 256u : 1u;

kernel void main0(
    device const uint2* codes2 [[buffer(0)]],
    device const uint* params [[buffer(1)]],
    device const int4* act4 [[buffer(2)]],
    device const float* asc [[buffer(3)]],
    device const uint* ids [[buffer(4)]],
    device const float* ws [[buffer(5)]],
    device const float* rw [[buffer(6)]],
    device float* outv [[buffer(7)]],
    constant Pc& pc [[buffer(30)]],
    uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup half2 pair_tab[256];
    threadgroup float ue4m3_tab[UE4_SZ];
    threadgroup int4  sh_act[M][SH_ACT_SZ];
    threadgroup float sh_sa[M][SH_SA_SZ];

    if (M == 1u) {
        if (USE_SWAR == 0u) {
            pair_tab[t] = half2(E2M1_H[t & 15u], E2M1_H[(t >> 4u) & 15u]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        uint lb = lane >> 2u;
        uint sub = lane & 3u;
        ushort leader = ushort(lane & ~3u);

        if (TWO_ROWS != 0u) {
            uint row0 = (tgid.x * 8u + warp) * 2u;
            if (row0 >= pc.n_rows) { return; }
            uint row1 = row0 + 1u;
            bool has1 = row1 < pc.n_rows;
            uint slot = tgid.y;
            uint eid = ids[slot];
            uint tr0 = eid * pc.n_rows + row0;
            uint tr1 = has1 ? (tr0 + 1u) : tr0;
            uint cb0 = tr0 * pc.n_blocks64 * 4u;
            uint cb1 = tr1 * pc.n_blocks64 * 4u;
            uint pb0 = tr0 * pc.n_blocks64;
            uint pb1 = tr1 * pc.n_blocks64;
            uint act_slot = ((pc.apply_rw >> 8u) != 0u) ? ((pc.apply_rw >> 8u) - 1u) : slot;
            uint a4_off = (act_slot * pc.act_stride_u32) >> 2u;
            uint sa_off = act_slot * pc.sa_stride;

            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint base = 0u; base < pc.n_blocks64; base += 8u) {
                uint blk = base + lb;
                uint p0_own = (sub == 0u && blk < pc.n_blocks64) ? params[pb0 + blk] : 0u;
                uint p1_own = (sub == 0u && blk < pc.n_blocks64) ? params[pb1 + blk] : 0u;
                uint pw0 = simd_shuffle(p0_own, leader);
                uint pw1 = simd_shuffle(p1_own, leader);
                if (blk < pc.n_blocks64) {
                    uint2 v0 = codes2[cb0 + blk * 4u + sub];
                    uint2 v1 = codes2[cb1 + blk * 4u + sub];
                    int4 av = act4[a4_off + blk * 4u + sub];
                    uint q8_blk = blk * 2u + (sub >> 1u);
                    float sa = asc[sa_off + q8_blk];
                    float ds0 = ue4m3_half((pw0 >> (sub * 8u)) & 0xFFu);
                    float ds1 = ue4m3_half((pw1 >> (sub * 8u)) & 0xFFu);
                    acc0 = fma(dp16_nvfp4(v0, av, pair_tab), sa * ds0, acc0);
                    acc1 = fma(dp16_nvfp4(v1, av, pair_tab), sa * ds1, acc1);
                }
            }
            acc0 = simd_sum(acc0);
            acc1 = simd_sum(acc1);
            if (lane == 0u) {
                float sc = ws[eid] * (((pc.apply_rw & 0xFFu) != 0u) ? rw[slot] : 1.0f);
                outv[slot * pc.n_rows + row0] = acc0 * sc;
                if (has1) { outv[slot * pc.n_rows + row1] = acc1 * sc; }
            }
            return;
        }

        uint row = tgid.x * 8u + warp;
        if (row >= pc.n_rows) { return; }
        uint slot = tgid.y;
        uint eid = ids[slot];
        uint total_row = eid * pc.n_rows + row;
        uint cbase = total_row * pc.n_blocks64 * 4u;
        uint pbase = total_row * pc.n_blocks64;
        uint act_slot = ((pc.apply_rw >> 8u) != 0u) ? ((pc.apply_rw >> 8u) - 1u) : slot;
        uint a4_off = (act_slot * pc.act_stride_u32) >> 2u;
        uint sa_off = act_slot * pc.sa_stride;

        float acc = 0.0f;
        for (uint base = 0u; base < pc.n_blocks64; base += 8u) {
            uint blk = base + lb;
            uint p_own = (sub == 0u && blk < pc.n_blocks64) ? params[pbase + blk] : 0u;
            uint p_word = simd_shuffle(p_own, leader);
            if (blk < pc.n_blocks64) {
                uint2 v = codes2[cbase + blk * 4u + sub];
                float ds = ue4m3_half((p_word >> (sub * 8u)) & 0xFFu);
                uint q8_blk = blk * 2u + (sub >> 1u);
                int4 av = act4[a4_off + blk * 4u + sub];
                acc = fma(dp16_nvfp4(v, av, pair_tab), asc[sa_off + q8_blk] * ds, acc);
            }
        }
        acc = simd_sum(acc);
        if (lane == 0u) {
            float y = acc * ws[eid];
            if ((pc.apply_rw & 0xFFu) != 0u) { y *= rw[slot]; }
            outv[slot * pc.n_rows + row] = y;
        }
        return;
    }

    // M > 1: Threadgroup-SRAM-pinned deduplicated expert GEMV (M = 2..8)
    if (tgid.y >= ids[0]) { return; }

    pair_tab[t] = half2(E2M1_H[t & 15u], E2M1_H[(t >> 4u) & 15u]);
    ue4m3_tab[t] = ue4m3_half(t);

    uint ubase = 1u + tgid.y * (2u + M);
    uint eid = ids[ubase];
    uint cnt = ids[ubase + 1u];
    uint slots[8];
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
        slots[s] = (s < M && s < cnt) ? ids[ubase + 2u + s] : 0u;
    }

    uint n_a4 = pc.n_blocks64 * 4u;
    uint n_sa = pc.n_blocks64 * 2u;
    uint stride4 = pc.act_stride_u32 >> 2u;
    for (uint s = 0u; s < cnt && s < M; ++s) {
        uint as_idx = (pc.apply_rw == 0u) ? (slots[s] >> 3u) : slots[s];
        if (t < n_a4) { sh_act[s][t] = act4[as_idx * stride4 + t]; }
        if (t < n_sa) { sh_sa[s][t] = asc[as_idx * pc.sa_stride + t]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = tgid.x * 8u + warp;
    if (row >= pc.n_rows) { return; }

    uint sub = lane & 3u;
    uint lb  = lane >> 2u;
    uint total_row = eid * pc.n_rows + row;
    uint cbase4 = total_row * pc.n_blocks64 * 4u;
    uint pbase  = total_row * pc.n_blocks64;

    float acc[M];
    #pragma unroll
    for (uint m = 0u; m < M; ++m) { acc[m] = 0.0f; }

    for (uint base = 0u; base < pc.n_blocks64; base += 8u) {
        uint blk = base + lb;
        if (blk < pc.n_blocks64) {
            uint2 v2 = codes2[cbase4 + blk * 4u + sub];
            float ds = ue4m3_tab[(params[pbase + blk] >> (sub * 8u)) & 0xFFu];
            float4 w0 = e2m1_expand4_lut(v2.x, pair_tab);
            float4 w1 = e2m1_expand4_lut(v2.y, pair_tab);
            float4 w2 = e2m1_expand4_lut(v2.x >> 4u, pair_tab);
            float4 w3 = e2m1_expand4_lut(v2.y >> 4u, pair_tab);
            uint a4_idx = blk * 4u + sub;
            uint sa_idx = blk * 2u + (sub >> 1u);

            #pragma unroll
            for (uint m = 0u; m < M; ++m) {
                if (m < cnt) {
                    int4 av = sh_act[m][a4_idx];
                    float4 s = w0 * unpack_i8x4(av.x);
                    s = fma(w1, unpack_i8x4(av.y), s);
                    s = fma(w2, unpack_i8x4(av.z), s);
                    s = fma(w3, unpack_i8x4(av.w), s);
                    float dp = (s.x + s.y) + (s.z + s.w);
                    acc[m] = fma(dp, sh_sa[m][sa_idx] * ds, acc[m]);
                }
            }
        }
    }

    float wscale = ws[eid];
    #pragma unroll
    for (uint m = 0u; m < M; ++m) {
        if (m < cnt) {
            float sum = simd_sum(acc[m]);
            if (lane == 0u) {
                uint sl = slots[m];
                float y = sum * wscale;
                if (pc.apply_rw != 0u) { y *= rw[sl]; }
                outv[sl * pc.n_rows + row] = y;
            }
        }
    }
}
