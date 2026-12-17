// LMTL_SLOTS: 0,1,2,3,4,5,6,7,8,9,10,11
// LMTL_PUSH: 30
// Native Apple Silicon Metal IQ4_XS decode/verify GEMV (`gemv_l4t.metal`).
// - Universal K-tiled bank-conflict-free `threadgroup half2 sh_af[128 * 17]` (`gcd(17, 32) == 1`, 8.7 KiB SLM)
//   for ALL `M = 1..8` and ALL `K` (`TILE_K = 16, 8, 4, 2` -> `M * TILE_K <= 16` -> 3 staggered WGs/core on M4!)
#include <metal_stdlib>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 1u
#endif
constexpr constant uint M = SPEC_0;

struct Pc {
    uint n_rows;
    uint n_blocks; // k / 256
};

constant half IQ4NL_H[16] = {
    -127.0h, -104.0h, -83.0h, -65.0h, -49.0h, -35.0h, -22.0h, -10.0h,
       1.0h,   13.0h,  25.0h,  38.0h,  53.0h,  69.0h,  89.0h, 113.0h
};

inline float4 expand4_f4(uint nibbles, threadgroup const half2* pair_tab) {
    uint i01 = (nibbles & 0xFu) | (((nibbles >> 8u) & 0xFu) << 4u);
    uint i23 = ((nibbles >> 16u) & 0xFu) | (((nibbles >> 24u) & 0xFu) << 4u);
    half2 p01 = pair_tab[i01];
    half2 p23 = pair_tab[i23];
    return float4(float(p01.x), float(p01.y), float(p23.x), float(p23.y));
}

kernel void main0(
    device const uint*  qs   [[buffer(0)]],
    device const uint*  sc   [[buffer(1)]],
    device const int*   act  [[buffer(2)]],
    device const float* asc  [[buffer(3)]],
    device float*       o0   [[buffer(4)]],
    device float*       o1   [[buffer(5)]],
    device float*       o2   [[buffer(6)]],
    device float*       o3   [[buffer(7)]],
    device float*       o4   [[buffer(8)]],
    device float*       o5   [[buffer(9)]],
    device float*       o6   [[buffer(10)]],
    device float*       o7   [[buffer(11)]],
    constant Pc&        pc   [[buffer(30)]],
    uint                tid  [[thread_index_in_threadgroup]],
    uint                lane [[thread_index_in_simdgroup]],
    uint                warp [[simdgroup_index_in_threadgroup]],
    uint3               tgid [[threadgroup_position_in_grid]],
    uint3               tgsz [[threads_per_threadgroup]]
) {
    constexpr uint SB_STRIDE = 17u;
    constexpr uint TILE_K    = (M == 1u) ? 16u : ((M == 2u) ? 8u : ((M <= 4u) ? 4u : 2u));
    threadgroup half2 pair_tab[256];
    threadgroup half2 sh_af[128u * SB_STRIDE];
    threadgroup float sh_sa[128];

    pair_tab[tid] = half2(IQ4NL_H[tid & 0xFu], IQ4NL_H[(tid >> 4u) & 0xFu]);

    uint warps_per_wg = tgsz.x >> 5u;
    uint row = tgid.x * warps_per_wg + warp;
    bool row_valid = (row < pc.n_rows);

    uint sub16 = lane & 15u;
    uint ib    = sub16 >> 1u;
    uint hlane = sub16 & 1u;
    uint lb    = lane >> 4u;
    uint AB    = pc.n_blocks * 64u;
    uint ABs   = pc.n_blocks * 8u;

    float acc[M];
    #pragma unroll
    for (uint m0 = 0u; m0 < M; ++m0) acc[m0] = 0.0f;

    uint qrow = row * pc.n_blocks * 32u;
    uint srow = row * pc.n_blocks * 2u;

    for (uint k_tile = 0u; k_tile < pc.n_blocks; k_tile += TILE_K) {
        uint tile_blks   = min(TILE_K, pc.n_blocks - k_tile);
        uint words_per_m = tile_blks * 64u;
        #pragma unroll
        for (uint m_i = 0u; m_i < M; ++m_i) {
            for (uint w_i = tid; w_i < words_per_m; w_i += tgsz.x) {
                uint sb    = (m_i * tile_blks * 8u) + (w_i >> 3u);
                uint in_sb = (w_i & 7u) * 2u;
                char4 c = as_type<char4>(act[m_i * AB + k_tile * 64u + w_i]);
                sh_af[sb * SB_STRIDE + in_sb + 0u] = half2(half(c.x), half(c.y));
                sh_af[sb * SB_STRIDE + in_sb + 1u] = half2(half(c.z), half(c.w));
            }
        }
        uint sc_per_m = tile_blks * 8u;
        for (uint s_idx = tid; s_idx < M * sc_per_m; s_idx += tgsz.x) {
            uint m_s = (M == 1u) ? 0u : (s_idx / sc_per_m);
            uint s_i = (M == 1u) ? s_idx : (s_idx - m_s * sc_per_m);
            sh_sa[s_idx] = asc[m_s * ABs + k_tile * 8u + s_i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row_valid) {
            for (uint lb_off = 0u; lb_off < tile_blks; lb_off += 2u) {
                uint tb  = lb_off + lb;
                if (tb < tile_blks) {
                    uint blk = k_tile + tb;
                    uint2 w  = *reinterpret_cast<device const uint2*>(qs + qrow + blk * 32u + sub16 * 2u);
                    uint2 sp = *reinterpret_cast<device const uint2*>(sc + srow + blk * 2u);
                    uint ls  = ((sp.y >> (4u * ib)) & 0xFu) | ((((sp.x >> 16u) >> (2u * ib)) & 3u) << 4u);
                    float dl = float(as_type<half2>(sp.x).x) * (float(ls) - 32.0f);
                    float4 wl0 = expand4_f4(w.x, pair_tab), wh0 = expand4_f4(w.x >> 4u, pair_tab);
                    float4 wl1 = expand4_f4(w.y, pair_tab), wh1 = expand4_f4(w.y >> 4u, pair_tab);
                    #pragma unroll
                    for (uint m2 = 0u; m2 < M; ++m2) {
                        uint sb = (m2 * tile_blks + tb) * 8u + ib;
                        uint a2 = sb * SB_STRIDE + hlane * 4u;
                        float4 s4 = wl0 * float4(half4(sh_af[a2 + 0u], sh_af[a2 + 1u]));
                        s4 = fma(wh0, float4(half4(sh_af[a2 + 8u],  sh_af[a2 + 9u])),  s4);
                        s4 = fma(wl1, float4(half4(sh_af[a2 + 2u],  sh_af[a2 + 3u])),  s4);
                        s4 = fma(wh1, float4(half4(sh_af[a2 + 10u], sh_af[a2 + 11u])), s4);
                        acc[m2] = fma(dl * sh_sa[sb], (s4.x + s4.y) + (s4.z + s4.w), acc[m2]);
                    }
                }
            }
        }
        if (k_tile + TILE_K < pc.n_blocks) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!row_valid) return;

    #pragma unroll
    for (uint m2 = 0u; m2 < M; ++m2) acc[m2] = simd_sum(acc[m2]);
    if (lane == 0u) {
        o0[row] = acc[0];
        if (M > 1u) o1[row] = acc[min(1u, M - 1u)];
        if (M > 2u) o2[row] = acc[min(2u, M - 1u)];
        if (M > 3u) o3[row] = acc[min(3u, M - 1u)];
        if (M > 4u) o4[row] = acc[min(4u, M - 1u)];
        if (M > 5u) o5[row] = acc[min(5u, M - 1u)];
        if (M > 6u) o6[row] = acc[min(6u, M - 1u)];
        if (M > 7u) o7[row] = acc[min(7u, M - 1u)];
    }
}
