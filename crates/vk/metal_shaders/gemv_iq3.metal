// LMTL_SLOTS: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12
// LMTL_PUSH: 30
// Native Apple Silicon MSL kernel for IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S GEMV (`gemv_iq3.metal`)
// - Universal `TILE_K` (`M * TILE_K <= 16`) bank-conflict-free `half2 sh_af[128 * 17]` cache across ALL `M = 1..8`!
#include <metal_stdlib>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 18u
#endif
#ifndef SPEC_1
#define SPEC_1 96u
#endif
#ifndef SPEC_2
#define SPEC_2 2u
#endif
#ifndef SPEC_3
#define SPEC_3 1u
#endif

constexpr constant uint FORMAT = SPEC_0; // 15=IQ2_XXS, 16=IQ2_XS, 17=IQ2_S, 18=IQ3_XXS, 19=IQ3_S
constexpr constant uint CB     = SPEC_1;
constexpr constant uint PB     = SPEC_2;
constexpr constant uint M      = SPEC_3;

constexpr constant uint T_KSIGNS  = 8u;
constexpr constant uint T_G2XXSL  = 136u;
constexpr constant uint T_G2XSL   = 648u;
constexpr constant uint T_G2XSH   = 1160u;
constexpr constant uint T_G2SL    = 1672u;
constexpr constant uint T_G2SH    = 2696u;
constexpr constant uint T_G3XXS   = 3720u;
constexpr constant uint T_G3S     = 3976u;
constexpr constant uint SB_STRIDE = 17u;
constexpr constant uint TILE_K    = (M == 1u) ? 16u : ((M == 2u) ? 8u : ((M <= 4u) ? 4u : 2u));

struct Pc {
    uint n_rows;
    uint n_blocks; // k / 256
};

inline uint p8(device const uint* params, uint off) {
    return (params[off >> 2u] >> ((off & 3u) * 8u)) & 0xFFu;
}
inline float h16_at(device const uint* params, uint off) {
    uint w = params[off >> 2u];
    half2 h = as_type<half2>(w);
    return float(((off & 2u) == 0u) ? h.x : h.y);
}
inline half4 unpack_iq3_word(uint gword, uint s4) {
    uchar4 b = as_type<uchar4>(gword);
    return half4(
        ((s4 & 1u) != 0u) ? -half(b.x) : half(b.x),
        ((s4 & 2u) != 0u) ? -half(b.y) : half(b.y),
        ((s4 & 4u) != 0u) ? -half(b.z) : half(b.z),
        ((s4 & 8u) != 0u) ? -half(b.w) : half(b.w)
    );
}

inline void decode_sub32(
    device const uint* codes,
    device const uint* params,
    device const uint* tab,
    threadgroup const uint* sh_grid,
    threadgroup const uchar* sh_ksigns,
    uint cb,
    uint pb,
    uint ib,
    thread float& db0,
    thread float& db1,
    thread half4& w0, thread half4& w1, thread half4& w2, thread half4& w3,
    thread half4& w4, thread half4& w5, thread half4& w6, thread half4& w7
) {
#if SPEC_0 == 15u
    float d  = h16_at(params, pb);
    uint2 u2 = *reinterpret_cast<device const uint2*>(codes + ((cb + 8u * ib) >> 2u));
    uchar4 idx4 = as_type<uchar4>(u2.x);
    uint aux = u2.y;
    db0 = db1 = d * (0.5f + float(aux >> 28u)) * 0.25f;
    uint s0 = uint(sh_ksigns[(aux >> 0u)  & 127u]), s1 = uint(sh_ksigns[(aux >> 7u)  & 127u]);
    uint s2 = uint(sh_ksigns[(aux >> 14u) & 127u]), s3 = uint(sh_ksigns[(aux >> 21u) & 127u]);
    w0 = unpack_iq3_word(sh_grid[idx4.x],        s0 & 0xFu); w1 = unpack_iq3_word(sh_grid[256u + idx4.x], s0 >> 4u);
    w2 = unpack_iq3_word(sh_grid[idx4.y],        s1 & 0xFu); w3 = unpack_iq3_word(sh_grid[256u + idx4.y], s1 >> 4u);
    w4 = unpack_iq3_word(sh_grid[idx4.z],        s2 & 0xFu); w5 = unpack_iq3_word(sh_grid[256u + idx4.z], s2 >> 4u);
    w6 = unpack_iq3_word(sh_grid[idx4.w],        s3 & 0xFu); w7 = unpack_iq3_word(sh_grid[256u + idx4.w], s3 >> 4u);
#elif SPEC_0 == 16u
    float d  = h16_at(params, pb);
    uint scb = p8(params, pb + 2u + ib);
    db0 = d * (0.5f + float(scb & 0xFu)) * 0.25f;
    db1 = d * (0.5f + float(scb >> 4u))  * 0.25f;
    uint2 u2 = *reinterpret_cast<device const uint2*>(codes + ((cb + 8u * ib) >> 2u));
    uint q0 = u2.x & 0xFFFFu, q1 = u2.x >> 16u, q2 = u2.y & 0xFFFFu, q3 = u2.y >> 16u;
    uint i0 = q0 & 511u, i1 = q1 & 511u, i2 = q2 & 511u, i3 = q3 & 511u;
    uint s0 = uint(sh_ksigns[q0 >> 9u]), s1 = uint(sh_ksigns[q1 >> 9u]);
    uint s2 = uint(sh_ksigns[q2 >> 9u]), s3 = uint(sh_ksigns[q3 >> 9u]);
    w0 = unpack_iq3_word(tab[T_G2XSL + i0], s0 & 0xFu); w1 = unpack_iq3_word(tab[T_G2XSH + i0], s0 >> 4u);
    w2 = unpack_iq3_word(tab[T_G2XSL + i1], s1 & 0xFu); w3 = unpack_iq3_word(tab[T_G2XSH + i1], s1 >> 4u);
    w4 = unpack_iq3_word(tab[T_G2XSL + i2], s2 & 0xFu); w5 = unpack_iq3_word(tab[T_G2XSH + i2], s2 >> 4u);
    w6 = unpack_iq3_word(tab[T_G2XSL + i3], s3 & 0xFu); w7 = unpack_iq3_word(tab[T_G2XSH + i3], s3 >> 4u);
#elif SPEC_0 == 17u
    float d  = h16_at(params, pb);
    uint scb = p8(params, pb + 10u + ib);
    db0 = d * (0.5f + float(scb & 0xFu)) * 0.25f;
    db1 = d * (0.5f + float(scb >> 4u))  * 0.25f;
    uint qh  = p8(params, pb + 2u + ib);
    uchar4 idx4 = as_type<uchar4>(codes[(cb + 4u * ib) >> 2u]);
    uchar4 sgn4 = as_type<uchar4>(codes[(cb + 32u + 4u * ib) >> 2u]);
    uint i0 = uint(idx4.x) | ((qh << 8u) & 0x300u), i1 = uint(idx4.y) | ((qh << 6u) & 0x300u);
    uint i2 = uint(idx4.z) | ((qh << 4u) & 0x300u), i3 = uint(idx4.w) | ((qh << 2u) & 0x300u);
    w0 = unpack_iq3_word(tab[T_G2SL + i0], uint(sgn4.x) & 0xFu); w1 = unpack_iq3_word(tab[T_G2SH + i0], uint(sgn4.x) >> 4u);
    w2 = unpack_iq3_word(tab[T_G2SL + i1], uint(sgn4.y) & 0xFu); w3 = unpack_iq3_word(tab[T_G2SH + i1], uint(sgn4.y) >> 4u);
    w4 = unpack_iq3_word(tab[T_G2SL + i2], uint(sgn4.z) & 0xFu); w5 = unpack_iq3_word(tab[T_G2SH + i2], uint(sgn4.z) >> 4u);
    w6 = unpack_iq3_word(tab[T_G2SL + i3], uint(sgn4.w) & 0xFu); w7 = unpack_iq3_word(tab[T_G2SH + i3], uint(sgn4.w) >> 4u);
#elif SPEC_0 == 18u
    float d = h16_at(params, pb);
    uint2 idx_u2  = *reinterpret_cast<device const uint2*>(codes + ((cb + 8u * ib) >> 2u));
    uchar4 idx_lo = as_type<uchar4>(idx_u2.x), idx_hi = as_type<uchar4>(idx_u2.y);
    uint aux      = codes[(cb + 64u + 4u * ib) >> 2u];
    db0 = db1     = d * (0.5f + float(aux >> 28u)) * 0.5f;
    uint s01 = uint(sh_ksigns[(aux >> 0u)  & 127u]), s23 = uint(sh_ksigns[(aux >> 7u)  & 127u]);
    uint s45 = uint(sh_ksigns[(aux >> 14u) & 127u]), s67 = uint(sh_ksigns[(aux >> 21u) & 127u]);
    w0 = unpack_iq3_word(sh_grid[idx_lo.x], s01 & 0xFu); w1 = unpack_iq3_word(sh_grid[idx_lo.y], s01 >> 4u);
    w2 = unpack_iq3_word(sh_grid[idx_lo.z], s23 & 0xFu); w3 = unpack_iq3_word(sh_grid[idx_lo.w], s23 >> 4u);
    w4 = unpack_iq3_word(sh_grid[idx_hi.x], s45 & 0xFu); w5 = unpack_iq3_word(sh_grid[idx_hi.y], s45 >> 4u);
    w6 = unpack_iq3_word(sh_grid[idx_hi.z], s67 & 0xFu); w7 = unpack_iq3_word(sh_grid[idx_hi.w], s67 >> 4u);
#else
    float d = h16_at(params, pb);
    uint hi = ib >> 1u, hf = ib & 1u;
    db0 = db1 = d * float(1 + 2 * int((p8(params, pb + 42u + hi) >> (4u * hf)) & 0xFu));
    uint qhb = p8(params, pb + 2u + 2u * hi + hf);
    uint qo = 16u * hi + 8u * hf, so = 8u * hi + 4u * hf;
    uint2 idx_u2  = *reinterpret_cast<device const uint2*>(codes + ((cb + qo) >> 2u));
    uchar4 idx_lo = as_type<uchar4>(idx_u2.x), idx_hi = as_type<uchar4>(idx_u2.y);
    uint s01 = p8(params, pb + 10u + so + 0u), s23 = p8(params, pb + 10u + so + 1u);
    uint s45 = p8(params, pb + 10u + so + 2u), s67 = p8(params, pb + 10u + so + 3u);
    w0 = unpack_iq3_word(sh_grid[uint(idx_lo.x) | ((qhb << 8u) & 0x100u)], s01 & 0xFu);
    w1 = unpack_iq3_word(sh_grid[uint(idx_lo.y) | ((qhb << 7u) & 0x100u)], s01 >> 4u);
    w2 = unpack_iq3_word(sh_grid[uint(idx_lo.z) | ((qhb << 6u) & 0x100u)], s23 & 0xFu);
    w3 = unpack_iq3_word(sh_grid[uint(idx_lo.w) | ((qhb << 5u) & 0x100u)], s23 >> 4u);
    w4 = unpack_iq3_word(sh_grid[uint(idx_hi.x) | ((qhb << 4u) & 0x100u)], s45 & 0xFu);
    w5 = unpack_iq3_word(sh_grid[uint(idx_hi.y) | ((qhb << 3u) & 0x100u)], s45 >> 4u);
    w6 = unpack_iq3_word(sh_grid[uint(idx_hi.z) | ((qhb << 2u) & 0x100u)], s67 & 0xFu);
    w7 = unpack_iq3_word(sh_grid[uint(idx_hi.w) | ((qhb << 1u) & 0x100u)], s67 >> 4u);
#endif
}

kernel void main0(
    device const uint*  codes  [[buffer(0)]],
    device const uint*  params [[buffer(1)]],
    device const int*   act    [[buffer(2)]],
    device const float* asc    [[buffer(3)]],
    device float*       o0     [[buffer(4)]],
    device const uint*  tab    [[buffer(5)]],
    device float*       o1     [[buffer(6)]],
    device float*       o2     [[buffer(7)]],
    device float*       o3     [[buffer(8)]],
    device float*       o4     [[buffer(9)]],
    device float*       o5     [[buffer(10)]],
    device float*       o6     [[buffer(11)]],
    device float*       o7     [[buffer(12)]],
    constant Pc&        pc     [[buffer(30)]],
    uint3               wg_id  [[threadgroup_position_in_grid]],
    uint                tid    [[thread_index_in_threadgroup]],
    uint                lane   [[thread_index_in_simdgroup]],
    uint                sg_id  [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint GRID_N   = (FORMAT == 18u) ? 256u : ((FORMAT == 15u || FORMAT == 19u) ? 512u : 1u);
    constexpr uint GRID_OFF = (FORMAT == 15u) ? T_G2XXSL : ((FORMAT == 18u) ? T_G3XXS : T_G3S);
    threadgroup uint  sh_grid[GRID_N];
    threadgroup uchar sh_ksigns[128];
    threadgroup half2 sh_af[128u * SB_STRIDE];
    threadgroup float sh_sa[128];

    if (FORMAT == 15u || FORMAT == 18u || FORMAT == 19u) {
        for (uint i = tid; i < GRID_N; i += 256u) sh_grid[i] = tab[GRID_OFF + i];
    }
    if ((FORMAT == 15u || FORMAT == 16u || FORMAT == 18u) && tid < 128u) {
        sh_ksigns[tid] = uchar(tab[T_KSIGNS + tid] & 0xFFu);
    }

    uint row = wg_id.x * 8u + sg_id;
    bool row_valid = (row < pc.n_rows);

    uint ib  = lane & 7u;
    uint lb  = lane >> 3u;
    uint AB  = pc.n_blocks * 64u;
    uint ABs = pc.n_blocks * 8u;
    float acc[M];
    #pragma unroll
    for (uint m0 = 0u; m0 < M; ++m0) acc[m0] = 0.0f;

    uint cbase = row * pc.n_blocks * CB;
    uint pbase = row * pc.n_blocks * PB;

    for (uint k_tile = 0u; k_tile < pc.n_blocks; k_tile += TILE_K) {
        uint tile_blks   = min(TILE_K, pc.n_blocks - k_tile);
        uint words_per_m = tile_blks * 64u;
        #pragma unroll
        for (uint m_i = 0u; m_i < M; ++m_i) {
            for (uint w_i = tid; w_i < words_per_m; w_i += 256u) {
                uint sb    = (m_i * tile_blks * 8u) + (w_i >> 3u);
                uint in_sb = (w_i & 7u) * 2u;
                char4 b4 = as_type<char4>(act[m_i * AB + k_tile * 64u + w_i]);
                sh_af[sb * SB_STRIDE + in_sb + 0u] = half2(half(b4.x), half(b4.y));
                sh_af[sb * SB_STRIDE + in_sb + 1u] = half2(half(b4.z), half(b4.w));
            }
        }
        uint sc_per_m = tile_blks * 8u;
        for (uint s_idx = tid; s_idx < M * sc_per_m; s_idx += 256u) {
            uint m_s = (M == 1u) ? 0u : (s_idx / sc_per_m);
            uint s_i = (M == 1u) ? s_idx : (s_idx - m_s * sc_per_m);
            sh_sa[s_idx] = asc[m_s * ABs + k_tile * 8u + s_i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row_valid) {
            uint tile_iters = (tile_blks + 3u) >> 2u;
            for (uint it = 0u; it < tile_iters; ++it) {
                uint tb = it * 4u + lb;
                if (tb < tile_blks) {
                    uint b = k_tile + tb;
                    float db0, db1;
                    half4 w0, w1, w2, w3, w4, w5, w6, w7;
                    decode_sub32(codes, params, tab, sh_grid, sh_ksigns,
                                 cbase + b * CB, pbase + b * PB, ib,
                                 db0, db1, w0, w1, w2, w3, w4, w5, w6, w7);
                    #pragma unroll
                    for (uint m2 = 0u; m2 < M; ++m2) {
                        uint sb = (m2 * tile_blks + tb) * 8u + ib;
                        uint a2 = sb * SB_STRIDE;
                        float4 p_lo = fma(float4(w1), float4(half4(sh_af[a2 + 2u],  sh_af[a2 + 3u])),  float4(w0) * float4(half4(sh_af[a2 + 0u],  sh_af[a2 + 1u])));
                        p_lo        = fma(float4(w2), float4(half4(sh_af[a2 + 4u],  sh_af[a2 + 5u])),  p_lo);
                        p_lo        = fma(float4(w3), float4(half4(sh_af[a2 + 6u],  sh_af[a2 + 7u])),  p_lo);
                        float4 p_hi = fma(float4(w5), float4(half4(sh_af[a2 + 10u], sh_af[a2 + 11u])), float4(w4) * float4(half4(sh_af[a2 + 8u],  sh_af[a2 + 9u])));
                        p_hi        = fma(float4(w6), float4(half4(sh_af[a2 + 12u], sh_af[a2 + 13u])), p_hi);
                        p_hi        = fma(float4(w7), float4(half4(sh_af[a2 + 14u], sh_af[a2 + 15u])), p_hi);
                        acc[m2] += sh_sa[sb] * (db0 * ((p_lo.x + p_lo.y) + (p_lo.z + p_lo.w)) + db1 * ((p_hi.x + p_hi.y) + (p_hi.z + p_hi.w)));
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
