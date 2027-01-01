// LMTL_SLOTS: 0,1,2,3,4,5,6,7,8,9,10,11
// LMTL_PUSH: 30
// Native Apple Silicon Metal K-quant decode/verify GEMV (`gemv_kq.metal`).
// - Universal `TILE_K` (`M * TILE_K <= 16`) bank-conflict-free `half2 sh_af[128 * 17]` cache across ALL `M = 1..8`
//   and ALL `K` (`10.2 KiB` @ Q4_K, `9.2 KiB` @ Q5_K/Q6_K -> 3 staggered WGs/core on Apple M4 even at `M = 8`!)
#include <metal_stdlib>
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
#define SPEC_3 1u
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

constexpr constant uint FORMAT = SPEC_0;
constexpr constant uint CB     = SPEC_1;
constexpr constant uint PB     = SPEC_2;
constexpr constant uint M      = SPEC_3;
constexpr constant uint CONTIG = SPEC_4;
#if SPEC_6 != 0u && (SPEC_0 == 5u || SPEC_0 == 6u || (SPEC_0 == 7u && SPEC_5 != 1u))
#define KQ_TWO 1u
#else
#define KQ_TWO 0u
#endif

struct Pc {
    uint n_rows;
    uint n_blocks;
};

inline uint p8(device const uint* params, uint off) {
    return (params[off >> 2u] >> ((off & 3u) * 8u)) & 0xFFu;
}
inline float pi8f(uint v) {
    return float(int(v) - (int(v & 0x80u) << 1));
}
inline float h16_at(device const uint* params, uint off) {
    half2 hp = as_type<half2>(params[off >> 2u]);
    return float(((off & 2u) == 0u) ? hp.x : hp.y);
}
inline float dot4_u8_i8(uint w, int a) {
    uchar4 wb = as_type<uchar4>(w);
    char4  ab = as_type<char4>(a);
    return (float(wb.x) * float(ab.x) + float(wb.y) * float(ab.y))
         + (float(wb.z) * float(ab.z) + float(wb.w) * float(ab.w));
}
inline float sum4_i8(int a) {
    char4 ab = as_type<char4>(a);
    return (float(ab.x) + float(ab.y)) + (float(ab.z) + float(ab.w));
}

#if (SPEC_0 == 5u || SPEC_0 == 6u) && SPEC_3 == 1u
// K-quant with one activation row: this lane's two 8-weight dot products. The weight is an integer
// and a staged activation an 8-bit integer, so every product and partial sum is an exact integer
// and the result equals the float4 route bit for bit. Two weights are converted at a time from
// 16-bit lanes (nibbles 0 and 2 of a byte quad, then 1 and 3), so the staged activations are
// re-paired the same way.
inline void kq4_dot(uint2 qw, threadgroup const half2* sh_af, uint sb_t, uint sb_lo, uint sb_hi, uint qlane,
                    thread float& dot_lo, thread float& dot_hi) {
    uint x = qw.x, y = qw.y;
    float2 wlA = float2(as_type<ushort2>(x & 0x000F000Fu)), wlB = float2(as_type<ushort2>((x >> 8) & 0x000F000Fu));
    float2 wlC = float2(as_type<ushort2>(y & 0x000F000Fu)), wlD = float2(as_type<ushort2>((y >> 8) & 0x000F000Fu));
    float2 whA = float2(as_type<ushort2>((x >> 4) & 0x000F000Fu)), whB = float2(as_type<ushort2>((x >> 12) & 0x000F000Fu));
    float2 whC = float2(as_type<ushort2>((y >> 4) & 0x000F000Fu)), whD = float2(as_type<ushort2>((y >> 12) & 0x000F000Fu));
    uint bl = (sb_t + sb_lo) * 17u + qlane * 4u, bh = (sb_t + sb_hi) * 17u + qlane * 4u;
    half2 h0 = sh_af[bl], h1 = sh_af[bl + 1u], h2 = sh_af[bl + 2u], h3 = sh_af[bl + 3u];
    half2 g0 = sh_af[bh], g1 = sh_af[bh + 1u], g2 = sh_af[bh + 2u], g3 = sh_af[bh + 3u];
    float2 pl1 = fma(wlB, float2(h0.y, h1.y), wlA * float2(h0.x, h1.x));
    float2 pl2 = fma(wlD, float2(h2.y, h3.y), wlC * float2(h2.x, h3.x));
    float2 ph1 = fma(whB, float2(g0.y, g1.y), whA * float2(g0.x, g1.x));
    float2 ph2 = fma(whD, float2(g2.y, g3.y), whC * float2(g2.x, g3.x));
    dot_lo = (pl1.x + pl1.y) + (pl2.x + pl2.y);
    dot_hi = (ph1.x + ph1.y) + (ph2.x + ph2.y);
}

#if SPEC_0 == 6u
// Q5_K: low nibbles and the separate high-bit plane form 5-bit non-negative weights; same exact
// integer dot route as Q4_K. Activations are converted once per tile row pair; only the weight
// lanes are re-paired into 16-bit conversions.
inline void kq5_dot(uint2 qw, uint2 hw, uint sb_lo, uint sb_hi,
                    float2 alA, float2 alB, float2 alC, float2 alD,
                    float2 ahA, float2 ahB, float2 ahC, float2 ahD,
                    thread float& dot_lo, thread float& dot_hi) {
    uint2 wl = (qw & 0x0F0F0F0Fu) | (((hw >> sb_lo) & 0x01010101u) << 4u);
    uint2 wh = ((qw >> 4u) & 0x0F0F0F0Fu) | (((hw >> sb_hi) & 0x01010101u) << 4u);
    float2 lA = float2(as_type<ushort2>(wl.x & 0x00FF00FFu)), lB = float2(as_type<ushort2>((wl.x >> 8u) & 0x00FF00FFu));
    float2 lC = float2(as_type<ushort2>(wl.y & 0x00FF00FFu)), lD = float2(as_type<ushort2>((wl.y >> 8u) & 0x00FF00FFu));
    float2 hA = float2(as_type<ushort2>(wh.x & 0x00FF00FFu)), hB = float2(as_type<ushort2>((wh.x >> 8u) & 0x00FF00FFu));
    float2 hC = float2(as_type<ushort2>(wh.y & 0x00FF00FFu)), hD = float2(as_type<ushort2>((wh.y >> 8u) & 0x00FF00FFu));
    float2 pl0 = fma(lC, alC, lA * alA);
    float2 pl1 = fma(lD, alD, lB * alB);
    float2 ph0 = fma(hC, ahC, hA * ahA);
    float2 ph1 = fma(hD, ahD, hB * ahB);
    dot_lo = (pl0.x + pl0.y) + (pl1.x + pl1.y);
    dot_hi = (ph0.x + ph0.y) + (ph1.x + ph1.y);
}
#endif
#endif

kernel void main0(
    device const uint*  codes  [[buffer(0)]],
    device const uint*  params [[buffer(1)]],
    device const int*   act    [[buffer(2)]],
    device const float* asc    [[buffer(3)]],
    device float*       o0     [[buffer(4)]],
    device float*       o1     [[buffer(5)]],
    device float*       o2     [[buffer(6)]],
    device float*       o3     [[buffer(7)]],
    device float*       o4     [[buffer(8)]],
    device float*       o5     [[buffer(9)]],
    device float*       o6     [[buffer(10)]],
    device float*       o7     [[buffer(11)]],
    constant Pc&        pc     [[buffer(30)]],
    uint                tid    [[thread_index_in_threadgroup]],
    uint                lane   [[thread_index_in_simdgroup]],
    uint                warp   [[simdgroup_index_in_threadgroup]],
    uint3               tgid   [[threadgroup_position_in_grid]],
    uint3               tgsz   [[threads_per_threadgroup]]
) {
#if SPEC_0 == 5u || SPEC_0 == 6u || SPEC_0 == 7u
    constexpr uint SB_STRIDE = 17u;
    constexpr uint TILE_K    = (M == 1u) ? 16u : ((M == 2u) ? 8u : ((M <= 4u) ? 4u : 2u));
    constexpr uint SH_SB     = M * ((SPEC_5 != 0u && SPEC_5 < TILE_K) ? SPEC_5 : TILE_K) * 8u; // <= 128 sub-blocks (9.5 KiB -> 3 WGs/core across all M=1..8!)
    threadgroup half2 sh_af[SH_SB * SB_STRIDE];
    threadgroup float sh_sa[SH_SB];
    #if SPEC_0 == 5u || SPEC_0 == 6u
    threadgroup float sh_sum[SH_SB];
    #endif
    #if (SPEC_0 == 5u || SPEC_0 == 6u) && SPEC_3 == 1u
    // The faster Q4_K/Q5_K block (see `kq4_dot`/`kq5_dot`). SPEC_7 = 1 declares 256-thread
    // threadgroups, which the scale table's layout assumes; a caller that does not declare it
    // keeps the stock block. Rows of at most five blocks with one row per simdgroup gain nothing
    // from the pair conversions (measured, 1024 to 2560 columns on an M2 Ultra: 0 to +8 percent
    // slower); every other single-row shape measured is 2.5 to 4 percent faster.
    constexpr bool KQ_FAST   = (SPEC_7 != 0u) && ((KQ_TWO != 0u) || (SPEC_5 == 0u) || (SPEC_5 >= 6u));
    constexpr bool KQ5_FAST  = KQ_FAST && (SPEC_0 == 5u || KQ_TWO != 0u);
    // With one row per simdgroup the table costs as much residency as it saves, so it is built
    // only for the two-row tile.
    constexpr bool KQ_SC     = KQ5_FAST && (KQ_TWO != 0u);
    constexpr uint SC_ROWS   = 8u * (KQ_TWO != 0u ? 2u : 1u);
    constexpr uint SC_BLOCKS = (SPEC_5 != 0u && SPEC_5 < TILE_K) ? SPEC_5 : TILE_K;
    // The 8 scales and 8 mins of every block of this threadgroup's rows, unpacked from 6-bit
    // fields to bytes once per tile: [row in threadgroup][block][16].
    threadgroup uchar sh_sc[KQ_SC ? SC_ROWS * SC_BLOCKS * 16u : 1u];
    #endif
#else
    (void)tid;
#endif

    constexpr uint nb_c      = SPEC_5;
    uint warps = tgsz.x >> 5u;
    #if SPEC_0 == 7u && SPEC_5 == 1u
    // Single-block (K=256) Q6_K fast path: two 16-lane half-warps per warp process 16 rows/WG (0% idle lanes!).
    uint half_warp = lane >> 4u;
    uint row = tgid.x * (warps * 2u) + warp * 2u + half_warp;
    #else
    uint row = (tgid.x * warps + warp) * (KQ_TWO ? 2u : 1u);
    #endif
    bool row_valid = (row < pc.n_rows);
    bool has1 = (KQ_TWO != 0u) && ((row + 1u) < pc.n_rows);
    (void)has1;
#if !(SPEC_0 == 5u || SPEC_0 == 6u || SPEC_0 == 7u)
    if (!row_valid) return;
#endif

    uint nb = nb_c ? nb_c : pc.n_blocks;
    uint AB  = nb * 64u;
    uint ABs = nb * 8u;
    float acc[M];
#if KQ_TWO != 0u
    float acc1[M];
#endif
    #pragma unroll
    for (uint m0 = 0u; m0 < M; ++m0) {
        acc[m0] = 0.0f;
#if KQ_TWO != 0u
        acc1[m0] = 0.0f;
#endif
    }

#if SPEC_0 == 5u || SPEC_0 == 6u || SPEC_0 == 7u
    uint sub16 = lane & 15u;
    uint lb2   = lane >> 4u;
    #if SPEC_0 == 5u
    uint pair  = sub16 >> 2u;
    uint qlane = sub16 & 3u;
    uint cbase_u32  = row * nb * 32u;
    uint pbase_u32  = row * nb * 4u;
    uint cbase1_u32 = (row + 1u) * nb * 32u;
    uint pbase1_u32 = (row + 1u) * nb * 4u;
    #elif SPEC_0 == 6u
    uint pair  = sub16 >> 2u;
    uint qlane = sub16 & 3u;
    uint cbase_u32  = row * nb * 40u;
    uint pbase_u32  = row * nb * 4u;
    uint cbase1_u32 = (row + 1u) * nb * 40u;
    uint pbase1_u32 = (row + 1u) * nb * 4u;
    #else
    uint half128 = sub16 >> 3u;
    uint l8      = sub16 & 7u;
    uint h16     = l8 >> 2u;
    uint cbase_u32  = row * nb * 48u;
    uint pbase      = row * nb * PB;
    uint cbase1_u32 = (row + 1u) * nb * 48u;
    uint pbase1     = (row + 1u) * nb * PB;
    #endif

    for (uint k_tile = 0u; k_tile < nb; k_tile += TILE_K) {
        uint tile_blks   = min(TILE_K, nb - k_tile);
        uint words_per_m = tile_blks * 64u;
        #pragma unroll
        for (uint m_i = 0u; m_i < M; ++m_i) {
            for (uint w_i = tid; w_i < words_per_m; w_i += tgsz.x) {
                uint sb    = (m_i * tile_blks * 8u) + (w_i >> 3u);
                uint in_sb = (w_i & 7u) * 2u;
                char4 c = as_type<char4>(act[m_i * AB + k_tile * 64u + w_i]);
                sh_af[sb * SB_STRIDE + in_sb + 0u] = half2(half(c.x), half(c.y));
                sh_af[sb * SB_STRIDE + in_sb + 1u] = half2(half(c.z), half(c.w));
                #if SPEC_0 == 5u || SPEC_0 == 6u
                float s4 = float(int(c.x) + int(c.y) + int(c.z) + int(c.w));
                s4 += simd_shuffle_xor(s4, 1u);
                s4 += simd_shuffle_xor(s4, 2u);
                s4 += simd_shuffle_xor(s4, 4u);
                if ((w_i & 7u) == 0u) { sh_sum[sb] = s4; }
                #endif
            }
        }
        #if (SPEC_0 == 5u || SPEC_0 == 6u) && SPEC_3 == 1u
        if (KQ_SC) {
            for (uint job = tid; job < SC_ROWS * tile_blks; job += tgsz.x) {
                uint jr = job / tile_blks, jb = job - jr * tile_blks;
                uint rr = tgid.x * SC_ROWS + jr;
                if (rr < pc.n_rows) {
                    uint4 pvj = *reinterpret_cast<device const uint4*>(params + (rr * nb + k_tile + jb) * 4u);
                    threadgroup uchar* t = sh_sc + (jr * SC_BLOCKS + jb) * 16u;
                    for (uint p = 0u; p < 4u; ++p) {
                        uint sj = p < 2u ? pvj.y : (pvj.w & 0x0f0f0f0fu) | ((pvj.y >> 2u) & 0x30303030u);
                        uint mj = p < 2u ? pvj.z : ((pvj.w >> 4u) & 0x0f0f0f0fu) | ((pvj.z >> 2u) & 0x30303030u);
                        uint sf = (p & 1u) * 16u;
                        t[p * 2u] = (uchar)((sj >> sf) & 63u); t[p * 2u + 1u] = (uchar)((sj >> (sf + 8u)) & 63u);
                        t[8u + p * 2u] = (uchar)((mj >> sf) & 63u); t[8u + p * 2u + 1u] = (uchar)((mj >> (sf + 8u)) & 63u);
                    }
                }
            }
        }
        #endif
        uint sc_per_m = tile_blks * 8u;
        for (uint s_idx = tid; s_idx < M * sc_per_m; s_idx += tgsz.x) {
            uint m_s = (M == 1u) ? 0u : (s_idx / sc_per_m);
            uint s_i = (M == 1u) ? s_idx : (s_idx - m_s * sc_per_m);
            sh_sa[s_idx] = asc[m_s * ABs + k_tile * 8u + s_i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row_valid) {
            #if SPEC_0 == 7u && SPEC_5 == 1u
            if (true) {
                constexpr uint b = 0u;
                {
                    uint pb = pbase;
                    device const char* ps8 = reinterpret_cast<device const char*>(params) + pb + half128 * 8u + h16;
                    float d25 = 0.25f * float(*reinterpret_cast<device const half*>(reinterpret_cast<device const uchar*>(params) + pb + 16u));
                    float ds0 = d25 * float(ps8[0]);
                    float ds1 = d25 * float(ps8[2]);
                    float ds2 = d25 * float(ps8[4]);
                    float ds3 = d25 * float(ps8[6]);
                    uint c_u32 = cbase_u32;
                    uint ql0 = codes[c_u32 + half128 * 16u + l8];
                    uint ql1 = codes[c_u32 + half128 * 16u + 8u + l8];
                    uint qhw = codes[c_u32 + 32u + half128 * 8u + l8];
                    float4 w0 = float4(as_type<char4>((((ql0 & 0x0F0F0F0Fu) << 2u) | ((qhw & 0x03030303u) << 6u)) ^ 0x80808080u));
                    float4 w1 = float4(as_type<char4>((((ql1 & 0x0F0F0F0Fu) << 2u) | (((qhw >> 2u) & 0x03030303u) << 6u)) ^ 0x80808080u));
                    float4 w2 = float4(as_type<char4>((((ql0 >> 2u) & 0x3C3C3C3Cu) | (((qhw >> 4u) & 0x03030303u) << 6u)) ^ 0x80808080u));
                    float4 w3 = float4(as_type<char4>((((ql1 >> 2u) & 0x3C3C3C3Cu) | (((qhw >> 6u) & 0x03030303u) << 6u)) ^ 0x80808080u));
                    uint sb_base = half128 * 4u;
                    #pragma unroll
                    for (uint m2 = 0u; m2 < M; ++m2) {
                        uint sc_idx = m2 * 8u + sb_base;
                        uint a2_0   = sc_idx * SB_STRIDE + l8 * 2u;
                        float4 a0 = float4(half4(sh_af[a2_0 + 0u],                sh_af[a2_0 + 1u]));
                        float4 a1 = float4(half4(sh_af[a2_0 + SB_STRIDE + 0u],    sh_af[a2_0 + SB_STRIDE + 1u]));
                        float4 a2 = float4(half4(sh_af[a2_0 + 2u*SB_STRIDE + 0u], sh_af[a2_0 + 2u*SB_STRIDE + 1u]));
                        float4 a3 = float4(half4(sh_af[a2_0 + 3u*SB_STRIDE + 0u], sh_af[a2_0 + 3u*SB_STRIDE + 1u]));
                        acc[m2] = fma(sh_sa[sc_idx + 0u] * ds0, dot(w0, a0), acc[m2]);
                        acc[m2] = fma(sh_sa[sc_idx + 1u] * ds1, dot(w1, a1), acc[m2]);
                        acc[m2] = fma(sh_sa[sc_idx + 2u] * ds2, dot(w2, a2), acc[m2]);
                        acc[m2] = fma(sh_sa[sc_idx + 3u] * ds3, dot(w3, a3), acc[m2]);
                    }
                    (void)b;
                }
            }
            #else
            for (uint lb_off = 0u; lb_off < tile_blks; lb_off += 2u) {
                uint tb = lb_off + lb2;
                if (tb < tile_blks) {
                    uint b = k_tile + tb;
                    #if SPEC_0 == 5u || SPEC_0 == 6u
                    uint4 pv = *reinterpret_cast<device const uint4*>(params + pbase_u32 + b * 4u);
                    half2 d_dm = as_type<half2>(pv.x);
                    float d = float(d_dm.x), dmin = float(d_dm.y);
                    // Unpack the high four 6-bit scales/mins in parallel, then
                    // select the pair without divergent control flow.
                    uint scales = pair < 2u ? pv.y : (pv.w & 0x0f0f0f0fu) | ((pv.y >> 2u) & 0x30303030u);
                    uint mins = pair < 2u ? pv.z : ((pv.w >> 4u) & 0x0f0f0f0fu) | ((pv.z >> 2u) & 0x30303030u);
                    uint shift = (pair & 1u) * 16u;
                    uint sc_lo = (scales >> shift) & 63u, sc_hi = (scales >> (shift + 8u)) & 63u;
                    uint mn_lo = (mins >> shift) & 63u, mn_hi = (mins >> (shift + 8u)) & 63u;
                    #endif
                    uint dl_ml_r1_lo = 0u, dl_ml_r1_hi = 0u; (void)dl_ml_r1_lo; (void)dl_ml_r1_hi;
                    #if SPEC_0 == 5u
#if SPEC_3 == 1u
                    if (KQ_FAST) {
                        constexpr uint KQ_ROWS = (KQ_TWO != 0u) ? 2u : 1u;
                        uint row_in_tg = warp * KQ_ROWS;
                        uint k_sb_lo = pair * 2u, k_sb_hi = k_sb_lo + 1u;
                        uint sb_t = tb * 8u;
                        uint sc0_lo = sc_lo, sc0_hi = sc_hi, mn0_lo = mn_lo, mn0_hi = mn_hi;
                        if (KQ_SC) {
                            uint ti = (row_in_tg * SC_BLOCKS + tb) * 16u;
                            sc0_lo = sh_sc[ti + k_sb_lo]; sc0_hi = sh_sc[ti + k_sb_hi];
                            mn0_lo = sh_sc[ti + 8u + k_sb_lo]; mn0_hi = sh_sc[ti + 8u + k_sb_hi];
                        }
                        float dl_lo = d * float(sc0_lo), ml_lo = (qlane == 0u) ? (dmin * float(mn0_lo)) : 0.0f;
                        float dl_hi = d * float(sc0_hi), ml_hi = (qlane == 0u) ? (dmin * float(mn0_hi)) : 0.0f;
                        uint2 qw  = *reinterpret_cast<device const uint2*>(codes + cbase_u32 + b * 32u + sub16 * 2u);
                        float sa_lo = sh_sa[sb_t + k_sb_lo], sa_hi = sh_sa[sb_t + k_sb_hi];
                        float sum_lo = sh_sum[sb_t + k_sb_lo], sum_hi = sh_sum[sb_t + k_sb_hi];
                        float dot_lo, dot_hi;
                        kq4_dot(qw, sh_af, sb_t, k_sb_lo, k_sb_hi, qlane, dot_lo, dot_hi);
                        acc[0] = fma(sa_lo, fma(dl_lo, dot_lo, -ml_lo * sum_lo), acc[0]);
                        acc[0] = fma(sa_hi, fma(dl_hi, dot_hi, -ml_hi * sum_hi), acc[0]);
                        #if KQ_TWO != 0u
                        if (has1) {
                            uint4 pv1 = *reinterpret_cast<device const uint4*>(params + pbase1_u32 + b * 4u);
                            uint sc_lo1, sc_hi1, mn_lo1, mn_hi1;
                            if (KQ_SC) {
                                uint ti1 = ((row_in_tg + 1u) * SC_BLOCKS + tb) * 16u;
                                sc_lo1 = sh_sc[ti1 + k_sb_lo]; sc_hi1 = sh_sc[ti1 + k_sb_hi];
                                mn_lo1 = sh_sc[ti1 + 8u + k_sb_lo]; mn_hi1 = sh_sc[ti1 + 8u + k_sb_hi];
                            } else {
                                uint scales1 = pair < 2u ? pv1.y : (pv1.w & 0x0f0f0f0fu) | ((pv1.y >> 2u) & 0x30303030u);
                                uint mins1   = pair < 2u ? pv1.z : ((pv1.w >> 4u) & 0x0f0f0f0fu) | ((pv1.z >> 2u) & 0x30303030u);
                                uint sh1 = (pair & 1u) * 16u;
                                sc_lo1 = (scales1 >> sh1) & 63u; sc_hi1 = (scales1 >> (sh1 + 8u)) & 63u;
                                mn_lo1 = (mins1 >> sh1) & 63u; mn_hi1 = (mins1 >> (sh1 + 8u)) & 63u;
                            }
                            half2 d_dm1 = as_type<half2>(pv1.x);
                            float d1 = float(d_dm1.x), dmin1 = float(d_dm1.y);
                            float dl1_lo = d1 * float(sc_lo1), ml1_lo = (qlane == 0u) ? (dmin1 * float(mn_lo1)) : 0.0f;
                            float dl1_hi = d1 * float(sc_hi1), ml1_hi = (qlane == 0u) ? (dmin1 * float(mn_hi1)) : 0.0f;
                            uint2 qw1 = *reinterpret_cast<device const uint2*>(codes + cbase1_u32 + b * 32u + sub16 * 2u);
                            kq4_dot(qw1, sh_af, sb_t, k_sb_lo, k_sb_hi, qlane, dot_lo, dot_hi);
                            acc1[0] = fma(sa_lo, fma(dl1_lo, dot_lo, -ml1_lo * sum_lo), acc1[0]);
                            acc1[0] = fma(sa_hi, fma(dl1_hi, dot_hi, -ml1_hi * sum_hi), acc1[0]);
                        }
                        #endif
                    } else {
#endif
                    float dl_lo = d * float(sc_lo), ml_lo = (qlane == 0u) ? (dmin * float(mn_lo)) : 0.0f;
                    float dl_hi = d * float(sc_hi), ml_hi = (qlane == 0u) ? (dmin * float(mn_hi)) : 0.0f;
                    uint2 qw  = *reinterpret_cast<device const uint2*>(codes + cbase_u32 + b * 32u + sub16 * 2u);
                    float4 wl0 = float4(as_type<uchar4>(qw.x & 0x0F0F0F0Fu));
                    float4 wl1 = float4(as_type<uchar4>(qw.y & 0x0F0F0F0Fu));
                    float4 wh0 = float4(as_type<uchar4>((qw.x >> 4u) & 0x0F0F0F0Fu));
                    float4 wh1 = float4(as_type<uchar4>((qw.y >> 4u) & 0x0F0F0F0Fu));
                    uint sb_lo = pair * 2u, sb_hi = sb_lo + 1u;
                    #if SPEC_6 != 0u
                    float dl1_lo = 0.0f, ml1_lo = 0.0f, dl1_hi = 0.0f, ml1_hi = 0.0f;
                    float4 wl10 = float4(0.0f), wl11 = float4(0.0f), wh10 = float4(0.0f), wh11 = float4(0.0f);
                    if (has1) {
                        uint4 pv1 = *reinterpret_cast<device const uint4*>(params + pbase1_u32 + b * 4u);
                        half2 d_dm1 = as_type<half2>(pv1.x);
                        float d1 = float(d_dm1.x), dmin1 = float(d_dm1.y);
                        uint scales1 = pair < 2u ? pv1.y : (pv1.w & 0x0f0f0f0fu) | ((pv1.y >> 2u) & 0x30303030u);
                        uint mins1   = pair < 2u ? pv1.z : ((pv1.w >> 4u) & 0x0f0f0f0fu) | ((pv1.z >> 2u) & 0x30303030u);
                        dl1_lo = d1 * float((scales1 >> shift) & 63u); ml1_lo = (qlane == 0u) ? (dmin1 * float((mins1 >> shift) & 63u)) : 0.0f;
                        dl1_hi = d1 * float((scales1 >> (shift + 8u)) & 63u); ml1_hi = (qlane == 0u) ? (dmin1 * float((mins1 >> (shift + 8u)) & 63u)) : 0.0f;
                        uint2 qw1 = *reinterpret_cast<device const uint2*>(codes + cbase1_u32 + b * 32u + sub16 * 2u);
                        wl10 = float4(as_type<uchar4>(qw1.x & 0x0F0F0F0Fu));
                        wl11 = float4(as_type<uchar4>(qw1.y & 0x0F0F0F0Fu));
                        wh10 = float4(as_type<uchar4>((qw1.x >> 4u) & 0x0F0F0F0Fu));
                        wh11 = float4(as_type<uchar4>((qw1.y >> 4u) & 0x0F0F0F0Fu));
                    }
                    #endif
                    #pragma unroll
                    for (uint m2 = 0u; m2 < M; ++m2) {
                        uint sb_t  = (m2 * tile_blks + tb) * 8u;
                        uint a2_lo = (sb_t + sb_lo) * SB_STRIDE + qlane * 4u;
                        uint a2_hi = a2_lo + SB_STRIDE;
                        float4 al0 = float4(half4(sh_af[a2_lo + 0u], sh_af[a2_lo + 1u]));
                        float4 al1 = float4(half4(sh_af[a2_lo + 2u], sh_af[a2_lo + 3u]));
                        float4 ah0 = float4(half4(sh_af[a2_hi + 0u], sh_af[a2_hi + 1u]));
                        float4 ah1 = float4(half4(sh_af[a2_hi + 2u], sh_af[a2_hi + 3u]));
                        float4 pl = fma(wl1, al1, wl0 * al0);
                        float4 ph = fma(wh1, ah1, wh0 * ah0);
                        float sa_lo = sh_sa[sb_t + sb_lo], sa_hi = sh_sa[sb_t + sb_hi];
                        float sum_lo = sh_sum[sb_t + sb_lo], sum_hi = sh_sum[sb_t + sb_hi];
                        acc[m2] = fma(sa_lo, fma(dl_lo, (pl.x + pl.y) + (pl.z + pl.w), -ml_lo * sum_lo), acc[m2]);
                        acc[m2] = fma(sa_hi, fma(dl_hi, (ph.x + ph.y) + (ph.z + ph.w), -ml_hi * sum_hi), acc[m2]);
                        #if SPEC_6 != 0u
                        if (has1) {
                            float4 pl1 = fma(wl11, al1, wl10 * al0);
                            float4 ph1 = fma(wh11, ah1, wh10 * ah0);
                            acc1[m2] = fma(sa_lo, fma(dl1_lo, (pl1.x + pl1.y) + (pl1.z + pl1.w), -ml1_lo * sum_lo), acc1[m2]);
                            acc1[m2] = fma(sa_hi, fma(dl1_hi, (ph1.x + ph1.y) + (ph1.z + ph1.w), -ml1_hi * sum_hi), acc1[m2]);
                        }
                        #endif
                    }
#if SPEC_3 == 1u
                    }
#endif
#elif SPEC_0 == 6u
#if SPEC_3 == 1u
                    if (KQ5_FAST) {
                        constexpr uint KQ_ROWS = (KQ_TWO != 0u) ? 2u : 1u;
                        uint row_in_tg = warp * KQ_ROWS;
                        uint k_sb_lo = pair * 2u, k_sb_hi = k_sb_lo + 1u;
                        uint sb_t = tb * 8u;
                        uint sc0_lo = sc_lo, sc0_hi = sc_hi, mn0_lo = mn_lo, mn0_hi = mn_hi;
                        if (KQ_SC) {
                            uint ti = (row_in_tg * SC_BLOCKS + tb) * 16u;
                            sc0_lo = sh_sc[ti + k_sb_lo]; sc0_hi = sh_sc[ti + k_sb_hi];
                            mn0_lo = sh_sc[ti + 8u + k_sb_lo]; mn0_hi = sh_sc[ti + 8u + k_sb_hi];
                        }
                        float dl_lo = d * float(sc0_lo), ml_lo = (qlane == 0u) ? (dmin * float(mn0_lo)) : 0.0f;
                        float dl_hi = d * float(sc0_hi), ml_hi = (qlane == 0u) ? (dmin * float(mn0_hi)) : 0.0f;
                        uint a2_lo = (sb_t + k_sb_lo) * SB_STRIDE + qlane * 4u;
                        uint a2_hi = a2_lo + SB_STRIDE;
                        half2 l0 = sh_af[a2_lo + 0u], l1 = sh_af[a2_lo + 1u], l2 = sh_af[a2_lo + 2u], l3 = sh_af[a2_lo + 3u];
                        half2 h0 = sh_af[a2_hi + 0u], h1 = sh_af[a2_hi + 1u], h2 = sh_af[a2_hi + 2u], h3 = sh_af[a2_hi + 3u];
                        float2 alA = float2(l0.x, l1.x), alB = float2(l0.y, l1.y);
                        float2 alC = float2(l2.x, l3.x), alD = float2(l2.y, l3.y);
                        float2 ahA = float2(h0.x, h1.x), ahB = float2(h0.y, h1.y);
                        float2 ahC = float2(h2.x, h3.x), ahD = float2(h2.y, h3.y);
                        uint c_u32 = cbase_u32 + b * 40u;
                        uint2 qw = *reinterpret_cast<device const uint2*>(codes + c_u32 + 8u + sub16 * 2u);
                        uint2 hw = *reinterpret_cast<device const uint2*>(codes + c_u32 + qlane * 2u);
                        float sa_lo = sh_sa[sb_t + k_sb_lo], sa_hi = sh_sa[sb_t + k_sb_hi];
                        float sum_lo = sh_sum[sb_t + k_sb_lo], sum_hi = sh_sum[sb_t + k_sb_hi];
                        float dot_lo, dot_hi;
                        kq5_dot(qw, hw, k_sb_lo, k_sb_hi, alA, alB, alC, alD, ahA, ahB, ahC, ahD, dot_lo, dot_hi);
                        acc[0] = fma(sa_lo, fma(dl_lo, dot_lo, -ml_lo * sum_lo), acc[0]);
                        acc[0] = fma(sa_hi, fma(dl_hi, dot_hi, -ml_hi * sum_hi), acc[0]);
                        #if KQ_TWO != 0u
                        if (has1) {
                            uint4 pv1 = *reinterpret_cast<device const uint4*>(params + pbase1_u32 + b * 4u);
                            uint sc_lo1, sc_hi1, mn_lo1, mn_hi1;
                            if (KQ_SC) {
                                uint ti1 = ((row_in_tg + 1u) * SC_BLOCKS + tb) * 16u;
                                sc_lo1 = sh_sc[ti1 + k_sb_lo]; sc_hi1 = sh_sc[ti1 + k_sb_hi];
                                mn_lo1 = sh_sc[ti1 + 8u + k_sb_lo]; mn_hi1 = sh_sc[ti1 + 8u + k_sb_hi];
                            } else {
                                uint scales1 = pair < 2u ? pv1.y : (pv1.w & 0x0f0f0f0fu) | ((pv1.y >> 2u) & 0x30303030u);
                                uint mins1   = pair < 2u ? pv1.z : ((pv1.w >> 4u) & 0x0f0f0f0fu) | ((pv1.z >> 2u) & 0x30303030u);
                                uint sh1 = (pair & 1u) * 16u;
                                sc_lo1 = (scales1 >> sh1) & 63u; sc_hi1 = (scales1 >> (sh1 + 8u)) & 63u;
                                mn_lo1 = (mins1 >> sh1) & 63u; mn_hi1 = (mins1 >> (sh1 + 8u)) & 63u;
                            }
                            half2 d_dm1 = as_type<half2>(pv1.x);
                            float d1 = float(d_dm1.x), dmin1 = float(d_dm1.y);
                            float dl1_lo = d1 * float(sc_lo1), ml1_lo = (qlane == 0u) ? (dmin1 * float(mn_lo1)) : 0.0f;
                            float dl1_hi = d1 * float(sc_hi1), ml1_hi = (qlane == 0u) ? (dmin1 * float(mn_hi1)) : 0.0f;
                            uint c1_u32 = cbase1_u32 + b * 40u;
                            uint2 qw1 = *reinterpret_cast<device const uint2*>(codes + c1_u32 + 8u + sub16 * 2u);
                            uint2 hw1 = *reinterpret_cast<device const uint2*>(codes + c1_u32 + qlane * 2u);
                            kq5_dot(qw1, hw1, k_sb_lo, k_sb_hi, alA, alB, alC, alD, ahA, ahB, ahC, ahD, dot_lo, dot_hi);
                            acc1[0] = fma(sa_lo, fma(dl1_lo, dot_lo, -ml1_lo * sum_lo), acc1[0]);
                            acc1[0] = fma(sa_hi, fma(dl1_hi, dot_hi, -ml1_hi * sum_hi), acc1[0]);
                        }
                        #endif
                    } else {
#endif
                    float dl_lo = d * float(sc_lo), ml_lo = (qlane == 0u) ? (dmin * float(mn_lo)) : 0.0f;
                    float dl_hi = d * float(sc_hi), ml_hi = (qlane == 0u) ? (dmin * float(mn_hi)) : 0.0f;
                    uint sb_lo = pair * 2u, sb_hi = sb_lo + 1u;
                    uint c_u32 = cbase_u32 + b * 40u;
                    uint2 qw = *reinterpret_cast<device const uint2*>(codes + c_u32 + 8u + sub16 * 2u);
                    uint2 hw = *reinterpret_cast<device const uint2*>(codes + c_u32 + qlane * 2u);
                    uint2 w5_lo = (qw & 0x0F0F0F0Fu)        | (((hw >> sb_lo) & 0x01010101u) << 4u);
                    uint2 w5_hi = ((qw >> 4u) & 0x0F0F0F0Fu) | (((hw >> sb_hi) & 0x01010101u) << 4u);
                    float4 wl0 = float4(as_type<uchar4>(w5_lo.x)), wl1 = float4(as_type<uchar4>(w5_lo.y));
                    float4 wh0 = float4(as_type<uchar4>(w5_hi.x)), wh1 = float4(as_type<uchar4>(w5_hi.y));
                    #if SPEC_6 != 0u
                    float dl1_lo = 0.0f, ml1_lo = 0.0f, dl1_hi = 0.0f, ml1_hi = 0.0f;
                    float4 wl10 = float4(0.0f), wl11 = float4(0.0f), wh10 = float4(0.0f), wh11 = float4(0.0f);
                    if (has1) {
                        uint4 pv1 = *reinterpret_cast<device const uint4*>(params + pbase1_u32 + b * 4u);
                        half2 d_dm1 = as_type<half2>(pv1.x);
                        float d1 = float(d_dm1.x), dmin1 = float(d_dm1.y);
                        uint scales1 = pair < 2u ? pv1.y : (pv1.w & 0x0f0f0f0fu) | ((pv1.y >> 2u) & 0x30303030u);
                        uint mins1   = pair < 2u ? pv1.z : ((pv1.w >> 4u) & 0x0f0f0f0fu) | ((pv1.z >> 2u) & 0x30303030u);
                        dl1_lo = d1 * float((scales1 >> shift) & 63u); ml1_lo = (qlane == 0u) ? (dmin1 * float((mins1 >> shift) & 63u)) : 0.0f;
                        dl1_hi = d1 * float((scales1 >> (shift + 8u)) & 63u); ml1_hi = (qlane == 0u) ? (dmin1 * float((mins1 >> (shift + 8u)) & 63u)) : 0.0f;
                        uint c1_u32 = cbase1_u32 + b * 40u;
                        uint2 qw1 = *reinterpret_cast<device const uint2*>(codes + c1_u32 + 8u + sub16 * 2u);
                        uint2 hw1 = *reinterpret_cast<device const uint2*>(codes + c1_u32 + qlane * 2u);
                        uint2 w51_lo = (qw1 & 0x0F0F0F0Fu)        | (((hw1 >> sb_lo) & 0x01010101u) << 4u);
                        uint2 w51_hi = ((qw1 >> 4u) & 0x0F0F0F0Fu) | (((hw1 >> sb_hi) & 0x01010101u) << 4u);
                        wl10 = float4(as_type<uchar4>(w51_lo.x)); wl11 = float4(as_type<uchar4>(w51_lo.y));
                        wh10 = float4(as_type<uchar4>(w51_hi.x)); wh11 = float4(as_type<uchar4>(w51_hi.y));
                    }
                    #endif
                    #pragma unroll
                    for (uint m2 = 0u; m2 < M; ++m2) {
                        uint sb_t  = (m2 * tile_blks + tb) * 8u;
                        uint a2_lo = (sb_t + sb_lo) * SB_STRIDE + qlane * 4u;
                        uint a2_hi = a2_lo + SB_STRIDE;
                        float4 al0 = float4(half4(sh_af[a2_lo + 0u], sh_af[a2_lo + 1u]));
                        float4 al1 = float4(half4(sh_af[a2_lo + 2u], sh_af[a2_lo + 3u]));
                        float4 ah0 = float4(half4(sh_af[a2_hi + 0u], sh_af[a2_hi + 1u]));
                        float4 ah1 = float4(half4(sh_af[a2_hi + 2u], sh_af[a2_hi + 3u]));
                        float4 pl = fma(wl1, al1, wl0 * al0);
                        float4 ph = fma(wh1, ah1, wh0 * ah0);
                        float sa_lo = sh_sa[sb_t + sb_lo], sa_hi = sh_sa[sb_t + sb_hi];
                        float sum_lo = sh_sum[sb_t + sb_lo], sum_hi = sh_sum[sb_t + sb_hi];
                        acc[m2] = fma(sa_lo, fma(dl_lo, (pl.x + pl.y) + (pl.z + pl.w), -ml_lo * sum_lo), acc[m2]);
                        acc[m2] = fma(sa_hi, fma(dl_hi, (ph.x + ph.y) + (ph.z + ph.w), -ml_hi * sum_hi), acc[m2]);
                        #if SPEC_6 != 0u
                        if (has1) {
                            float4 pl1 = fma(wl11, al1, wl10 * al0);
                            float4 ph1 = fma(wh11, ah1, wh10 * ah0);
                            acc1[m2] = fma(sa_lo, fma(dl1_lo, (pl1.x + pl1.y) + (pl1.z + pl1.w), -ml1_lo * sum_lo), acc1[m2]);
                            acc1[m2] = fma(sa_hi, fma(dl1_hi, (ph1.x + ph1.y) + (ph1.z + ph1.w), -ml1_hi * sum_hi), acc1[m2]);
                        }
                        #endif
                    }
#if SPEC_3 == 1u
                    }
#endif
                    #else
                    uint pb = pbase + b * PB;
                    device const char* ps8 = reinterpret_cast<device const char*>(params) + pb + half128 * 8u + h16;
                    float d25 = 0.25f * float(*reinterpret_cast<device const half*>(reinterpret_cast<device const uchar*>(params) + pb + 16u));
                    float ds0 = d25 * float(ps8[0]);
                    float ds1 = d25 * float(ps8[2]);
                    float ds2 = d25 * float(ps8[4]);
                    float ds3 = d25 * float(ps8[6]);
                    uint c_u32 = cbase_u32 + b * 48u;
                    uint ql0 = codes[c_u32 + half128 * 16u + l8];
                    uint ql1 = codes[c_u32 + half128 * 16u + 8u + l8];
                    uint qhw = codes[c_u32 + 32u + half128 * 8u + l8];
                    float4 w0 = float4(as_type<char4>((((ql0 & 0x0F0F0F0Fu) << 2u) | ((qhw & 0x03030303u) << 6u)) ^ 0x80808080u));
                    float4 w1 = float4(as_type<char4>((((ql1 & 0x0F0F0F0Fu) << 2u) | (((qhw >> 2u) & 0x03030303u) << 6u)) ^ 0x80808080u));
                    float4 w2 = float4(as_type<char4>((((ql0 >> 2u) & 0x3C3C3C3Cu) | (((qhw >> 4u) & 0x03030303u) << 6u)) ^ 0x80808080u));
                    float4 w3 = float4(as_type<char4>((((ql1 >> 2u) & 0x3C3C3C3Cu) | (((qhw >> 6u) & 0x03030303u) << 6u)) ^ 0x80808080u));
                    uint sb_base = half128 * 4u;
                    #if KQ_TWO != 0u
                    float ds1_0 = 0.0f, ds1_1 = 0.0f, ds1_2 = 0.0f, ds1_3 = 0.0f;
                    float4 w10 = float4(0.0f), w11 = float4(0.0f), w12 = float4(0.0f), w13 = float4(0.0f);
                    if (has1) {
                        uint pb1 = pbase1 + b * PB;
                        device const char* ps8_1 = reinterpret_cast<device const char*>(params) + pb1 + half128 * 8u + h16;
                        float d25_1 = 0.25f * float(*reinterpret_cast<device const half*>(reinterpret_cast<device const uchar*>(params) + pb1 + 16u));
                        ds1_0 = d25_1 * float(ps8_1[0]);
                        ds1_1 = d25_1 * float(ps8_1[2]);
                        ds1_2 = d25_1 * float(ps8_1[4]);
                        ds1_3 = d25_1 * float(ps8_1[6]);
                        uint c1_u32 = cbase1_u32 + b * 48u;
                        uint ql10 = codes[c1_u32 + half128 * 16u + l8];
                        uint ql11 = codes[c1_u32 + half128 * 16u + 8u + l8];
                        uint qhw1 = codes[c1_u32 + 32u + half128 * 8u + l8];
                        w10 = float4(as_type<char4>((((ql10 & 0x0F0F0F0Fu) << 2u) | ((qhw1 & 0x03030303u) << 6u)) ^ 0x80808080u));
                        w11 = float4(as_type<char4>((((ql11 & 0x0F0F0F0Fu) << 2u) | (((qhw1 >> 2u) & 0x03030303u) << 6u)) ^ 0x80808080u));
                        w12 = float4(as_type<char4>((((ql10 >> 2u) & 0x3C3C3C3Cu) | (((qhw1 >> 4u) & 0x03030303u) << 6u)) ^ 0x80808080u));
                        w13 = float4(as_type<char4>((((ql11 >> 2u) & 0x3C3C3C3Cu) | (((qhw1 >> 6u) & 0x03030303u) << 6u)) ^ 0x80808080u));
                    }
                    #endif
                    #pragma unroll
                    for (uint m2 = 0u; m2 < M; ++m2) {
                        uint sc_idx = (m2 * tile_blks + tb) * 8u + sb_base;
                        uint a2_0   = sc_idx * SB_STRIDE + l8 * 2u;
                        float4 a0 = float4(half4(sh_af[a2_0 + 0u],                sh_af[a2_0 + 1u]));
                        float4 a1 = float4(half4(sh_af[a2_0 + SB_STRIDE + 0u],    sh_af[a2_0 + SB_STRIDE + 1u]));
                        float4 a2 = float4(half4(sh_af[a2_0 + 2u*SB_STRIDE + 0u], sh_af[a2_0 + 2u*SB_STRIDE + 1u]));
                        float4 a3 = float4(half4(sh_af[a2_0 + 3u*SB_STRIDE + 0u], sh_af[a2_0 + 3u*SB_STRIDE + 1u]));
                        float sa0 = sh_sa[sc_idx + 0u], sa1 = sh_sa[sc_idx + 1u], sa2 = sh_sa[sc_idx + 2u], sa3 = sh_sa[sc_idx + 3u];
                        acc[m2] = fma(sa0 * ds0, dot(w0, a0), acc[m2]);
                        acc[m2] = fma(sa1 * ds1, dot(w1, a1), acc[m2]);
                        acc[m2] = fma(sa2 * ds2, dot(w2, a2), acc[m2]);
                        acc[m2] = fma(sa3 * ds3, dot(w3, a3), acc[m2]);
                        #if KQ_TWO != 0u
                        if (has1) {
                            acc1[m2] = fma(sa0 * ds1_0, dot(w10, a0), acc1[m2]);
                            acc1[m2] = fma(sa1 * ds1_1, dot(w11, a1), acc1[m2]);
                            acc1[m2] = fma(sa2 * ds1_2, dot(w12, a2), acc1[m2]);
                            acc1[m2] = fma(sa3 * ds1_3, dot(w13, a3), acc1[m2]);
                        }
                        #endif
                    }
                    #endif
                }
            }
            #endif
        }
        if (k_tile + TILE_K < nb) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#if SPEC_0 == 7u && SPEC_5 == 1u
    #pragma unroll
    for (uint m2 = 0u; m2 < M; ++m2) {
        float v = acc[m2];
        v += simd_shuffle_xor(v, 8u);
        v += simd_shuffle_xor(v, 4u);
        v += simd_shuffle_xor(v, 2u);
        v += simd_shuffle_xor(v, 1u);
        acc[m2] = v;
    }
    if (!row_valid) return;
    if (sub16 == 0u) {
        if (CONTIG != 0u) {
            for (uint m2 = 0u; m2 < M; ++m2) o0[m2 * pc.n_rows + row] = acc[m2];
        } else {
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
    return;
#else
    if (!row_valid) return;
#endif
#else
    uint ib = lane & 7u;
    uint lb = lane >> 3u;
    uint cbase = row * pc.n_blocks * CB;
    uint pbase = row * pc.n_blocks * PB;
    for (uint it = 0u; it < (pc.n_blocks + 3u) / 4u; ++it) {
        uint b = it * 4u + lb;
        if (b < pc.n_blocks) {
            uint cb = cbase + b * CB;
            uint pb = pbase + b * PB;
            uint ao = (b * 256u + ib * 32u) >> 2u;
            float sag[M];
            for (uint m = 0u; m < M; ++m) sag[m] = asc[m * ABs + b * 8u + ib];

#if SPEC_0 == 2u
            float d = h16_at(params, pb + 16u), dmin = h16_at(params, pb + 18u);
            uint sc0 = p8(params, pb + ib * 2u), sc1 = p8(params, pb + ib * 2u + 1u);
            float dl0 = d * float(sc0 & 15u), ml0 = dmin * float(sc0 >> 4u);
            float dl1 = d * float(sc1 & 15u), ml1 = dmin * float(sc1 >> 4u);
            uint qo = (cb + (ib >> 2u) * 32u) >> 2u, sh = (ib & 3u) * 2u;
            float da[M], db[M], sa0[M], sa1[M];
            for (uint m2 = 0u; m2 < M; ++m2) { da[m2] = 0.0f; db[m2] = 0.0f; sa0[m2] = 0.0f; sa1[m2] = 0.0f; }
            for (uint j = 0u; j < 4u; ++j) {
                uint w0 = (codes[qo + j] >> sh) & 0x03030303u, w1 = (codes[qo + 4u + j] >> sh) & 0x03030303u;
                for (uint m2 = 0u; m2 < M; ++m2) {
                    int a0 = act[m2 * AB + ao + j], a1 = act[m2 * AB + ao + 4u + j];
                    da[m2] += dot4_u8_i8(w0, a0); db[m2] += dot4_u8_i8(w1, a1);
                    sa0[m2] += sum4_i8(a0);       sa1[m2] += sum4_i8(a1);
                }
            }
            for (uint m2 = 0u; m2 < M; ++m2) acc[m2] += sag[m2] * ((dl0 * da[m2] - ml0 * sa0[m2]) + (dl1 * db[m2] - ml1 * sa1[m2]));
#else
            float d = h16_at(params, pb + 12u);
            uint a0 = p8(params, pb) | (p8(params, pb + 1u) << 8u) | (p8(params, pb + 2u) << 16u) | (p8(params, pb + 3u) << 24u);
            uint a1 = p8(params, pb + 4u) | (p8(params, pb + 5u) << 8u) | (p8(params, pb + 6u) << 16u) | (p8(params, pb + 7u) << 24u);
            uint tm = p8(params, pb + 8u) | (p8(params, pb + 9u) << 8u) | (p8(params, pb + 10u) << 16u) | (p8(params, pb + 11u) << 24u);
            uint x0 = (a0 & 0x0F0F0F0Fu) | ((tm & 0x03030303u) << 4u);
            uint x1 = (a1 & 0x0F0F0F0Fu) | (((tm >> 2u) & 0x03030303u) << 4u);
            uint x2 = ((a0 >> 4u) & 0x0F0F0F0Fu) | (((tm >> 4u) & 0x03030303u) << 4u);
            uint x3 = ((a1 >> 4u) & 0x0F0F0F0Fu) | (((tm >> 6u) & 0x03030303u) << 4u);
            uint g0 = ib * 2u, g1 = ib * 2u + 1u;
            uint xv0 = (g0 < 4u) ? x0 : (g0 < 8u) ? x1 : (g0 < 12u) ? x2 : x3;
            uint xv1 = (g1 < 4u) ? x0 : (g1 < 8u) ? x1 : (g1 < 12u) ? x2 : x3;
            float dl0 = d * (pi8f((xv0 >> (8u * (g0 & 3u))) & 0xFFu) - 32.0f);
            float dl1 = d * (pi8f((xv1 >> (8u * (g1 & 3u))) & 0xFFu) - 32.0f);
            float d20[M], d2h[M], db0[M], dbh[M], as0[M], ash[M];
            uint sh0 = 2u * ((g0 & 7u) >> 1u), shh = 2u * ((g1 & 7u) >> 1u);
            for (uint m2 = 0u; m2 < M; ++m2) { d20[m2] = 0.0f; d2h[m2] = 0.0f; db0[m2] = 0.0f; dbh[m2] = 0.0f; as0[m2] = 0.0f; ash[m2] = 0.0f; }
            for (uint j = 0u; j < 4u; ++j) {
                uint q0 = (codes[(cb >> 2u) + 8u + 8u * (g0 >> 3u) + 4u * (g0 & 1u) + j] >> sh0) & 0x03030303u;
                uint qh = (codes[(cb >> 2u) + 8u + 8u * (g1 >> 3u) + 4u * (g1 & 1u) + j] >> shh) & 0x03030303u;
                uint h0 = (codes[(cb >> 2u) + 4u * (g0 & 1u) + j] >> (g0 >> 1u)) & 0x01010101u;
                uint hh = (codes[(cb >> 2u) + 4u * (g1 & 1u) + j] >> (g1 >> 1u)) & 0x01010101u;
                for (uint m2 = 0u; m2 < M; ++m2) {
                    uint am = m2 * AB + ao;
                    int a_lo = act[am + j], a_hi = act[am + 4u + j];
                    d20[m2] += dot4_u8_i8(q0, a_lo); d2h[m2] += dot4_u8_i8(qh, a_hi);
                    db0[m2] += dot4_u8_i8(h0, a_lo); dbh[m2] += dot4_u8_i8(hh, a_hi);
                    as0[m2] += sum4_i8(a_lo);        ash[m2] += sum4_i8(a_hi);
                }
            }
            for (uint m2 = 0u; m2 < M; ++m2) {
                acc[m2] += sag[m2] * dl0 * (d20[m2] - 4.0f * as0[m2] + 4.0f * db0[m2]);
                acc[m2] += sag[m2] * dl1 * (d2h[m2] - 4.0f * ash[m2] + 4.0f * dbh[m2]);
            }
#endif
        }
    }
#endif

    #pragma unroll
    for (uint m2 = 0u; m2 < M; ++m2) {
        acc[m2] = simd_sum(acc[m2]);
#if KQ_TWO != 0u
        if (has1) { acc1[m2] = simd_sum(acc1[m2]); }
#endif
    }
    if (lane == 0u) {
        if (CONTIG != 0u) {
            for (uint m2 = 0u; m2 < M; ++m2) {
                o0[m2 * pc.n_rows + row] = acc[m2];
#if KQ_TWO != 0u
                if (has1) { o0[m2 * pc.n_rows + row + 1u] = acc1[m2]; }
#endif
            }
        } else {
            o0[row] = acc[0];
            if (M > 1u) o1[row] = acc[min(1u, M - 1u)];
            if (M > 2u) o2[row] = acc[min(2u, M - 1u)];
            if (M > 3u) o3[row] = acc[min(3u, M - 1u)];
            if (M > 4u) o4[row] = acc[min(4u, M - 1u)];
            if (M > 5u) o5[row] = acc[min(5u, M - 1u)];
            if (M > 6u) o6[row] = acc[min(6u, M - 1u)];
            if (M > 7u) o7[row] = acc[min(7u, M - 1u)];
#if KQ_TWO != 0u
            if (has1) {
                o0[row + 1u] = acc1[0];
                if (M > 1u) o1[row + 1u] = acc1[min(1u, M - 1u)];
                if (M > 2u) o2[row + 1u] = acc1[min(2u, M - 1u)];
                if (M > 3u) o3[row + 1u] = acc1[min(3u, M - 1u)];
                if (M > 4u) o4[row + 1u] = acc1[min(4u, M - 1u)];
                if (M > 5u) o5[row + 1u] = acc1[min(5u, M - 1u)];
                if (M > 6u) o6[row + 1u] = acc1[min(6u, M - 1u)];
                if (M > 7u) o7[row + 1u] = acc1[min(7u, M - 1u)];
            }
#endif
        }
    }
}
