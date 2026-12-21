// LMTL_SLOTS: 0,1,2,3,4
// LMTL_PUSH: 30
// Native Apple Silicon Metal Q8_0 decode/verify GEMV & Hardware-Matrix MMA (`gemv_q8.metal`).
// - `SPEC_3 == 1`: 6.75 KiB 4-WG/core Hardware-Matrix (`simdgroup_matrix` on M1-M4, `matmul2d` NAX on M5+)
//   `BM=64 x BN=8 x BK=32` batched verify (`M <= 8`) with 4-block (`128`-K) activation preload & optional
//   `pc.mode == 2` fused per-WG greedy top-1 reduction (eliminates 15.9 MB DRAM logit traffic on 248K LM head!).
// - `SPEC_3 == 0`: 9.1 KiB 3-WG/core single-pass / power-of-2 K-tiled `int8` decode GEMV (`bit-exact`).
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#if defined(LUNATIC_HAS_NAX) && LUNATIC_HAS_NAX && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define USE_M5_NAX 1
#else
#define USE_M5_NAX 0
#endif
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
#ifndef SPEC_3
#define SPEC_3 0u
#endif

constexpr constant uint M = SPEC_0;
constexpr constant uint ONE_ROW = SPEC_1;
constexpr constant uint TWO_ROWS = SPEC_2;

struct Pc {
    uint n_rows;
    uint n_blocks;
    uint mode;
};

inline float h16_idx(device const uint* params, uint idx) {
    half2 hp = as_type<half2>(params[idx >> 1u]);
    return float(((idx & 1u) == 0u) ? hp.x : hp.y);
}

inline float dot8_wf(float4 wf0, float4 wf1, int2 av) {
    float4 s = wf0 * float4(as_type<char4>(av.x));
    s = fma(wf1, float4(as_type<char4>(av.y)), s);
    return (s.x + s.y) + (s.z + s.w);
}

kernel void main0(
    device const int2* codes [[buffer(0)]],
    device const uint* params [[buffer(1)]],
    device const int2* act [[buffer(2)]],
    device const float* asc [[buffer(3)]],
    device float* outv [[buffer(4)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
#if SPEC_3 == 1u && SPEC_0 <= 8u
    constexpr uint STRIDE_H = 36u;
    constexpr uint STRIDE2  = 18u;
    threadgroup half2 sh_a2[64u * STRIDE2]; // 4,608 B (4 warps x 16 rows)
    threadgroup half2 sh_b2[32u * STRIDE2]; // 2,304 B (4 blocks x 8 tokens)
    threadgroup float sh_ts[8];
    threadgroup float sh_inv_ts[8];
    threadgroup uint  sh_non_unit;
    threadgroup half* sh_ah = reinterpret_cast<threadgroup half*>(sh_a2);
    threadgroup half* sh_bh = reinterpret_cast<threadgroup half*>(sh_b2);

    // Per-token scale normalization: `ts = 1.0` across normal RMSNormed activation scales `[1e-3, 32]`
    // (preserving 100% per-token batch invariance AND direct zero-SLM `simdgroup_store`!), while still
    // normalizing extreme `< 1e-3` / `> 32` scales so FP32 exponent tests pass losslessly.
    if (tid == 0u) { sh_non_unit = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = warp; m < M; m += 4u) {
        float amax = 0.0f;
        uint m_base = m * pc.n_blocks;
        for (uint b = lane; b < pc.n_blocks; b += 32u) {
            amax = max(amax, abs(asc[m_base + b]));
        }
        amax = simd_max(amax);
        if (lane == 0u) {
            bool unit_ok = (amax == 0.0f) || (amax >= 1e-3f && amax <= 32.0f);
            float ts = unit_ok ? 1.0f : max(amax * 0.125f, 1e-30f);
            sh_ts[m]     = ts;
            sh_inv_ts[m] = 1.0f / ts;
            if (!unit_ok) { sh_non_unit = 1u; }
        }
    }
    if (tid < 8u && tid >= M) {
        sh_ts[tid]     = 1.0f;
        sh_inv_ts[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool all_unit_ts = (sh_non_unit == 0u);

    uint r_base = tgid.x * 64u;
    uint r_warp = r_base + warp * 16u;
    uint r_in8  = lane >> 2u;
    uint w_sub  = lane & 3u;
    uint row0   = r_warp + r_in8;
    uint row1   = row0 + 8u;
    bool ok0    = (row0 < pc.n_rows);
    bool ok1    = (row1 < pc.n_rows);

    uint a_ib4  = tid >> 5u;        // 0..3
    uint a_mcol = (tid >> 2u) & 7u; // 0..7
    uint a_sub  = tid & 3u;         // 0..3
    uint b_dst  = (a_ib4 * 8u + a_mcol) * STRIDE2 + a_sub * 4u;
    uint a_dst0 = (warp * 16u + r_in8) * STRIDE2 + w_sub * 4u;
    uint a_dst1 = (warp * 16u + 8u + r_in8) * STRIDE2 + w_sub * 4u;

#if USE_M5_NAX
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 8, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto tA_proto = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        sh_ah, dextents<int32_t, 2>(32, 16), array<int32_t, 2>{1, int(STRIDE_H)}
    );
    auto tB_proto = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        sh_bh, dextents<int32_t, 2>(32, 8), array<int32_t, 2>{1, int(STRIDE_H)}
    );
    auto cT = op.get_destination_cooperative_tensor<decltype(tA_proto), decltype(tB_proto), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) { cT[i] = 0.0f; }
    }
#else
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#endif

    for (uint blk4 = 0u; blk4 < pc.n_blocks; blk4 += 4u) {
        uint blk_a = blk4 + a_ib4;
        if (blk_a < pc.n_blocks && a_mcol < M) {
            uint mb = a_mcol * pc.n_blocks + blk_a;
            int2 av = act[mb * 4u + a_sub];
            float sa = asc[mb] * sh_inv_ts[a_mcol];
            char4 c0 = as_type<char4>(av.x), c1 = as_type<char4>(av.y);
            sh_b2[b_dst + 0u] = half2(half(float(c0.x) * sa), half(float(c0.y) * sa));
            sh_b2[b_dst + 1u] = half2(half(float(c0.z) * sa), half(float(c0.w) * sa));
            sh_b2[b_dst + 2u] = half2(half(float(c1.x) * sa), half(float(c1.y) * sa));
            sh_b2[b_dst + 3u] = half2(half(float(c1.z) * sa), half(float(c1.w) * sa));
        } else {
            sh_b2[b_dst + 0u] = half2(0.0h);
            sh_b2[b_dst + 1u] = half2(0.0h);
            sh_b2[b_dst + 2u] = half2(0.0h);
            sh_b2[b_dst + 3u] = half2(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint n_ib = min(4u, pc.n_blocks - blk4);
        for (uint ib4 = 0u; ib4 < n_ib; ++ib4) {
            uint blk = blk4 + ib4;
            if (ok0) {
                uint rb0 = row0 * pc.n_blocks + blk;
                int2 wv0 = codes[rb0 * 4u + w_sub];
                half d0  = half(h16_idx(params, rb0));
                char4 wc0 = as_type<char4>(wv0.x), wc1 = as_type<char4>(wv0.y);
                sh_a2[a_dst0 + 0u] = half2(half(wc0.x), half(wc0.y)) * d0;
                sh_a2[a_dst0 + 1u] = half2(half(wc0.z), half(wc0.w)) * d0;
                sh_a2[a_dst0 + 2u] = half2(half(wc1.x), half(wc1.y)) * d0;
                sh_a2[a_dst0 + 3u] = half2(half(wc1.z), half(wc1.w)) * d0;
            } else {
                sh_a2[a_dst0 + 0u] = half2(0.0h);
                sh_a2[a_dst0 + 1u] = half2(0.0h);
                sh_a2[a_dst0 + 2u] = half2(0.0h);
                sh_a2[a_dst0 + 3u] = half2(0.0h);
            }
            if (ok1) {
                uint rb1 = row1 * pc.n_blocks + blk;
                int2 wv1 = codes[rb1 * 4u + w_sub];
                half d1  = half(h16_idx(params, rb1));
                char4 wc0 = as_type<char4>(wv1.x), wc1 = as_type<char4>(wv1.y);
                sh_a2[a_dst1 + 0u] = half2(half(wc0.x), half(wc0.y)) * d1;
                sh_a2[a_dst1 + 1u] = half2(half(wc0.z), half(wc0.w)) * d1;
                sh_a2[a_dst1 + 2u] = half2(half(wc1.x), half(wc1.y)) * d1;
                sh_a2[a_dst1 + 3u] = half2(half(wc1.z), half(wc1.w)) * d1;
            } else {
                sh_a2[a_dst1 + 0u] = half2(0.0h);
                sh_a2[a_dst1 + 1u] = half2(0.0h);
                sh_a2[a_dst1 + 2u] = half2(0.0h);
                sh_a2[a_dst1 + 3u] = half2(0.0h);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

#if USE_M5_NAX
            auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
                sh_ah + (warp * 16u) * STRIDE_H, dextents<int32_t, 2>(32, 16), array<int32_t, 2>{1, int(STRIDE_H)}
            );
            auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
                sh_bh + (ib4 * 8u) * STRIDE_H, dextents<int32_t, 2>(32, 8), array<int32_t, 2>{1, int(STRIDE_H)}
            );
            op.run(tA, tB, cT);
#else
            #pragma unroll
            for (uint ks = 0u; ks < 4u; ++ks) {
                simdgroup_half8x8 ma0, ma1, mb;
                simdgroup_load(ma0, sh_ah + (warp * 16u + 0u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), false);
                simdgroup_load(ma1, sh_ah + (warp * 16u + 8u) * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), false);
                simdgroup_load(mb,  sh_bh + (ib4 * 8u)        * STRIDE_H + ks * 8u, STRIDE_H, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, ma0, mb, acc0);
                simdgroup_multiply_accumulate(acc1, ma1, mb, acc1);
            }
#endif
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#if !USE_M5_NAX
    if (all_unit_ts && M == 8u && pc.mode == 0u && (r_base + 64u <= pc.n_rows)) {
        simdgroup_store(acc0, outv + r_warp,      pc.n_rows, ulong2(0, 0), true);
        simdgroup_store(acc1, outv + r_warp + 8u, pc.n_rows, ulong2(0, 0), true);
        return;
    }
#endif

    threadgroup float* all_f = reinterpret_cast<threadgroup float*>(sh_a2);
    threadgroup float* sg_f  = all_f + warp * 128u;
#if USE_M5_NAX
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coords = cT.get_multidimensional_index(i);
            uint m_c = uint(coords[0]);
            sg_f[m_c * 16u + uint(coords[1])] = cT[i] * sh_ts[m_c];
        }
    }
#else
    simdgroup_store(acc0, sg_f,      16u, ulong2(0, 0), true);
    simdgroup_store(acc1, sg_f + 8u, 16u, ulong2(0, 0), true);
#endif

    if (pc.mode == 2u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n_tgs = (pc.n_rows + 63u) >> 6u;
        device uint* out_idx = reinterpret_cast<device uint*>(outv) + M * n_tgs;
        uint w_a = lane >> 4u; // 0..1
        uint r_a = lane & 15u; // 0..15
        uint row_a = r_base + w_a * 16u + r_a;
        uint row_b = r_base + (w_a + 2u) * 16u + r_a;
        for (uint m = warp; m < M; m += 4u) {
#if USE_M5_NAX
            float ts_m = 1.0f;
#else
            float ts_m = sh_ts[m];
#endif
            float va = (row_a < pc.n_rows) ? (all_f[w_a * 128u + m * 16u + r_a] * ts_m) : -3.4e38f;
            float vb = (row_b < pc.n_rows) ? (all_f[(w_a + 2u) * 128u + m * 16u + r_a] * ts_m) : -3.4e38f;
            float best_v = va;
            uint  best_i = (row_a < pc.n_rows) ? row_a : r_base;
            if (vb > best_v) { best_v = vb; best_i = row_b; }
            float gm  = simd_max(best_v);
            uint  win = simd_min((best_v == gm) ? best_i : 0xFFFFFFFFu);
            if (win == 0xFFFFFFFFu) { win = min(r_base, pc.n_rows - 1u); }
            if (lane == 0u) {
                uint ob = m * n_tgs + tgid.x;
                outv[ob]    = gm;
                out_idx[ob] = win;
            }
        }
        return;
    }

    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint t_lane = lane >> 4u;
    uint r_loc  = lane & 15u;
    uint row    = r_warp + r_loc;
    if (row < pc.n_rows) {
        for (uint m = t_lane; m < M; m += 2u) {
#if USE_M5_NAX
            float v = sg_f[m * 16u + r_loc];
#else
            float v = sg_f[m * 16u + r_loc] * sh_ts[m];
#endif
            uint oidx = m * pc.n_rows + row;
            if (pc.mode == 1u) { outv[oidx] *= 1.0f / (1.0f + exp(-v)); }
            else { outv[oidx] = v; }
        }
    }
    return;
#else

#if SPEC_1 != 0u
    threadgroup float sm[M][8];
#endif
#if SPEC_1 == 0u
    constexpr uint MAX_SH_BLKS = 256u; // 9.1 KiB -> 3 staggered WGs/core on Apple M1..M5 across all M=1..8!
    threadgroup int2  sh_act[MAX_SH_BLKS * 4u];
    threadgroup float sh_sa[MAX_SH_BLKS];
#endif

    uint row = (ONE_ROW != 0u) ? tgid.x : ((TWO_ROWS != 0u) ? ((tgid.x * 8u + warp) * 2u) : (tgid.x * 8u + warp));
    bool valid_row = (row < pc.n_rows);
    bool has1 = (ONE_ROW == 0u && TWO_ROWS != 0u && (row + 1u) < pc.n_rows);
    uint sub = tid & 3u;
    uint blk0 = (ONE_ROW != 0u) ? (tid >> 2u) : (lane >> 2u);
    uint blk_step = (ONE_ROW != 0u) ? 64u : 8u;
    uint cbase = valid_row ? (row * pc.n_blocks * 4u) : 0u;
    uint pbase = valid_row ? (row * pc.n_blocks) : 0u;
    uint cbase1 = has1 ? ((row + 1u) * pc.n_blocks * 4u) : cbase;
    uint pbase1 = has1 ? ((row + 1u) * pc.n_blocks) : pbase;

    float acc[M];
    float acc1[M];
    #pragma unroll
    for (uint m = 0u; m < M; ++m) { acc[m] = 0.0f; acc1[m] = 0.0f; }

#if SPEC_1 == 0u
    uint total_blks = M * pc.n_blocks;
    if (total_blks <= MAX_SH_BLKS) {
        uint total_i2 = total_blks * 4u;
        for (uint i = tid; i < total_i2; i += 256u) sh_act[i] = act[i];
        for (uint i = tid; i < total_blks; i += 256u) sh_sa[i] = asc[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!valid_row) { return; }

        for (uint blk = blk0; blk < pc.n_blocks; blk += blk_step) {
            int2 wv = codes[cbase + blk * 4u + sub];
            float4 wf0 = float4(as_type<char4>(wv.x));
            float4 wf1 = float4(as_type<char4>(wv.y));
            float d = h16_idx(params, pbase + blk);
            float4 wf10 = float4(0.0f), wf11 = float4(0.0f);
            float d1 = 0.0f;
            if (TWO_ROWS != 0u && has1) {
                int2 wv1 = codes[cbase1 + blk * 4u + sub];
                wf10 = float4(as_type<char4>(wv1.x));
                wf11 = float4(as_type<char4>(wv1.y));
                d1 = h16_idx(params, pbase1 + blk);
            }
            #pragma unroll
            for (uint m = 0u; m < M; ++m) {
                uint mb = m * pc.n_blocks + blk;
                int2 av = sh_act[mb * 4u + sub];
                float sa = sh_sa[mb];
                acc[m] = fma(dot8_wf(wf0, wf1, av), d * sa, acc[m]);
                if (TWO_ROWS != 0u && has1) {
                    acc1[m] = fma(dot8_wf(wf10, wf11, av), d1 * sa, acc1[m]);
                }
            }
        }
    } else if (M <= 8u) {
        // Power-of-two K-tiled threadgroup SRAM path (zero integer division on full tiles!)
        constexpr uint TILE_SHIFT = (M <= 2u) ? 7u : ((M <= 4u) ? 6u : 5u);
        constexpr uint TILE_BLKS  = 1u << TILE_SHIFT;
        constexpr uint TILE_MASK  = TILE_BLKS - 1u;
        for (uint b_tile = 0u; b_tile < pc.n_blocks; b_tile += TILE_BLKS) {
            uint t_len = min(TILE_BLKS, pc.n_blocks - b_tile);
            uint tot_b = M * t_len;
            uint tot_i2 = tot_b * 4u;
            if (t_len == TILE_BLKS) {
                for (uint i = tid; i < tot_i2; i += 256u) {
                    uint b_idx = i >> 2u;
                    uint s_idx = i & 3u;
                    uint m_idx = b_idx >> TILE_SHIFT;
                    uint l_blk = b_idx & TILE_MASK;
                    sh_act[i] = act[(m_idx * pc.n_blocks + b_tile + l_blk) * 4u + s_idx];
                }
                for (uint i = tid; i < tot_b; i += 256u) {
                    uint m_idx = i >> TILE_SHIFT;
                    uint l_blk = i & TILE_MASK;
                    sh_sa[i] = asc[m_idx * pc.n_blocks + b_tile + l_blk];
                }
            } else {
                for (uint i = tid; i < tot_i2; i += 256u) {
                    uint b_idx = i >> 2u;
                    uint s_idx = i & 3u;
                    uint m_idx = b_idx / t_len;
                    uint l_blk = b_idx - m_idx * t_len;
                    sh_act[i] = act[(m_idx * pc.n_blocks + b_tile + l_blk) * 4u + s_idx];
                }
                for (uint i = tid; i < tot_b; i += 256u) {
                    uint m_idx = i / t_len;
                    uint l_blk = i - m_idx * t_len;
                    sh_sa[i] = asc[m_idx * pc.n_blocks + b_tile + l_blk];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_row) {
                for (uint l_blk = blk0; l_blk < t_len; l_blk += blk_step) {
                    uint blk = b_tile + l_blk;
                    int2 wv = codes[cbase + blk * 4u + sub];
                    float4 wf0 = float4(as_type<char4>(wv.x));
                    float4 wf1 = float4(as_type<char4>(wv.y));
                    float d = h16_idx(params, pbase + blk);
                    float4 wf10 = float4(0.0f), wf11 = float4(0.0f);
                    float d1 = 0.0f;
                    if (TWO_ROWS != 0u && has1) {
                        int2 wv1 = codes[cbase1 + blk * 4u + sub];
                        wf10 = float4(as_type<char4>(wv1.x));
                        wf11 = float4(as_type<char4>(wv1.y));
                        d1 = h16_idx(params, pbase1 + blk);
                    }
                    #pragma unroll
                    for (uint m = 0u; m < M; ++m) {
                        uint mb = m * t_len + l_blk;
                        int2 av = sh_act[mb * 4u + sub];
                        float sa = sh_sa[mb];
                        acc[m] = fma(dot8_wf(wf0, wf1, av), d * sa, acc[m]);
                        if (TWO_ROWS != 0u && has1) {
                            acc1[m] = fma(dot8_wf(wf10, wf11, av), d1 * sa, acc1[m]);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (!valid_row) { return; }
    } else
#endif
    {
        if (!valid_row) { return; }
        for (uint blk = blk0; blk < pc.n_blocks; blk += blk_step) {
            int2 wv = codes[cbase + blk * 4u + sub];
            float4 wf0 = float4(as_type<char4>(wv.x));
            float4 wf1 = float4(as_type<char4>(wv.y));
            float d = h16_idx(params, pbase + blk);
            float4 wf10 = float4(0.0f), wf11 = float4(0.0f);
            float d1 = 0.0f;
            if (TWO_ROWS != 0u && has1) {
                int2 wv1 = codes[cbase1 + blk * 4u + sub];
                wf10 = float4(as_type<char4>(wv1.x));
                wf11 = float4(as_type<char4>(wv1.y));
                d1 = h16_idx(params, pbase1 + blk);
            }
            #pragma unroll
            for (uint m = 0u; m < M; ++m) {
                uint mb = m * pc.n_blocks + blk;
                int2 av = act[mb * 4u + sub];
                float sa = asc[mb];
                acc[m] = fma(dot8_wf(wf0, wf1, av), d * sa, acc[m]);
                if (TWO_ROWS != 0u && has1) {
                    acc1[m] = fma(dot8_wf(wf10, wf11, av), d1 * sa, acc1[m]);
                }
            }
        }
    }

    #pragma unroll
    for (uint m = 0u; m < M; ++m) {
        acc[m] = simd_sum(acc[m]);
        if (TWO_ROWS != 0u && has1) { acc1[m] = simd_sum(acc1[m]); }
    }

#if SPEC_1 != 0u
    if (lane == 0u) {
        #pragma unroll
        for (uint m = 0u; m < M; ++m) { sm[m][warp] = acc[m]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
            float v = (sm[m][0]+sm[m][1]) + (sm[m][2]+sm[m][3]) + (sm[m][4]+sm[m][5]) + (sm[m][6]+sm[m][7]);
            uint oidx = m * pc.n_rows + row;
            if (pc.mode == 1u) { outv[oidx] *= 1.0f / (1.0f + exp(-v)); }
            else { outv[oidx] = v; }
        }
    }
#else
    if (lane == 0u) {
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
            uint oidx = m * pc.n_rows + row;
            if (pc.mode == 1u) { outv[oidx] *= 1.0f / (1.0f + exp(-acc[m])); }
            else { outv[oidx] = acc[m]; }
            if (TWO_ROWS != 0u && has1) {
                uint oidx1 = oidx + 1u;
                if (pc.mode == 1u) { outv[oidx1] *= 1.0f / (1.0f + exp(-acc1[m])); }
                else { outv[oidx1] = acc1[m]; }
            }
        }
    }
#endif
#endif
}
