// LMTL_SLOTS: 0,1,2,3,4
// LMTL_PUSH: 30
// Native Apple Silicon Metal Q8_0 decode/verify GEMV (`gemv_q8.metal`).
// Caches up to 8 KiB of packed `int2` activations + 1 KiB of scales (`M * n_blocks <= 256`,
// covering M=1..4 @ K=2048, M=1..2 @ K=4096, and M=1 @ K=8192 Hyper-Connections!) in 9.1 KiB
// threadgroup SRAM (3 staggered WGs/core on Apple M4!).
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

inline float dot8_i8(int2 wv, int2 av) {
    char4 w0 = as_type<char4>(wv.x), w1 = as_type<char4>(wv.y);
    char4 a0 = as_type<char4>(av.x), a1 = as_type<char4>(av.y);
    float4 s = float4(w0) * float4(a0);
    s = fma(float4(w1), float4(a1), s);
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
    constexpr uint MAX_SH_BLKS = (M >= 2u) ? 512u : 256u; // M==1: 9.1 KiB (3 WGs/core); M>=2: 18.1 KiB (caches M=2 @ K=8192 HC!)
    threadgroup float sm[4][8];
    threadgroup int2  sh_act[MAX_SH_BLKS * 4u];
    threadgroup float sh_sa[MAX_SH_BLKS];

    uint total_blks = M * pc.n_blocks;
    bool use_sh = (ONE_ROW == 0u) && (total_blks <= MAX_SH_BLKS);
    if (use_sh) {
        uint total_i2 = total_blks * 4u;
        for (uint i = tid; i < total_i2; i += 256u) {
            sh_act[i] = act[i];
        }
        for (uint i = tid; i < total_blks; i += 256u) {
            sh_sa[i] = asc[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint sub = tid & 3u;
    uint blk0 = (ONE_ROW != 0u) ? (tid >> 2u) : (lane >> 2u);
    uint blk_step = (ONE_ROW != 0u) ? 64u : 8u;

    if (M > 1u && TWO_ROWS != 0u) {
        uint row0 = (tgid.x * 8u + warp) * 2u;
        if (row0 >= pc.n_rows) { return; }
        uint row1 = row0 + 1u;
        bool has1 = row1 < pc.n_rows;
        uint cbase0 = row0 * pc.n_blocks * 4u;
        uint cbase1 = row1 * pc.n_blocks * 4u;
        uint pbase0 = row0 * pc.n_blocks;
        uint pbase1 = row1 * pc.n_blocks;
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (use_sh) {
            for (uint blk = blk0; blk < pc.n_blocks; blk += blk_step) {
                int2 wv0 = codes[cbase0 + blk * 4u + sub];
                int2 wv1 = codes[cbase1 + blk * 4u + sub];
                float d0 = h16_idx(params, pbase0 + blk);
                float d1 = h16_idx(params, pbase1 + blk);
                int2 av0 = sh_act[blk * 4u + sub];
                float sa0 = sh_sa[blk];
                acc0[0] = fma(dot8_i8(wv0, av0), d0 * sa0, acc0[0]);
                acc1[0] = fma(dot8_i8(wv1, av0), d1 * sa0, acc1[0]);
                if (M > 1u) {
                    uint mb = pc.n_blocks + blk;
                    int2 av1 = sh_act[mb * 4u + sub];
                    float sa1 = sh_sa[mb];
                    acc0[1] = fma(dot8_i8(wv0, av1), d0 * sa1, acc0[1]);
                    acc1[1] = fma(dot8_i8(wv1, av1), d1 * sa1, acc1[1]);
                }
                if (M > 2u) {
                    uint mb = 2u * pc.n_blocks + blk;
                    int2 av2 = sh_act[mb * 4u + sub];
                    float sa2 = sh_sa[mb];
                    acc0[2] = fma(dot8_i8(wv0, av2), d0 * sa2, acc0[2]);
                    acc1[2] = fma(dot8_i8(wv1, av2), d1 * sa2, acc1[2]);
                }
                if (M > 3u) {
                    uint mb = 3u * pc.n_blocks + blk;
                    int2 av3 = sh_act[mb * 4u + sub];
                    float sa3 = sh_sa[mb];
                    acc0[3] = fma(dot8_i8(wv0, av3), d0 * sa3, acc0[3]);
                    acc1[3] = fma(dot8_i8(wv1, av3), d1 * sa3, acc1[3]);
                }
            }
        } else {
            for (uint blk = blk0; blk < pc.n_blocks; blk += blk_step) {
                int2 wv0 = codes[cbase0 + blk * 4u + sub];
                int2 wv1 = codes[cbase1 + blk * 4u + sub];
                float d0 = h16_idx(params, pbase0 + blk);
                float d1 = h16_idx(params, pbase1 + blk);
                int2 av0 = act[blk * 4u + sub];
                float sa0 = asc[blk];
                acc0[0] = fma(dot8_i8(wv0, av0), d0 * sa0, acc0[0]);
                acc1[0] = fma(dot8_i8(wv1, av0), d1 * sa0, acc1[0]);
                if (M > 1u) {
                    uint mb = pc.n_blocks + blk;
                    int2 av1 = act[mb * 4u + sub];
                    float sa1 = asc[mb];
                    acc0[1] = fma(dot8_i8(wv0, av1), d0 * sa1, acc0[1]);
                    acc1[1] = fma(dot8_i8(wv1, av1), d1 * sa1, acc1[1]);
                }
                if (M > 2u) {
                    uint mb = 2u * pc.n_blocks + blk;
                    int2 av2 = act[mb * 4u + sub];
                    float sa2 = asc[mb];
                    acc0[2] = fma(dot8_i8(wv0, av2), d0 * sa2, acc0[2]);
                    acc1[2] = fma(dot8_i8(wv1, av2), d1 * sa2, acc1[2]);
                }
                if (M > 3u) {
                    uint mb = 3u * pc.n_blocks + blk;
                    int2 av3 = act[mb * 4u + sub];
                    float sa3 = asc[mb];
                    acc0[3] = fma(dot8_i8(wv0, av3), d0 * sa3, acc0[3]);
                    acc1[3] = fma(dot8_i8(wv1, av3), d1 * sa3, acc1[3]);
                }
            }
        }
        #pragma unroll
        for (uint m = 0u; m < 4u; ++m) {
            if (m < M) {
                acc0[m] = simd_sum(acc0[m]);
                acc1[m] = simd_sum(acc1[m]);
            }
        }
        if (lane == 0u) {
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) {
                if (m < M) {
                    uint oidx0 = m * pc.n_rows + row0;
                    uint oidx1 = m * pc.n_rows + row1;
                    if (pc.mode == 1u) {
                        outv[oidx0] *= 1.0f / (1.0f + exp(-acc0[m]));
                        if (has1) { outv[oidx1] *= 1.0f / (1.0f + exp(-acc1[m])); }
                    } else {
                        outv[oidx0] = acc0[m];
                        if (has1) { outv[oidx1] = acc1[m]; }
                    }
                }
            }
        }
        return;
    }

    uint row = (ONE_ROW != 0u) ? tgid.x : (tgid.x * 8u + warp);
    if (row >= pc.n_rows) { return; }

    uint cbase = row * pc.n_blocks * 4u;
    uint pbase = row * pc.n_blocks;

    if (M <= 4u) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        if (use_sh) {
            for (uint blk = blk0; blk < pc.n_blocks; blk += blk_step) {
                int2 wv = codes[cbase + blk * 4u + sub];
                float d = h16_idx(params, pbase + blk);
                acc0 = fma(dot8_i8(wv, sh_act[blk * 4u + sub]), d * sh_sa[blk], acc0);
                if (M > 1u) {
                    uint mb = pc.n_blocks + blk;
                    acc1 = fma(dot8_i8(wv, sh_act[mb * 4u + sub]), d * sh_sa[mb], acc1);
                }
                if (M > 2u) {
                    uint mb = 2u * pc.n_blocks + blk;
                    acc2 = fma(dot8_i8(wv, sh_act[mb * 4u + sub]), d * sh_sa[mb], acc2);
                }
                if (M > 3u) {
                    uint mb = 3u * pc.n_blocks + blk;
                    acc3 = fma(dot8_i8(wv, sh_act[mb * 4u + sub]), d * sh_sa[mb], acc3);
                }
            }
        } else {
            for (uint blk = blk0; blk < pc.n_blocks; blk += blk_step) {
                int2 wv = codes[cbase + blk * 4u + sub];
                float d = h16_idx(params, pbase + blk);
                acc0 = fma(dot8_i8(wv, act[blk * 4u + sub]), d * asc[blk], acc0);
                if (M > 1u) {
                    uint mb = pc.n_blocks + blk;
                    acc1 = fma(dot8_i8(wv, act[mb * 4u + sub]), d * asc[mb], acc1);
                }
                if (M > 2u) {
                    uint mb = 2u * pc.n_blocks + blk;
                    acc2 = fma(dot8_i8(wv, act[mb * 4u + sub]), d * asc[mb], acc2);
                }
                if (M > 3u) {
                    uint mb = 3u * pc.n_blocks + blk;
                    acc3 = fma(dot8_i8(wv, act[mb * 4u + sub]), d * asc[mb], acc3);
                }
            }
        }
        acc0 = simd_sum(acc0);
        if (M > 1u) { acc1 = simd_sum(acc1); }
        if (M > 2u) { acc2 = simd_sum(acc2); }
        if (M > 3u) { acc3 = simd_sum(acc3); }

        if (ONE_ROW != 0u) {
            if (lane == 0u) {
                sm[0][warp] = acc0;
                if (M > 1u) { sm[1][warp] = acc1; }
                if (M > 2u) { sm[2][warp] = acc2; }
                if (M > 3u) { sm[3][warp] = acc3; }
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
        } else if (lane == 0u) {
            float s[4] = {acc0, acc1, acc2, acc3};
            #pragma unroll
            for (uint m = 0u; m < M; ++m) {
                uint oidx = m * pc.n_rows + row;
                if (pc.mode == 1u) { outv[oidx] *= 1.0f / (1.0f + exp(-s[m])); }
                else { outv[oidx] = s[m]; }
            }
        }
        return;
    }

    float acc[M];
    #pragma unroll
    for (uint m = 0u; m < M; ++m) { acc[m] = 0.0f; }
    for (uint blk = blk0; blk < pc.n_blocks; blk += blk_step) {
        int2 wv = codes[cbase + blk * 4u + sub];
        float d = h16_idx(params, pbase + blk);
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
            uint m_blk = m * pc.n_blocks + blk;
            int2 av = use_sh ? sh_act[m_blk * 4u + sub] : act[m_blk * 4u + sub];
            float sa = use_sh ? sh_sa[m_blk] : asc[m_blk];
            acc[m] = fma(dot8_i8(wv, av), d * sa, acc[m]);
        }
    }
    #pragma unroll
    for (uint m = 0u; m < M; ++m) { acc[m] = simd_sum(acc[m]); }
    if (lane == 0u) {
        #pragma unroll
        for (uint m = 0u; m < M; ++m) {
            uint oidx = m * pc.n_rows + row;
            if (pc.mode == 1u) { outv[oidx] *= 1.0f / (1.0f + exp(-acc[m])); }
            else { outv[oidx] = acc[m]; }
        }
    }
}
