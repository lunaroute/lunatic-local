// Glimmer tiled Q4_K prefill. One warp computes 32 output channels x
// 32 tokens. K is partitioned in exactly the same 128-wide
// units as the general IMMA32 path, including non-even split boundaries.
// The caller guarantees N % 128 == 0, K % 256 == 0, M*K fits in i32,
// and Q8 activations without an additional tensor scale or logit transform.
#include "glimmer_q4k.cuh"

template<bool Compact>
LF_DEV void gl_prefill_tile(const QscLinearArgs& a) {
    int tid = threadIdx.x;
    int m0 = blockIdx.x * 64, n0 = blockIdx.y * 128;
    int wn = (tid >> 5) & 3, wm = tid >> 7;
    int g = (tid >> 2) & 7, t = tid & 3;
    int sk = blockIdx.z, split = gridDim.z;
    int lo = (a.k / 128 * sk) / split, hi = (a.k / 128 * (sk + 1)) / split;
    int row = tid >> 1, half = tid & 1;
    int tile = (n0 + row) >> 6;
    const uint8_t* codes = a.codes + (int64_t)tile * (a.k >> 8) * 8192 + (row & 63) * 128 + half * 32;
    constexpr int stride = Compact ? 4 : 16;
    const uint8_t* params = a.params + ((int64_t)tile * (a.k >> 8) * 64 + (row & 63)) * stride;
    // All lanes must participate in ldmatrix/IMMA. Duplicate a valid row
    // into the final tile's unused lanes, then mask only the output stores.
    int token = min(m0 + (tid >> 2), a.m - 1);
    const int8_t* x = (const int8_t*)a.x + token * a.k + t * 32;
    const float2* ds = a.x_q8_ds + token * (a.k >> 4) + t * 2;

    __shared__ __align__(128) uint8_t sw[128][80];
    __shared__ __align__(128) int8_t sx[64][144];
    __shared__ float2 wd[Compact ? 1 : 4][128], xd[4][64];
    __shared__ float xs[4][64];
    struct Stage {
        uint4 code[2], header, act[2];
        float4 scale;
    };
    // Issue all loads for the next tile before the current tile's IMMA loop.
    auto load = [&](int b, Stage& r) {
        const uint4* p = (const uint4*)(codes + (b >> 1) * 8192 + (b & 1) * 64);
        r.scale = __ldg((const float4*)(ds + b * 8));
        const uint8_t* ph = params + (b >> 1) * 64 * stride;
        if constexpr (Compact) r.header = make_uint4(__ldg((const uint32_t*)ph), 0, 0, 0);
        else r.header = __ldg((const uint4*)ph);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            r.code[i] = __ldg(p + i);
            r.act[i] = __ldg((const uint4*)(x + b * 128) + i);
        }
    };
    auto store = [&](int b, const Stage& r) {
        uint4 h = r.header;
        float d = __half2float(__ushort_as_half((uint16_t)h.x));
        float mn = __half2float(__ushort_as_half((uint16_t)(h.x >> 16)));
        // The second four scale/min pairs borrow the top two bits of
        // each byte of the first four pairs (GGML Q4_K packing).
        uint32_t sc = (b & 1) ? (h.w & 0x0f0f0f0fu) | ((h.y >> 2) & 0x30303030u) : (h.y & 0x3f3f3f3fu);
        uint32_t mi = (b & 1) ? ((h.w >> 4) & 0x0f0f0f0fu) | ((h.z >> 2) & 0x30303030u) : (h.z & 0x3f3f3f3fu);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int ks = half * 2 + i;
            *(uint4*)&sw[row][half * 32 + i * 16] = r.code[i];
            if constexpr (!Compact) wd[ks][row] = make_float2(d * ((sc >> (8 * ks)) & 63u), mn * ((mi >> (8 * ks)) & 63u));
        }
        if constexpr (Compact) {
            if (!half) wd[0][row] = gl_compact_dm(h.x, -a.fmt);
        }
        xd[t][tid >> 2] = qsc_magic_scale_pair(r.scale.x);
        xs[t][tid >> 2] = r.scale.y + r.scale.w;
#pragma unroll
        for (int i = 0; i < 2; ++i) *(uint4*)&sx[tid >> 2][t * 32 + i * 16] = r.act[i];
    };

    float acc[2][4][4] = {};
    Stage first;
    load(lo, first);
    store(lo, first);
    __syncthreads();
    for (int b = lo; b < hi; ++b) {
        Stage next;
        if (b + 1 < hi) load(b + 1, next);
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            uint32_t packed[2][4];
#pragma unroll
            for (int ni = 0; ni < 2; ++ni)
                qsc_ldsm4_a(packed[ni], (const bf16_t*)sw, 40, wn * 32 + ni * 16, pair * 16);
#pragma unroll
            for (int odd = 0; odd < 2; ++odd) {
                int ks = pair * 2 + odd;
                uint32_t af[2][4];
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) af[ni][j] = (packed[ni][j] >> (odd * 4)) & 0x0f0f0f0fu;
                }
#pragma unroll
                for (int mp = 0; mp < 2; ++mp) {
                    uint32_t bf[4];
                    qsc_ldsm4_b(bf, (const bf16_t*)sx, 72, wm * 32 + mp * 16, ks * 16);
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        int m = wm * 32 + mp * 16 + mi * 8 + 2 * t;
#pragma unroll
                        for (int ni = 0; ni < 2; ++ni) {
                            int32_t id[4];
                            qsc_imma_s8_m16n8k32_seed(id, af[ni], bf[mi*2], bf[mi*2+1]);
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                int mr = m + (j & 1), nr = wn * 32 + ni * 16 + g + (j >> 1) * 8;
                                float2 dx = xd[ks][mr], dw = wd[Compact ? 0 : ks][nr];
                                float& dst = acc[ni][2 * mp + mi][j];
                                dst = fmaf(fmaf(__int_as_float(id[j]), dx.x, dx.y), dw.x, dst);
                                dst = fmaf(-dw.y, xs[ks][mr], dst);
                            }
                        }
                    }
                }
            }
        }
        if (b + 1 < hi) {
            __syncthreads();
            store(b + 1, next);
            __syncthreads();
        }
    }
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int m = m0 + wm * 32 + mi * 8 + t * 2 + (j & 1);
                if (m >= a.m) continue;
                int n = n0 + wn * 32 + ni * 16 + g + (j >> 1) * 8;
                int64_t idx = ((int64_t)sk * a.m + m) * a.n + n;
                if (split == 1 && !(a.mode & 255)) ((bf16_t*)a.out)[idx] = lf_tobf(acc[ni][mi][j]);
                else ((float*)a.out)[idx] = acc[ni][mi][j];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void gl_prefill_q4k_64x128(const __grid_constant__ QscLinearArgs a) {
    gl_prefill_tile<false>(a);
}
extern "C" __global__ __launch_bounds__(256, 2) void gl_prefill_q4k_compact_64x128(const __grid_constant__ QscLinearArgs a) {
    gl_prefill_tile<true>(a);
}
