// Native CUDA kernels for Caramel-2 (1.1B flow-matching TTS + 48 kHz conv vocoder).
// Every kernel uses the 112-byte `TtsOpArgs` struct (`b0..b7`, `a0..a7`, `f0..f3`) so no extra
// host ABI types are required. Compiled for sm_86 / sm_120a / sm_121a with zero ptxas spills.

#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

struct TtsOpArgs {
    uint64_t b0, b1, b2, b3, b4, b5, b6, b7;
    uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
    float    f0, f1, f2, f3;
};

__device__ __forceinline__ float c2_bf16_to_f32(uint16_t u) {
    return __uint_as_float(uint32_t(u) << 16);
}

__device__ __forceinline__ uint16_t c2_f32_to_bf16_rn(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u);
    uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(r >> 16);
}

__device__ __forceinline__ float c2_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float c2_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float c2_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

// =========================================================================
// 1. BF16 Warp-per-Row GEMV for M in 1..=4 (`base_lm` / `residual_lm` AR decode & small bridges).
//    out[m, n] = x[m, 0..K] . W[n, 0..K]^T (+ bias[n]) (+ out_prev)
//    b0: x (f32 if (flags&4)==0 else bf16), stride a4
//    b1: W (bf16 [N, K] row-major)
//    b2: out (f32 [M, out_stride]), stride a5
//    b3: bias (f32 [N], used when flags & 1)
//    a0=K, a1=N, a2=M (1..=4), a3=flags (bit0:bias, bit1:accum, bit2:x_bf16), a4=x_stride, a5=out_stride
//    grid: (ceil(N/4), 1, 1), block: 128 (4 warps, 1 warp per output row n)
// =========================================================================
extern "C" __global__ void __launch_bounds__(128)
c2_bf16_gemv_m1_4(TtsOpArgs p) {
    const uint32_t K = p.a0, N = p.a1, M = p.a2, flags = p.a3;
    const uint32_t xs = p.a4, os = p.a5;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp;
    if (n >= N) return;

    const uint16_t* w_row = reinterpret_cast<const uint16_t*>(p.b1) + size_t(n) * K;
    const bool x_bf16 = (flags & 4u) != 0u;
    const uint16_t* x_bf = reinterpret_cast<const uint16_t*>(p.b0);
    const float* x_f = reinterpret_cast<const float*>(p.b0);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool w_vec = ((uintptr_t(w_row) & 15u) == 0u);
    const bool x_vec = x_bf16 ? (((uintptr_t(x_bf) & 15u) == 0u) && ((xs & 7u) == 0u))
                              : (((uintptr_t(x_f)  & 15u) == 0u) && ((xs & 3u) == 0u));

    if (w_vec && x_vec) {
        const uint32_t k_vec = K & ~7u;
        if (M == 1u && !x_bf16) {
            for (uint32_t k = lane * 8u; k < k_vec; k += 256u) {
                uint4 wv = __ldcs(reinterpret_cast<const uint4*>(w_row + k));
                float4 x0 = *reinterpret_cast<const float4*>(x_f + k);
                float4 x1 = *reinterpret_cast<const float4*>(x_f + k + 4u);
                acc[0] = fmaf(x0.x, c2_bf16_to_f32(uint16_t(wv.x & 0xFFFFu)), acc[0]);
                acc[0] = fmaf(x0.y, c2_bf16_to_f32(uint16_t(wv.x >> 16)),      acc[0]);
                acc[0] = fmaf(x0.z, c2_bf16_to_f32(uint16_t(wv.y & 0xFFFFu)), acc[0]);
                acc[0] = fmaf(x0.w, c2_bf16_to_f32(uint16_t(wv.y >> 16)),      acc[0]);
                acc[0] = fmaf(x1.x, c2_bf16_to_f32(uint16_t(wv.z & 0xFFFFu)), acc[0]);
                acc[0] = fmaf(x1.y, c2_bf16_to_f32(uint16_t(wv.z >> 16)),      acc[0]);
                acc[0] = fmaf(x1.z, c2_bf16_to_f32(uint16_t(wv.w & 0xFFFFu)), acc[0]);
                acc[0] = fmaf(x1.w, c2_bf16_to_f32(uint16_t(wv.w >> 16)),      acc[0]);
            }
        } else {
            for (uint32_t k = lane * 8u; k < k_vec; k += 256u) {
                uint4 wv = __ldcs(reinterpret_cast<const uint4*>(w_row + k));
                uint32_t wp[4] = {wv.x, wv.y, wv.z, wv.w};
                float wf[8];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    wf[2 * i]     = c2_bf16_to_f32(uint16_t(wp[i] & 0xFFFFu));
                    wf[2 * i + 1] = c2_bf16_to_f32(uint16_t(wp[i] >> 16));
                }
                if (x_bf16) {
                    #pragma unroll
                    for (uint32_t m = 0; m < 4u; ++m) {
                        if (m < M) {
                            uint4 xv = *reinterpret_cast<const uint4*>(x_bf + size_t(m) * xs + k);
                            uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                acc[m] = fmaf(c2_bf16_to_f32(uint16_t(xp[i] & 0xFFFFu)), wf[2 * i], acc[m]);
                                acc[m] = fmaf(c2_bf16_to_f32(uint16_t(xp[i] >> 16)),      wf[2 * i + 1], acc[m]);
                            }
                        }
                    }
                } else {
                    #pragma unroll
                    for (uint32_t m = 0; m < 4u; ++m) {
                        if (m < M) {
                            float4 x0 = *reinterpret_cast<const float4*>(x_f + size_t(m) * xs + k);
                            float4 x1 = *reinterpret_cast<const float4*>(x_f + size_t(m) * xs + k + 4u);
                            acc[m] = fmaf(x0.x, wf[0], acc[m]);
                            acc[m] = fmaf(x0.y, wf[1], acc[m]);
                            acc[m] = fmaf(x0.z, wf[2], acc[m]);
                            acc[m] = fmaf(x0.w, wf[3], acc[m]);
                            acc[m] = fmaf(x1.x, wf[4], acc[m]);
                            acc[m] = fmaf(x1.y, wf[5], acc[m]);
                            acc[m] = fmaf(x1.z, wf[6], acc[m]);
                            acc[m] = fmaf(x1.w, wf[7], acc[m]);
                        }
                    }
                }
            }
        }
        for (uint32_t k = k_vec + lane; k < K; k += 32u) {
            float w = c2_bf16_to_f32(w_row[k]);
            #pragma unroll
            for (uint32_t m = 0; m < 4u; ++m) {
                if (m < M) {
                    float xv = x_bf16 ? c2_bf16_to_f32(x_bf[size_t(m) * xs + k]) : x_f[size_t(m) * xs + k];
                    acc[m] = fmaf(xv, w, acc[m]);
                }
            }
        }
    } else {
        for (uint32_t k = lane; k < K; k += 32u) {
            float w = c2_bf16_to_f32(w_row[k]);
            #pragma unroll
            for (uint32_t m = 0; m < 4u; ++m) {
                if (m < M) {
                    float xv = x_bf16 ? c2_bf16_to_f32(x_bf[size_t(m) * xs + k]) : x_f[size_t(m) * xs + k];
                    acc[m] = fmaf(xv, w, acc[m]);
                }
            }
        }
    }

    const float b = (flags & 1u) ? reinterpret_cast<const float*>(p.b3)[n] : 0.0f;
    float* out = reinterpret_cast<float*>(p.b2);
    #pragma unroll
    for (uint32_t m = 0; m < 4u; ++m) {
        if (m < M) {
            float sum = c2_warp_sum(acc[m]);
            if (lane == 0u) {
                float* dst = out + size_t(m) * os + n;
                float val = sum + b;
                if (flags & 2u) *dst += val; else *dst = val;
            }
        }
    }
}

// =========================================================================
// 2. Double-Buffered BF16 Tensor-Core HMMA GEMM (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`)
//    Computes out[M, N] = X[M, K] . W[N, K]^T (+ bias) (+ out_prev) with optional Split-K along grid.z.
//    X is row-major [M, xs] (bf16 when flags&4, f32 otherwise); W is row-major bf16 [N, K].
//    b0: X, b1: W, b2: out (or split_k scratch [split_k, M, N] when split_k > 1), b3: bias
//    a0=K, a1=N, a2=M, a3=flags (bit0:bias, bit1:accum, bit2:x_bf16), a4=xs, a5=os, a6=split_k (>=1)
//    grid: (ceil(N/BN), ceil(M/BM), split_k), block: 128 (4 warps arranged 2x2)
// =========================================================================
__device__ __forceinline__ void c2_cp_async_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_ptr));
}

template <int BM, int BN, int WARPS_M, int WARPS_N>
__device__ __forceinline__ void c2_bf16_gemm_hmma_impl(const TtsOpArgs& p) {
    constexpr int BK = 32;
    constexpr int STRIDE = BK + 8; // 40 uint16_t = 80 B (16-byte aligned for cp.async & bank-conflict-free)
    constexpr int NTHREADS = WARPS_M * WARPS_N * 32;
    constexpr int WM = BM / WARPS_M;
    constexpr int WN = BN / WARPS_N;
    constexpr int RM = WM / 16;
    constexpr int CN = WN / 8;

    const uint32_t K = p.a0, N = p.a1, M = p.a2, flags = p.a3;
    const uint32_t xs = p.a4, os = p.a5;
    const uint32_t split_k = p.a6 > 0u ? p.a6 : 1u;
    const uint32_t sk = blockIdx.z;

    const uint32_t n0 = blockIdx.x * BN;
    const uint32_t m0 = blockIdx.y * BM;
    if (n0 >= N || m0 >= M) return;

    const uint32_t k_tiles_total = (K + BK - 1u) / BK;
    const uint32_t kt0 = (sk * k_tiles_total) / split_k;
    const uint32_t kt1 = ((sk + 1u) * k_tiles_total) / split_k;

    const bool x_bf16 = (flags & 4u) != 0u;
    const uint16_t* x_bf = reinterpret_cast<const uint16_t*>(p.b0);
    const float* x_f = reinterpret_cast<const float*>(p.b0);
    const uint16_t* w_bf = reinterpret_cast<const uint16_t*>(p.b1);

    __shared__ alignas(16) uint16_t As[2][BM][STRIDE];
    __shared__ alignas(16) uint16_t Bs[2][BN][STRIDE];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wy = warp / WARPS_N;
    const uint32_t wx = warp % WARPS_N;
    const uint32_t g = lane >> 2;  // 0..7
    const uint32_t tg = lane & 3u; // 0..3

    float acc[RM][CN][4];
    #pragma unroll
    for (int rm = 0; rm < RM; ++rm)
        #pragma unroll
        for (int cn = 0; cn < CN; ++cn) {
            acc[rm][cn][0] = 0.0f; acc[rm][cn][1] = 0.0f;
            acc[rm][cn][2] = 0.0f; acc[rm][cn][3] = 0.0f;
        }

    const bool w_vec_ok = ((K & 7u) == 0u) && ((uintptr_t(w_bf) & 15u) == 0u);
    const bool x_vec_ok = x_bf16 && ((xs & 7u) == 0u) && ((uintptr_t(x_bf) & 15u) == 0u);

    auto load_stage = [&](uint32_t kt, int stage) {
        const uint32_t kb = kt * BK;
        const bool full_k = (kb + BK <= K);
        constexpr int A_CHUNKS = (BM * BK) / 8;
        #pragma unroll
        for (int idx = int(tid); idx < A_CHUNKS; idx += NTHREADS) {
            const uint32_t r = uint32_t(idx) >> 2;
            const uint32_t c = (uint32_t(idx) & 3u) << 3;
            const uint32_t gm = m0 + r;
            const uint32_t gk = kb + c;
            if (gm < M && full_k && x_vec_ok) {
                c2_cp_async_16(&As[stage][r][c], x_bf + size_t(gm) * xs + gk);
            } else if (gm < M) {
                #pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) {
                    uint16_t u = 0u;
                    if (gk + j < K) {
                        u = x_bf16 ? x_bf[size_t(gm) * xs + gk + j]
                                   : c2_f32_to_bf16_rn(x_f[size_t(gm) * xs + gk + j]);
                    }
                    As[stage][r][c + j] = u;
                }
            } else {
                *reinterpret_cast<uint4*>(&As[stage][r][c]) = make_uint4(0, 0, 0, 0);
            }
        }
        constexpr int B_CHUNKS = (BN * BK) / 8;
        #pragma unroll
        for (int idx = int(tid); idx < B_CHUNKS; idx += NTHREADS) {
            const uint32_t r = uint32_t(idx) >> 2;
            const uint32_t c = (uint32_t(idx) & 3u) << 3;
            const uint32_t gn = n0 + r;
            const uint32_t gk = kb + c;
            if (gn < N && full_k && w_vec_ok) {
                c2_cp_async_16(&Bs[stage][r][c], w_bf + size_t(gn) * K + gk);
            } else if (gn < N) {
                #pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) {
                    Bs[stage][r][c + j] = (gk + j < K) ? w_bf[size_t(gn) * K + gk + j] : 0u;
                }
            } else {
                *reinterpret_cast<uint4*>(&Bs[stage][r][c]) = make_uint4(0, 0, 0, 0);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    if (kt0 < kt1) {
        load_stage(kt0, 0);
        for (uint32_t kt = kt0; kt < kt1; ++kt) {
            const int cur = int((kt - kt0) & 1u);
            const int nxt = cur ^ 1;
            if (kt + 1u < kt1) {
                load_stage(kt + 1u, nxt);
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                uint32_t b_frag[CN][2];
                #pragma unroll
                for (int cn = 0; cn < CN; ++cn) {
                    const uint32_t nr = wx * WN + cn * 8 + g;
                    b_frag[cn][0] = *reinterpret_cast<const uint32_t*>(&Bs[cur][nr][kk + tg * 2]);
                    b_frag[cn][1] = *reinterpret_cast<const uint32_t*>(&Bs[cur][nr][kk + tg * 2 + 8]);
                }
                #pragma unroll
                for (int rm = 0; rm < RM; ++rm) {
                    const uint32_t mr0 = wy * WM + rm * 16 + g;
                    const uint32_t mr1 = mr0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&As[cur][mr0][kk + tg * 2]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&As[cur][mr1][kk + tg * 2]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&As[cur][mr0][kk + tg * 2 + 8]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&As[cur][mr1][kk + tg * 2 + 8]);
                    #pragma unroll
                    for (int cn = 0; cn < CN; ++cn) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(acc[rm][cn][0]), "+f"(acc[rm][cn][1]),
                              "+f"(acc[rm][cn][2]), "+f"(acc[rm][cn][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                              "r"(b_frag[cn][0]), "r"(b_frag[cn][1])
                        );
                    }
                }
            }
            if (kt + 1u < kt1) __syncthreads();
        }
    }

    float* out = reinterpret_cast<float*>(p.b2);
    if (split_k > 1u) {
        float* part = out + size_t(sk) * M * N;
        #pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const uint32_t r0 = m0 + wy * WM + rm * 16 + g;
            const uint32_t r1 = r0 + 8u;
            #pragma unroll
            for (int cn = 0; cn < CN; ++cn) {
                const uint32_t c0 = n0 + wx * WN + cn * 8 + tg * 2;
                const uint32_t c1 = c0 + 1u;
                if (r0 < M && c0 < N) part[size_t(r0) * N + c0] = acc[rm][cn][0];
                if (r0 < M && c1 < N) part[size_t(r0) * N + c1] = acc[rm][cn][1];
                if (r1 < M && c0 < N) part[size_t(r1) * N + c0] = acc[rm][cn][2];
                if (r1 < M && c1 < N) part[size_t(r1) * N + c1] = acc[rm][cn][3];
            }
        }
    } else {
        const float* bias = (flags & 1u) ? reinterpret_cast<const float*>(p.b3) : nullptr;
        const bool accum = (flags & 2u) != 0u;
        #pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const uint32_t r0 = m0 + wy * WM + rm * 16 + g;
            const uint32_t r1 = r0 + 8u;
            #pragma unroll
            for (int cn = 0; cn < CN; ++cn) {
                const uint32_t c0 = n0 + wx * WN + cn * 8 + tg * 2;
                const uint32_t c1 = c0 + 1u;
                const float b0 = (bias && c0 < N) ? bias[c0] : 0.0f;
                const float b1 = (bias && c1 < N) ? bias[c1] : 0.0f;
                if (r0 < M && c0 < N) {
                    float* d = out + size_t(r0) * os + c0;
                    float v = acc[rm][cn][0] + b0;
                    if (accum) *d += v; else *d = v;
                }
                if (r0 < M && c1 < N) {
                    float* d = out + size_t(r0) * os + c1;
                    float v = acc[rm][cn][1] + b1;
                    if (accum) *d += v; else *d = v;
                }
                if (r1 < M && c0 < N) {
                    float* d = out + size_t(r1) * os + c0;
                    float v = acc[rm][cn][2] + b0;
                    if (accum) *d += v; else *d = v;
                }
                if (r1 < M && c1 < N) {
                    float* d = out + size_t(r1) * os + c1;
                    float v = acc[rm][cn][3] + b1;
                    if (accum) *d += v; else *d = v;
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 4)
c2_bf16_gemm_32x32(TtsOpArgs p) {
    c2_bf16_gemm_hmma_impl<32, 32, 2, 2>(p);
}

extern "C" __global__ void __launch_bounds__(128, 3)
c2_bf16_gemm_32x64(TtsOpArgs p) {
    c2_bf16_gemm_hmma_impl<32, 64, 2, 2>(p);
}

extern "C" __global__ void __launch_bounds__(128, 2)
c2_bf16_gemm_64x32(TtsOpArgs p) {
    c2_bf16_gemm_hmma_impl<64, 32, 2, 2>(p);
}

extern "C" __global__ void __launch_bounds__(128, 2)
c2_bf16_gemm_64x64(TtsOpArgs p) {
    c2_bf16_gemm_hmma_impl<64, 64, 2, 2>(p);
}

extern "C" __global__ void __launch_bounds__(192, 2)
c2_bf16_gemm_96x64(TtsOpArgs p) {
    c2_bf16_gemm_hmma_impl<96, 64, 3, 2>(p);
}

extern "C" __global__ void __launch_bounds__(192, 2)
c2_bf16_gemm_96x32(TtsOpArgs p) {
    c2_bf16_gemm_hmma_impl<96, 32, 3, 2>(p);
}

// Deterministic Split-K reduction: part[split_k, M, N] -> out[M, os] (+ bias) (+ out_prev)
// b0: part, b1: out, b2: bias; a0=M, a1=N, a2=split_k, a3=flags (bit0:bias, bit1:accum), a4=os
extern "C" __global__ void __launch_bounds__(256)
c2_splitk_reduce(TtsOpArgs p) {
    const uint32_t M = p.a0, N = p.a1, sk = p.a2, flags = p.a3, os = p.a4;
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    const uint32_t total = M * N;
    if (idx >= total) return;
    const uint32_t r = idx / N;
    const uint32_t c = idx % N;
    const float* part = reinterpret_cast<const float*>(p.b0);
    float sum = 0.0f;
    for (uint32_t s = 0; s < sk; ++s) {
        sum += part[size_t(s) * total + idx];
    }
    if (flags & 1u) sum += reinterpret_cast<const float*>(p.b2)[c];
    float* dst = reinterpret_cast<float*>(p.b1) + size_t(r) * os + c;
    if (flags & 2u) *dst += sum; else *dst = sum;
}

// =========================================================================
// 3. RMSNorm (FP32 input, BF16 weight -> BF16 or FP32 output)
//    b0: x_in (f32 [M, x_stride]), b1: weight (bf16 [H]), b2: out (bf16 if flags&1 else f32)
//    a0=H, a1=M, a2=flags (bit0: write_bf16, bit1: flow_tail_7_11), a3=x_stride (0 -> H), f0=eps
//    grid: (M, 1, 1), block: 128
// =========================================================================
extern "C" __global__ void __launch_bounds__(128)
c2_rmsnorm(TtsOpArgs p) {
    const uint32_t H = p.a0, M = p.a1, flags = p.a2;
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t src_row = (flags & 2u) ? ((m >> 2) * 11u + 7u + (m & 3u)) : m;
    const uint32_t xs = p.a3 ? p.a3 : H;
    const float* x = reinterpret_cast<const float*>(p.b0) + size_t(src_row) * xs;
    const uint16_t* w = reinterpret_cast<const uint16_t*>(p.b1);

    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < H; i += 128u) {
        float v = x[i];
        ss = fmaf(v, v, ss);
    }
    ss = c2_warp_sum(ss);
    __shared__ float s_part[4];
    if ((threadIdx.x & 31u) == 0u) s_part[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 4u) {
        float v = s_part[threadIdx.x];
        v += __shfl_down_sync(0xFu, v, 2);
        v += __shfl_down_sync(0xFu, v, 1);
        if (threadIdx.x == 0u) s_part[0] = rsqrtf(v / float(H) + p.f0);
    }
    __syncthreads();
    const float inv = s_part[0];

    if (flags & 1u) {
        uint16_t* out = reinterpret_cast<uint16_t*>(p.b2) + size_t(m) * H;
        for (uint32_t i = threadIdx.x; i < H; i += 128u) {
            out[i] = c2_f32_to_bf16_rn(x[i] * inv * c2_bf16_to_f32(w[i]));
        }
    } else {
        float* out = reinterpret_cast<float*>(p.b2) + size_t(m) * H;
        for (uint32_t i = threadIdx.x; i < H; i += 128u) {
            out[i] = x[i] * inv * c2_bf16_to_f32(w[i]);
        }
    }
}

// SwiGLU on fused gate_up[M, 2*inter] -> out[M, inter] (bf16 if flags&1 else f32)
// b0: gate_up (f32), b1: out; a0=M, a1=inter, a2=flags
extern "C" __global__ void __launch_bounds__(256)
c2_swiglu(TtsOpArgs p) {
    const uint32_t M = p.a0, inter = p.a1, flags = p.a2;
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= M * inter) return;
    const uint32_t m = idx / inter;
    const uint32_t c = idx % inter;
    const float* row = reinterpret_cast<const float*>(p.b0) + size_t(m) * (2u * inter);
    const float v = c2_silu(row[c]) * row[inter + c];
    if (flags & 1u) {
        reinterpret_cast<uint16_t*>(p.b1)[idx] = c2_f32_to_bf16_rn(v);
    } else {
        reinterpret_cast<float*>(p.b1)[idx] = v;
    }
}

// Convert f32[n] -> bf16[n] (b0: src, b1: dst, a0=n)
extern "C" __global__ void __launch_bounds__(256)
c2_f32_to_bf16(TtsOpArgs p) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= p.a0) return;
    reinterpret_cast<uint16_t*>(p.b1)[i] = c2_f32_to_bf16_rn(reinterpret_cast<const float*>(p.b0)[i]);
}

// =========================================================================
// 4. Fused Local RoPE + Bidirectional GQA-8 Attention (`feat_encoder` L=5, `estimator` L=11).
//    Reads fused qkv[R, L, 2560] (f32), applies local_rope[0..L] in FP32, computes full
//    bidirectional attention in SMEM (zero KV DRAM traffic!), writes out[R, L, 2048] (bf16 or f32).
//    b0: qkv, b1: cos_local [64, 128], b2: sin_local [64, 128], b3: out
//    a0=R, a1=L (<=16), a2=flags (bit0: write_bf16)
//    grid: (2, R, 1), block: 256 (8 warps = 8 query heads sharing kv_head = blockIdx.x)
// =========================================================================
extern "C" __global__ void __launch_bounds__(256)
c2_local_rope_attn(TtsOpArgs p) {
    const uint32_t R = p.a0, L = p.a1, flags = p.a2;
    const uint32_t kh = blockIdx.x; // 0..1
    const uint32_t r  = blockIdx.y; // 0..R-1
    if (kh >= 2u || r >= R) return;

    __shared__ float sK[16][128];
    __shared__ float sV[16][128];

    const float* qkv_base = reinterpret_cast<const float*>(p.b0) + size_t(r) * L * 2560u;
    const float* cos_tbl = reinterpret_cast<const float*>(p.b1);
    const float* sin_tbl = reinterpret_cast<const float*>(p.b2);

    // Cooperatively load K (with GPT-NeoX rotate-half RoPE) and V for all L tokens into SMEM.
    // 64 pairs per token -> L * 64 pairs total.
    for (uint32_t idx = threadIdx.x; idx < L * 64u; idx += 256u) {
        const uint32_t l = idx >> 6;
        const uint32_t d = idx & 63u;
        const float* row = qkv_base + size_t(l) * 2560u;
        const float* k_ptr = row + 2048u + kh * 128u;
        const float* v_ptr = row + 2304u + kh * 128u;
        const float c = cos_tbl[l * 128u + d];
        const float s = sin_tbl[l * 128u + d];
        const float ka = k_ptr[d];
        const float kb = k_ptr[d + 64u];
        sK[l][d]       = ka * c - kb * s;
        sK[l][d + 64u] = kb * c + ka * s;
        sV[l][d]       = v_ptr[d];
        sV[l][d + 64u] = v_ptr[d + 64u];
    }
    __syncthreads();

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t qh = kh * 8u + warp;
    const uint32_t d0 = lane;
    const uint32_t d1 = lane + 32u;
    const uint32_t d2 = lane + 64u;
    const uint32_t d3 = lane + 96u;
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)

    for (uint32_t l = 0; l < L; ++l) {
        const float* q_ptr = qkv_base + size_t(l) * 2560u + qh * 128u;
        const float c0 = cos_tbl[l * 128u + d0], s0 = sin_tbl[l * 128u + d0];
        const float c1 = cos_tbl[l * 128u + d1], s1 = sin_tbl[l * 128u + d1];
        const float qa0 = q_ptr[d0], qb0 = q_ptr[d2];
        const float qa1 = q_ptr[d1], qb1 = q_ptr[d3];
        const float q0 = qa0 * c0 - qb0 * s0;
        const float q2 = qb0 * c0 + qa0 * s0;
        const float q1 = qa1 * c1 - qb1 * s1;
        const float q3 = qb1 * c1 + qa1 * s1;

        float m_i = -1e30f, l_i = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        for (uint32_t t = 0; t < L; ++t) {
            float dot = q0 * sK[t][d0] + q1 * sK[t][d1] + q2 * sK[t][d2] + q3 * sK[t][d3];
            dot = __shfl_sync(0xFFFFFFFFu, c2_warp_sum(dot), 0) * scale;
            float m_new = fmaxf(m_i, dot);
            float alpha = expf(m_i - m_new);
            float beta  = expf(dot - m_new);
            l_i = l_i * alpha + beta;
            o0 = fmaf(beta, sV[t][d0], o0 * alpha);
            o1 = fmaf(beta, sV[t][d1], o1 * alpha);
            o2 = fmaf(beta, sV[t][d2], o2 * alpha);
            o3 = fmaf(beta, sV[t][d3], o3 * alpha);
            m_i = m_new;
        }
        const float inv = 1.0f / l_i;
        o0 *= inv; o1 *= inv; o2 *= inv; o3 *= inv;
        const size_t base = (size_t(r) * L + l) * 2048u + qh * 128u;
        if (flags & 1u) {
            uint16_t* out = reinterpret_cast<uint16_t*>(p.b3) + base;
            out[d0] = c2_f32_to_bf16_rn(o0);
            out[d1] = c2_f32_to_bf16_rn(o1);
            out[d2] = c2_f32_to_bf16_rn(o2);
            out[d3] = c2_f32_to_bf16_rn(o3);
        } else {
            float* out = reinterpret_cast<float*>(p.b3) + base;
            out[d0] = o0; out[d1] = o1; out[d2] = o2; out[d3] = o3;
        }
    }
}

// =========================================================================
// 5. LM Prefill KV Write (with optional RoPE on Q & K) + Causal GQA-8 Prefill Attention.
//    c2_lm_prefill_kv_write:
//      b0: qkv[L, 2560] (f32, Q rotated in-place if use_rope), b1: k_cache[cache_len, 256],
//      b2: v_cache[cache_len, 256], b3: cos_lm, b4: sin_lm
//      a0=L, a1=ref_len, a2=use_rope (0|1)
//      grid: (L, 1, 1), block: 256
// =========================================================================
extern "C" __global__ void __launch_bounds__(256)
c2_lm_prefill_kv_write(TtsOpArgs p) {
    const uint32_t L = p.a0, ref_len = p.a1, use_rope = p.a2;
    const uint32_t l = blockIdx.x;
    if (l >= L) return;
    const uint32_t pos = ref_len + l;
    float* row = reinterpret_cast<float*>(p.b0) + size_t(l) * 2560u;
    float* k_dst = reinterpret_cast<float*>(p.b1) + size_t(pos) * 256u;
    float* v_dst = reinterpret_cast<float*>(p.b2) + size_t(pos) * 256u;
    const float* cos_r = reinterpret_cast<const float*>(p.b3) + size_t(pos) * 128u;
    const float* sin_r = reinterpret_cast<const float*>(p.b4) + size_t(pos) * 128u;

    if (use_rope) {
        // Rotate 16 Q heads (1024 pairs)
        for (uint32_t idx = threadIdx.x; idx < 1024u; idx += 256u) {
            const uint32_t h = idx >> 6;
            const uint32_t d = idx & 63u;
            float* qh = row + h * 128u;
            const float a = qh[d], b = qh[d + 64u];
            const float c = cos_r[d], s = sin_r[d];
            qh[d]       = a * c - b * s;
            qh[d + 64u] = b * c + a * s;
        }
    }
    // Write 2 K heads + 2 V heads (128 pairs)
    if (threadIdx.x < 128u) {
        const uint32_t kh = threadIdx.x >> 6;
        const uint32_t d  = threadIdx.x & 63u;
        const float* ks = row + 2048u + kh * 128u;
        const float* vs = row + 2304u + kh * 128u;
        float ka = ks[d], kb = ks[d + 64u];
        if (use_rope) {
            const float c = cos_r[d], s = sin_r[d];
            k_dst[kh * 128u + d]       = ka * c - kb * s;
            k_dst[kh * 128u + d + 64u] = kb * c + ka * s;
        } else {
            k_dst[kh * 128u + d]       = ka;
            k_dst[kh * 128u + d + 64u] = kb;
        }
        v_dst[kh * 128u + d]       = vs[d];
        v_dst[kh * 128u + d + 64u] = vs[d + 64u];
    }
}

// c2_lm_prefill_attn:
//   b0: qkv[L, 2560], b1: k_cache[cache_len, 256], b2: v_cache[cache_len, 256], b3: out[L, 2048]
//   a0=L, a1=ref_len, a2=flags (bit0: write_bf16)
//   grid: (16, L, 1), block: 32 (1 warp per (q_head, tok))
extern "C" __global__ void __launch_bounds__(32)
c2_lm_prefill_attn(TtsOpArgs p) {
    const uint32_t L = p.a0, ref_len = p.a1, flags = p.a2;
    const uint32_t qh = blockIdx.x;
    const uint32_t l  = blockIdx.y;
    if (qh >= 16u || l >= L) return;
    const uint32_t kh = qh >> 3;
    const uint32_t lane = threadIdx.x;
    const uint32_t d0 = lane, d1 = lane + 32u, d2 = lane + 64u, d3 = lane + 96u;
    const float* q_ptr = reinterpret_cast<const float*>(p.b0) + size_t(l) * 2560u + qh * 128u;
    const float q0 = q_ptr[d0], q1 = q_ptr[d1], q2 = q_ptr[d2], q3 = q_ptr[d3];

    const float* kc = reinterpret_cast<const float*>(p.b1) + kh * 128u;
    const float* vc = reinterpret_cast<const float*>(p.b2) + kh * 128u;
    const uint32_t max_j = ref_len + l;
    const float scale = 0.08838834764831845f;

    float m_i = -1e30f, l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (uint32_t j = 0; j <= max_j; ++j) {
        const float* kr = kc + size_t(j) * 256u;
        const float* vr = vc + size_t(j) * 256u;
        float dot = q0 * kr[d0] + q1 * kr[d1] + q2 * kr[d2] + q3 * kr[d3];
        dot = __shfl_sync(0xFFFFFFFFu, c2_warp_sum(dot), 0) * scale;
        float m_new = fmaxf(m_i, dot);
        float alpha = expf(m_i - m_new);
        float beta  = expf(dot - m_new);
        l_i = l_i * alpha + beta;
        o0 = fmaf(beta, vr[d0], o0 * alpha);
        o1 = fmaf(beta, vr[d1], o1 * alpha);
        o2 = fmaf(beta, vr[d2], o2 * alpha);
        o3 = fmaf(beta, vr[d3], o3 * alpha);
        m_i = m_new;
    }
    const float inv = 1.0f / l_i;
    const size_t base = size_t(l) * 2048u + qh * 128u;
    if (flags & 1u) {
        uint16_t* out = reinterpret_cast<uint16_t*>(p.b3) + base;
        out[d0] = c2_f32_to_bf16_rn(o0 * inv);
        out[d1] = c2_f32_to_bf16_rn(o1 * inv);
        out[d2] = c2_f32_to_bf16_rn(o2 * inv);
        out[d3] = c2_f32_to_bf16_rn(o3 * inv);
    } else {
        float* out = reinterpret_cast<float*>(p.b3) + base;
        out[d0] = o0 * inv; out[d1] = o1 * inv; out[d2] = o2 * inv; out[d3] = o3 * inv;
    }
}

// =========================================================================
// 6. Fused LM Decode RoPE + KV Write + Causal GQA-8 Attention (`M = B <= 4`, CUDA-Graph safe).
//    Reads `pos = d_aux[a3]`, writes K/V at slot `pos` for take `b`, attends `0..=pos`.
//    b0: qkv[B, 2560], b1: k_cache[B, cache_len, 256], b2: v_cache[B, cache_len, 256],
//    b3: cos_lm, b4: sin_lm, b5: out[B, 2048] (f32), b6: d_aux (const uint32_t*)
//    a0=B, a1=cache_len, a2=use_rope (0|1), a3=aux_pos_idx
//    grid: (2, B, 1), block: 256 (8 warps = 8 Q heads per kv_head)
// =========================================================================
extern "C" __global__ void __launch_bounds__(256)
c2_lm_rope_kv_attn_decode(TtsOpArgs p) {
    const uint32_t B = p.a0, cache_len = p.a1, use_rope = p.a2;
    const uint32_t kh = blockIdx.x; // 0..1
    const uint32_t b  = blockIdx.y; // 0..B-1
    if (kh >= 2u || b >= B) return;

    const uint32_t pos = reinterpret_cast<const uint32_t*>(p.b6)[p.a3];
    const float* row = reinterpret_cast<const float*>(p.b0) + size_t(b) * 2560u;
    float* kc_take = reinterpret_cast<float*>(p.b1) + size_t(b) * cache_len * 256u + kh * 128u;
    float* vc_take = reinterpret_cast<float*>(p.b2) + size_t(b) * cache_len * 256u + kh * 128u;
    const float* cos_r = reinterpret_cast<const float*>(p.b3) + size_t(pos) * 128u;
    const float* sin_r = reinterpret_cast<const float*>(p.b4) + size_t(pos) * 128u;

    // Threads 0..63 write the current token's K (rotated if use_rope) and V into cache[pos].
    if (threadIdx.x < 64u) {
        const uint32_t d = threadIdx.x;
        const float* ks = row + 2048u + kh * 128u;
        const float* vs = row + 2304u + kh * 128u;
        float ka = ks[d], kb = ks[d + 64u];
        float* k_dst = kc_take + size_t(pos) * 256u;
        float* v_dst = vc_take + size_t(pos) * 256u;
        if (use_rope) {
            const float c = cos_r[d], s = sin_r[d];
            k_dst[d]       = ka * c - kb * s;
            k_dst[d + 64u] = kb * c + ka * s;
        } else {
            k_dst[d]       = ka;
            k_dst[d + 64u] = kb;
        }
        v_dst[d]       = vs[d];
        v_dst[d + 64u] = vs[d + 64u];
    }
    __syncthreads();

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t qh = kh * 8u + warp;
    const uint32_t d0 = lane, d1 = lane + 32u, d2 = lane + 64u, d3 = lane + 96u;

    const float* q_ptr = row + qh * 128u;
    float q0 = q_ptr[d0], q1 = q_ptr[d1], q2 = q_ptr[d2], q3 = q_ptr[d3];
    if (use_rope) {
        const float c0 = cos_r[d0], s0 = sin_r[d0];
        const float c1 = cos_r[d1], s1 = sin_r[d1];
        float nq0 = q0 * c0 - q2 * s0, nq2 = q2 * c0 + q0 * s0;
        float nq1 = q1 * c1 - q3 * s1, nq3 = q3 * c1 + q1 * s1;
        q0 = nq0; q1 = nq1; q2 = nq2; q3 = nq3;
    }

    const float scale = 0.08838834764831845f;
    float m_i = -1e30f, l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (uint32_t j = 0; j <= pos; ++j) {
        const float* kr = kc_take + size_t(j) * 256u;
        const float* vr = vc_take + size_t(j) * 256u;
        float dot = q0 * kr[d0] + q1 * kr[d1] + q2 * kr[d2] + q3 * kr[d3];
        dot = __shfl_sync(0xFFFFFFFFu, c2_warp_sum(dot), 0) * scale;
        float m_new = fmaxf(m_i, dot);
        float alpha = expf(m_i - m_new);
        float beta  = expf(dot - m_new);
        l_i = l_i * alpha + beta;
        o0 = fmaf(beta, vr[d0], o0 * alpha);
        o1 = fmaf(beta, vr[d1], o1 * alpha);
        o2 = fmaf(beta, vr[d2], o2 * alpha);
        o3 = fmaf(beta, vr[d3], o3 * alpha);
        m_i = m_new;
    }
    const float inv = 1.0f / l_i;
    float* out = reinterpret_cast<float*>(p.b5) + size_t(b) * 2048u + qh * 128u;
    out[d0] = o0 * inv; out[d1] = o1 * inv; out[d2] = o2 * inv; out[d3] = o3 * inv;
}

// =========================================================================
// 7. Elementwise & Layout Ops for Prefill, Flow, and AR Loop
// =========================================================================

// Embed gather: out[m, H] = embed_bf16[ids[m], 0..H]
// b0: ids (uint32_t [M]), b1: embed_w (bf16 [V, H]), b2: out (f32 [M, H]); a0=M, a1=H
extern "C" __global__ void __launch_bounds__(256)
c2_embed_gather(TtsOpArgs p) {
    const uint32_t M = p.a0, H = p.a1;
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t id = reinterpret_cast<const uint32_t*>(p.b0)[m];
    const uint16_t* src = reinterpret_cast<const uint16_t*>(p.b1) + size_t(id) * H;
    float* dst = reinterpret_cast<float*>(p.b2) + size_t(m) * H;
    for (uint32_t i = threadIdx.x; i < H; i += 256u) {
        dst[i] = c2_bf16_to_f32(src[i]);
    }
}

// SiLU in-place over n floats (b0: x, a0=n)
extern "C" __global__ void __launch_bounds__(256)
c2_silu_inplace(TtsOpArgs p) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= p.a0) return;
    float* x = reinterpret_cast<float*>(p.b0);
    x[i] = c2_silu(x[i]);
}

// FSQ in-place over n floats: rounds_to_bf16(clamp(roundf(tanhf(x) * scale) / scale, -1, 1))
// b0: x, a0=n, f0=scale (9.0)
extern "C" __global__ void __launch_bounds__(256)
c2_fsq_inplace(TtsOpArgs p) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= p.a0) return;
    float* x = reinterpret_cast<float*>(p.b0);
    const float s = p.f0;
    float q = roundf(tanhf(x[i]) * s) / s;
    q = fminf(1.0f, fmaxf(-1.0f, q));
    x[i] = c2_bf16_to_f32(c2_f32_to_bf16_rn(q));
}

// Build flow input sequence seq[2*B, 11, H] (H=1024):
//   row r = (neg ? B : 0) + b:
//     t in 0..2: neg ? 0 : mu[b, t]
//     t == 2:    t_emb[step]
//     t in 3..7: cond[b, t-3]
//     t in 7..11: xp[b, t-7]
// b0: seq_out, b1: mu [B, 2, H], b2: t_emb [steps, H], b3: cond [B, 4, H], b4: xp [B, 4, H]
// a0=B, a1=H (1024), a2=step; grid: (2*B*11, 1, 1), block: 256
extern "C" __global__ void __launch_bounds__(256)
c2_flow_seq_build(TtsOpArgs p) {
    const uint32_t B = p.a0, H = p.a1, step = p.a2;
    const uint32_t row = blockIdx.x;
    if (row >= 2u * B * 11u) return;
    const uint32_t r = row / 11u;
    const uint32_t t = row % 11u;
    const bool neg = (r >= B);
    const uint32_t b = neg ? (r - B) : r;

    float* dst = reinterpret_cast<float*>(p.b0) + size_t(row) * H;
    const float* src = nullptr;
    if (t < 2u) {
        if (!neg) src = reinterpret_cast<const float*>(p.b1) + (size_t(b) * 2u + t) * H;
    } else if (t == 2u) {
        src = reinterpret_cast<const float*>(p.b2) + size_t(step) * H;
    } else if (t < 7u) {
        src = reinterpret_cast<const float*>(p.b3) + (size_t(b) * 4u + (t - 3u)) * H;
    } else {
        src = reinterpret_cast<const float*>(p.b4) + (size_t(b) * 4u + (t - 7u)) * H;
    }

    for (uint32_t i = threadIdx.x; i < H; i += 256u) {
        dst[i] = src ? src[i] : 0.0f;
    }
}

// Flow Euler CFG guidance update per take b < B:
//   pos = vel[b, 0..256], neg = vel[B + b, 0..256]
//   st = sum(pos * neg) / (sum(neg * neg) + 1e-8)
//   base = neg * st; guided = base + w * (pos - base); x[b] -= dt * guided
// b0: x [B, 256], b1: vel [2*B, 256], b2: sched [steps, 2] ({w, dt}); a0=B, a1=step
// grid: (B, 1, 1), block: 256
extern "C" __global__ void __launch_bounds__(256)
c2_flow_update(TtsOpArgs p) {
    const uint32_t B = p.a0, step = p.a1;
    const uint32_t b = blockIdx.x;
    if (b >= B) return;
    const uint32_t tid = threadIdx.x; // 0..255
    const float* vel = reinterpret_cast<const float*>(p.b1);
    const float pos = vel[size_t(b) * 256u + tid];
    const float neg = vel[size_t(B + b) * 256u + tid];

    float pn = c2_warp_sum(pos * neg);
    float nn = c2_warp_sum(neg * neg);
    __shared__ float s_pn[8], s_nn[8];
    if ((tid & 31u) == 0u) {
        s_pn[tid >> 5] = pn;
        s_nn[tid >> 5] = nn;
    }
    __syncthreads();
    if (tid < 8u) {
        float a = s_pn[tid], c = s_nn[tid];
        a += __shfl_down_sync(0xFFu, a, 4); c += __shfl_down_sync(0xFFu, c, 4);
        a += __shfl_down_sync(0xFFu, a, 2); c += __shfl_down_sync(0xFFu, c, 2);
        a += __shfl_down_sync(0xFFu, a, 1); c += __shfl_down_sync(0xFFu, c, 1);
        if (tid == 0u) s_pn[0] = a / (c + 1e-8f);
    }
    __syncthreads();
    const float st = s_pn[0];
    const float* sched = reinterpret_cast<const float*>(p.b2) + size_t(step) * 2u;
    const float w = sched[0];
    const float dt = sched[1];
    const float base = neg * st;
    const float guided = base + w * (pos - base);
    float* x = reinterpret_cast<float*>(p.b0) + size_t(b) * 256u;
    x[tid] -= dt * guided;
}

// Build feat_encoder input enc_in[B, 5, H]: row 0 = special_token[H], rows 1..5 = feat[b, 0..4, H]
// b0: enc_in, b1: special [H], b2: feat [B, 4, H]; a0=B, a1=H (1024); grid: (B*5, 1, 1), block: 256
extern "C" __global__ void __launch_bounds__(256)
c2_enc_build(TtsOpArgs p) {
    const uint32_t B = p.a0, H = p.a1;
    const uint32_t row = blockIdx.x;
    if (row >= B * 5u) return;
    const uint32_t b = row / 5u;
    const uint32_t t = row % 5u;
    const float* src = (t == 0u)
        ? reinterpret_cast<const float*>(p.b1)
        : (reinterpret_cast<const float*>(p.b2) + (size_t(b) * 4u + (t - 1u)) * H);
    float* dst = reinterpret_cast<float*>(p.b0) + size_t(row) * H;
    for (uint32_t i = threadIdx.x; i < H; i += 256u) dst[i] = src[i];
}

// Gather row 0 of each take from enc_in[B, 5, H] -> enc_cls[B, H] (or strided row copy)
// b0: src [B, stride_rows, H], b1: dst [B, H]; a0=B, a1=H, a2=stride_rows; grid: (B, 1, 1), block: 256
extern "C" __global__ void __launch_bounds__(256)
c2_gather_first_row(TtsOpArgs p) {
    const uint32_t B = p.a0, H = p.a1, stride_rows = p.a2;
    const uint32_t b = blockIdx.x;
    if (b >= B) return;
    const float* src = reinterpret_cast<const float*>(p.b0) + size_t(b) * stride_rows * H;
    float* dst = reinterpret_cast<float*>(p.b1) + size_t(b) * H;
    for (uint32_t i = threadIdx.x; i < H; i += 256u) dst[i] = src[i];
}

// Concat two [M, H] matrices row-wise into [M, 2*H]: dst[m] = [a[m] | b[m]] (b1==0 -> zeros)
// b0: a [M, H], b1: b [M, H] (optional), b2: dst [M, 2*H]; a0=M, a1=H; grid: (M, 1, 1), block: 256
extern "C" __global__ void __launch_bounds__(256)
c2_concat_rows(TtsOpArgs p) {
    const uint32_t M = p.a0, H = p.a1;
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const float* a = reinterpret_cast<const float*>(p.b0) + size_t(m) * H;
    const float* b = p.b1 ? (reinterpret_cast<const float*>(p.b1) + size_t(m) * H) : nullptr;
    float* dst = reinterpret_cast<float*>(p.b2) + size_t(m) * (2u * H);
    for (uint32_t i = threadIdx.x; i < H; i += 256u) {
        dst[i]     = a[i];
        dst[H + i] = b ? b[i] : 0.0f;
    }
}

// Copy noise[b, patch, 0..256] -> x[b, 0..256] (dir=0) or x[b, 0..256] -> patches[b, patch, 0..256] (dir=1)
// Reads patch = d_aux[a2] so CUDA Graphs work across all patches.
// b0: x [B, 256], b1: pool [B, cap, 256], b2: d_aux; a0=B, a1=cap, a2=aux_patch_idx, a3=dir (0:in, 1:out)
// grid: (B, 1, 1), block: 256
extern "C" __global__ void __launch_bounds__(256)
c2_copy_patch(TtsOpArgs p) {
    const uint32_t B = p.a0, cap = p.a1, dir = p.a3;
    const uint32_t b = blockIdx.x;
    if (b >= B) return;
    const uint32_t patch = reinterpret_cast<const uint32_t*>(p.b2)[p.a2];
    const uint32_t i = threadIdx.x;
    float* x = reinterpret_cast<float*>(p.b0) + size_t(b) * 256u;
    float* pool = reinterpret_cast<float*>(p.b1) + (size_t(b) * cap + patch) * 256u;
    if (dir == 0u) x[i] = pool[i]; else pool[i] = x[i];
}

// =========================================================================
// 8. 48 kHz Pure-FP32 CUDA Vocoder Kernels (`c2_voc_*`, >115 dB SNR vs MLX)
// =========================================================================

// Snake activation: out[i] = v + sin(a*v)^2 / (a + 1e-9), optional affine v = v*sr_scale + sr_bias
// b0: x, b1: out, b2: alpha[C], b3: sr_scale[C], b4: sr_bias[C]; a0=L*C, a1=C, a2=flags (bit0: affine)
extern "C" __global__ void __launch_bounds__(256)
c2_voc_snake(TtsOpArgs p) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= p.a0) return;
    const uint32_t c = i % p.a1;
    float v = reinterpret_cast<const float*>(p.b0)[i];
    if (p.a2 & 1u) {
        v = fmaf(v, reinterpret_cast<const float*>(p.b3)[c], reinterpret_cast<const float*>(p.b4)[c]);
    }
    const float a = reinterpret_cast<const float*>(p.b2)[c];
    const float s = sinf(a * v);
    reinterpret_cast<float*>(p.b1)[i] = v + (s * s) / (a + 1e-9f);
}

// Causal depthwise conv k=7 with dilation `dil` and left context `hist[pad, C]`
// b0: x [L, C], b1: out [L, C], b2: hist [pad, C], b3: w [C, 7], b4: bias [C]
// a0=L, a1=C, a2=dil, a3=pad (6*dil); grid: (ceil(L*C/256), 1, 1), block: 256
extern "C" __global__ void __launch_bounds__(256)
c2_voc_dw_conv(TtsOpArgs p) {
    const uint32_t L = p.a0, C = p.a1, dil = p.a2, pad = p.a3;
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= L * C) return;
    const uint32_t t = idx / C;
    const uint32_t c = idx % C;
    const float* x = reinterpret_cast<const float*>(p.b0);
    const float* hist = reinterpret_cast<const float*>(p.b2);
    const float* wc = reinterpret_cast<const float*>(p.b3) + size_t(c) * 7u;
    float acc = reinterpret_cast<const float*>(p.b4)[c];
    #pragma unroll
    for (uint32_t j = 0; j < 7u; ++j) {
        const uint32_t back = (6u - j) * dil;
        const float xv = (t >= back) ? x[size_t(t - back) * C + c]
                                     : hist[size_t(pad + t - back) * C + c];
        acc = fmaf(wc[j], xv, acc);
    }
    reinterpret_cast<float*>(p.b1)[idx] = acc;
}

// Pure-FP32 Tiled GEMM (`BM=32, BN=64, BK=16`, 256 threads = 16x16, 2x4 outputs/thread)
// Shared by BOTH pointwise 1x1 conv (`stride=1`) AND repacked multi-phase ConvTranspose1d (`grid.z = stride`):
//   phase = blockIdx.z (0..stride-1)
//   W_phase = W + phase * (N * K)   (repacked [stride, C_out, K])
//   out[(m * stride + phase) * N + n] = X[m * x_stride .. +K] . W_phase[n, 0..K] + bias[n] (+ prev if accum)
// b0: X, b1: W, b2: out, b3: bias
// a0=K, a1=N (C_out), a2=M (L), a3=flags (bit0:bias, bit1:accum), a4=x_stride, a5=stride (1 for pw)
// grid: (ceil(N/64), ceil(M/32), stride), block: 256
extern "C" __global__ void __launch_bounds__(256)
c2_voc_gemm_32x64(TtsOpArgs p) {
    constexpr int BM = 32, BN = 64, BK = 16;
    const uint32_t K = p.a0, N = p.a1, M = p.a2, flags = p.a3;
    const uint32_t xs = p.a4;
    const uint32_t stride = p.a5 > 0u ? p.a5 : 1u;
    const uint32_t phase = blockIdx.z;

    const uint32_t n0 = blockIdx.x * BN;
    const uint32_t m0 = blockIdx.y * BM;
    if (n0 >= N || m0 >= M) return;

    const float* X = reinterpret_cast<const float*>(p.b0);
    const float* W = reinterpret_cast<const float*>(p.b1) + size_t(phase) * N * K;
    float* out = reinterpret_cast<float*>(p.b2);
    const float* bias = (flags & 1u) ? reinterpret_cast<const float*>(p.b3) : nullptr;

    __shared__ float As[2][BM][BK + 1];
    __shared__ float Bs[2][BK][BN + 1];

    const uint32_t tid = threadIdx.x;
    const uint32_t ty = tid >> 4;  // 0..15 -> 2 rows of M (ty*2, ty*2+1)
    const uint32_t tx = tid & 15u; // 0..15 -> 4 cols of N (tx*4 .. tx*4+3)

    float acc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};

    auto load_tile = [&](uint32_t kb, int st) {
        // Load As[st][32][16] (512 floats = 2 per thread)
        #pragma unroll
        for (uint32_t i = tid; i < BM * BK; i += 256u) {
            const uint32_t r = i >> 4;
            const uint32_t c = i & 15u;
            const uint32_t gm = m0 + r;
            const uint32_t gk = kb + c;
            As[st][r][c] = (gm < M && gk < K) ? X[size_t(gm) * xs + gk] : 0.0f;
        }
        // Load Bs[st][16][64] transposed from W[n0..n0+64, kb..kb+16] (1024 floats = 4 per thread)
        #pragma unroll
        for (uint32_t i = tid; i < BN * BK; i += 256u) {
            const uint32_t nr = i >> 4;
            const uint32_t kc = i & 15u;
            const uint32_t gn = n0 + nr;
            const uint32_t gk = kb + kc;
            Bs[st][kc][nr] = (gn < N && gk < K) ? W[size_t(gn) * K + gk] : 0.0f;
        }
    };

    const uint32_t k_tiles = (K + BK - 1u) / BK;
    if (k_tiles > 0u) {
        load_tile(0u, 0);
        __syncthreads();
        for (uint32_t kt = 0; kt < k_tiles; ++kt) {
            const int cur = int(kt & 1u);
            const int nxt = cur ^ 1;
            if (kt + 1u < k_tiles) load_tile((kt + 1u) * BK, nxt);

            #pragma unroll
            for (int k = 0; k < BK; ++k) {
                float a0 = As[cur][ty * 2u][k];
                float a1 = As[cur][ty * 2u + 1u][k];
                float b0 = Bs[cur][k][tx * 4u];
                float b1 = Bs[cur][k][tx * 4u + 1u];
                float b2 = Bs[cur][k][tx * 4u + 2u];
                float b3 = Bs[cur][k][tx * 4u + 3u];
                acc[0][0] = fmaf(a0, b0, acc[0][0]);
                acc[0][1] = fmaf(a0, b1, acc[0][1]);
                acc[0][2] = fmaf(a0, b2, acc[0][2]);
                acc[0][3] = fmaf(a0, b3, acc[0][3]);
                acc[1][0] = fmaf(a1, b0, acc[1][0]);
                acc[1][1] = fmaf(a1, b1, acc[1][1]);
                acc[1][2] = fmaf(a1, b2, acc[1][2]);
                acc[1][3] = fmaf(a1, b3, acc[1][3]);
            }
            if (kt + 1u < k_tiles) __syncthreads();
        }
    }

    const bool accum = (flags & 2u) != 0u;
    #pragma unroll
    for (uint32_t dr = 0; dr < 2u; ++dr) {
        const uint32_t gm = m0 + ty * 2u + dr;
        if (gm >= M) continue;
        float* dst_row = out + (size_t(gm) * stride + phase) * N;
        #pragma unroll
        for (uint32_t dc = 0; dc < 4u; ++dc) {
            const uint32_t gn = n0 + tx * 4u + dc;
            if (gn < N) {
                float v = acc[dr][dc] + (bias ? bias[gn] : 0.0f);
                if (accum) dst_row[gn] += v; else dst_row[gn] = v;
            }
        }
    }
}

// Final vocoder causal conv k=7 (32 -> 1) + tanh
// b0: x [L, 32], b1: out [L], b2: hist [6, 32], b3: w [7, 32], b4: bias [1]; a0=L
extern "C" __global__ void __launch_bounds__(256)
c2_voc_out_conv(TtsOpArgs p) {
    const uint32_t L = p.a0;
    const uint32_t t = blockIdx.x * 256u + threadIdx.x;
    if (t >= L) return;
    const float* x = reinterpret_cast<const float*>(p.b0);
    const float* hist = reinterpret_cast<const float*>(p.b2);
    const float* w = reinterpret_cast<const float*>(p.b3);
    float acc = reinterpret_cast<const float*>(p.b4)[0];
    #pragma unroll
    for (uint32_t j = 0; j < 7u; ++j) {
        const uint32_t back = 6u - j;
        const float* xr = (t >= back) ? (x + size_t(t - back) * 32u)
                                      : (hist + size_t(6u + t - back) * 32u);
        const float* wr = w + size_t(j) * 32u;
        #pragma unroll
        for (uint32_t k = 0; k < 32u; ++k) {
            acc = fmaf(wr[k], xr[k], acc);
        }
    }
    reinterpret_cast<float*>(p.b1)[t] = tanhf(acc);
}
