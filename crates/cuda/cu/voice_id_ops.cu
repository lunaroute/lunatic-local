// Native FP32 CUDA kernels for SpeechBrain ECAPA-TDNN speaker embeddings (`voice_id.rs`),
// mirroring `model::speaker_embedding::ecapa` op for op (channel-major `[C, T]` activations,
// reflect-padded Conv1d, folded BatchNorm1d, ReLU / Tanh, SE block, global-context attentive
// statistics pooling). Every Conv1d runs as im2col (reflect gather) + a tiled FP32 GEMM, so the
// weights are used in their PyTorch `[c_out, c_in * k]` layout verbatim. No tensor cores: the
// GPU embedding matches the CPU engine to ~1e-6, which the speaker-identification thresholds
// and the parity tests rely on.
//
// `sm_86` Ampere + `sm_120a` / `sm_121a` Blackwell; every kernel takes the generic 112-byte
// `TtsOpArgs` layout (`b0..b7` pointers, `a0..a7` u32, `f0..f3` f32).
#include "common.cuh"

struct VoiceIdArgs {
    uint64_t b0, b1, b2, b3, b4, b5, b6, b7;
    uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
    float f0, f1, f2, f3;
};
static_assert(sizeof(VoiceIdArgs) == 112, "VoiceIdArgs layout");

// PyTorch `F.pad(mode = "reflect")` index (never repeats the edge sample).
LF_DEV int vi_reflect(int p, int t) {
    if (t <= 1) return 0;
    int max = t - 1;
    while (p < 0 || p > max) {
        if (p < 0) {
            p = -p;
        } else {
            p = 2 * max - p;
        }
    }
    return p;
}

// ---------------------------------------------------------------------------
// vi_transpose_cl: fbank `[T, M]` (frame-major) -> `[M, T]` channel-major.
// b0 = src f32, b1 = dst f32, a0 = M, a1 = T. grid = ceil(M * T / 256), block = 256.
// ---------------------------------------------------------------------------
LF_KERNEL(vi_transpose_cl, VoiceIdArgs) {
    int m = (int)a.a0, t_len = (int)a.a1;
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)m * (uint64_t)t_len;
    if (i >= total) return;
    uint32_t t = (uint32_t)(i % (uint64_t)t_len);
    uint32_t mi = (uint32_t)(i / (uint64_t)t_len);
    ((float*)a.b1)[(size_t)mi * t_len + t] = ((const float*)a.b0)[(size_t)t * m + mi];
}

// ---------------------------------------------------------------------------
// vi_im2col_reflect: channel-major `x [C_in, T]` -> `col [C_in * K, T]` with
// `col[(c * K + ki) * T + t] = x[c, reflect(t + ki * D - pad)] (+ y[c, src] when b2 != 0)`.
// b0 = x, b1 = col, b2 = optional y (0 = none), a0 = C_in, a1 = T, a2 = K, a3 = pad, a4 = D.
// grid = ceil(C_in * K * T / 256), block = 256.
// ---------------------------------------------------------------------------
LF_KERNEL(vi_im2col_reflect, VoiceIdArgs) {
    int c = (int)a.a0, t_len = (int)a.a1, kk = (int)a.a2, pad = (int)a.a3, d = (int)a.a4;
    uint64_t total = (uint64_t)c * kk * t_len;
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    uint32_t t = (uint32_t)(i % (uint64_t)t_len);
    uint32_t ck = (uint32_t)(i / (uint64_t)t_len);
    uint32_t ci = ck / kk, ki = ck % kk;
    int src = vi_reflect((int)t + (int)ki * d - pad, t_len);
    size_t idx = (size_t)ci * t_len + src;
    float v = ((const float*)a.b0)[idx];
    if (a.b2) v += ((const float*)a.b2)[idx];
    ((float*)a.b1)[i] = v;
}

// ---------------------------------------------------------------------------
// vi_gemv: `out[M] = post(A[M, K] * x[K] + bias[M])`, warp-per-row FP32 GEMV for N = 1
// (`se_conv1`, `se_conv2`, `asp_tdnn_ctx`, `fc`).
// b0 = A, b1 = x, b2 = out, b3 = bias (0 = none), b4 = bn_scale (0 = none), b5 = bn_shift (0 = none),
// a0 = M, a2 = K, a3 = flags (bit 0 relu, bit 1 tanh).
// grid = [ceil(M / 4)], block = 128 (4 warps/block).
// ---------------------------------------------------------------------------
LF_KERNEL(vi_gemv, VoiceIdArgs) {
    const int M = (int)a.a0, K = (int)a.a2;
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row = (int)blockIdx.x * 4 + wid;
    if (row >= M) return;
    const float* A = (const float*)a.b0 + (size_t)row * K;
    const float* x = (const float*)a.b1;
    float acc = 0.f;
    if (((K & 3) == 0) && (((size_t)A & 15u) == 0u) && (((size_t)x & 15u) == 0u)) {
        int k4 = K >> 2;
        const float4* A4 = (const float4*)A;
        const float4* x4 = (const float4*)x;
        for (int k = lane; k < k4; k += 32) {
            float4 av = __ldg(A4 + k);
            float4 xv = __ldg(x4 + k);
            acc = fmaf(av.x, xv.x, acc);
            acc = fmaf(av.y, xv.y, acc);
            acc = fmaf(av.z, xv.z, acc);
            acc = fmaf(av.w, xv.w, acc);
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            acc = fmaf(__ldg(A + k), __ldg(x + k), acc);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) {
        if (a.b3) acc += ((const float*)a.b3)[row];
        if (a.a3 & 1u) acc = fmaxf(acc, 0.f);
        if (a.b4) acc = fmaf(acc, ((const float*)a.b4)[row], a.b5 ? ((const float*)a.b5)[row] : 0.f);
        if (a.a3 & 2u) acc = tanhf(acc);
        ((float*)a.b2)[row] = acc;
    }
}

// ---------------------------------------------------------------------------
// vi_gemm: `C[M, N] = post(A[M, K] * B[K, N] + bias[M])`, all row-major FP32.
// 128x128 block tiles, K step 8, 16x16 threads with 8x8 register tiles, `float4` global loads,
// zero cuBLAS. b0 = A, b1 = B, b2 = C, b3 = bias (0 = none), b4 = bn_scale (0 = none),
// b5 = bn_shift (0 = none), a0 = M, a1 = N, a2 = K, a3 = flags (bit 0 relu, bit 1 tanh).
// grid = [ceil(M / 128), ceil(N / 128)], block = 256. `M`, `N` and `K` may be arbitrary
// (scalar tails for the last partial tiles).
// ---------------------------------------------------------------------------
#define VI_BM 128
#define VI_BN 128
#define VI_BK 8

LF_KERNEL(vi_gemm, VoiceIdArgs) {
    const int M = (int)a.a0, N = (int)a.a1, K = (int)a.a2;
    __shared__ __align__(16) float As[VI_BM][VI_BK];
    __shared__ __align__(16) float Bs[VI_BK][VI_BN + 4];
    const float* A = (const float*)a.b0;
    const float* B = (const float*)a.b1;
    float* C = (float*)a.b2;
    const float* bias = (const float*)a.b3;
    int tid = (int)threadIdx.x;
    int tx = tid & 15, ty = tid >> 4;
    int m0 = (int)blockIdx.x * VI_BM, n0 = (int)blockIdx.y * VI_BN;

    float acc[8][8];
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.f;

    for (int k0 = 0; k0 < K; k0 += VI_BK) {
        // A tile: 128 rows x 8 k -> one float4 per thread (256 loads); scalar tail for K % 4.
        {
            int r = tid >> 1, h = (tid & 1) * 4;
            int gr = m0 + r;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (gr < M) {
                const float* src = A + (size_t)gr * K + k0 + h;
                // float4 needs a 16-byte aligned address (row stride K need not be a multiple of 4).
                if ((k0 + h + 3 < K) && ((((size_t)gr * K + k0 + h) & 3u) == 0u)) {
                    v = __ldg((const float4*)src);
                } else {
                    v.x = (k0 + h + 0 < K) ? src[0] : 0.f;
                    v.y = (k0 + h + 1 < K) ? src[1] : 0.f;
                    v.z = (k0 + h + 2 < K) ? src[2] : 0.f;
                    v.w = (k0 + h + 3 < K) ? src[3] : 0.f;
                }
            }
            As[r][h + 0] = v.x;
            As[r][h + 1] = v.y;
            As[r][h + 2] = v.z;
            As[r][h + 3] = v.w;
        }
        // B tile: 8 rows x 128 cols -> one float4 per thread (256 loads); scalar tails for K and N.
        {
            int k = tid >> 5, c = (tid & 31) * 4;
            int gc = n0 + c, gk = k0 + k;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (gk < K) {
                const float* src = B + (size_t)gk * N;
                if ((gc + 3 < N) && ((((size_t)gk * N + gc) & 3u) == 0u)) {
                    v = __ldg((const float4*)(src + gc));
                } else {
                    v.x = (gc + 0 < N) ? src[gc + 0] : 0.f;
                    v.y = (gc + 1 < N) ? src[gc + 1] : 0.f;
                    v.z = (gc + 2 < N) ? src[gc + 2] : 0.f;
                    v.w = (gc + 3 < N) ? src[gc + 3] : 0.f;
                }
            }
            Bs[k][c + 0] = v.x;
            Bs[k][c + 1] = v.y;
            Bs[k][c + 2] = v.z;
            Bs[k][c + 3] = v.w;
        }
        __syncthreads();
        float a[8], b[8];
#pragma unroll
        for (int k = 0; k < VI_BK; ++k) {
#pragma unroll
            for (int r = 0; r < 8; ++r) a[r] = As[ty * 8 + r][k];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                float4 v = *(const float4*)(&Bs[k][tx * 8 + c * 4]);
                b[c * 4 + 0] = v.x;
                b[c * 4 + 1] = v.y;
                b[c * 4 + 2] = v.z;
                b[c * 4 + 3] = v.w;
            }
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                float ar = a[r];
#pragma unroll
                for (int c = 0; c < 8; ++c) acc[r][c] = fmaf(ar, b[c], acc[r][c]);
            }
        }
        __syncthreads();
    }

    const float* bn_s = (const float*)a.b4;
    const float* bn_sh = (const float*)a.b5;
    const uint32_t flags = a.a3;
    int gr0 = m0 + ty * 8, gc0 = n0 + tx * 8;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        int gr = gr0 + r;
        if (gr >= M) continue;
        float bv = bias ? bias[gr] : 0.f;
        float sv = bn_s ? bn_s[gr] : 1.f;
        float shv = bn_sh ? bn_sh[gr] : 0.f;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            int gc = gc0 + c;
            if (gc < N) {
                float v = acc[r][c] + bv;
                if (flags & 1u) v = fmaxf(v, 0.f);
                if (bn_s) v = fmaf(v, sv, shv);
                if (flags & 2u) v = tanhf(v);
                C[(size_t)gr * N + gc] = v;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tensor-Core TF32 GEMM (`mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32`):
//   `C[M, N] = post(A[M, K] * B[K, N] + bias[M])` with full FP32 8-bit exponent and
//   10-bit TF32 mantissa (`cvt.rna.tf32.f32`).
//   Template parameters:
//     BM, BN: block tile dimensions (multiples of 16)
//     WM, WN: warp grid (WM * WN = warps/block; each warp owns (BM/WM) x (BN/WN))
//   BK = 16 (2 k-steps of 8 per SMEM tile), padded strides avoid SMEM bank conflicts.
//   Handles arbitrary M, N, K with zero-padded scalar tails.
// ---------------------------------------------------------------------------
LF_DEV uint32_t vi_f32_to_tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

template <int BM, int BN, int WM, int WN>
LF_DEV void vi_gemm_tf32_impl(const VoiceIdArgs& a) {
    constexpr int BK = 16;
    constexpr int NTHREADS = WM * WN * 32;
    constexpr int TM = (BM / WM) / 16; // 16-row MMA tiles per warp
    constexpr int TN = (BN / WN) / 8;  // 8-col MMA tiles per warp

    const int M = (int)a.a0, N = (int)a.a1, K = (int)a.a2;
    const float* A = (const float*)a.b0;
    const float* B = (const float*)a.b1;
    float* C = (float*)a.b2;
    const float* bias = (const float*)a.b3;
    const float* bn_s = (const float*)a.b4;
    const float* bn_sh = (const float*)a.b5;
    const uint32_t flags = a.a3;

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wm = wid / WN;
    const int wn = wid % WN;
    const int g = lane >> 2;  // 0..7
    const int tg = lane & 3;  // 0..3
    const int m0 = (int)blockIdx.x * BM;
    const int n0 = (int)blockIdx.y * BN;

    __shared__ __align__(16) uint32_t As[2][BM][BK + 4];
    __shared__ __align__(16) uint32_t Bs[2][BK][BN + 4];

    float acc[TM][TN][4];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;

    const bool a_vec_ok = ((K & 3) == 0) && (((size_t)A & 15u) == 0u);
    const bool b_vec_ok = ((N & 3) == 0) && (((size_t)B & 15u) == 0u);

    auto load_tile = [&](int st, int k0) {
        for (int idx = tid; idx < BM * (BK / 4); idx += NTHREADS) {
            int r = idx >> 2;
            int kc = (idx & 3) << 2;
            int gr = m0 + r;
            int gk = k0 + kc;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (gr < M) {
                const float* src = A + (size_t)gr * K + gk;
                if (a_vec_ok && (gk + 3 < K)) {
                    v = __ldg((const float4*)src);
                } else {
                    v.x = (gk + 0 < K) ? src[0] : 0.f;
                    v.y = (gk + 1 < K) ? src[1] : 0.f;
                    v.z = (gk + 2 < K) ? src[2] : 0.f;
                    v.w = (gk + 3 < K) ? src[3] : 0.f;
                }
            }
            As[st][r][kc + 0] = vi_f32_to_tf32(v.x);
            As[st][r][kc + 1] = vi_f32_to_tf32(v.y);
            As[st][r][kc + 2] = vi_f32_to_tf32(v.z);
            As[st][r][kc + 3] = vi_f32_to_tf32(v.w);
        }
        for (int idx = tid; idx < BK * (BN / 4); idx += NTHREADS) {
            int k = idx / (BN / 4);
            int nc = (idx % (BN / 4)) << 2;
            int gk = k0 + k;
            int gc = n0 + nc;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (gk < K) {
                const float* src = B + (size_t)gk * N + gc;
                if (b_vec_ok && (gc + 3 < N)) {
                    v = __ldg((const float4*)src);
                } else {
                    v.x = (gc + 0 < N) ? src[0] : 0.f;
                    v.y = (gc + 1 < N) ? src[1] : 0.f;
                    v.z = (gc + 2 < N) ? src[2] : 0.f;
                    v.w = (gc + 3 < N) ? src[3] : 0.f;
                }
            }
            Bs[st][k][nc + 0] = vi_f32_to_tf32(v.x);
            Bs[st][k][nc + 1] = vi_f32_to_tf32(v.y);
            Bs[st][k][nc + 2] = vi_f32_to_tf32(v.z);
            Bs[st][k][nc + 3] = vi_f32_to_tf32(v.w);
        }
    };

    auto mma_tile = [&](int st) {
#pragma unroll
        for (int kk = 0; kk < BK; kk += 8) {
            uint32_t ar[TM][4];
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                int r0 = wm * (TM * 16) + i * 16 + g;
                ar[i][0] = As[st][r0][kk + tg];
                ar[i][1] = As[st][r0 + 8][kk + tg];
                ar[i][2] = As[st][r0][kk + tg + 4];
                ar[i][3] = As[st][r0 + 8][kk + tg + 4];
            }
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                int c0 = wn * (TN * 8) + j * 8 + g;
                uint32_t b0 = Bs[st][kk + tg][c0];
                uint32_t b1 = Bs[st][kk + tg + 4][c0];
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[i][j][0]), "+f"(acc[i][j][1]),
                          "+f"(acc[i][j][2]), "+f"(acc[i][j][3])
                        : "r"(ar[i][0]), "r"(ar[i][1]), "r"(ar[i][2]), "r"(ar[i][3]),
                          "r"(b0), "r"(b1));
                }
            }
        }
    };

    if (K > 0) {
        int st = 0;
        load_tile(st, 0);
        __syncthreads();
        for (int k0 = BK; k0 < K; k0 += BK) {
            int nxt = st ^ 1;
            load_tile(nxt, k0);
            mma_tile(st);
            __syncthreads();
            st = nxt;
        }
        mma_tile(st);
    }

    auto epilogue = [&](int gr, int gc, float v) {
        if (gr < M && gc < N) {
            if (bias) v += bias[gr];
            if (flags & 1u) v = fmaxf(v, 0.f);
            if (bn_s) v = fmaf(v, bn_s[gr], bn_sh ? bn_sh[gr] : 0.f);
            if (flags & 2u) v = tanhf(v);
            C[(size_t)gr * N + gc] = v;
        }
    };

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        int r0 = m0 + wm * (TM * 16) + i * 16 + g;
        int r1 = r0 + 8;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            int c0 = n0 + wn * (TN * 8) + j * 8 + tg * 2;
            epilogue(r0, c0, acc[i][j][0]);
            epilogue(r0, c0 + 1, acc[i][j][1]);
            epilogue(r1, c0, acc[i][j][2]);
            epilogue(r1, c0 + 1, acc[i][j][3]);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4)
void vi_gemm_tf32_32x32(const __grid_constant__ VoiceIdArgs a) {
    vi_gemm_tf32_impl<32, 32, 2, 2>(a);
}

extern "C" __global__ __launch_bounds__(128, 4)
void vi_gemm_tf32_64x64(const __grid_constant__ VoiceIdArgs a) {
    vi_gemm_tf32_impl<64, 64, 2, 2>(a);
}

extern "C" __global__ __launch_bounds__(256, 2)
void vi_gemm_tf32_128x128(const __grid_constant__ VoiceIdArgs a) {
    vi_gemm_tf32_impl<128, 128, 4, 2>(a);
}

// ---------------------------------------------------------------------------
// vi_post: in place on `[C, T]`: `x = relu(x) * bn_scale[c] + bn_shift[c]`, then optional
// `tanh`. b0 = x, b1 = scale (0 = 1), b2 = shift (0 = 0), a0 = C, a1 = T, a2 = flags
// (bit 0 relu, bit 1 tanh, bit 2 "bn_shift/scale swapped-off" unused).
// grid = ceil(C * T / 256), block = 256.
// ---------------------------------------------------------------------------
LF_KERNEL(vi_post, VoiceIdArgs) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)a.a0 * a.a1;
    if (i >= total) return;
    uint32_t c = (uint32_t)(i / a.a1);
    float v = ((const float*)a.b0)[i];
    if (a.a2 & 1u) v = fmaxf(v, 0.f);
    float s = a.b1 ? ((const float*)a.b1)[c] : 1.f;
    float sh = a.b2 ? ((const float*)a.b2)[c] : 0.f;
    v = fmaf(v, s, sh);
    if (a.a2 & 2u) v = tanhf(v);
    ((float*)a.b0)[i] = v;
}

// ---------------------------------------------------------------------------
// vi_add: `out = x + y` on `[n]` (`a1 = 0`: `y` absent, `out = x`). grid = ceil(n / 256), block = 256.
// a0 = n, a1 = y present.
// ---------------------------------------------------------------------------
LF_KERNEL(vi_add, VoiceIdArgs) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.a0) return;
    float v = ((const float*)a.b0)[i];
    if (a.a1) v += ((const float*)a.b1)[i];
    ((float*)a.b2)[i] = v;
}

// ---------------------------------------------------------------------------
// vi_time_mean: channel mean over time, `[C, T] -> mean[C]` (FP32 block tree sum * 1 / T).
// b0 = x, b1 = out mean, a0 = C, a1 = T. grid = [C], block = 256.
// ---------------------------------------------------------------------------
LF_KERNEL(vi_time_mean, VoiceIdArgs) {
    const float* x = (const float*)a.b0 + (size_t)blockIdx.x * a.a1;
    int t_len = (int)a.a1;
    float acc = 0.f;
    for (int t = (int)threadIdx.x; t < t_len; t += 256) acc += x[t];
    __shared__ float sh[8];
    // warp reduce
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += sh[w];
        ((float*)a.b1)[blockIdx.x] = total / (float)t_len;
    }
}

// ---------------------------------------------------------------------------
// vi_se_scale: SE block output `out[c, t] = h2[c, t] * sigmoid(se[c]) + x[c, t]`.
// b0 = h2, b1 = se [C], b2 = x (residual), b3 = out, a0 = C, a1 = T.
// ---------------------------------------------------------------------------
LF_KERNEL(vi_se_scale, VoiceIdArgs) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)a.a0 * a.a1;
    if (i >= total) return;
    uint32_t c = (uint32_t)(i / a.a1);
    float g = 1.f / (1.f + __expf(-((const float*)a.b1)[c]));
    ((float*)a.b3)[i] = fmaf(((const float*)a.b0)[i], g, ((const float*)a.b2)[i]);
}

// ---------------------------------------------------------------------------
// vi_stats: per-channel (weighted) mean and `sqrt(max(var, 1e-12))` std over time.
// b0 = x [C, T], b1 = weights [C, T] (0 = uniform 1 / T), b2 = out mean [C], b3 = out std [C],
// a0 = C, a1 = T. grid = [C], block = 256. Mean as f32, variance about the f32 mean (as the CPU
// engine does with f64 accumulation).
// ---------------------------------------------------------------------------
LF_KERNEL(vi_stats, VoiceIdArgs) {
    int c = (int)blockIdx.x, t_len = (int)a.a1;
    const float* x = (const float*)a.b0 + (size_t)c * t_len;
    const float* w = a.b1 ? (const float*)a.b1 + (size_t)c * t_len : nullptr;
    float inv_t = 1.f / (float)t_len;
    float m = 0.f;
    for (int t = (int)threadIdx.x; t < t_len; t += 256) m += (w ? w[t] : inv_t) * x[t];
    __shared__ float sh[8];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) m += __shfl_xor_sync(0xffffffffu, m, off);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = m;
    __syncthreads();
    __shared__ float smean;
    if (threadIdx.x == 0) {
        float total = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) total += sh[k];
        smean = total;
        ((float*)a.b2)[c] = total;
    }
    __syncthreads();
    float mean = smean;
    float var = 0.f;
    for (int t = (int)threadIdx.x; t < t_len; t += 256) {
        float d = x[t] - mean;
        var += (w ? w[t] : inv_t) * d * d;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) var += __shfl_xor_sync(0xffffffffu, var, off);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = var;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) total += sh[k];
        ((float*)a.b3)[c] = sqrtf(fmaxf(total, 1e-12f));
    }
}

// ---------------------------------------------------------------------------
// vi_global_context: ASP global-context input `v [3C, T]`: rows `< C` copy `x`, rows
// `C + c` fill `mean[c]`, rows `2C + c` fill `std[c]`.
// b0 = x [C, T], b1 = mean [C], b2 = std [C], b3 = v [3C, T], a0 = C, a1 = T.
// ---------------------------------------------------------------------------
LF_KERNEL(vi_global_context, VoiceIdArgs) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)3 * a.a0 * a.a1;
    if (i >= total) return;
    uint32_t c3 = (uint32_t)(i / a.a1);
    uint32_t c = c3 % a.a0;
    float v;
    if (c3 < a.a0) {
        v = ((const float*)a.b0)[i];
    } else if (c3 < 2 * a.a0) {
        v = ((const float*)a.b1)[c];
    } else {
        v = ((const float*)a.b2)[c];
    }
    ((float*)a.b3)[i] = v;
}

// ---------------------------------------------------------------------------
// vi_softmax_time: in-place per-channel softmax over time on `scores [C, T]`.
// b0 = scores, a0 = C, a1 = T. grid = [C], block = 256.
// ---------------------------------------------------------------------------
LF_KERNEL(vi_softmax_time, VoiceIdArgs) {
    float* row = (float*)a.b0 + (size_t)blockIdx.x * a.a1;
    int t_len = (int)a.a1;
    __shared__ float sh[8];
    float mx = -INFINITY;
    for (int t = (int)threadIdx.x; t < t_len; t += 256) mx = fmaxf(mx, row[t]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = sh[0];
#pragma unroll
        for (int k = 1; k < 8; ++k) m = fmaxf(m, sh[k]);
        sh[7] = m;
    }
    __syncthreads();
    mx = sh[7];
    float sum = 0.f;
    for (int t = (int)threadIdx.x; t < t_len; t += 256) {
        float e = __expf(row[t] - mx);
        row[t] = e;
        sum += e;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) s += sh[k];
        sh[7] = s;
    }
    __syncthreads();
    float inv = 1.f / sh[7];
    for (int t = (int)threadIdx.x; t < t_len; t += 256) row[t] *= inv;
}

// ---------------------------------------------------------------------------
// vi_finalize: `v = raw - glob_mean` (`/ glob_std[d]` when `std_norm`), L2-normalized.
// b0 = raw [D], b1 = glob_mean [D], b2 = glob_std ([D] or [1]), b3 = out [D],
// a0 = D, a1 = std_norm, a2 = glob_std has length D (else 1). grid = [1], block = 256.
// ---------------------------------------------------------------------------
LF_KERNEL(vi_finalize, VoiceIdArgs) {
    int d_len = (int)a.a0;
    __shared__ float sh[8];
    float v[4];
    int idx[4];
    int n = 0;
    for (int d = (int)threadIdx.x; d < d_len; d += 256) {
        float x = ((const float*)a.b0)[d] - ((const float*)a.b1)[d];
        if (a.a1) {
            float sd = ((const float*)a.b2)[a.a2 ? d : 0];
            x /= sd;
        }
        idx[n] = d;
        v[n] = x;
        ++n;
    }
    float ss = 0.f;
    for (int i = 0; i < n; ++i) ss += v[i] * v[i];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) total += sh[k];
        sh[7] = (total > 0.f) ? rsqrtf(total) : 0.f;
    }
    __syncthreads();
    float inv = sh[7];
    for (int i = 0; i < n; ++i) ((float*)a.b3)[idx[i]] = v[i] * inv;
}

// ===========================================================================
// SpeechBrain fbank frontend (replicates `model::speaker_embedding::fbank::extract`).
// ===========================================================================
// vi_fbank_db: one block per frame `t`: center-padded (pad = n_fft / 2) Hann-windowed 400-point
// direct DFT (`power[k] = re^2 + im^2`), mel filterbank energies, `10 * log10(max(e, amin))`.
// b0 = pcm f32, b1 = window [n_fft], b2 = cos_tab f32 [n_bins * n_fft], b3 = sin_tab f32,
// b4 = mel_fb [n_mels * n_bins], b5 = db out [T, n_mels], b6 = frame_max out [T],
// a0 = pcm_len, a1 = hop, a2 = n_fft, a3 = n_bins, a4 = n_mels, a5 = ranges [n_mels * 2] (lo, hi),
// f0 = amin. grid = [T], block = 256.
LF_KERNEL(vi_fbank_db, VoiceIdArgs) {
    const int n_fft = (int)a.a2, n_bins = (int)a.a3, n_mels = (int)a.a4, hop = (int)a.a1;
    const int pad = n_fft >> 1;
    int t = (int)blockIdx.x, tid = (int)threadIdx.x;
    extern __shared__ float smem[]; // frame[n_fft] | power[n_bins] | red[8]
    float* frame = smem;
    float* power = smem + n_fft;
    float* red = smem + n_fft + n_bins;
    const float* pcm = (const float*)a.b0;
    const float* win = (const float*)a.b1;
    int pcm_len = (int)a.a0;
    long base = (long)t * hop;
    for (int s = tid; s < n_fft; s += 256) {
        long padded = base + s;
        float v = (padded >= pad && padded - pad < pcm_len) ? pcm[padded - pad] : 0.f;
        frame[s] = v * win[s];
    }
    __syncthreads();
    if (tid < n_bins) {
        // Coalesced [n_fft, stride] DFT table layout: 32 warp lanes read 32 contiguous floats per `s`.
        const int stride = (int)a.a5;
        const float* ct = (const float*)a.b2 + tid;
        const float* st = (const float*)a.b3 + tid;
        float re = 0.f, im = 0.f;
        for (int s = 0; s < n_fft; ++s) {
            float x = frame[s];
            re = fmaf(x, __ldg(ct + (size_t)s * stride), re);
            im = fmaf(-x, __ldg(st + (size_t)s * stride), im);
        }
        power[tid] = fmaf(re, re, im * im);
    }
    __syncthreads();
    // red[8] = warp partial maxima for the frame's dB maximum; every thread joins the reduction.
    float db = -INFINITY;
    if (tid < n_mels) {
        const uint32_t* ranges = (const uint32_t*)a.b7;
        int r_lo = (int)ranges[tid * 2], r_hi = (int)ranges[tid * 2 + 1];
        const float* fb = (const float*)a.b4 + (size_t)tid * n_bins;
        float e = 0.f;
        for (int j = r_lo; j < r_hi; ++j) e = fmaf(fb[j], power[j], e);
        db = 10.f * log10f(fmaxf(e, a.f0));
        ((float*)a.b5)[(size_t)t * n_mels + tid] = db;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) db = fmaxf(db, __shfl_xor_sync(0xffffffffu, db, off));
    if ((tid & 31) == 0) red[tid >> 5] = db;
    __syncthreads();
    if (tid == 0) {
        float mx = red[0];
        for (int w = 1; w < 8; ++w) mx = fmaxf(mx, red[w]);
        ((float*)a.b6)[t] = mx;
    }
}

// vi_fbank_norm: top_db floor then per-mel sentence normalization `(v - floor_clamped - mean) / std`
// (`std = 1` unless `a2 = std_norm`; `NORM_EPS = 1e-10` clamp).
// b0 = db [T, n_mels] (in place), b1 = frame_max [T], a0 = T, a1 = n_mels, a2 = std_norm, f0 = top_db.
// grid = [n_mels], block = 256.
LF_KERNEL(vi_fbank_norm, VoiceIdArgs) {
    int m = (int)blockIdx.x, T = (int)a.a0, n_mels = (int)a.a1;
    const float* fmax_row = (const float*)a.b1;
    float* out = (float*)a.b0;
    __shared__ float sh[8];
    float gmax = -INFINITY;
    for (int t = (int)threadIdx.x; t < T; t += 256) gmax = fmaxf(gmax, fmax_row[t]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, off));
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = gmax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = sh[0];
        for (int w = 1; w < 8; ++w) mx = fmaxf(mx, sh[w]);
        sh[7] = mx - a.f0; // floor
    }
    __syncthreads();
    float floor_v = sh[7];
    float sum = 0.f;
    for (int t = (int)threadIdx.x; t < T; t += 256) sum += fmaxf(out[(size_t)t * n_mels + m], floor_v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.f;
        for (int w = 0; w < 8; ++w) total += sh[w];
        sh[6] = total / (float)T; // mean
    }
    __syncthreads();
    float mean = sh[6];
    float istd = 1.f;
    if (a.a2) {
        float var = 0.f;
        for (int t = (int)threadIdx.x; t < T; t += 256) {
            float d = fmaxf(out[(size_t)t * n_mels + m], floor_v) - mean;
            var = fmaf(d, d, var);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) var += __shfl_xor_sync(0xffffffffu, var, off);
        if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = var;
        __syncthreads();
        if (threadIdx.x == 0) {
            float total = 0.f;
            for (int w = 0; w < 8; ++w) total += sh[w];
            sh[5] = total / (float)T;
        }
        __syncthreads();
        istd = 1.f / fmaxf(sqrtf(sh[5]), 1e-10f);
    }
    float* dst_cm = (float*)a.b2;
    for (int t = (int)threadIdx.x; t < T; t += 256) {
        float* p = &out[(size_t)t * n_mels + m];
        float v = (fmaxf(*p, floor_v) - mean) * istd;
        if (dst_cm) {
            dst_cm[(size_t)m * T + t] = v;
        } else {
            *p = v;
        }
    }
}
