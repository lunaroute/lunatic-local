// Native zero-cuBLAS dual-arch (sm_86 RTX 3090 + sm_120a Blackwell) CUDA Vision Encoder (ViT) kernels
// for `mmproj-F16.gguf` / `BF16` / `F32` encoders:
//   - `qwen3vl_merger` (Qwen4-35B-A3B, Qwen3.5/3.6/3.8): 27L ViT (E=1152, 16H x 72D, Vision 2D M-RoPE, 2x2 merge)
//   - `inkling2v` (Inkling-2-Mini): 23L ViT (E=1024, 16H x 64D, CLS + LayerScale + 2D RoPE + 2x2 merge)
//
// Features:
//   - 3-stage XOR-swizzled 128x128x32 cp.async.cg HMMA.16816.F32.F16 Tensor-Core GEMMs (48 KiB SMEM -> 2 CTAs/SM,
//     0 bank conflicts, 1 barrier/tile, software-pipelined ldmatrix, L2 CTA swizzling, fused bias + GELU epilogue)
//   - Double-buffered cp.async.cg register-only-softmax Tensor-Core FlashAttention-2 for Dh=64 and Dh=72 (padded 80)
//   - GPU-native RGB8 normalize + patch packing + bilinear pos_embd interpolation (8x less PCIe H2D traffic)
//   - Vectorized float4 fused LayerNorm + LayerScale + residual, fast 2D Vision/Normal RoPE QKV split, 2x2 spatial merge
//   - All kernels verified `STACK:0 LOCAL:0` and `0` compute-sanitizer racecheck hazards.

#include "common.cuh"
#include <cuda_fp16.h>
#include <float.h>

struct VitOpArgs {
    uint64_t b0;
    uint64_t b1;
    uint64_t b2;
    uint64_t b3;
    uint64_t b4;
    uint64_t b5;
    uint64_t b6;
    uint32_t a0;
    uint32_t a1;
    uint32_t a2;
    uint32_t a3;
    uint32_t a4;
    uint32_t a5;
    float f0;
    float f1;
};

LF_DEV uint32_t vit_pack_half2(float a, float b) {
    __half2 h = __halves2half2(__float2half(a), __float2half(b));
    return *(const uint32_t*)&h;
}

LF_DEV float vit_gelu_tanh(float x) {
    float z = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    z = fmaxf(-10.f, fminf(10.f, z));
    return 0.5f * x * (1.f + tanhf(z));
}

LF_DEV float vit_gelu_erf(float x) {
    return 0.5f * x * (1.f + erff(x * 0.7071067811865475f));
}

LF_DEV void vit_mma_f16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if LF_ARCH >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

LF_DEV void vit_ldsm4_a(uint32_t (&r)[4], const uint16_t* base, int stride, int row_base, int col_base) {
#if LF_ARCH >= 800
    int lane = threadIdx.x & 31;
    int lm = lane >> 3, lr = lane & 7;
    const void* p = base + (row_base + (lm & 1) * 8 + lr) * stride + col_base + (lm >> 1) * 8;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lf_smem_u32(p)));
#else
    r[0] = r[1] = r[2] = r[3] = 0; (void)base; (void)stride; (void)row_base; (void)col_base;
#endif
}

LF_DEV void vit_ldsm4_b(uint32_t (&r)[4], const uint16_t* base, int stride, int row_base, int col_base) {
#if LF_ARCH >= 800
    int lane = threadIdx.x & 31;
    int lm = lane >> 3, lr = lane & 7;
    const void* p = base + (row_base + (lm >> 1) * 8 + lr) * stride + col_base + (lm & 1) * 8;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lf_smem_u32(p)));
#else
    r[0] = r[1] = r[2] = r[3] = 0; (void)base; (void)stride; (void)row_base; (void)col_base;
#endif
}

LF_DEV void vit_ldsm4_bt(uint32_t (&r)[4], const uint16_t* base, int stride, int k_base, int d_base) {
#if LF_ARCH >= 800
    int lane = threadIdx.x & 31;
    int lm = lane >> 3, lr = lane & 7;
    const void* p = base + (k_base + (lm & 1) * 8 + lr) * stride + d_base + (lm >> 1) * 8;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lf_smem_u32(p)));
#else
    r[0] = r[1] = r[2] = r[3] = 0; (void)base; (void)stride; (void)k_base; (void)d_base;
#endif
}

// Bank-conflict-free XOR-swizzled ldmatrix helpers for STR=32 (64B/row) 3-stage SMEM tiles!
LF_DEV void vit_ldsm4_swz_a(uint32_t (&r)[4], const uint16_t* base, int row_base, int col_c) {
#if LF_ARCH >= 800
    int lane = threadIdx.x & 31;
    int lm = lane >> 3, lr = lane & 7;
    int row = row_base + (lm & 1) * 8 + lr;
    int phys_c = (col_c + (lm >> 1)) ^ (row & 3);
    const void* p = base + row * 32 + phys_c * 8;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lf_smem_u32(p)));
#else
    r[0] = r[1] = r[2] = r[3] = 0; (void)base; (void)row_base; (void)col_c;
#endif
}

LF_DEV void vit_ldsm4_swz_b(uint32_t (&r)[4], const uint16_t* base, int row_base, int col_c) {
#if LF_ARCH >= 800
    int lane = threadIdx.x & 31;
    int lm = lane >> 3, lr = lane & 7;
    int row = row_base + (lm >> 1) * 8 + lr;
    int phys_c = (col_c + (lm & 1)) ^ (row & 3);
    const void* p = base + row * 32 + phys_c * 8;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lf_smem_u32(p)));
#else
    r[0] = r[1] = r[2] = r[3] = 0; (void)base; (void)row_base; (void)col_c;
#endif
}

// L2-resident 2D CTA swizzling: groups `GROUP_M = 8` tiles along M so adjacent CTAs reuse
// the same X and W slices inside RTX 3090's 6 MiB L2 cache!
template <int GROUP_M>
LF_DEV void vit_swizzle_cta_gm(int& m_cta, int& n_cta, int BM, int BN) {
    int gm = (int)gridDim.x;
    int gn = (int)gridDim.y;
    int lin = (int)blockIdx.y * gm + (int)blockIdx.x;
    int group_size = GROUP_M * gn;
    int gid = lin / group_size;
    int first_m = gid * GROUP_M;
    int cur_gm = min(gm - first_m, GROUP_M);
    int in_g = lin - gid * group_size;
    int tm = first_m + (in_g % cur_gm);
    int tn = in_g / cur_gm;
    m_cta = tm * BM;
    n_cta = tn * BN;
}

LF_DEV void vit_swizzle_cta(int& m_cta, int& n_cta, int BM, int BN) {
    vit_swizzle_cta_gm<8>(m_cta, n_cta, BM, BN);
}

// ============================================================================
// 1. 3-Stage XOR-Swizzled Pipelined 128x128x32 Zero-cuBLAS Tensor-Core ViT GEMM (`HMMA.16816.F32.F16`)
//    Computes `Y[n, m] = act(sum_k X[n, k] * W[m, k] + bias[m])` in full FP32 accumulation.
//    - 8 warps (256 threads), 64x32/warp, 48 KiB SMEM -> 2 CTAs/SM under 100 KiB carveout
//    - 3-stage cp.async.cg ring buffer -> strictly ONE `__syncthreads()` per BK=32 tile!
//    - Zero SMEM bank conflicts (`phys_c = c ^ (row & 3)`), software-pipelined ldmatrix
//    - L2-resident 2D CTA swizzling, optional fused bias + GELU (tanh or erf) epilogue
//    `grid = [ceil(M / 128), ceil(N / 128), 1], block = [256, 1, 1]`.
//    b0=W [M, K] F16, b1=X [N, K] F16, b2=out (F32 or F16) [N, M], b3=bias [M] F32 (or 0).
//    a0=M (rows of W), a1=N (tokens), a2=K (multiple of 32), a3=act (0=none, 1=gelu_tanh, 2=gelu_erf).
// ============================================================================
template <bool OUT_F16>
LF_DEV void vit_gemm_hmma_128x128_impl(const VitOpArgs& a) {
#if LF_ARCH >= 800
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int STAGES = 3;

    int m_cta, n_cta;
    vit_swizzle_cta(m_cta, n_cta, BM, BN);
    int M = (int)a.a0, N = (int)a.a1;
    int K_full = (int)a.a2;
    // Split-K (`a.a4 = split`, `grid.z = split`): each z-slice accumulates an aligned K slice into its
    // own F32 partial plane `a.b2 + z * N * M`; `vit_splitk_reduce` sums the planes in fixed order.
    uint32_t split = (a.a4 == 0u) ? 1u : a.a4;
    uint32_t k_per = (((uint32_t)K_full + split - 1u) / split + (uint32_t)BK - 1u) / (uint32_t)BK * (uint32_t)BK;
    uint32_t k_lo = blockIdx.z * k_per;
    if (m_cta >= M || n_cta >= N || K_full <= 0 || k_lo >= (uint32_t)K_full) return;
    int K = (int)min(k_per, (uint32_t)K_full - k_lo);

    __shared__ __align__(128) uint16_t s_x[STAGES][BN][BK]; // 24 KiB
    __shared__ __align__(128) uint16_t s_w[STAGES][BM][BK]; // 24 KiB -> 48 KiB total!

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int wn = wid >> 2;
    int wm = wid & 3;

    int r0 = tid >> 2;
    int c  = tid & 3;
    int c8 = c << 3;
    int pc8_0 = (c ^ (r0 & 3)) << 3;
    int pc8_1 = (c ^ ((r0 + 64) & 3)) << 3;

    const uint16_t* x_base = (const uint16_t*)a.b1 + k_lo;
    const uint16_t* w_base = (const uint16_t*)a.b0 + k_lo;
    const uint16_t* gx0 = x_base + (int64_t)(n_cta + r0) * K_full + c8;
    const uint16_t* gx1 = x_base + (int64_t)(n_cta + r0 + 64) * K_full + c8;
    const uint16_t* gw0 = w_base + (int64_t)(m_cta + r0) * K_full + c8;
    const uint16_t* gw1 = w_base + (int64_t)(m_cta + r0 + 64) * K_full + c8;
    bool vx0 = (n_cta + r0) < N;
    bool vx1 = (n_cta + r0 + 64) < N;
    bool vw0 = (m_cta + r0) < M;
    bool vw1 = (m_cta + r0 + 64) < M;

    auto stage = [&](int buf, int k0) {
        bool vk = (k0 + c8) < K;
        if (vx0 && vk) lf_cp_async16(&s_x[buf][r0][pc8_0], gx0 + k0);
        else *(uint4*)&s_x[buf][r0][pc8_0] = make_uint4(0u, 0u, 0u, 0u);
        if (vx1 && vk) lf_cp_async16(&s_x[buf][r0 + 64][pc8_1], gx1 + k0);
        else *(uint4*)&s_x[buf][r0 + 64][pc8_1] = make_uint4(0u, 0u, 0u, 0u);
        if (vw0 && vk) lf_cp_async16(&s_w[buf][r0][pc8_0], gw0 + k0);
        else *(uint4*)&s_w[buf][r0][pc8_0] = make_uint4(0u, 0u, 0u, 0u);
        if (vw1 && vk) lf_cp_async16(&s_w[buf][r0 + 64][pc8_1], gw1 + k0);
        else *(uint4*)&s_w[buf][r0 + 64][pc8_1] = make_uint4(0u, 0u, 0u, 0u);
        lf_cp_async_commit();
    };

    float acc[4][4][4];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni)
#pragma unroll
        for (int mi = 0; mi < 4; ++mi)
            acc[ni][mi][0] = acc[ni][mi][1] = acc[ni][mi][2] = acc[ni][mi][3] = 0.f;

    int n_tiles_k = (K + BK - 1) / BK;
    stage(0, 0);
    if (n_tiles_k > 1) stage(1, BK);

    for (int kt = 0; kt < n_tiles_k; ++kt) {
        int cur = kt % STAGES;
        if (kt + 1 < n_tiles_k) lf_cp_async_wait<1>();
        else lf_cp_async_wait<0>();
        __syncthreads();

        // After this single barrier, all warps have finished reading `(kt - 1) % 3 == (kt + 2) % 3`,
        // so staging `(kt + 2) % 3` right here is 100% race-free with strictly 1 barrier per tile!
        int next_k = kt + 2;
        if (next_k < n_tiles_k) {
            stage(next_k % STAGES, next_k * BK);
        }

        const uint16_t* xb = &s_x[cur][0][0];
        const uint16_t* wb = &s_w[cur][0][0];
        uint32_t af[2][4], bf0[2][4], bf1[2][4];

        // ks = 0: double-buffered register prefetch hiding ldmatrix latency behind HMMA!
        vit_ldsm4_swz_a(af[0], xb, wn * 64 + 0, 0);
        vit_ldsm4_swz_b(bf0[0], wb, wm * 32 + 0, 0);
        vit_ldsm4_swz_b(bf1[0], wb, wm * 32 + 16, 0);

        vit_ldsm4_swz_a(af[1], xb, wn * 64 + 16, 0);
        vit_mma_f16_m16n8k16(acc[0][0], af[0], bf0[0][0], bf0[0][1]);
        vit_mma_f16_m16n8k16(acc[0][1], af[0], bf0[0][2], bf0[0][3]);
        vit_mma_f16_m16n8k16(acc[0][2], af[0], bf1[0][0], bf1[0][1]);
        vit_mma_f16_m16n8k16(acc[0][3], af[0], bf1[0][2], bf1[0][3]);

        vit_ldsm4_swz_a(af[0], xb, wn * 64 + 32, 0);
        vit_mma_f16_m16n8k16(acc[1][0], af[1], bf0[0][0], bf0[0][1]);
        vit_mma_f16_m16n8k16(acc[1][1], af[1], bf0[0][2], bf0[0][3]);
        vit_mma_f16_m16n8k16(acc[1][2], af[1], bf1[0][0], bf1[0][1]);
        vit_mma_f16_m16n8k16(acc[1][3], af[1], bf1[0][2], bf1[0][3]);

        vit_ldsm4_swz_a(af[1], xb, wn * 64 + 48, 0);
        vit_mma_f16_m16n8k16(acc[2][0], af[0], bf0[0][0], bf0[0][1]);
        vit_mma_f16_m16n8k16(acc[2][1], af[0], bf0[0][2], bf0[0][3]);
        vit_mma_f16_m16n8k16(acc[2][2], af[0], bf1[0][0], bf1[0][1]);
        vit_mma_f16_m16n8k16(acc[2][3], af[0], bf1[0][2], bf1[0][3]);

        vit_ldsm4_swz_a(af[0], xb, wn * 64 + 0, 2);
        vit_ldsm4_swz_b(bf0[1], wb, wm * 32 + 0, 2);
        vit_ldsm4_swz_b(bf1[1], wb, wm * 32 + 16, 2);
        vit_mma_f16_m16n8k16(acc[3][0], af[1], bf0[0][0], bf0[0][1]);
        vit_mma_f16_m16n8k16(acc[3][1], af[1], bf0[0][2], bf0[0][3]);
        vit_mma_f16_m16n8k16(acc[3][2], af[1], bf1[0][0], bf1[0][1]);
        vit_mma_f16_m16n8k16(acc[3][3], af[1], bf1[0][2], bf1[0][3]);

        // ks = 1
        vit_ldsm4_swz_a(af[1], xb, wn * 64 + 16, 2);
        vit_mma_f16_m16n8k16(acc[0][0], af[0], bf0[1][0], bf0[1][1]);
        vit_mma_f16_m16n8k16(acc[0][1], af[0], bf0[1][2], bf0[1][3]);
        vit_mma_f16_m16n8k16(acc[0][2], af[0], bf1[1][0], bf1[1][1]);
        vit_mma_f16_m16n8k16(acc[0][3], af[0], bf1[1][2], bf1[1][3]);

        vit_ldsm4_swz_a(af[0], xb, wn * 64 + 32, 2);
        vit_mma_f16_m16n8k16(acc[1][0], af[1], bf0[1][0], bf0[1][1]);
        vit_mma_f16_m16n8k16(acc[1][1], af[1], bf0[1][2], bf0[1][3]);
        vit_mma_f16_m16n8k16(acc[1][2], af[1], bf1[1][0], bf1[1][1]);
        vit_mma_f16_m16n8k16(acc[1][3], af[1], bf1[1][2], bf1[1][3]);

        vit_ldsm4_swz_a(af[1], xb, wn * 64 + 48, 2);
        vit_mma_f16_m16n8k16(acc[2][0], af[0], bf0[1][0], bf0[1][1]);
        vit_mma_f16_m16n8k16(acc[2][1], af[0], bf0[1][2], bf0[1][3]);
        vit_mma_f16_m16n8k16(acc[2][2], af[0], bf1[1][0], bf1[1][1]);
        vit_mma_f16_m16n8k16(acc[2][3], af[0], bf1[1][2], bf1[1][3]);

        vit_mma_f16_m16n8k16(acc[3][0], af[1], bf0[1][0], bf0[1][1]);
        vit_mma_f16_m16n8k16(acc[3][1], af[1], bf0[1][2], bf0[1][3]);
        vit_mma_f16_m16n8k16(acc[3][2], af[1], bf1[1][0], bf1[1][1]);
        vit_mma_f16_m16n8k16(acc[3][3], af[1], bf1[1][2], bf1[1][3]);
    }

    const float* bias = (const float*)a.b3;
    uint32_t act = a.a3;
    auto apply_act = [&](float v) -> float {
        if (act == 1u) return vit_gelu_tanh(v);
        if (act == 2u) return vit_gelu_erf(v);
        return v;
    };

    bool even_m = ((M & 1) == 0);
    if (split > 1u) {
        // Raw F32 partial plane for this K slice (bias + activation are applied by the reducer).
        float* pout = (float*)a.b2 + (int64_t)blockIdx.z * N * M;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int row0 = n_cta + wn * 64 + ni * 16 + g;
            int row1 = row0 + 8;
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int c0 = m_cta + wm * 32 + mi * 8 + 2 * t0;
                if (row0 < N) {
                    if (c0 + 1 < M && even_m) {
                        *(float2*)(pout + (int64_t)row0 * M + c0) = make_float2(acc[ni][mi][0], acc[ni][mi][1]);
                    } else {
                        if (c0 < M) pout[(int64_t)row0 * M + c0] = acc[ni][mi][0];
                        if (c0 + 1 < M) pout[(int64_t)row0 * M + c0 + 1] = acc[ni][mi][1];
                    }
                }
                if (row1 < N) {
                    if (c0 + 1 < M && even_m) {
                        *(float2*)(pout + (int64_t)row1 * M + c0) = make_float2(acc[ni][mi][2], acc[ni][mi][3]);
                    } else {
                        if (c0 < M) pout[(int64_t)row1 * M + c0] = acc[ni][mi][2];
                        if (c0 + 1 < M) pout[(int64_t)row1 * M + c0 + 1] = acc[ni][mi][3];
                    }
                }
            }
        }
        return;
    }

    float b0[4], b1[4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        int c0 = m_cta + wm * 32 + mi * 8 + 2 * t0;
        b0[mi] = (bias && c0 < M) ? __ldg(bias + c0) : 0.f;
        b1[mi] = (bias && c0 + 1 < M) ? __ldg(bias + c0 + 1) : 0.f;
    }

    if constexpr (OUT_F16) {
        uint16_t* out = (uint16_t*)a.b2;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int row0 = n_cta + wn * 64 + ni * 16 + g;
            int row1 = row0 + 8;
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int c0 = m_cta + wm * 32 + mi * 8 + 2 * t0;
                if (row0 < N) {
                    float v0 = apply_act(acc[ni][mi][0] + b0[mi]);
                    float v1 = apply_act(acc[ni][mi][1] + b1[mi]);
                    if (c0 + 1 < M && even_m) {
                        *(uint32_t*)(out + (int64_t)row0 * M + c0) = vit_pack_half2(v0, v1);
                    } else {
                        if (c0 < M)     out[(int64_t)row0 * M + c0]     = __half_as_ushort(__float2half(v0));
                        if (c0 + 1 < M) out[(int64_t)row0 * M + c0 + 1] = __half_as_ushort(__float2half(v1));
                    }
                }
                if (row1 < N) {
                    float v2 = apply_act(acc[ni][mi][2] + b0[mi]);
                    float v3 = apply_act(acc[ni][mi][3] + b1[mi]);
                    if (c0 + 1 < M && even_m) {
                        *(uint32_t*)(out + (int64_t)row1 * M + c0) = vit_pack_half2(v2, v3);
                    } else {
                        if (c0 < M)     out[(int64_t)row1 * M + c0]     = __half_as_ushort(__float2half(v2));
                        if (c0 + 1 < M) out[(int64_t)row1 * M + c0 + 1] = __half_as_ushort(__float2half(v3));
                    }
                }
            }
        }
    } else {
        float* out = (float*)a.b2;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int row0 = n_cta + wn * 64 + ni * 16 + g;
            int row1 = row0 + 8;
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int c0 = m_cta + wm * 32 + mi * 8 + 2 * t0;
                if (row0 < N) {
                    float v0 = apply_act(acc[ni][mi][0] + b0[mi]);
                    float v1 = apply_act(acc[ni][mi][1] + b1[mi]);
                    if (c0 + 1 < M && even_m) {
                        *(float2*)(out + (int64_t)row0 * M + c0) = make_float2(v0, v1);
                    } else {
                        if (c0 < M)     out[(int64_t)row0 * M + c0]     = v0;
                        if (c0 + 1 < M) out[(int64_t)row0 * M + c0 + 1] = v1;
                    }
                }
                if (row1 < N) {
                    float v2 = apply_act(acc[ni][mi][2] + b0[mi]);
                    float v3 = apply_act(acc[ni][mi][3] + b1[mi]);
                    if (c0 + 1 < M && even_m) {
                        *(float2*)(out + (int64_t)row1 * M + c0) = make_float2(v2, v3);
                    } else {
                        if (c0 < M)     out[(int64_t)row1 * M + c0]     = v2;
                        if (c0 + 1 < M) out[(int64_t)row1 * M + c0 + 1] = v3;
                    }
                }
            }
        }
    }
#else
    (void)a;
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void vit_gemm_hmma_128x128_f16(const __grid_constant__ VitOpArgs a) { vit_gemm_hmma_128x128_impl<true>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void vit_gemm_hmma_128x128_f32(const __grid_constant__ VitOpArgs a) { vit_gemm_hmma_128x128_impl<false>(a); }

// ============================================================================
// 1b. 64x64x32 Tensor-Core ViT GEMM for small token counts (RTX 3090 `wo`/`down` at small images).
//     The 128x128 tile only produces `ceil(M/128) * ceil(N/128)` CTAs, so `M = E = 1536` (`wo`, `down`)
//     at `N = 256` tokens is 24 CTAs on 164 slots (85% of the GPU idle, one 294 MFLOP `down` CTA on the
//     critical path). 64x64 with 4 warps (128 threads, 24 KiB SMEM -> 4 CTAs/SM) gives 4x the CTAs.
//     Same `BK = 32`, same `k`-step order and same swizzle as the 128x128 kernel -> per-element
//     accumulation order is unchanged (results are bit-identical to the 128x128 tile).
//     `grid = [ceil(M / 64), ceil(N / 64), 1], block = [128, 1, 1]`.
// ============================================================================
template <bool OUT_F16, int GROUP_M>
LF_DEV void vit_gemm_hmma_64x64_impl(const VitOpArgs& a) {
#if LF_ARCH >= 800
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int STAGES = 3;

    int m_cta, n_cta;
    {
        int gm = (int)gridDim.x;
        int gn = (int)gridDim.y;
        int lin = (int)blockIdx.y * gm + (int)blockIdx.x;
        int group_size = GROUP_M * gn;
        int gid = lin / group_size;
        int first_m = gid * GROUP_M;
        int cur_gm = min(gm - first_m, GROUP_M);
        int in_g = lin - gid * group_size;
        int tm = first_m + (in_g % cur_gm);
        int tn = in_g / cur_gm;
        m_cta = tm * BM;
        n_cta = tn * BN;
    }
    int M = (int)a.a0, N = (int)a.a1;
    int K_full = (int)a.a2;
    uint32_t split = (a.a4 == 0u) ? 1u : a.a4;
    uint32_t k_per = (((uint32_t)K_full + split - 1u) / split + (uint32_t)BK - 1u) / (uint32_t)BK * (uint32_t)BK;
    uint32_t k_lo = blockIdx.z * k_per;
    if (m_cta >= M || n_cta >= N || K_full <= 0 || k_lo >= (uint32_t)K_full) return;
    int K = (int)min(k_per, (uint32_t)K_full - k_lo);

    __shared__ __align__(128) uint16_t s_x[STAGES][BN][BK]; // 12 KiB
    __shared__ __align__(128) uint16_t s_w[STAGES][BM][BK]; // 12 KiB -> 24 KiB total

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int wn = wid >> 1; // 0..1: 32 N-rows (tokens) per warp
    int wm = wid & 1;  // 0..1: 32 M-cols per warp

    int r0 = tid >> 2;
    int c  = tid & 3;
    int c8 = c << 3;
    int pc8 = (c ^ (r0 & 3)) << 3; // r0 + 32 has the same `row & 3`, so one swizzle chunk for both rows

    const uint16_t* x_base = (const uint16_t*)a.b1 + k_lo;
    const uint16_t* w_base = (const uint16_t*)a.b0 + k_lo;
    const uint16_t* gx0 = x_base + (int64_t)(n_cta + r0) * K_full + c8;
    const uint16_t* gx1 = x_base + (int64_t)(n_cta + r0 + 32) * K_full + c8;
    const uint16_t* gw0 = w_base + (int64_t)(m_cta + r0) * K_full + c8;
    const uint16_t* gw1 = w_base + (int64_t)(m_cta + r0 + 32) * K_full + c8;
    bool vx0 = (n_cta + r0) < N;
    bool vx1 = (n_cta + r0 + 32) < N;
    bool vw0 = (m_cta + r0) < M;
    bool vw1 = (m_cta + r0 + 32) < M;

    auto stage = [&](int buf, int k0) {
        bool vk = (k0 + c8) < K;
        if (vx0 && vk) lf_cp_async16(&s_x[buf][r0][pc8], gx0 + k0);
        else *(uint4*)&s_x[buf][r0][pc8] = make_uint4(0u, 0u, 0u, 0u);
        if (vx1 && vk) lf_cp_async16(&s_x[buf][r0 + 32][pc8], gx1 + k0);
        else *(uint4*)&s_x[buf][r0 + 32][pc8] = make_uint4(0u, 0u, 0u, 0u);
        if (vw0 && vk) lf_cp_async16(&s_w[buf][r0][pc8], gw0 + k0);
        else *(uint4*)&s_w[buf][r0][pc8] = make_uint4(0u, 0u, 0u, 0u);
        if (vw1 && vk) lf_cp_async16(&s_w[buf][r0 + 32][pc8], gw1 + k0);
        else *(uint4*)&s_w[buf][r0 + 32][pc8] = make_uint4(0u, 0u, 0u, 0u);
        lf_cp_async_commit();
    };

    float acc[2][4][4]; // [ni 0..1 (16 N-rows each)][mi 0..3 (8 M-cols each)][4]
#pragma unroll
    for (int ni = 0; ni < 2; ++ni)
#pragma unroll
        for (int mi = 0; mi < 4; ++mi)
            acc[ni][mi][0] = acc[ni][mi][1] = acc[ni][mi][2] = acc[ni][mi][3] = 0.f;

    int n_tiles_k = (K + BK - 1) / BK;
    stage(0, 0);
    if (n_tiles_k > 1) stage(1, BK);

    for (int kt = 0; kt < n_tiles_k; ++kt) {
        int cur = kt % STAGES;
        if (kt + 1 < n_tiles_k) lf_cp_async_wait<1>();
        else lf_cp_async_wait<0>();
        __syncthreads();

        int next_k = kt + 2;
        if (next_k < n_tiles_k) stage(next_k % STAGES, next_k * BK);

        const uint16_t* xb = &s_x[cur][0][0];
        const uint16_t* wb = &s_w[cur][0][0];
        uint32_t af[2][4], bf0[4], bf1[4];

        // ks = 0 (K columns 0..15)
        vit_ldsm4_swz_a(af[0], xb, wn * 32 + 0, 0);
        vit_ldsm4_swz_a(af[1], xb, wn * 32 + 16, 0);
        vit_ldsm4_swz_b(bf0, wb, wm * 32 + 0, 0);
        vit_ldsm4_swz_b(bf1, wb, wm * 32 + 16, 0);
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            vit_mma_f16_m16n8k16(acc[ni][0], af[ni], bf0[0], bf0[1]);
            vit_mma_f16_m16n8k16(acc[ni][1], af[ni], bf0[2], bf0[3]);
            vit_mma_f16_m16n8k16(acc[ni][2], af[ni], bf1[0], bf1[1]);
            vit_mma_f16_m16n8k16(acc[ni][3], af[ni], bf1[2], bf1[3]);
        }

        // ks = 1 (K columns 16..31)
        vit_ldsm4_swz_a(af[0], xb, wn * 32 + 0, 2);
        vit_ldsm4_swz_a(af[1], xb, wn * 32 + 16, 2);
        vit_ldsm4_swz_b(bf0, wb, wm * 32 + 0, 2);
        vit_ldsm4_swz_b(bf1, wb, wm * 32 + 16, 2);
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            vit_mma_f16_m16n8k16(acc[ni][0], af[ni], bf0[0], bf0[1]);
            vit_mma_f16_m16n8k16(acc[ni][1], af[ni], bf0[2], bf0[3]);
            vit_mma_f16_m16n8k16(acc[ni][2], af[ni], bf1[0], bf1[1]);
            vit_mma_f16_m16n8k16(acc[ni][3], af[ni], bf1[2], bf1[3]);
        }
    }

    const float* bias = (const float*)a.b3;
    uint32_t act = a.a3;
    auto apply_act = [&](float v) -> float {
        if (act == 1u) return vit_gelu_tanh(v);
        if (act == 2u) return vit_gelu_erf(v);
        return v;
    };

    float b0[4], b1[4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        int c0 = m_cta + wm * 32 + mi * 8 + 2 * t0;
        b0[mi] = (bias && c0 < M) ? __ldg(bias + c0) : 0.f;
        b1[mi] = (bias && c0 + 1 < M) ? __ldg(bias + c0 + 1) : 0.f;
    }

    bool even_m = ((M & 1) == 0);
    if (split > 1u) {
        float* pout = (float*)a.b2 + (int64_t)blockIdx.z * N * M;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int row0 = n_cta + wn * 32 + ni * 16 + g;
            int row1 = row0 + 8;
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int c0 = m_cta + wm * 32 + mi * 8 + 2 * t0;
                if (row0 < N) {
                    if (c0 + 1 < M && even_m) {
                        *(float2*)(pout + (int64_t)row0 * M + c0) = make_float2(acc[ni][mi][0], acc[ni][mi][1]);
                    } else {
                        if (c0 < M) pout[(int64_t)row0 * M + c0] = acc[ni][mi][0];
                        if (c0 + 1 < M) pout[(int64_t)row0 * M + c0 + 1] = acc[ni][mi][1];
                    }
                }
                if (row1 < N) {
                    if (c0 + 1 < M && even_m) {
                        *(float2*)(pout + (int64_t)row1 * M + c0) = make_float2(acc[ni][mi][2], acc[ni][mi][3]);
                    } else {
                        if (c0 < M) pout[(int64_t)row1 * M + c0] = acc[ni][mi][2];
                        if (c0 + 1 < M) pout[(int64_t)row1 * M + c0 + 1] = acc[ni][mi][3];
                    }
                }
            }
        }
        return;
    }
    if constexpr (OUT_F16) {
        uint16_t* out = (uint16_t*)a.b2;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int row0 = n_cta + wn * 32 + ni * 16 + g;
            int row1 = row0 + 8;
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int c0 = m_cta + wm * 32 + mi * 8 + 2 * t0;
                if (row0 < N) {
                    float v0 = apply_act(acc[ni][mi][0] + b0[mi]);
                    float v1 = apply_act(acc[ni][mi][1] + b1[mi]);
                    if (c0 + 1 < M && even_m) {
                        *(uint32_t*)(out + (int64_t)row0 * M + c0) = vit_pack_half2(v0, v1);
                    } else {
                        if (c0 < M)     out[(int64_t)row0 * M + c0]     = __half_as_ushort(__float2half(v0));
                        if (c0 + 1 < M) out[(int64_t)row0 * M + c0 + 1] = __half_as_ushort(__float2half(v1));
                    }
                }
                if (row1 < N) {
                    float v2 = apply_act(acc[ni][mi][2] + b0[mi]);
                    float v3 = apply_act(acc[ni][mi][3] + b1[mi]);
                    if (c0 + 1 < M && even_m) {
                        *(uint32_t*)(out + (int64_t)row1 * M + c0) = vit_pack_half2(v2, v3);
                    } else {
                        if (c0 < M)     out[(int64_t)row1 * M + c0]     = __half_as_ushort(__float2half(v2));
                        if (c0 + 1 < M) out[(int64_t)row1 * M + c0 + 1] = __half_as_ushort(__float2half(v3));
                    }
                }
            }
        }
    } else {
        float* out = (float*)a.b2;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int row0 = n_cta + wn * 32 + ni * 16 + g;
            int row1 = row0 + 8;
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int c0 = m_cta + wm * 32 + mi * 8 + 2 * t0;
                if (row0 < N) {
                    float v0 = apply_act(acc[ni][mi][0] + b0[mi]);
                    float v1 = apply_act(acc[ni][mi][1] + b1[mi]);
                    if (c0 + 1 < M && even_m) {
                        *(float2*)(out + (int64_t)row0 * M + c0) = make_float2(v0, v1);
                    } else {
                        if (c0 < M)     out[(int64_t)row0 * M + c0]     = v0;
                        if (c0 + 1 < M) out[(int64_t)row0 * M + c0 + 1] = v1;
                    }
                }
                if (row1 < N) {
                    float v2 = apply_act(acc[ni][mi][2] + b0[mi]);
                    float v3 = apply_act(acc[ni][mi][3] + b1[mi]);
                    if (c0 + 1 < M && even_m) {
                        *(float2*)(out + (int64_t)row1 * M + c0) = make_float2(v2, v3);
                    } else {
                        if (c0 < M)     out[(int64_t)row1 * M + c0]     = v2;
                        if (c0 + 1 < M) out[(int64_t)row1 * M + c0 + 1] = v3;
                    }
                }
            }
        }
    }
#else
    (void)a;
#endif
}

// `GROUP_M = 2` for large-K matrices (`down`, K = 8960): the W slice of one 64-row tile is
// 64 * K * 2 = 1.1 MiB, so 8 tiles (9 MiB) miss the 3090's 6 MiB L2 between N-tiles.
extern "C" __global__ __launch_bounds__(128, 4) void vit_gemm_hmma_64x64_f16(const __grid_constant__ VitOpArgs a) { vit_gemm_hmma_64x64_impl<true, 8>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void vit_gemm_hmma_64x64_f32(const __grid_constant__ VitOpArgs a) { vit_gemm_hmma_64x64_impl<false, 8>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void vit_gemm_hmma_64x64_f32_gm2(const __grid_constant__ VitOpArgs a) { vit_gemm_hmma_64x64_impl<false, 2>(a); }

// Deterministic Split-K reducer: `out[n, m] = act(bias[m] + sum_{z < split} partial[z][n, m])`.
// Partials are summed in fixed `z` order, so repeated runs are bit-identical. `NM` is a multiple of 4
// (`M` is a multiple of 32 for every vision matrix) and rows are 4-aligned, so the bias column is
// looked up once per `float4`.
// `grid = [ceil(NM / 1024), 1, 1], block = [256, 1, 1]`.
// b0 = partials [split, N * M] F32, b1 = bias [M] F32 (or 0), b2 = out [N, M] F16 or F32.
// a0 = split, a1 = NM, a2 = out_f16 (0/1), a3 = act (0 none, 1 gelu_tanh, 2 gelu_erf), a4 = M.
extern "C" __global__ __launch_bounds__(256, 4) void vit_splitk_reduce(const __grid_constant__ VitOpArgs a) {
    uint32_t NM = a.a1;
    uint32_t n4 = NM >> 2;
    uint32_t i4 = blockIdx.x * 256u + threadIdx.x;
    if (i4 >= n4) return;
    uint32_t split = a.a0;
    const float4* p = (const float4*)a.b0;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (uint32_t z = 0u; z < split; ++z) {
        float4 v = p[(int64_t)z * n4 + i4];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    const float* bias = (const float*)a.b1;
    if (bias) {
        uint32_t M = a.a4;
        uint32_t col = (i4 * 4u) % M;
        float4 b = *(const float4*)(bias + col);
        acc.x += b.x; acc.y += b.y; acc.z += b.z; acc.w += b.w;
    }
    uint32_t act = a.a3;
    if (act == 1u) {
        acc.x = vit_gelu_tanh(acc.x); acc.y = vit_gelu_tanh(acc.y);
        acc.z = vit_gelu_tanh(acc.z); acc.w = vit_gelu_tanh(acc.w);
    } else if (act == 2u) {
        acc.x = vit_gelu_erf(acc.x); acc.y = vit_gelu_erf(acc.y);
        acc.z = vit_gelu_erf(acc.z); acc.w = vit_gelu_erf(acc.w);
    }
    if (a.a2 != 0u) {
        uint2* out = (uint2*)a.b2;
        out[i4] = make_uint2(vit_pack_half2(acc.x, acc.y), vit_pack_half2(acc.z, acc.w));
    } else {
        ((float4*)a.b2)[i4] = acc;
    }
}

// ============================================================================
// 1c. W8A8 `IMMA.16832.S32.S8` ViT GEMM (opt-in via `LUNATIC_VISION_Q8=1`).
//
// `mma.m16n8k32.s32.s8.s8.s32` runs at 2x the FP16 (FP16-acc) rate and 4x the FP16->FP32 rate on
// Ampere (`284 TOPS` vs `71 TFLOPS` on an RTX 3090) with half the weight bytes (Q8_0 `mmproj`
// codes are already int8). Scales are per output row (weight) / per token row (activation) —
// the standard W8A8 per-channel/per-token scheme — so the whole K reduction stays in the int32
// MMA accumulator and each output is rescaled ONCE in the epilogue. (Per-32-block scales need two
// FMAs per output per block, which caps the kernel at FP16->FP32 speed.)
//
// `grid = [ceil(M / 128), ceil(N / 128), split], block = [256, 1, 1]`.
// b0 = W codes int8 [M, K] row-major, b1 = W scales f32 [M],
// b2 = X codes int8 [N, K] row-major, b3 = X scales f32 [N],
// b4 = out [N, M] (F16 when OUT_F16, else F32), b5 = bias [M] F32 (or 0),
// b6 = F32 Split-K partial planes [split, N, M] (when a4 = split > 1).
// a0 = M (features), a1 = N (tokens), a2 = K (multiple of 32), a3 = act (0/1/2), a4 = split.
// ============================================================================
LF_DEV void vit_ldsm4_imma_a(uint32_t (&r)[4], const uint16_t* sm_base, int stride, int row_base, int col_base) {
#if LF_ARCH >= 800
    int lane = threadIdx.x & 31;
    int lm = lane >> 3;
    int lr = lane & 7;
    const void* p = sm_base + (row_base + (lm & 1) * 8 + lr) * stride + col_base + (lm >> 1) * 8;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lf_smem_u32(p)));
#else
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    r[0] = *(const uint32_t*)(sm_base + (row_base + g) * stride + col_base + 2 * t);
    r[1] = *(const uint32_t*)(sm_base + (row_base + 8 + g) * stride + col_base + 2 * t);
    r[2] = *(const uint32_t*)(sm_base + (row_base + g) * stride + col_base + 8 + 2 * t);
    r[3] = *(const uint32_t*)(sm_base + (row_base + 8 + g) * stride + col_base + 8 + 2 * t);
#endif
}

LF_DEV void vit_ldsm4_imma_b(uint32_t (&r)[4], const uint16_t* sm_base, int stride, int row_base, int col_base) {
#if LF_ARCH >= 800
    int lane = threadIdx.x & 31;
    int lm = lane >> 3;
    int lr = lane & 7;
    const void* p = sm_base + (row_base + (lm >> 1) * 8 + lr) * stride + col_base + (lm & 1) * 8;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lf_smem_u32(p)));
#else
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    r[0] = *(const uint32_t*)(sm_base + (row_base + g) * stride + col_base + 2 * t);
    r[1] = *(const uint32_t*)(sm_base + (row_base + g) * stride + col_base + 8 + 2 * t);
    r[2] = *(const uint32_t*)(sm_base + (row_base + 8 + g) * stride + col_base + 2 * t);
    r[3] = *(const uint32_t*)(sm_base + (row_base + 8 + g) * stride + col_base + 8 + 2 * t);
#endif
}

// `d = c + A * B` (`m16n8k32`, s8 x s8 -> s32, in-place accumulation).
LF_DEV void vit_imma_s8_m16n8k32_acc(int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if LF_ARCH >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
    );
#else
    (void)a; (void)b0; (void)b1; (void)d;
#endif
}

LF_DEV void vit_ldsm4_imma_a_swiz(uint32_t (&r)[4], const int8_t (*sm_stage)[64], int row_base, int ks) {
#if LF_ARCH >= 800
    int lane = threadIdx.x & 31;
    int lm = lane >> 3;
    int lr = lane & 7;
    int row = row_base + (lm & 1) * 8 + lr;
    int c16 = ks * 2 + (lm >> 1);
    const void* p = &sm_stage[row][(c16 ^ ((row >> 1) & 3)) << 4];
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lf_smem_u32(p)));
#else
    (void)r; (void)sm_stage; (void)row_base; (void)ks;
#endif
}

LF_DEV void vit_ldsm4_imma_b_swiz(uint32_t (&r)[4], const int8_t (*sm_stage)[64], int row_base, int ks) {
#if LF_ARCH >= 800
    int lane = threadIdx.x & 31;
    int lm = lane >> 3;
    int lr = lane & 7;
    int row = row_base + (lm >> 1) * 8 + lr;
    int c16 = ks * 2 + (lm & 1);
    const void* p = &sm_stage[row][(c16 ^ ((row >> 1) & 3)) << 4];
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lf_smem_u32(p)));
#else
    (void)r; (void)sm_stage; (void)row_base; (void)ks;
#endif
}

LF_DEV uint32_t vit_pack_i8x4(float v0, float v1, float v2, float v3, float inv) {
    uint32_t q0 = (uint32_t)(uint8_t)(int8_t)max(-127, min(127, __float2int_rn(v0 * inv)));
    uint32_t q1 = (uint32_t)(uint8_t)(int8_t)max(-127, min(127, __float2int_rn(v1 * inv)));
    uint32_t q2 = (uint32_t)(uint8_t)(int8_t)max(-127, min(127, __float2int_rn(v2 * inv)));
    uint32_t q3 = (uint32_t)(uint8_t)(int8_t)max(-127, min(127, __float2int_rn(v3 * inv)));
    return q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
}

// Per-row activation quantization for the W8A8 GEMM: F16 [rows, cols] -> int8 codes [rows, cols] +
// f32 scale per row (`d = amax / 127`, `q = rn(v / d)`, clamped to +-127). `grid = [rows, 1, 1]`.
// Vectorized uint4 (8 x F16) loads + single-pass register cache for cols <= 6144 + uint2 (8 x i8) stores.
// b0 = src F16, b1 = codes int8, b2 = scales f32; a0 = cols (multiple of 32), a1 = rows.
extern "C" __global__ __launch_bounds__(256, 4) void vit_quant_rows_q8(const __grid_constant__ VitOpArgs a) {
    int row = (int)blockIdx.x;
    int cols = (int)a.a0;
    if (row >= (int)a.a1 || cols <= 0) return;
    int cols8 = cols >> 3;
    const uint4* src8 = (const uint4*)((const uint16_t*)a.b0 + (int64_t)row * cols);
    uint2* dst8 = (uint2*)((int8_t*)a.b1 + (int64_t)row * cols);
    float* sc = (float*)a.b2 + row;
    int tid = (int)threadIdx.x;
    __shared__ float sm[8];

    if (cols8 <= 768) {
        // Fast single-pass register-cached path: covers E=1536 (1 vec), F=4096 (2 vecs), 4*E=6144 (3 vecs).
        uint4 raw[3];
        float amax = 0.f;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            int idx = tid + k * 256;
            if (idx < cols8) {
                uint4 u = src8[idx];
                raw[k] = u;
                __half2 h0 = __halves2half2(__ushort_as_half(u.x & 0xFFFFu), __ushort_as_half(u.x >> 16));
                __half2 h1 = __halves2half2(__ushort_as_half(u.y & 0xFFFFu), __ushort_as_half(u.y >> 16));
                __half2 h2 = __halves2half2(__ushort_as_half(u.z & 0xFFFFu), __ushort_as_half(u.z >> 16));
                __half2 h3 = __halves2half2(__ushort_as_half(u.w & 0xFFFFu), __ushort_as_half(u.w >> 16));
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1), f2 = __half22float2(h2), f3 = __half22float2(h3);
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
            }
        }
        amax = lf_warp_max(amax);
        if ((tid & 31) == 0) sm[tid >> 5] = amax;
        __syncthreads();
        amax = fmaxf(fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3])),
                     fmaxf(fmaxf(sm[4], sm[5]), fmaxf(sm[6], sm[7])));
        float d = amax / 127.f;
        float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            int idx = tid + k * 256;
            if (idx < cols8) {
                uint4 u = raw[k];
                float2 f0 = __half22float2(__halves2half2(__ushort_as_half(u.x & 0xFFFFu), __ushort_as_half(u.x >> 16)));
                float2 f1 = __half22float2(__halves2half2(__ushort_as_half(u.y & 0xFFFFu), __ushort_as_half(u.y >> 16)));
                float2 f2 = __half22float2(__halves2half2(__ushort_as_half(u.z & 0xFFFFu), __ushort_as_half(u.z >> 16)));
                float2 f3 = __half22float2(__halves2half2(__ushort_as_half(u.w & 0xFFFFu), __ushort_as_half(u.w >> 16)));
                dst8[idx] = make_uint2(
                    vit_pack_i8x4(f0.x, f0.y, f1.x, f1.y, inv),
                    vit_pack_i8x4(f2.x, f2.y, f3.x, f3.y, inv)
                );
            }
        }
        if (tid == 0) *sc = d;
        return;
    }

    float amax = 0.f;
    for (int idx = tid; idx < cols8; idx += 256) {
        uint4 u = src8[idx];
        float2 f0 = __half22float2(__halves2half2(__ushort_as_half(u.x & 0xFFFFu), __ushort_as_half(u.x >> 16)));
        float2 f1 = __half22float2(__halves2half2(__ushort_as_half(u.y & 0xFFFFu), __ushort_as_half(u.y >> 16)));
        float2 f2 = __half22float2(__halves2half2(__ushort_as_half(u.z & 0xFFFFu), __ushort_as_half(u.z >> 16)));
        float2 f3 = __half22float2(__halves2half2(__ushort_as_half(u.w & 0xFFFFu), __ushort_as_half(u.w >> 16)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    }
    amax = lf_warp_max(amax);
    if ((tid & 31) == 0) sm[tid >> 5] = amax;
    __syncthreads();
    amax = fmaxf(fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3])),
                 fmaxf(fmaxf(sm[4], sm[5]), fmaxf(sm[6], sm[7])));
    float d = amax / 127.f;
    float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
    for (int idx = tid; idx < cols8; idx += 256) {
        uint4 u = src8[idx];
        float2 f0 = __half22float2(__halves2half2(__ushort_as_half(u.x & 0xFFFFu), __ushort_as_half(u.x >> 16)));
        float2 f1 = __half22float2(__halves2half2(__ushort_as_half(u.y & 0xFFFFu), __ushort_as_half(u.y >> 16)));
        float2 f2 = __half22float2(__halves2half2(__ushort_as_half(u.z & 0xFFFFu), __ushort_as_half(u.z >> 16)));
        float2 f3 = __half22float2(__halves2half2(__ushort_as_half(u.w & 0xFFFFu), __ushort_as_half(u.w >> 16)));
        dst8[idx] = make_uint2(
            vit_pack_i8x4(f0.x, f0.y, f1.x, f1.y, inv),
            vit_pack_i8x4(f2.x, f2.y, f3.x, f3.y, inv)
        );
    }
    if (tid == 0) *sc = d;
}

// Tile: 128 features x 128 tokens, K-tile 64 (2 x k32 IMMA steps), 256 threads, 2-stage cp.async
// pipeline (`~40 KiB` SMEM -> 2 CTAs/SM), `s[2][128][80]` (80 B rows = 20 banks, conflict-free
// `ldmatrix.x4`). The pipeline overlaps the next K-tile's global DMA with the current IMMA steps.
template <bool OUT_F16, int GROUP_M>
LF_DEV void vit_gemm_imma32_q8_impl(const VitOpArgs& a) {
#if LF_ARCH >= 800
    constexpr int BM = 128;   // features (M)
    constexpr int BN = 128;   // tokens (N)
    constexpr int BK = 64;    // K tile (2 x k32)
    constexpr int WM_ROWS = 64;
    constexpr int N_MI = 8;

    int M = (int)a.a0, N = (int)a.a1;
    int K_full = (int)a.a2;
    uint32_t split = (a.a4 == 0u) ? 1u : a.a4;
    uint32_t k_per = (((uint32_t)K_full + split - 1u) / split + (uint32_t)BK - 1u) / (uint32_t)BK * (uint32_t)BK;
    uint32_t k_lo = blockIdx.z * k_per;
    int m_cta, n_cta;
    vit_swizzle_cta_gm<GROUP_M>(m_cta, n_cta, BM, BN);
    if (m_cta >= M || n_cta >= N || K_full <= 0 || k_lo >= (uint32_t)K_full) return;
    int K = (int)min(k_per, (uint32_t)K_full - k_lo);
    int k_end = (int)k_lo + K;
    int n_tiles = (K + BK - 1) / BK;

    __shared__ __align__(128) int8_t s_w[3][128][64]; // 3 x 8 KiB = 24 KiB
    __shared__ __align__(128) int8_t s_x[3][128][64]; // 3 x 8 KiB = 24 KiB -> 48 KiB exact

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int wn = wid & 3;   // 32 features / warp (2 x 16)
    int wm = wid >> 2;  // 64 tokens / warp (8 x 8)

    int32_t acc[2][N_MI][4];
#pragma unroll
    for (int ni = 0; ni < 2; ++ni)
#pragma unroll
        for (int mi = 0; mi < N_MI; ++mi) acc[ni][mi][0] = acc[ni][mi][1] = acc[ni][mi][2] = acc[ni][mi][3] = 0;

    // Stage one 64-wide K tile into XOR-swizzled SMEM: c16_swiz = c16 ^ ((mr >> 1) & 3).
    auto stage = [&](int buf, int kg) {
        int c16 = tid & 3;
        int kc = c16 << 4;
        int r0 = tid >> 2; // 0..63
        bool k_ok = kg + kc + 16 <= k_end;
#pragma unroll
        for (int st = 0; st < 2; ++st) {
            int mr = st * 64 + r0;
            int swiz = (c16 ^ ((mr >> 1) & 3)) << 4;
            int tg = n_cta + mr;
            int8_t* dx = &s_x[buf][mr][swiz];
            if (tg < N && k_ok) lf_cp_async16(dx, (const int8_t*)a.b2 + (int64_t)tg * K_full + kg + kc);
            else *(uint4*)dx = make_uint4(0u, 0u, 0u, 0u);
            int rf = m_cta + mr;
            int8_t* dw = &s_w[buf][mr][swiz];
            if (rf < M && k_ok) {
                lf_cp_async16(dw, (const int8_t*)a.b0 + (int64_t)rf * K_full + kg + kc);
            } else {
                *(uint4*)dw = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        lf_cp_async_commit();
    };

    stage(0, (int)k_lo);
    if (n_tiles > 1) stage(1, (int)k_lo + BK);
    int cur = 0;
    int nxt2 = 2;
    for (int t = 0; t < n_tiles; ++t) {
        if (t + 1 < n_tiles) {
            lf_cp_async_wait<1>();
        } else {
            lf_cp_async_wait<0>();
        }
        __syncthreads();

        // 2 x k32 IMMA steps (features x tokens), pure int32 accumulation.
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t af0[4], af1[4];
            vit_ldsm4_imma_a_swiz(af0, s_w[cur], wn * 32 + 0, ks);
            vit_ldsm4_imma_a_swiz(af1, s_w[cur], wn * 32 + 16, ks);
#pragma unroll
            for (int mp = 0; mp < N_MI / 2; ++mp) {
                int mb = wm * WM_ROWS + mp * 16;
                uint32_t bf[4];
                vit_ldsm4_imma_b_swiz(bf, s_x[cur], mb, ks);
                vit_imma_s8_m16n8k32_acc(acc[0][2 * mp + 0], af0, bf[0], bf[1]);
                vit_imma_s8_m16n8k32_acc(acc[0][2 * mp + 1], af0, bf[2], bf[3]);
                vit_imma_s8_m16n8k32_acc(acc[1][2 * mp + 0], af1, bf[0], bf[1]);
                vit_imma_s8_m16n8k32_acc(acc[1][2 * mp + 1], af1, bf[2], bf[3]);
            }
        }
        if (t + 2 < n_tiles) {
            stage(nxt2, (int)k_lo + (t + 2) * BK);
        }
        cur = (cur == 2) ? 0 : (cur + 1);
        nxt2 = (nxt2 == 2) ? 0 : (nxt2 + 1);
    }

    const float* w_scales = (const float*)a.b1;
    const float* x_scales = (const float*)a.b3;
    if (split > 1u) {
        float* pout = (float*)a.b6 + (int64_t)blockIdx.z * N * M;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int f0 = m_cta + wn * 32 + ni * 16 + g, f1 = f0 + 8;
            bool f0_ok = f0 < M, f1_ok = f1 < M;
            float sw0 = f0_ok ? __ldg(w_scales + f0) : 0.f;
            float sw1 = f1_ok ? __ldg(w_scales + f1) : 0.f;
#pragma unroll
            for (int mi = 0; mi < N_MI; ++mi) {
                int t0i = n_cta + wm * WM_ROWS + mi * 8 + 2 * t0, t1i = t0i + 1;
                float sx0 = (t0i < N) ? __ldg(x_scales + t0i) : 0.f;
                float sx1 = (t1i < N) ? __ldg(x_scales + t1i) : 0.f;
                if (f0_ok) {
                    if (t0i < N) pout[(int64_t)t0i * M + f0] = (float)acc[ni][mi][0] * sw0 * sx0;
                    if (t1i < N) pout[(int64_t)t1i * M + f0] = (float)acc[ni][mi][1] * sw0 * sx1;
                }
                if (f1_ok) {
                    if (t0i < N) pout[(int64_t)t0i * M + f1] = (float)acc[ni][mi][2] * sw1 * sx0;
                    if (t1i < N) pout[(int64_t)t1i * M + f1] = (float)acc[ni][mi][3] * sw1 * sx1;
                }
            }
        }
        return;
    }

    const float* bias = (const float*)a.b5;
    uint32_t act = a.a3;
    auto apply_act = [&](float v) -> float {
        if (act == 1u) return vit_gelu_tanh(v);
        if (act == 2u) return vit_gelu_erf(v);
        return v;
    };
    if constexpr (OUT_F16) {
        uint16_t* out = (uint16_t*)a.b4;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int f0 = m_cta + wn * 32 + ni * 16 + g, f1 = f0 + 8;
            bool f0_ok = f0 < M, f1_ok = f1 < M;
            float sw0 = f0_ok ? __ldg(w_scales + f0) : 0.f;
            float sw1 = f1_ok ? __ldg(w_scales + f1) : 0.f;
            float b0 = (bias && f0_ok) ? __ldg(bias + f0) : 0.f;
            float b1 = (bias && f1_ok) ? __ldg(bias + f1) : 0.f;
#pragma unroll
            for (int mi = 0; mi < N_MI; ++mi) {
                int t0i = n_cta + wm * WM_ROWS + mi * 8 + 2 * t0, t1i = t0i + 1;
                float sx0 = (t0i < N) ? __ldg(x_scales + t0i) : 0.f;
                float sx1 = (t1i < N) ? __ldg(x_scales + t1i) : 0.f;
                if (f0_ok) {
                    if (t0i < N) out[(int64_t)t0i * M + f0] = __half_as_ushort(__float2half(apply_act((float)acc[ni][mi][0] * sw0 * sx0 + b0)));
                    if (t1i < N) out[(int64_t)t1i * M + f0] = __half_as_ushort(__float2half(apply_act((float)acc[ni][mi][1] * sw0 * sx1 + b0)));
                }
                if (f1_ok) {
                    if (t0i < N) out[(int64_t)t0i * M + f1] = __half_as_ushort(__float2half(apply_act((float)acc[ni][mi][2] * sw1 * sx0 + b1)));
                    if (t1i < N) out[(int64_t)t1i * M + f1] = __half_as_ushort(__float2half(apply_act((float)acc[ni][mi][3] * sw1 * sx1 + b1)));
                }
            }
        }
    } else {
        float* out = (float*)a.b4;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int f0 = m_cta + wn * 32 + ni * 16 + g, f1 = f0 + 8;
            bool f0_ok = f0 < M, f1_ok = f1 < M;
            float sw0 = f0_ok ? __ldg(w_scales + f0) : 0.f;
            float sw1 = f1_ok ? __ldg(w_scales + f1) : 0.f;
            float b0 = (bias && f0_ok) ? __ldg(bias + f0) : 0.f;
            float b1 = (bias && f1_ok) ? __ldg(bias + f1) : 0.f;
#pragma unroll
            for (int mi = 0; mi < N_MI; ++mi) {
                int t0i = n_cta + wm * WM_ROWS + mi * 8 + 2 * t0, t1i = t0i + 1;
                float sx0 = (t0i < N) ? __ldg(x_scales + t0i) : 0.f;
                float sx1 = (t1i < N) ? __ldg(x_scales + t1i) : 0.f;
                if (f0_ok) {
                    if (t0i < N) out[(int64_t)t0i * M + f0] = apply_act((float)acc[ni][mi][0] * sw0 * sx0 + b0);
                    if (t1i < N) out[(int64_t)t1i * M + f0] = apply_act((float)acc[ni][mi][1] * sw0 * sx1 + b0);
                }
                if (f1_ok) {
                    if (t0i < N) out[(int64_t)t0i * M + f1] = apply_act((float)acc[ni][mi][2] * sw1 * sx0 + b1);
                    if (t1i < N) out[(int64_t)t1i * M + f1] = apply_act((float)acc[ni][mi][3] * sw1 * sx1 + b1);
                }
            }
        }
    }
#else
    (void)a;
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void vit_gemm_imma32_q8_128x128_f16(const __grid_constant__ VitOpArgs a) { vit_gemm_imma32_q8_impl<true, 8>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void vit_gemm_imma32_q8_128x128_f32(const __grid_constant__ VitOpArgs a) { vit_gemm_imma32_q8_impl<false, 8>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void vit_gemm_imma32_q8_128x128_f16_gm2(const __grid_constant__ VitOpArgs a) { vit_gemm_imma32_q8_impl<true, 2>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void vit_gemm_imma32_q8_128x128_f32_gm2(const __grid_constant__ VitOpArgs a) { vit_gemm_imma32_q8_impl<false, 2>(a); }

// ============================================================================
// 2. Bidirectional Tensor-Core FlashAttention-2 for ViT (`Dh = 64` Inkling2v, `Dh = 72 -> pad 80` Qwen3VL)
//    `BQ = 64, BK = 32, 128` threads (4 warps -> 16 queries/warp), double-buffered `cp.async.cg`,
//    register-only softmax! Reads padded `[H, N, D_PAD]` F16 (with `D_REAL..D_PAD` zeroed by RoPE kernel),
//    writes tightly packed `[N, H * D_REAL]` F16 directly for `attn_out`!
//    `grid = [ceil(N / 64), H, 1], block = [128, 1, 1]`.
//    b0=Q [H, N, D_PAD] F16, b1=K [H, N, D_PAD] F16, b2=V [H, N, D_PAD] F16, b3=out [N, H*D_REAL] F16.
//    a0=N, a1=H, f0=scale (1/sqrt(D_REAL)).
// ============================================================================
template <int D_REAL, int D_PAD>
LF_DEV void vit_fa_hmma_impl(const VitOpArgs& a) {
#if LF_ARCH >= 800
    constexpr int BQ = 64;
    constexpr int BK = 32;
    constexpr int D_STR = D_PAD + 8;
    constexpr int D_K16 = D_PAD / 16;
    constexpr int D_N8  = D_PAD / 8;
    constexpr int VEC8_PER_ROW = D_PAD / 8;

    uint32_t q_tile = blockIdx.x;
    uint32_t h = blockIdx.y;
    uint32_t N = a.a0, H = a.a1;
    uint32_t q0 = q_tile * BQ;
    if (q0 >= N) return;

    __shared__ __align__(128) union {
        uint16_t q[BQ][D_STR];
        struct {
            uint16_t k[2][BK][D_STR];
            uint16_t v[2][BK][D_STR];
        } kv;
    } sm;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    const uint16_t* q_h = ((const uint16_t*)a.b0) + (int64_t)h * N * D_PAD;
    const uint16_t* k_h = ((const uint16_t*)a.b1) + (int64_t)h * N * D_PAD;
    const uint16_t* v_h = ((const uint16_t*)a.b2) + (int64_t)h * N * D_PAD;
    uint16_t* o_out = (uint16_t*)a.b3;

    constexpr int Q_TOT = BQ * VEC8_PER_ROW;
    for (int idx = tid; idx < Q_TOT; idx += 128) {
        int r = idx / VEC8_PER_ROW;
        int c8 = (idx - r * VEC8_PER_ROW) * 8;
        uint32_t gr = q0 + (uint32_t)r;
        uint16_t* dst = &sm.q[r][c8];
        if (gr < N) lf_cp_async16(dst, q_h + (int64_t)gr * D_PAD + c8);
        else *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
    }
    lf_cp_async_commit();
    lf_cp_async_wait<0>();
    __syncthreads();

    uint32_t qf[D_K16][4];
#pragma unroll
    for (int di = 0; di < D_K16; ++di) {
        vit_ldsm4_a(qf[di], &sm.q[0][0], D_STR, wid * 16, di * 16);
    }
    __syncthreads();

    constexpr int KV_TOT = BK * VEC8_PER_ROW;
    auto stage_kv = [&](int buf, uint32_t k0) {
        for (int idx = tid; idx < KV_TOT; idx += 128) {
            int r = idx / VEC8_PER_ROW;
            int c8 = (idx - r * VEC8_PER_ROW) * 8;
            uint32_t gr = k0 + (uint32_t)r;
            uint16_t* dk = &sm.kv.k[buf][r][c8];
            uint16_t* dv = &sm.kv.v[buf][r][c8];
            if (gr < N) {
                lf_cp_async16(dk, k_h + (int64_t)gr * D_PAD + c8);
                lf_cp_async16(dv, v_h + (int64_t)gr * D_PAD + c8);
            } else {
                *(uint4*)dk = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)dv = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        lf_cp_async_commit();
    };

    float o[D_N8][4];
#pragma unroll
    for (int dt = 0; dt < D_N8; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.f;
    float m_lo = -FLT_MAX, l_lo = 0.f;
    float m_hi = -FLT_MAX, l_hi = 0.f;
    float scale_log2 = a.f0 * 1.4426950408889634f;

    uint32_t n_tiles = (N + BK - 1u) / BK;
    stage_kv(0, 0u);
    for (uint32_t kt = 0u; kt < n_tiles; ++kt) {
        int cur = (int)(kt & 1u);
        uint32_t k0 = kt * BK;
        if (kt + 1u < n_tiles) {
            stage_kv(cur ^ 1, (kt + 1u) * BK);
            lf_cp_async_wait<1>();
        } else {
            lf_cp_async_wait<0>();
        }
        __syncthreads();

        float s_reg[4][4] = {{0.f}};
#pragma unroll
        for (int di = 0; di < D_K16; ++di) {
            uint32_t kf0[4], kf1[4];
            vit_ldsm4_b(kf0, &sm.kv.k[cur][0][0], D_STR, 0,  di * 16);
            vit_ldsm4_b(kf1, &sm.kv.k[cur][0][0], D_STR, 16, di * 16);
            vit_mma_f16_m16n8k16(s_reg[0], qf[di], kf0[0], kf0[1]);
            vit_mma_f16_m16n8k16(s_reg[1], qf[di], kf0[2], kf0[3]);
            vit_mma_f16_m16n8k16(s_reg[2], qf[di], kf1[0], kf1[1]);
            vit_mma_f16_m16n8k16(s_reg[3], qf[di], kf1[2], kf1[3]);
        }

        float mb_lo = -FLT_MAX, mb_hi = -FLT_MAX;
        bool has_tail = (k0 + BK > N);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            uint32_t c0 = k0 + (uint32_t)(nt * 8 + 2 * t);
            float v0 = (!has_tail || c0 < N)      ? (s_reg[nt][0] * scale_log2) : -1e30f;
            float v1 = (!has_tail || c0 + 1u < N) ? (s_reg[nt][1] * scale_log2) : -1e30f;
            float v2 = (!has_tail || c0 < N)      ? (s_reg[nt][2] * scale_log2) : -1e30f;
            float v3 = (!has_tail || c0 + 1u < N) ? (s_reg[nt][3] * scale_log2) : -1e30f;
            s_reg[nt][0] = v0; s_reg[nt][1] = v1; s_reg[nt][2] = v2; s_reg[nt][3] = v3;
            mb_lo = fmaxf(mb_lo, fmaxf(v0, v1));
            mb_hi = fmaxf(mb_hi, fmaxf(v2, v3));
        }
        mb_lo = fmaxf(mb_lo, __shfl_xor_sync(0xffffffffu, mb_lo, 1));
        mb_lo = fmaxf(mb_lo, __shfl_xor_sync(0xffffffffu, mb_lo, 2));
        mb_hi = fmaxf(mb_hi, __shfl_xor_sync(0xffffffffu, mb_hi, 1));
        mb_hi = fmaxf(mb_hi, __shfl_xor_sync(0xffffffffu, mb_hi, 2));

        float m_lo_new = fmaxf(m_lo, mb_lo);
        float m_hi_new = fmaxf(m_hi, mb_hi);
        float a_lo = (kt > 0u) ? exp2f(m_lo - m_lo_new) : 0.f;
        float a_hi = (kt > 0u) ? exp2f(m_hi - m_hi_new) : 0.f;
        m_lo = m_lo_new; m_hi = m_hi_new;

        float lb_lo = 0.f, lb_hi = 0.f;
        uint32_t pf[2][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float p0 = exp2f(s_reg[nt][0] - m_lo);
            float p1 = exp2f(s_reg[nt][1] - m_lo);
            float p2 = exp2f(s_reg[nt][2] - m_hi);
            float p3 = exp2f(s_reg[nt][3] - m_hi);
            lb_lo += p0 + p1;
            lb_hi += p2 + p3;
            int kp = nt >> 1, kh = nt & 1;
            pf[kp][kh * 2 + 0] = vit_pack_half2(p0, p1);
            pf[kp][kh * 2 + 1] = vit_pack_half2(p2, p3);
        }
        lb_lo += __shfl_xor_sync(0xffffffffu, lb_lo, 1);
        lb_lo += __shfl_xor_sync(0xffffffffu, lb_lo, 2);
        lb_hi += __shfl_xor_sync(0xffffffffu, lb_hi, 1);
        lb_hi += __shfl_xor_sync(0xffffffffu, lb_hi, 2);
        l_lo = fmaf(l_lo, a_lo, lb_lo);
        l_hi = fmaf(l_hi, a_hi, lb_hi);
        if (kt > 0u) {
#pragma unroll
            for (int dt = 0; dt < D_N8; ++dt) {
                o[dt][0] *= a_lo; o[dt][1] *= a_lo;
                o[dt][2] *= a_hi; o[dt][3] *= a_hi;
            }
        }

#pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
#pragma unroll
            for (int dp = 0; dp < D_K16; ++dp) {
                uint32_t vf[4];
                vit_ldsm4_bt(vf, &sm.kv.v[cur][0][0], D_STR, kp * 16, dp * 16);
                vit_mma_f16_m16n8k16(o[2 * dp + 0], pf[kp], vf[0], vf[1]);
                vit_mma_f16_m16n8k16(o[2 * dp + 1], pf[kp], vf[2], vf[3]);
            }
        }
        if (kt + 1u < n_tiles) __syncthreads();
    }

    float il_lo = (l_lo > 0.f) ? (1.f / l_lo) : 0.f;
    float il_hi = (l_hi > 0.f) ? (1.f / l_hi) : 0.f;
    uint32_t qt0 = q0 + (uint32_t)(wid * 16 + g);
    uint32_t qt1 = qt0 + 8u;
    constexpr int REAL_N8 = D_REAL / 8;
#pragma unroll
    for (int dt = 0; dt < REAL_N8; ++dt) {
        uint32_t d0 = (uint32_t)(dt * 8 + 2 * t);
        if (qt0 < N) *(uint32_t*)(o_out + (int64_t)qt0 * (H * D_REAL) + h * D_REAL + d0) = vit_pack_half2(o[dt][0] * il_lo, o[dt][1] * il_lo);
        if (qt1 < N) *(uint32_t*)(o_out + (int64_t)qt1 * (H * D_REAL) + h * D_REAL + d0) = vit_pack_half2(o[dt][2] * il_hi, o[dt][3] * il_hi);
    }
#else
    (void)a;
#endif
}

extern "C" __global__ __launch_bounds__(128, 3) void vit_fa_hmma_d64(const __grid_constant__ VitOpArgs a) { vit_fa_hmma_impl<64, 64>(a); }
extern "C" __global__ __launch_bounds__(128, 3) void vit_fa_hmma_d72(const __grid_constant__ VitOpArgs a) { vit_fa_hmma_impl<72, 80>(a); }

// ============================================================================
// 3. Fused ViT Elementwise Kernels (`STACK:0 LOCAL:0`)
// ============================================================================

// LayerNorm: F32 [N, E] -> F16 [N, E] (+ optional F32 in-place write when a1 != 0 for Inkling2v pre_ln).
// `grid = [N, 1, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void vit_layernorm_f16(const __grid_constant__ VitOpArgs a) {
    __shared__ float sm_s[8];
    __shared__ float sm_sq[8];
    uint32_t tok = blockIdx.x;
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t E = a.a0;
    uint32_t E4 = E >> 2;
    float4* h4 = ((float4*)a.b0) + (int64_t)tok * E4;
    float s = 0.f, sq = 0.f;
    for (uint32_t i4 = tid; i4 < E4; i4 += 256u) {
        float4 v = h4[i4];
        s += v.x + v.y + v.z + v.w;
        sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
    }
    s = lf_warp_sum(s);
    sq = lf_warp_sum(sq);
    if (lane == 0u) { sm_s[wid] = s; sm_sq[wid] = sq; }
    __syncthreads();
    float mean = ((sm_s[0]+sm_s[1]) + (sm_s[2]+sm_s[3]) + (sm_s[4]+sm_s[5]) + (sm_s[6]+sm_s[7])) / (float)E;
    float var  = ((sm_sq[0]+sm_sq[1]) + (sm_sq[2]+sm_sq[3]) + (sm_sq[4]+sm_sq[5]) + (sm_sq[6]+sm_sq[7])) / (float)E - mean * mean;
    float inv  = rsqrtf(fmaxf(var, 0.f) + a.f0);
    const float4* w4 = (const float4*)a.b1;
    const float4* b4 = (const float4*)a.b2;
    uint2* out4 = ((uint2*)a.b3) + (int64_t)tok * E4;
    for (uint32_t i4 = tid; i4 < E4; i4 += 256u) {
        float4 hv = h4[i4];
        float4 wv = __ldg(w4 + i4);
        float4 bv = __ldg(b4 + i4);
        float y0 = (hv.x - mean) * inv * wv.x + bv.x;
        float y1 = (hv.y - mean) * inv * wv.y + bv.y;
        float y2 = (hv.z - mean) * inv * wv.z + bv.z;
        float y3 = (hv.w - mean) * inv * wv.w + bv.w;
        out4[i4] = make_uint2(vit_pack_half2(y0, y1), vit_pack_half2(y2, y3));
        if (a.a1 != 0u) h4[i4] = make_float4(y0, y1, y2, y3);
    }
}

// Fused QKV split + 2D Vision/Normal RoPE -> [H, N, D_PAD] F16 (bias already fused in GEMM!).
// `grid = [N, H, 1], block = [128, 1, 1]`.
extern "C" __global__ __launch_bounds__(128, 6) void vit_rope_qkv_f16(const __grid_constant__ VitOpArgs a) {
    uint32_t tok = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    uint32_t N = a.a0, H = a.a1, D = a.a2, D_PAD = a.a3;
    uint32_t E = H * D;
    int64_t dst_base = ((int64_t)h * N + tok) * D_PAD;
    __half* qo = ((__half*)a.b3) + dst_base;
    __half* ko = ((__half*)a.b4) + dst_base;
    __half* vo = ((__half*)a.b5) + dst_base;

    if (tid >= D && tid < D_PAD) {
        qo[tid] = __float2half(0.f);
        ko[tid] = __float2half(0.f);
        vo[tid] = __float2half(0.f);
        return;
    }

    uint32_t half_d = D >> 1;
    uint32_t qtr_d = D >> 2;
    if (a.a4 == 0u) {
        const __half* row = ((const __half*)a.b0) + (int64_t)tok * (3u * E);
        uint32_t qbase = h * D;
        if (tid < D) vo[tid] = row[2u * E + qbase + tid];
        if (tid < half_d) {
            const uint32_t* pos_yx = (const uint32_t*)a.b1;
            float py = (float)pos_yx[tok * 2u];
            float px = (float)pos_yx[tok * 2u + 1u];
            float p = (tid < qtr_d) ? py : px;
            uint32_t j = (tid < qtr_d) ? tid : (tid - qtr_d);
            float ang = p * exp2f(__log2f(a.f0) * (-2.f * (float)j / (float)half_d));
            float s, c;
            __sincosf(ang, &s, &c);
            float q0 = __half2float(row[qbase + tid]);
            float q1 = __half2float(row[qbase + tid + half_d]);
            qo[tid]          = __float2half(q0 * c - q1 * s);
            qo[tid + half_d] = __float2half(q0 * s + q1 * c);
            float k0 = __half2float(row[E + qbase + tid]);
            float k1 = __half2float(row[E + qbase + tid + half_d]);
            ko[tid]          = __float2half(k0 * c - k1 * s);
            ko[tid + half_d] = __float2half(k0 * s + k1 * c);
        }
    } else {
        int64_t ibase = (int64_t)tok * E + h * D;
        const __half* q_in = ((const __half*)a.b0) + ibase;
        const __half* k_in = ((const __half*)a.b1) + ibase;
        const __half* v_in = ((const __half*)a.b2) + ibase;
        if (tid < D) vo[tid] = v_in[tid];
        if (tid < half_d) {
            const uint32_t* pos_wh = (const uint32_t*)a.b6;
            float pw = (float)pos_wh[tok * 2u];
            float ph = (float)pos_wh[tok * 2u + 1u];
            float p = (tid < qtr_d) ? pw : ph;
            uint32_t j = (tid < qtr_d) ? tid : (tid - qtr_d);
            float ang = p * exp2f(__log2f(a.f0) * (-2.f * (float)j / (float)half_d));
            float s, c;
            __sincosf(ang, &s, &c);
            uint32_t i0 = tid * 2u, i1 = i0 + 1u;
            float q0 = __half2float(q_in[i0]), q1 = __half2float(q_in[i1]);
            qo[i0] = __float2half(q0 * c - q1 * s);
            qo[i1] = __float2half(q0 * s + q1 * c);
            float k0 = __half2float(k_in[i0]), k1 = __half2float(k_in[i1]);
            ko[i0] = __float2half(k0 * c - k1 * s);
            ko[i1] = __float2half(k0 * s + k1 * c);
        }
    }
}

// Vectorized float4 fused `sub = (sub + opt_bias) * opt_ls; h += sub; if do_ln { LayerNorm(h) -> xn_f16 }`.
// `grid = [N, 1, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void vit_bias_ls_res_ln_f16(const __grid_constant__ VitOpArgs a) {
    __shared__ float sm_s[8];
    __shared__ float sm_sq[8];
    uint32_t tok = blockIdx.x;
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t E = a.a0;
    uint32_t E4 = E >> 2;
    float4* h4 = ((float4*)a.b0) + (int64_t)tok * E4;
    const float4* sub4 = ((const float4*)a.b1) + (int64_t)tok * E4;
    const float4* bias4 = (const float4*)a.b2;
    const float4* ls4 = (const float4*)a.b3;
    float s = 0.f, sq = 0.f;
    for (uint32_t i4 = tid; i4 < E4; i4 += 256u) {
        float4 v = sub4[i4];
        if (bias4) { float4 b = __ldg(bias4 + i4); v.x += b.x; v.y += b.y; v.z += b.z; v.w += b.w; }
        if (ls4)   { float4 l = __ldg(ls4 + i4);   v.x *= l.x; v.y *= l.y; v.z *= l.z; v.w *= l.w; }
        float4 hv = h4[i4];
        hv.x += v.x; hv.y += v.y; hv.z += v.z; hv.w += v.w;
        h4[i4] = hv;
        s += hv.x + hv.y + hv.z + hv.w;
        sq = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, sq))));
    }
    if (a.a1 == 0u) return;
    s = lf_warp_sum(s);
    sq = lf_warp_sum(sq);
    if (lane == 0u) { sm_s[wid] = s; sm_sq[wid] = sq; }
    __syncthreads();
    float mean = ((sm_s[0]+sm_s[1]) + (sm_s[2]+sm_s[3]) + (sm_s[4]+sm_s[5]) + (sm_s[6]+sm_s[7])) / (float)E;
    float var  = ((sm_sq[0]+sm_sq[1]) + (sm_sq[2]+sm_sq[3]) + (sm_sq[4]+sm_sq[5]) + (sm_sq[6]+sm_sq[7])) / (float)E - mean * mean;
    float inv  = rsqrtf(fmaxf(var, 0.f) + a.f0);
    const float4* w4 = (const float4*)a.b4;
    const float4* b4 = (const float4*)a.b5;
    uint2* out4 = ((uint2*)a.b6) + (int64_t)tok * E4;
    for (uint32_t i4 = tid; i4 < E4; i4 += 256u) {
        float4 hv = h4[i4];
        float4 wv = __ldg(w4 + i4);
        float4 bv = __ldg(b4 + i4);
        float y0 = (hv.x - mean) * inv * wv.x + bv.x;
        float y1 = (hv.y - mean) * inv * wv.y + bv.y;
        float y2 = (hv.z - mean) * inv * wv.z + bv.z;
        float y3 = (hv.w - mean) * inv * wv.w + bv.w;
        out4[i4] = make_uint2(vit_pack_half2(y0, y1), vit_pack_half2(y2, y3));
    }
}

// Fused `sub = sub * opt_ls; h += sub; LayerNorm(h) -> per-row int8 (b6) + f32 scale (b2)`.
// Eliminates the intermediate F16 write/read and separate `vit_quant_rows_q8` launch for `qkv`/`up`.
// `grid = [N, 1, 1], block = [256, 1, 1]`. Requires `E % 4 == 0` and `E <= 4096` (register-cached).
extern "C" __global__ __launch_bounds__(256, 4) void vit_bias_ls_res_ln_q8(const __grid_constant__ VitOpArgs a) {
    __shared__ float sm_s[8];
    __shared__ float sm_sq[8];
    uint32_t tok = blockIdx.x;
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t E = a.a0;
    uint32_t E4 = E >> 2;
    float4* h4 = ((float4*)a.b0) + (int64_t)tok * E4;
    const float4* sub4 = ((const float4*)a.b1) + (int64_t)tok * E4;
    const float4* ls4 = (const float4*)a.b3;
    float s = 0.f, sq = 0.f;
    float4 hc[4];
#pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
        uint32_t i4 = tid + k * 256u;
        if (i4 < E4) {
            float4 v = sub4[i4];
            if (ls4) { float4 l = __ldg(ls4 + i4); v.x *= l.x; v.y *= l.y; v.z *= l.z; v.w *= l.w; }
            float4 hv = h4[i4];
            hv.x += v.x; hv.y += v.y; hv.z += v.z; hv.w += v.w;
            h4[i4] = hv;
            hc[k] = hv;
            s += hv.x + hv.y + hv.z + hv.w;
            sq = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, sq))));
        }
    }
    s = lf_warp_sum(s);
    sq = lf_warp_sum(sq);
    if (lane == 0u) { sm_s[wid] = s; sm_sq[wid] = sq; }
    __syncthreads();
    float mean = ((sm_s[0]+sm_s[1]) + (sm_s[2]+sm_s[3]) + (sm_s[4]+sm_s[5]) + (sm_s[6]+sm_s[7])) / (float)E;
    float var  = ((sm_sq[0]+sm_sq[1]) + (sm_sq[2]+sm_sq[3]) + (sm_sq[4]+sm_sq[5]) + (sm_sq[6]+sm_sq[7])) / (float)E - mean * mean;
    float inv  = rsqrtf(fmaxf(var, 0.f) + a.f0);
    const float4* w4 = (const float4*)a.b4;
    const float4* b4 = (const float4*)a.b5;
    float4 yc[4];
    float amax = 0.f;
#pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
        uint32_t i4 = tid + k * 256u;
        if (i4 < E4) {
            float4 hv = hc[k];
            float4 wv = __ldg(w4 + i4);
            float4 bv = __ldg(b4 + i4);
            float y0 = (hv.x - mean) * inv * wv.x + bv.x;
            float y1 = (hv.y - mean) * inv * wv.y + bv.y;
            float y2 = (hv.z - mean) * inv * wv.z + bv.z;
            float y3 = (hv.w - mean) * inv * wv.w + bv.w;
            yc[k] = make_float4(y0, y1, y2, y3);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
        }
    }
    amax = lf_warp_max(amax);
    if (lane == 0u) sm_s[wid] = amax;
    __syncthreads();
    amax = fmaxf(fmaxf(fmaxf(sm_s[0], sm_s[1]), fmaxf(sm_s[2], sm_s[3])),
                 fmaxf(fmaxf(sm_s[4], sm_s[5]), fmaxf(sm_s[6], sm_s[7])));
    float d = amax / 127.f;
    float qinv = (amax > 0.f) ? (127.f / amax) : 0.f;
    uint32_t* dst4 = ((uint32_t*)a.b6) + (int64_t)tok * E4;
#pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
        uint32_t i4 = tid + k * 256u;
        if (i4 < E4) {
            float4 yv = yc[k];
            dst4[i4] = vit_pack_i8x4(yv.x, yv.y, yv.z, yv.w, qinv);
        }
    }
    if (tid == 0u) ((float*)a.b2)[tok] = d;
}

// 2x2 Spatial Patch Merge (Inkling2v: drops CLS token when `a3 == 1`):
// `grid = [ceil((4*E/2) / 256), N_merged, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void vit_merge_f16(const __grid_constant__ VitOpArgs a) {
    uint32_t out_tok = blockIdx.y;
    uint32_t p = blockIdx.x * 256u + threadIdx.x;
    uint32_t E = a.a0, E2 = E >> 1;
    if (p >= 4u * E2) return;
    uint32_t sub = p / E2;
    uint32_t c2 = p - sub * E2;
    uint32_t by = out_tok / a.a2;
    uint32_t bx = out_tok - by * a.a2;
    uint32_t y = by * 2u + (sub >> 1);
    uint32_t x = bx * 2u + (sub & 1u);
    uint32_t src_tok = a.a3 + y * a.a1 + x;
    const float* src = ((const float*)a.b0) + (int64_t)src_tok * E;
    uint32_t* dst = ((uint32_t*)a.b1) + (int64_t)out_tok * (4u * E2);
    dst[p] = vit_pack_half2(src[c2 * 2u], src[c2 * 2u + 1u]);
}

// ============================================================================
// 4. GPU-Native Image Patch Packing + Bilinear Position Embedding Interpolation
// ============================================================================

extern "C" __global__ __launch_bounds__(256, 4) void vit_rgb8_pack_patches(const __grid_constant__ VitOpArgs a) {
    uint32_t tok = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t rw = a.a0, rh = a.a1;
    uint32_t nx_p = a.a2 & 0xFFFFu;
    uint32_t ps = a.a3 & 0xFFFFu;
    uint32_t m_merge = a.a3 >> 16;
    uint32_t kp = a.a4 & 0xFFFFu;
    bool is_inkling = (a.a4 >> 16) != 0u;
    uint32_t p_area = ps * ps;
    uint32_t k_patch = 3u * p_area;

    __half* dst = ((__half*)a.b2) + (int64_t)tok * kp;
    uint32_t* pos2d = (uint32_t*)a.b3;

    if (is_inkling && tok == 0u) {
        if (tid == 0u) { pos2d[0] = 0u; pos2d[1] = 0u; }
        for (uint32_t j = tid; j < kp; j += 256u) dst[j] = __float2half(0.f);
        return;
    }

    uint32_t y_p, x_p;
    if (!is_inkling) {
        uint32_t m2 = m_merge * m_merge;
        uint32_t block_id = tok / m2;
        uint32_t sub = tok - block_id * m2;
        uint32_t pw = nx_p / m_merge;
        uint32_t ty = block_id / pw;
        uint32_t tx = block_id - ty * pw;
        uint32_t dy = sub / m_merge;
        uint32_t dx = sub - dy * m_merge;
        y_p = ty * m_merge + dy;
        x_p = tx * m_merge + dx;
        if (tid == 0u) { pos2d[tok * 2u] = y_p; pos2d[tok * 2u + 1u] = x_p; }
    } else {
        uint32_t p_idx = tok - 1u;
        y_p = p_idx / nx_p;
        x_p = p_idx - y_p * nx_p;
        if (tid == 0u) { pos2d[tok * 2u] = x_p + 1u; pos2d[tok * 2u + 1u] = y_p + 1u; }
    }

    const uint8_t* rgb = (const uint8_t*)a.b0;
    const float* np = (const float*)a.b1;
    float is0 = np[0], is1 = np[1], is2 = np[2];
    float bi0 = np[3], bi1 = np[4], bi2 = np[5];

    for (uint32_t j = tid; j < kp; j += 256u) {
        if (j >= k_patch) {
            dst[j] = __float2half(0.f);
            continue;
        }
        uint32_t ch = j / p_area;
        uint32_t cell = j - ch * p_area;
        uint32_t py = cell / ps;
        uint32_t px = cell - py * ps;
        uint32_t gy = y_p * ps + py;
        uint32_t gx = x_p * ps + px;
        float raw = (gx < rw && gy < rh) ? (float)rgb[((int64_t)gy * rw + gx) * 3 + ch] : -1.0f;
        float inv_s = (ch == 0u) ? is0 : ((ch == 1u) ? is1 : is2);
        float bias  = (ch == 0u) ? bi0 : ((ch == 1u) ? bi1 : bi2);
        dst[j] = __float2half(fmaf(raw, inv_s, bias));
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void vit_interp_pos_embd(const __grid_constant__ VitOpArgs a) {
    uint32_t tok = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t E = a.a0;
    uint32_t side = a.a1;
    uint32_t nx_p = a.a2 & 0xFFFFu;
    uint32_t ny_p = a.a2 >> 16;
    uint32_t m_merge = a.a3 & 0xFFFFu;
    bool is_inkling = (a.a3 >> 16) != 0u;
    float* dst = ((float*)a.b2) + (int64_t)tok * E;

    if (is_inkling && tok == 0u) {
        const float* cls = (const float*)a.b1;
        for (uint32_t i = tid; i < E; i += 256u) dst[i] = cls ? cls[i] : 0.f;
        return;
    }

    uint32_t y, x;
    if (!is_inkling) {
        uint32_t m2 = m_merge * m_merge;
        uint32_t block_id = tok / m2;
        uint32_t sub = tok - block_id * m2;
        uint32_t pw = nx_p / m_merge;
        uint32_t ty = block_id / pw;
        uint32_t tx = block_id - ty * pw;
        uint32_t dy = sub / m_merge;
        uint32_t dx = sub - dy * m_merge;
        y = ty * m_merge + dy;
        x = tx * m_merge + dx;
    } else {
        uint32_t p_idx = tok - 1u;
        y = p_idx / nx_p;
        x = p_idx - y * nx_p;
    }

    const float* pe = (const float*)a.b0;
    if (nx_p == side && ny_p == side) {
        const float* src = pe + (int64_t)(y * side + x) * E;
        for (uint32_t i = tid; i < E; i += 256u) dst[i] = src[i];
        return;
    }

    bool align_corners = !is_inkling;
    float fy = align_corners
        ? ((ny_p > 1u) ? ((float)y * (float)(side - 1u) / (float)(ny_p - 1u)) : 0.f)
        : fminf(fmaxf(((float)y + 0.5f) * (float)side / (float)ny_p - 0.5f, 0.f), (float)(side - 1u));
    float fx = align_corners
        ? ((nx_p > 1u) ? ((float)x * (float)(side - 1u) / (float)(nx_p - 1u)) : 0.f)
        : fminf(fmaxf(((float)x + 0.5f) * (float)side / (float)nx_p - 0.5f, 0.f), (float)(side - 1u));
    uint32_t y0 = min((uint32_t)floorf(fy), side - 1u);
    uint32_t y1 = min(y0 + 1u, side - 1u);
    uint32_t x0 = min((uint32_t)floorf(fx), side - 1u);
    uint32_t x1 = min(x0 + 1u, side - 1u);
    float wy = fy - (float)y0;
    float wx = fx - (float)x0;
    float w00 = (1.f - wy) * (1.f - wx);
    float w01 = (1.f - wy) * wx;
    float w10 = wy * (1.f - wx);
    float w11 = wy * wx;
    const float* r00 = pe + (int64_t)(y0 * side + x0) * E;
    const float* r01 = pe + (int64_t)(y0 * side + x1) * E;
    const float* r10 = pe + (int64_t)(y1 * side + x0) * E;
    const float* r11 = pe + (int64_t)(y1 * side + x1) * E;
    for (uint32_t i = tid; i < E; i += 256u) {
        dst[i] = w00 * r00[i] + w01 * r01[i] + w10 * r10[i] + w11 * r11[i];
    }
}

// ============================================================================
// 5. Meta Muse Glimmer 1.5 (`MuseGlimmer`) 50L Vision Kernels (`Dh = 96`, 32x32 Sparse Windows)
// ============================================================================

// Closed-form `O(1)` window-tile permutation + `[seg_start, seg_end)` table builder (CUDA-Graph safe).
// `grid = [ceil((gh * gw) / 256), 1, 1], block = [256, 1, 1]`.
// b0=perm [N] u32, b1=inv_perm [N] u32, b2=seg_bounds [N] uint2.
// a0=gh, a1=gw, a2=win_h (pos_emb_h), a3=win_w (pos_emb_w).
extern "C" __global__ __launch_bounds__(256, 4) void vit_glimmer_build_win_tables(const __grid_constant__ VitOpArgs a) {
    uint32_t orig = blockIdx.x * 256u + threadIdx.x;
    uint32_t gh = a.a0, gw = a.a1, wh = a.a2, ww = a.a3;
    uint32_t n_patches = gh * gw;
    if (orig >= n_patches) return;

    uint32_t r = orig / gw;
    uint32_t c = orig - r * gw;
    uint32_t wr_idx = r / wh;
    uint32_t r0 = wr_idx * wh;
    uint32_t lr = r - r0;
    uint32_t h_len = min(wh, gh - r0);

    uint32_t wc_idx = c / ww;
    uint32_t c0 = wc_idx * ww;
    uint32_t lc = c - c0;
    uint32_t w_len = min(ww, gw - c0);

    uint32_t seg_start = r0 * gw + c0 * h_len;
    uint32_t seg_end = seg_start + h_len * w_len;
    uint32_t p = seg_start + lr * w_len + lc;

    uint32_t* perm = (uint32_t*)a.b0;
    uint32_t* inv_perm = (uint32_t*)a.b1;
    uint2* seg_bounds = (uint2*)a.b2;
    perm[p] = orig;
    inv_perm[orig] = p;
    seg_bounds[p] = make_uint2(seg_start, seg_end);
}

// Raster RGB8 `[gh * ps, gw * ps, 3]` -> `[gh * gw, k_patch_pad]` FP16 in `[ch, py, px]` order.
// `grid = [gh * gw, 1, 1], block = [256, 1, 1]`.
// b0=rgb_u8, b1=norm_params [6] F32, b2=dst_f16 [N, k_patch_pad].
// a0=gw, a1=patch_size, a2=k_patch_pad.
extern "C" __global__ __launch_bounds__(256, 4) void vit_glimmer_rgb8_to_patches_f16(const __grid_constant__ VitOpArgs a) {
    uint32_t tok = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t gw = a.a0, ps = a.a1, kp = a.a2;
    uint32_t rw = gw * ps;
    uint32_t p_area = ps * ps;
    uint32_t k_patch = 3u * p_area;
    uint32_t y_p = tok / gw;
    uint32_t x_p = tok - y_p * gw;

    const uint8_t* rgb = (const uint8_t*)a.b0;
    const float* np = (const float*)a.b1;
    float is0 = np[0], is1 = np[1], is2 = np[2];
    float bi0 = np[3], bi1 = np[4], bi2 = np[5];
    __half* dst = ((__half*)a.b2) + (int64_t)tok * kp;

    for (uint32_t j = tid; j < kp; j += 256u) {
        if (j >= k_patch) {
            dst[j] = __float2half(0.f);
            continue;
        }
        uint32_t ch = j / p_area;
        uint32_t cell = j - ch * p_area;
        uint32_t py = cell / ps;
        uint32_t px = cell - py * ps;
        uint32_t gy = y_p * ps + py;
        uint32_t gx = x_p * ps + px;
        float raw = (float)rgb[((int64_t)gy * rw + gx) * 3 + ch];
        float inv_s = (ch == 0u) ? is0 : ((ch == 1u) ? is1 : is2);
        float bias  = (ch == 0u) ? bi0 : ((ch == 1u) ? bi1 : bi2);
        dst[j] = __float2half(fmaf(raw, inv_s, bias));
    }
}

// Adds zero-masked border bilinear `pos_emb` (`_get_pos_emb_layout`, `pos_h x pos_w`) onto patch GEMM output.
// `grid = [gh * gw, 1, 1], block = [256, 1, 1]`.
// b0=patch_f16 [N, E] (in/out FP16), b1=pos_table [pos_h * pos_w, E] F32, b3=opt_out_f32 [N, E] F32 (if != 0).
// a0=E, a1=gh | (gw << 16), a2=pos_h | (pos_w << 16), a3=use_ij_pos_encoding (0 or 1).
extern "C" __global__ __launch_bounds__(256, 4) void vit_glimmer_add_pos_f16(const __grid_constant__ VitOpArgs a) {
    uint32_t tok = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t E = a.a0;
    uint32_t gh = a.a1 & 0xFFFFu;
    uint32_t gw = a.a1 >> 16;
    int pos_h = (int)(a.a2 & 0xFFFFu);
    int pos_w = (int)(a.a2 >> 16);
    bool use_ij = (a.a3 != 0u);

    uint32_t ri = use_ij ? (tok / gw) : (tok % gh);
    uint32_t ci = use_ij ? (tok % gw) : (tok / gh);
    float hy = ((float)ri + 0.5f) * ((float)pos_h / (float)gh) - 0.5f;
    float wx = ((float)ci + 0.5f) * ((float)pos_w / (float)gw) - 0.5f;

    int yf = (int)floorf(hy), yc = yf + 1;
    int xf = (int)floorf(wx), xc = xf + 1;
    float dy = hy - (float)yf;
    float dx = wx - (float)xf;
    bool yf_ok = (yf >= 0 && yf < pos_h);
    bool yc_ok = (yc >= 0 && yc < pos_h);
    bool xf_ok = (xf >= 0 && xf < pos_w);
    bool xc_ok = (xc >= 0 && xc < pos_w);

    int yfu = min(max(yf, 0), pos_h - 1);
    int ycu = min(max(yc, 0), pos_h - 1);
    int xfu = min(max(xf, 0), pos_w - 1);
    int xcu = min(max(xc, 0), pos_w - 1);

    float w00 = (yf_ok && xf_ok) ? ((1.f - dy) * (1.f - dx)) : 0.f;
    float w01 = (yf_ok && xc_ok) ? ((1.f - dy) * dx) : 0.f;
    float w10 = (yc_ok && xf_ok) ? (dy * (1.f - dx)) : 0.f;
    float w11 = (yc_ok && xc_ok) ? (dy * dx) : 0.f;

    const float* pe = (const float*)a.b1;
    const float* r00 = pe + (int64_t)(yfu * pos_w + xfu) * E;
    const float* r01 = pe + (int64_t)(yfu * pos_w + xcu) * E;
    const float* r10 = pe + (int64_t)(ycu * pos_w + xfu) * E;
    const float* r11 = pe + (int64_t)(ycu * pos_w + xcu) * E;

    __half* xh = ((__half*)a.b0) + (int64_t)tok * E;
    float* out_f32 = a.b3 ? (((float*)a.b3) + (int64_t)tok * E) : nullptr;
    for (uint32_t i = tid; i < E; i += 256u) {
        float pos = w00 * r00[i] + w01 * r01[i] + w10 * r10[i] + w11 * r11[i];
        float v = __half2float(xh[i]) + pos;
        xh[i] = __float2half(v);
        if (out_f32) out_f32[i] = v;
    }
}

// Permutes `[N, E]` FP16 rows (`dst[row] = src[perm[row]]`, `uint4` vectorized; optional F32 mirror in `b3`).
// `grid = [N, 1, 1], block = [256, 1, 1]`.
// b0=src_f16 [N, E], b1=perm [N] u32, b2=dst_f16 [N, E], b3=opt_dst_f32 [N, E] (or 0), b4=opt_src_f32 [N, E] (or 0).
// a0=E (multiple of 8).
extern "C" __global__ __launch_bounds__(256, 4) void vit_permute_rows_f16(const __grid_constant__ VitOpArgs a) {
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t E = a.a0;
    uint32_t src_row = ((const uint32_t*)a.b1)[row];

    uint32_t E8 = E >> 3;
    const uint4* src8 = ((const uint4*)a.b0) + (int64_t)src_row * E8;
    uint4* dst8 = ((uint4*)a.b2) + (int64_t)row * E8;
    for (uint32_t i = tid; i < E8; i += 256u) {
        dst8[i] = __ldg(src8 + i);
    }

    if (a.b3 != 0ull) {
        uint32_t E4 = E >> 2;
        float4* dst_f4 = ((float4*)a.b3) + (int64_t)row * E4;
        if (a.b4 != 0ull) {
            const float4* src_f4 = ((const float4*)a.b4) + (int64_t)src_row * E4;
            for (uint32_t i = tid; i < E4; i += 256u) {
                dst_f4[i] = __ldg(src_f4 + i);
            }
        } else {
            const __half* sh = ((const __half*)a.b0) + (int64_t)src_row * E;
            for (uint32_t i = tid; i < E4; i += 256u) {
                uint32_t c = i << 2;
                dst_f4[i] = make_float4(
                    __half2float(sh[c]),
                    __half2float(sh[c + 1u]),
                    __half2float(sh[c + 2u]),
                    __half2float(sh[c + 3u])
                );
            }
        }
    }
}

// Fused QKV split + 1-indexed 2D NeoX half-split RoPE for `MuseGlimmer` (`Dh = 96`).
// `grid = [N, H, 1], block = [128, 1, 1]`.
// b0=qkv_f16 [N, 3*H*96], b1=perm [N] u32, b3=Q [H, N, 96] F16, b4=K [H, N, 96] F16, b5=V [H, N, 96] F16.
// a0=N, a1=H, a2=gw, f0=rope_theta (10000.0).
extern "C" __global__ __launch_bounds__(128, 6) void vit_glimmer_rope_qkv_f16(const __grid_constant__ VitOpArgs a) {
    constexpr uint32_t D = 96u;
    constexpr uint32_t HALF_D = 48u;
    constexpr uint32_t QTR_D = 24u;
    uint32_t tok = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    uint32_t N = a.a0, H = a.a1, gw = a.a2;
    uint32_t E = H * D;

    int64_t dst_base = ((int64_t)h * N + tok) * D;
    __half* qo = ((__half*)a.b3) + dst_base;
    __half* ko = ((__half*)a.b4) + dst_base;
    __half* vo = ((__half*)a.b5) + dst_base;

    const __half* row = ((const __half*)a.b0) + (int64_t)tok * (3u * E);
    uint32_t qbase = h * D;
    if (tid < D) {
        vo[tid] = row[2u * E + qbase + tid];
    }
    if (tid < HALF_D) {
        uint32_t orig = ((const uint32_t*)a.b1)[tok];
        float h_1idx = (float)(orig / gw + 1u);
        float w_1idx = (float)(orig % gw + 1u);
        float p = (tid < QTR_D) ? w_1idx : h_1idx;
        uint32_t j = (tid < QTR_D) ? tid : (tid - QTR_D);
        float ang = p * exp2f(__log2f(a.f0) * (-2.f * (float)j / (float)HALF_D));
        float s, c;
        __sincosf(ang, &s, &c);
        float q0 = __half2float(row[qbase + tid]);
        float q1 = __half2float(row[qbase + tid + HALF_D]);
        qo[tid]          = __float2half(q0 * c - q1 * s);
        qo[tid + HALF_D] = __float2half(q1 * c + q0 * s);
        float k0 = __half2float(row[E + qbase + tid]);
        float k1 = __half2float(row[E + qbase + tid + HALF_D]);
        ko[tid]          = __float2half(k0 * c - k1 * s);
        ko[tid + HALF_D] = __float2half(k1 * c + k0 * s);
    }
}

// Double-buffered `cp.async.cg` `HMMA.16816.F32.F16` FlashAttention-2 for `Dh = 96` (`6 x 16`),
// supporting both `full_attention` (`b4 == 0`) and `window_attention` (`b4 = const uint2* seg_bounds`).
// `26.0 KiB` static SMEM (`<= 48 KiB` on sm_86 / sm_120a / sm_121a).
// `grid = [ceil(N / 64), H, 1], block = [128, 1, 1]`.
// b0=Q [H, N, 96] F16, b1=K [H, N, 96] F16, b2=V [H, N, 96] F16, b3=out [N, H*96] F16, b4=opt seg_bounds [N] uint2.
// a0=N, a1=H, f0=scale (1/sqrt(96)).
extern "C" __global__ __launch_bounds__(128, 2) void vit_fa2_dh96(const __grid_constant__ VitOpArgs a) {
#if LF_ARCH >= 800
    constexpr int BQ = 64;
    constexpr int BK = 32;
    constexpr int D_PAD = 96;
    constexpr int D_STR = D_PAD + 8; // 104
    constexpr int D_K16 = D_PAD / 16; // 6
    constexpr int D_N8  = D_PAD / 8;  // 12
    constexpr int VEC8_PER_ROW = D_PAD / 8; // 12

    uint32_t q_tile = blockIdx.x;
    uint32_t h = blockIdx.y;
    uint32_t N = a.a0, H = a.a1;
    uint32_t q0 = q_tile * BQ;
    if (q0 >= N) return;

    __shared__ __align__(128) union {
        uint16_t q[BQ][D_STR];
        struct {
            uint16_t k[2][BK][D_STR];
            uint16_t v[2][BK][D_STR];
        } kv;
        uint32_t cta_minmax[2];
    } sm;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    const uint2* seg_b = (const uint2*)a.b4;
    uint32_t cta_k_min = 0u;
    uint32_t cta_k_max = N;
    if (seg_b != nullptr) {
        if (tid == 0) {
            sm.cta_minmax[0] = 0xFFFFFFFFu;
            sm.cta_minmax[1] = 0u;
        }
        __syncthreads();
        if (tid < BQ && (q0 + (uint32_t)tid) < N) {
            uint2 sb = seg_b[q0 + (uint32_t)tid];
            atomicMin(&sm.cta_minmax[0], sb.x);
            atomicMax(&sm.cta_minmax[1], sb.y);
        }
        __syncthreads();
        cta_k_min = sm.cta_minmax[0];
        cta_k_max = min(sm.cta_minmax[1], N);
        __syncthreads();
    }

    const uint16_t* q_h = ((const uint16_t*)a.b0) + (int64_t)h * N * D_PAD;
    const uint16_t* k_h = ((const uint16_t*)a.b1) + (int64_t)h * N * D_PAD;
    const uint16_t* v_h = ((const uint16_t*)a.b2) + (int64_t)h * N * D_PAD;
    uint16_t* o_out = (uint16_t*)a.b3;

    uint32_t qt0 = q0 + (uint32_t)(wid * 16 + g);
    uint32_t qt1 = qt0 + 8u;
    if (cta_k_min >= cta_k_max) {
#pragma unroll
        for (int dt = 0; dt < D_N8; ++dt) {
            uint32_t d0 = (uint32_t)(dt * 8 + 2 * t);
            if (qt0 < N) *(uint32_t*)(o_out + (int64_t)qt0 * (H * D_PAD) + h * D_PAD + d0) = 0u;
            if (qt1 < N) *(uint32_t*)(o_out + (int64_t)qt1 * (H * D_PAD) + h * D_PAD + d0) = 0u;
        }
        return;
    }

    constexpr int Q_TOT = BQ * VEC8_PER_ROW;
    for (int idx = tid; idx < Q_TOT; idx += 128) {
        int r = idx / VEC8_PER_ROW;
        int c8 = (idx - r * VEC8_PER_ROW) * 8;
        uint32_t gr = q0 + (uint32_t)r;
        uint16_t* dst = &sm.q[r][c8];
        if (gr < N) lf_cp_async16(dst, q_h + (int64_t)gr * D_PAD + c8);
        else *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
    }
    lf_cp_async_commit();
    lf_cp_async_wait<0>();
    __syncthreads();

    uint32_t qf[D_K16][4];
#pragma unroll
    for (int di = 0; di < D_K16; ++di) {
        vit_ldsm4_a(qf[di], &sm.q[0][0], D_STR, wid * 16, di * 16);
    }
    __syncthreads();

    uint2 sb_lo = (qt0 < N) ? (seg_b ? seg_b[qt0] : make_uint2(0u, N)) : make_uint2(0u, 0u);
    uint2 sb_hi = (qt1 < N) ? (seg_b ? seg_b[qt1] : make_uint2(0u, N)) : make_uint2(0u, 0u);

    constexpr int KV_TOT = BK * VEC8_PER_ROW;
    auto stage_kv = [&](int buf, uint32_t k0) {
        for (int idx = tid; idx < KV_TOT; idx += 128) {
            int r = idx / VEC8_PER_ROW;
            int c8 = (idx - r * VEC8_PER_ROW) * 8;
            uint32_t gr = k0 + (uint32_t)r;
            uint16_t* dk = &sm.kv.k[buf][r][c8];
            uint16_t* dv = &sm.kv.v[buf][r][c8];
            if (gr < cta_k_max) {
                lf_cp_async16(dk, k_h + (int64_t)gr * D_PAD + c8);
                lf_cp_async16(dv, v_h + (int64_t)gr * D_PAD + c8);
            } else {
                *(uint4*)dk = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)dv = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        lf_cp_async_commit();
    };

    float o[D_N8][4];
#pragma unroll
    for (int dt = 0; dt < D_N8; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.f;
    float m_lo = -FLT_MAX, l_lo = 0.f;
    float m_hi = -FLT_MAX, l_hi = 0.f;
    float scale_log2 = a.f0 * 1.4426950408889634f;

    uint32_t n_tiles = (cta_k_max - cta_k_min + BK - 1u) / BK;
    stage_kv(0, cta_k_min);
    for (uint32_t kt = 0u; kt < n_tiles; ++kt) {
        int cur = (int)(kt & 1u);
        uint32_t k0 = cta_k_min + kt * BK;
        if (kt + 1u < n_tiles) {
            stage_kv(cur ^ 1, cta_k_min + (kt + 1u) * BK);
            lf_cp_async_wait<1>();
        } else {
            lf_cp_async_wait<0>();
        }
        __syncthreads();

        float s_reg[4][4] = {{0.f}};
#pragma unroll
        for (int di = 0; di < D_K16; ++di) {
            uint32_t kf0[4], kf1[4];
            vit_ldsm4_b(kf0, &sm.kv.k[cur][0][0], D_STR, 0,  di * 16);
            vit_ldsm4_b(kf1, &sm.kv.k[cur][0][0], D_STR, 16, di * 16);
            vit_mma_f16_m16n8k16(s_reg[0], qf[di], kf0[0], kf0[1]);
            vit_mma_f16_m16n8k16(s_reg[1], qf[di], kf0[2], kf0[3]);
            vit_mma_f16_m16n8k16(s_reg[2], qf[di], kf1[0], kf1[1]);
            vit_mma_f16_m16n8k16(s_reg[3], qf[di], kf1[2], kf1[3]);
        }

        float mb_lo = -FLT_MAX, mb_hi = -FLT_MAX;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            uint32_t c0 = k0 + (uint32_t)(nt * 8 + 2 * t);
            uint32_t c1 = c0 + 1u;
            float v0 = (c0 >= sb_lo.x && c0 < sb_lo.y) ? (s_reg[nt][0] * scale_log2) : -1e30f;
            float v1 = (c1 >= sb_lo.x && c1 < sb_lo.y) ? (s_reg[nt][1] * scale_log2) : -1e30f;
            float v2 = (c0 >= sb_hi.x && c0 < sb_hi.y) ? (s_reg[nt][2] * scale_log2) : -1e30f;
            float v3 = (c1 >= sb_hi.x && c1 < sb_hi.y) ? (s_reg[nt][3] * scale_log2) : -1e30f;
            s_reg[nt][0] = v0; s_reg[nt][1] = v1; s_reg[nt][2] = v2; s_reg[nt][3] = v3;
            mb_lo = fmaxf(mb_lo, fmaxf(v0, v1));
            mb_hi = fmaxf(mb_hi, fmaxf(v2, v3));
        }
        mb_lo = fmaxf(mb_lo, __shfl_xor_sync(0xffffffffu, mb_lo, 1));
        mb_lo = fmaxf(mb_lo, __shfl_xor_sync(0xffffffffu, mb_lo, 2));
        mb_hi = fmaxf(mb_hi, __shfl_xor_sync(0xffffffffu, mb_hi, 1));
        mb_hi = fmaxf(mb_hi, __shfl_xor_sync(0xffffffffu, mb_hi, 2));

        bool valid_lo = (mb_lo > -1e29f);
        bool valid_hi = (mb_hi > -1e29f);
        float a_lo = 1.f, a_hi = 1.f;
        if (valid_lo) {
            float m_lo_new = fmaxf(m_lo, mb_lo);
            a_lo = (m_lo > -1e29f) ? exp2f(m_lo - m_lo_new) : 0.f;
            m_lo = m_lo_new;
        }
        if (valid_hi) {
            float m_hi_new = fmaxf(m_hi, mb_hi);
            a_hi = (m_hi > -1e29f) ? exp2f(m_hi - m_hi_new) : 0.f;
            m_hi = m_hi_new;
        }

        float lb_lo = 0.f, lb_hi = 0.f;
        uint32_t pf[2][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float p0 = valid_lo ? exp2f(s_reg[nt][0] - m_lo) : 0.f;
            float p1 = valid_lo ? exp2f(s_reg[nt][1] - m_lo) : 0.f;
            float p2 = valid_hi ? exp2f(s_reg[nt][2] - m_hi) : 0.f;
            float p3 = valid_hi ? exp2f(s_reg[nt][3] - m_hi) : 0.f;
            lb_lo += p0 + p1;
            lb_hi += p2 + p3;
            int kp = nt >> 1, kh = nt & 1;
            pf[kp][kh * 2 + 0] = vit_pack_half2(p0, p1);
            pf[kp][kh * 2 + 1] = vit_pack_half2(p2, p3);
        }
        lb_lo += __shfl_xor_sync(0xffffffffu, lb_lo, 1);
        lb_lo += __shfl_xor_sync(0xffffffffu, lb_lo, 2);
        lb_hi += __shfl_xor_sync(0xffffffffu, lb_hi, 1);
        lb_hi += __shfl_xor_sync(0xffffffffu, lb_hi, 2);
        l_lo = fmaf(l_lo, a_lo, lb_lo);
        l_hi = fmaf(l_hi, a_hi, lb_hi);
        if (a_lo != 1.f || a_hi != 1.f) {
#pragma unroll
            for (int dt = 0; dt < D_N8; ++dt) {
                o[dt][0] *= a_lo; o[dt][1] *= a_lo;
                o[dt][2] *= a_hi; o[dt][3] *= a_hi;
            }
        }

#pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
#pragma unroll
            for (int dp = 0; dp < D_K16; ++dp) {
                uint32_t vf[4];
                vit_ldsm4_bt(vf, &sm.kv.v[cur][0][0], D_STR, kp * 16, dp * 16);
                vit_mma_f16_m16n8k16(o[2 * dp + 0], pf[kp], vf[0], vf[1]);
                vit_mma_f16_m16n8k16(o[2 * dp + 1], pf[kp], vf[2], vf[3]);
            }
        }
        if (kt + 1u < n_tiles) __syncthreads();
    }

    float il_lo = (l_lo > 0.f) ? (1.f / l_lo) : 0.f;
    float il_hi = (l_hi > 0.f) ? (1.f / l_hi) : 0.f;
#pragma unroll
    for (int dt = 0; dt < D_N8; ++dt) {
        uint32_t d0 = (uint32_t)(dt * 8 + 2 * t);
        if (qt0 < N) *(uint32_t*)(o_out + (int64_t)qt0 * (H * D_PAD) + h * D_PAD + d0) = vit_pack_half2(o[dt][0] * il_lo, o[dt][1] * il_lo);
        if (qt1 < N) *(uint32_t*)(o_out + (int64_t)qt1 * (H * D_PAD) + h * D_PAD + d0) = vit_pack_half2(o[dt][2] * il_hi, o[dt][3] * il_hi);
    }
#else
    (void)a;
#endif
}

// Channel-major `2x2` pixel shuffle `[gh * gw, E] -> [(gh/2)*(gw/2), 4 * E]` FP16 (`dst[y, c * 4 + s]`).
// `grid = [ceil(E / 256), n_out, 1], block = [256, 1, 1]`.
// b0=src_f16 [gh * gw, E], b1=dst_f16 [n_out, 4 * E].
// a0=E, a1=gw, a2=out_w (gw / 2).
extern "C" __global__ __launch_bounds__(256, 4) void vit_glimmer_pixel_shuffle_f16(const __grid_constant__ VitOpArgs a) {
    uint32_t c = blockIdx.x * 256u + threadIdx.x;
    uint32_t y = blockIdx.y;
    uint32_t E = a.a0, gw = a.a1, out_w = a.a2;
    if (c >= E) return;

    uint32_t ty = y / out_w;
    uint32_t tx = y - ty * out_w;
    uint32_t p00 = (2u * ty) * gw + (2u * tx);
    uint32_t p01 = p00 + 1u;
    uint32_t p10 = p00 + gw;
    uint32_t p11 = p10 + 1u;

    const uint16_t* src = (const uint16_t*)a.b0;
    uint32_t v0 = (uint32_t)src[(int64_t)p00 * E + c];
    uint32_t v1 = (uint32_t)src[(int64_t)p01 * E + c];
    uint32_t v2 = (uint32_t)src[(int64_t)p10 * E + c];
    uint32_t v3 = (uint32_t)src[(int64_t)p11 * E + c];

    uint2* dst4 = ((uint2*)a.b1) + (int64_t)y * E;
    dst4[c] = make_uint2(v0 | (v1 << 16), v2 | (v3 << 16));
}

// Weightless FP32 RMSNorm (`perception_emb_norm`): `y_f32[r, d] = f16_to_f32(x[r, d]) * rsqrtf(mean_sq + eps)`.
// `grid = [n_out, 1, 1], block = [256, 1, 1]`.
// b0=src_f16 [n_out, proj_dim], b1=dst_f32 [n_out, proj_dim], a0=proj_dim, f0=eps.
extern "C" __global__ __launch_bounds__(256, 4) void vit_rmsnorm_weightless_f16_to_f32(const __grid_constant__ VitOpArgs a) {
    __shared__ float sm_sq[8];
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t D = a.a0;
    const __half* xr = ((const __half*)a.b0) + (int64_t)row * D;
    float* yr = ((float*)a.b1) + (int64_t)row * D;

    float sq = 0.f;
    for (uint32_t d = tid; d < D; d += 256u) {
        float v = __half2float(xr[d]);
        sq = fmaf(v, v, sq);
    }
    sq = lf_warp_sum(sq);
    if (lane == 0u) sm_sq[wid] = sq;
    __syncthreads();
    float mean_sq = ((sm_sq[0] + sm_sq[1]) + (sm_sq[2] + sm_sq[3]) + (sm_sq[4] + sm_sq[5]) + (sm_sq[6] + sm_sq[7])) / (float)D;
    float inv = rsqrtf(mean_sq + a.f0);

    for (uint32_t d = tid; d < D; d += 256u) {
        yr[d] = __half2float(xr[d]) * inv;
    }
}
