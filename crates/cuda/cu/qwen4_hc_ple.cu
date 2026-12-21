// Qwen4 (`sm_120a`) Hyper-Connections (HC), PLE Engram, Shared Expert, NVFP4 load quantizer,
// MTP prep, and multi-slot pointer binder kernels.
#include "qwen4_common.cuh"

struct Q4PackMxfp8Args {
    const uint8_t* src;
    const float* scales;
    uint8_t* codes;
    uint8_t* dst_scales;
    int32_t rows, cols, scale_rows, scale_cols;
    int32_t row_offset, col_offset, projection, repack;
};
static_assert(sizeof(Q4PackMxfp8Args) == 64, "Q4PackMxfp8Args size");

// One warp per 32 values. Input matrices are TP-local, but their 128x128
// scales address the full checkpoint; even shards within a block share it.
// Write the final Inkling MMA layout directly, without a host round trip.
LF_KERNEL(q4_pack_mxfp8_experts, Q4PackMxfp8Args) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.rows * a.cols) return;
    const int e = blockIdx.y, r = i / a.cols, c = i % a.cols;
    const int sr = (r + a.row_offset) / 128, sc = (c + a.col_offset) / 128;
    const float scale = a.scales[(e * a.scale_rows + sr) * a.scale_cols + sc];
    const uint8_t code = a.src[(int64_t)e * a.rows * a.cols + i];
    const float v = lf_e4m3_to_f32(code) * scale;
    float mx = fabsf(v);
    #pragma unroll
    for (int d = 16; d; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
    const float p2 = lf_pow2ceil(fmaxf(__fdiv_rn(mx, 448.f), FLT_MIN));
    const uint8_t q = lf_e4m3_from_f32(v / p2);
    const int row = a.projection == 2 ? e * a.rows + r : 2 * (e * a.rows + r) + a.projection;
    const int k = c / 32, steps = a.cols / 32;
    int64_t dst = (int64_t)row * a.cols + c;
    int64_t sdst = (int64_t)row * steps + k;
    if (a.repack) {
        // Same permutation as ink2_repack_moe_codes_mma and ink2_repack_mxfp8_scales_mma.
        const int lane = (row & 7) * 4 + ((c >> 2) & 3);
        const int word = ((row >> 3) & 1) + 2 * ((c >> 4) & 1);
        dst = ((int64_t)(row >> 4) * steps + k) * 512 + lane * 16 + word * 4 + (c & 3);
        sdst = ((int64_t)(row >> 4) * (steps / 2) + k / 2) * 32 + (row & 15) * 2 + (k & 1);
    }
    a.codes[dst] = q;
    if ((c & 31) == 0) a.dst_scales[sdst] = mx == 0.f ? 0 : lf_e8m0_from_pow2(p2);
}

// 1. Token embedding lookup + broadcast across `hc` (`4`) residual streams:
//    `res_hc[m, c * H + i] = embed_w[tokens[m], i]`.
//    grid = [M * (H / 256), 1, 1] or [M, 1, 1], block = [256, 1, 1].
LF_KERNEL(q4_embed_hc, Q4EmbedHcArgs) {
    lf_pdl_wait();
    int tok = (int)blockIdx.x;
    if (tok >= a.m) {
        lf_pdl_launch();
        return;
    }
    int tid = (int)threadIdx.x;
    int id = a.tokens[tok];
    int h = a.hidden;
    const uint4* src = (const uint4*)(a.embed_w + (int64_t)id * h);
    int n8 = h >> 3;
    for (int i = tid; i < n8; i += (int)blockDim.x) {
        uint4 v = __ldg(src + i);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < a.hc) {
                uint4* dst = (uint4*)(a.res_hc + ((int64_t)tok * a.hc + c) * h);
                dst[i] = v;
            }
        }
    }
    lf_pdl_launch();
}

// 2. Fused HC Combine + Grouped RMSNorm:
//    If `blk_out != nullptr`: `res_hc[m, c, i] += 2*sigmoid(inject[m, c]) * (blk_out[m, i] + shexp_out[m, i])`.
//    Then if `xn_out != nullptr`: `xn_out[m, c, i] = rms_norm(res_hc[m, c], w_norm[c], eps)`.
//    grid = [hc, M, 1], block = [256, 1, 1] (for H = 2048, 256 threads * 8 BF16 = exact 1 uint4/thread!).
LF_KERNEL(q4_hc_combine_norm, Q4HcNormArgs) {
    lf_pdl_wait();
    int c = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    if (c >= a.hc || m >= a.m) {
        lf_pdl_launch();
        return;
    }
    int tid = (int)threadIdx.x;
    int h = a.hidden;
    int hc_dim = a.hc * h;
    bf16_t* res_p = a.res_hc + (int64_t)m * hc_dim + (int64_t)c * h;
    bf16_t* xn_p = a.xn_out ? (a.xn_out + (int64_t)m * hc_dim + (int64_t)c * h) : nullptr;
    const float* wn_p = a.w_norm ? (a.w_norm + (int64_t)c * h) : nullptr;
    float w_inj = (a.blk_out && a.inject) ? (2.f * lf_sigmoid(a.inject[(int64_t)m * a.hc + c])) : 0.f;

    __shared__ float s_sum[8];
    if (h == 2048 && blockDim.x == 256) {
        uint4 ru = ((const uint4*)res_p)[tid];
        const bf16_t* rb = (const bf16_t*)&ru;
        float vals[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) vals[j] = lf_bf(rb[j]);
        if (a.blk_out) {
            uint4 bu = ((const uint4*)(a.blk_out + (int64_t)m * h))[tid];
            const bf16_t* bb = (const bf16_t*)&bu;
            if (a.shexp_out) {
                uint4 su = ((const uint4*)(a.shexp_out + (int64_t)m * h))[tid];
                const bf16_t* sb = (const bf16_t*)&su;
#pragma unroll
                for (int j = 0; j < 8; ++j) vals[j] = fmaf(w_inj, lf_bf(bb[j]) + lf_bf(sb[j]), vals[j]);
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) vals[j] = fmaf(w_inj, lf_bf(bb[j]), vals[j]);
            }
            uint4 out_r;
            bf16_t* orb = (bf16_t*)&out_r;
#pragma unroll
            for (int j = 0; j < 8; ++j) orb[j] = lf_tobf(vals[j]);
            ((uint4*)res_p)[tid] = out_r;
        }
        if (xn_p) {
            float ss = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) ss = fmaf(vals[j], vals[j], ss);
            float tot = lf_block_sum<8>(ss, s_sum);
            float rrms = rsqrtf(tot / 2048.f + a.eps);
            float4 w0 = __ldg((const float4*)(wn_p + tid * 8));
            float4 w1 = __ldg((const float4*)(wn_p + tid * 8 + 4));
            uint4 out_x;
            bf16_t* oxb = (bf16_t*)&out_x;
            oxb[0] = lf_tobf(vals[0] * rrms * w0.x);
            oxb[1] = lf_tobf(vals[1] * rrms * w0.y);
            oxb[2] = lf_tobf(vals[2] * rrms * w0.z);
            oxb[3] = lf_tobf(vals[3] * rrms * w0.w);
            oxb[4] = lf_tobf(vals[4] * rrms * w1.x);
            oxb[5] = lf_tobf(vals[5] * rrms * w1.y);
            oxb[6] = lf_tobf(vals[6] * rrms * w1.z);
            oxb[7] = lf_tobf(vals[7] * rrms * w1.w);
            ((uint4*)xn_p)[tid] = out_x;
        }
        lf_pdl_launch();
        return;
    }

    float ss = 0.f;
    for (int i = tid; i < h; i += (int)blockDim.x) {
        float v = lf_bf(res_p[i]);
        if (a.blk_out) {
            float b = lf_bf(a.blk_out[(int64_t)m * h + i]);
            if (a.shexp_out) b += lf_bf(a.shexp_out[(int64_t)m * h + i]);
            v = fmaf(w_inj, b, v);
            res_p[i] = lf_tobf(v);
        }
        ss = fmaf(v, v, ss);
    }
    if (xn_p) {
        float tot = lf_block_sum<8>(ss, s_sum);
        float rrms = rsqrtf(tot / (float)h + a.eps);
        for (int i = tid; i < h; i += (int)blockDim.x) {
            float v = lf_bf(res_p[i]);
            xn_p[i] = lf_tobf(v * rrms * (wn_p ? wn_p[i] : 1.f));
        }
    }
    lf_pdl_launch();
}

// 2b. Fused MoE Partials (top-8 F32) + Shared Expert (BF16) + HC Combine + Next Layer Grouped RMSNorm!
//     Eliminates 40 `q4_moe_shexp_merge` launches and 40 `[M, H]` DRAM round-trips per step!
//     `a.blk_out` points to `const float* moe_partials [M * 8, H]`, `a.shexp_out` points to `const bf16_t* [M, H]`.
//     grid = [hc, M, 1], block = [256, 1, 1] (`H = 2048` -> exact 1 `uint4` / 8 elems per thread!).
LF_KERNEL(q4_moe_hc_combine_norm, Q4HcNormArgs) {
    lf_pdl_wait();
    int c = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    if (c >= a.hc || m >= a.m) {
        lf_pdl_launch();
        return;
    }
    int tid = (int)threadIdx.x;
    int h = a.hidden;
    int hc_dim = a.hc * h;
    bf16_t* res_p = a.res_hc + (int64_t)m * hc_dim + (int64_t)c * h;
    bf16_t* xn_p = a.xn_out ? (a.xn_out + (int64_t)m * hc_dim + (int64_t)c * h) : nullptr;
    const float* wn_p = a.w_norm ? (a.w_norm + (int64_t)c * h) : nullptr;
    const float* partials = (const float*)a.blk_out;
    float w_inj = 2.f * lf_sigmoid(a.inject[(int64_t)m * a.hc + c]);

    __shared__ float s_sum[8];
    if (h == 2048 && blockDim.x == 256) {
        uint4 ru = ((const uint4*)res_p)[tid];
        uint4 su = ((const uint4*)(a.shexp_out + (int64_t)m * h))[tid];
        const bf16_t* rb = (const bf16_t*)&ru;
        const bf16_t* sb = (const bf16_t*)&su;
        float sum_p[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) sum_p[j] = lf_bf(sb[j]);
        int base = m * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float* pk = partials + (int64_t)(base + k) * 2048 + tid * 8;
            float4 p0 = *(const float4*)(pk);
            float4 p1 = *(const float4*)(pk + 4);
            sum_p[0] += p0.x; sum_p[1] += p0.y; sum_p[2] += p0.z; sum_p[3] += p0.w;
            sum_p[4] += p1.x; sum_p[5] += p1.y; sum_p[6] += p1.z; sum_p[7] += p1.w;
        }
        float vals[8];
        uint4 out_r;
        bf16_t* orb = (bf16_t*)&out_r;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            // Round FFN sum to BF16 first for bit-exact parity with unfused path
            float ffn_v = lf_rbf(sum_p[j]);
            vals[j] = fmaf(w_inj, ffn_v, lf_bf(rb[j]));
            orb[j] = lf_tobf(vals[j]);
        }
        ((uint4*)res_p)[tid] = out_r;
        if (xn_p) {
            float ss = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) ss = fmaf(vals[j], vals[j], ss);
            float tot = lf_block_sum<8>(ss, s_sum);
            float rrms = rsqrtf(tot / 2048.f + a.eps);
            float4 w0 = __ldg((const float4*)(wn_p + tid * 8));
            float4 w1 = __ldg((const float4*)(wn_p + tid * 8 + 4));
            uint4 out_x;
            bf16_t* oxb = (bf16_t*)&out_x;
            oxb[0] = lf_tobf(vals[0] * rrms * w0.x);
            oxb[1] = lf_tobf(vals[1] * rrms * w0.y);
            oxb[2] = lf_tobf(vals[2] * rrms * w0.z);
            oxb[3] = lf_tobf(vals[3] * rrms * w0.w);
            oxb[4] = lf_tobf(vals[4] * rrms * w1.x);
            oxb[5] = lf_tobf(vals[5] * rrms * w1.y);
            oxb[6] = lf_tobf(vals[6] * rrms * w1.z);
            oxb[7] = lf_tobf(vals[7] * rrms * w1.w);
            ((uint4*)xn_p)[tid] = out_x;
        }
        lf_pdl_launch();
        return;
    }

    float ss = 0.f;
    for (int i = tid; i < h; i += (int)blockDim.x) {
        float sp = lf_bf(a.shexp_out[(int64_t)m * h + i]);
        for (int k = 0; k < 8; ++k) sp += partials[(int64_t)(m * 8 + k) * h + i];
        float v = fmaf(w_inj, lf_rbf(sp), lf_bf(res_p[i]));
        res_p[i] = lf_tobf(v);
        ss = fmaf(v, v, ss);
    }
    if (xn_p) {
        float tot = lf_block_sum<8>(ss, s_sum);
        float rrms = rsqrtf(tot / (float)h + a.eps);
        for (int i = tid; i < h; i += (int)blockDim.x) {
            xn_p[i] = lf_tobf(lf_bf(res_p[i]) * rrms * wn_p[i]);
        }
    }
    lf_pdl_launch();
}

// 3. HC SiLU + Split (`lo_inj_f32 [M, lr + hc_inj]` -> `lo_bf16 [M, lr]` = silu(v / hc), `inject_out [M, hc]` = v / hc).
//    When `a.is_mxfp8 > 1`, `a.part_buf` holds `split_k = a.is_mxfp8` Split-K partials `[split_k, M, out_cols]` to sum!
//    grid = [M, 1, 1], block = [256, 1, 1] (exact 1 thread per lr col when lr == 256).
LF_KERNEL(q4_hc_silu_split, Q4HcMixArgs) {
    lf_pdl_wait();
    int m = (int)blockIdx.x;
    if (m >= a.m) {
        lf_pdl_launch();
        return;
    }
    int tid = (int)threadIdx.x;
    int lr = a.lr;
    int hc = a.hc;
    int out_cols = lr + (a.has_inject ? hc : 0);
    int split_k = (a.is_mxfp8 > 1) ? a.is_mxfp8 : 1;
    float inv_hc = 1.f / (float)hc;
    int64_t plane_stride = (int64_t)a.m * out_cols;
    for (int i = tid; i < lr; i += (int)blockDim.x) {
        float acc = 0.f;
        for (int sk = 0; sk < split_k; ++sk) {
            acc += a.part_buf[sk * plane_stride + (int64_t)m * out_cols + i];
        }
        a.lo_bf16[(int64_t)m * lr + i] = lf_tobf(lf_silu(acc * inv_hc));
    }
    if (a.has_inject && a.inject_out && tid < hc) {
        float acc = 0.f;
        for (int sk = 0; sk < split_k; ++sk) {
            acc += a.part_buf[sk * plane_stride + (int64_t)m * out_cols + lr + tid];
        }
        a.inject_out[(int64_t)m * hc + tid] = acc * inv_hc;
    }
    lf_pdl_launch();
}

LF_DEV void q4_mma_f16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if LF_ARCH >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

// 3b. Split-K=8 Hardware FP8->F16 Tensor-Core HC Down Projection (`N = 256 or 260, K = 8192, 1 <= M <= 16`):
//     Launches `17 * 8 = 136` CTAs (vs 17 CTAs in `ink2_rows_gemm_nt128_1`), cutting 81 `hc_down` calls by ~3X!
//     grid = [ceil(N / 16), 8, 1], block = [128, 1, 1] (`4` warps, `34 KiB` smem -> 2 CTAs/SM!).
LF_KERNEL(q4_hc_down_splitk_fp8, Q4HcMixArgs) {
    __shared__ __align__(16) __half s_x[16][1024];   // 32 KiB: [M][1024]
    __shared__ __align__(16) float s_red[4][16][16]; //  4 KiB: [wid][m][row_loc]

    lf_pdl_wait();
    int M = a.m;
    int N = a.lr + (a.has_inject ? a.hc : 0);
    int K = a.hc * a.hidden; // 8192
    int n_base = (int)blockIdx.x * 16;
    int sk = (int)blockIdx.y; // 0..7
    if (M <= 0 || M > 16 || n_base >= N || K != 8192) {
        lf_pdl_launch();
        return;
    }
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int k_cta = sk * 1024;

    // Load `xn_bf16[0..M-1, k_cta..k_cta+1023]` -> F16 `s_x` (128 threads x M*128 uint4s)
    int total_v8 = M * 128; // 1024 / 8 = 128 uint4s/row
    for (int idx = tid; idx < total_v8; idx += 128) {
        int m = idx >> 7;
        int c8 = (idx & 127) * 8;
        uint4 bu = __ldg((const uint4*)(a.xn_bf16 + (int64_t)m * K + k_cta + c8));
        const bf16_t* bp = (const bf16_t*)&bu;
        __half2* hp = (__half2*)&s_x[m][c8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            hp[j] = __floats2half2_rn(lf_bf(bp[2 * j]), lf_bf(bp[2 * j + 1]));
        }
    }
    __syncthreads();

    int row0 = n_base + g;
    int row1 = n_base + 8 + g;
    int kw_base = k_cta + wid * 256;
    const uint8_t* w0 = (row0 < N) ? (((const uint8_t*)a.w_down_codes) + (int64_t)row0 * K + kw_base) : nullptr;
    const uint8_t* w1 = (row1 < N) ? (((const uint8_t*)a.w_down_codes) + (int64_t)row1 * K + kw_base) : nullptr;

    float d0[4] = {0.f, 0.f, 0.f, 0.f};
    float d1[4] = {0.f, 0.f, 0.f, 0.f};
    for (int ks = 0; ks < 16; ++ks) {
        int k_off = ks * 16;
        uint16_t p0 = w0 ? __ldg((const uint16_t*)(w0 + k_off + 2 * t)) : 0u;
        uint16_t p1 = w1 ? __ldg((const uint16_t*)(w1 + k_off + 2 * t)) : 0u;
        uint16_t p2 = w0 ? __ldg((const uint16_t*)(w0 + k_off + 8 + 2 * t)) : 0u;
        uint16_t p3 = w1 ? __ldg((const uint16_t*)(w1 + k_off + 8 + 2 * t)) : 0u;
        uint32_t fa[4] = {
            q4_e4m3x2_to_f16x2(p0),
            q4_e4m3x2_to_f16x2(p1),
            q4_e4m3x2_to_f16x2(p2),
            q4_e4m3x2_to_f16x2(p3),
        };
        int sx_off = wid * 256 + k_off;
        uint32_t b0 = (g < M) ? *(const uint32_t*)&s_x[g][sx_off + 2 * t] : 0u;
        uint32_t b1 = (g < M) ? *(const uint32_t*)&s_x[g][sx_off + 8 + 2 * t] : 0u;
        q4_mma_f16_m16n8k16(d0, fa, b0, b1);
        if (M > 8) {
            uint32_t b2 = (8 + g < M) ? *(const uint32_t*)&s_x[8 + g][sx_off + 2 * t] : 0u;
            uint32_t b3 = (8 + g < M) ? *(const uint32_t*)&s_x[8 + g][sx_off + 8 + 2 * t] : 0u;
            q4_mma_f16_m16n8k16(d1, fa, b2, b3);
        }
    }

    int m0 = 2 * t, m1 = 2 * t + 1;
    if (m0 < M) { s_red[wid][m0][g] = d0[0]; s_red[wid][m0][8 + g] = d0[2]; }
    if (m1 < M) { s_red[wid][m1][g] = d0[1]; s_red[wid][m1][8 + g] = d0[3]; }
    if (M > 8) {
        if (8 + m0 < M) { s_red[wid][8 + m0][g] = d1[0]; s_red[wid][8 + m0][8 + g] = d1[2]; }
        if (8 + m1 < M) { s_red[wid][8 + m1][g] = d1[1]; s_red[wid][8 + m1][8 + g] = d1[3]; }
    }
    __syncthreads();

    const float* w_sc = (const float*)a.w_down_scales;
    int64_t plane_off = (int64_t)sk * M * N;
    int total_out = M * 16;
    for (int idx = tid; idx < total_out; idx += 128) {
        int m = idx >> 4;
        int r_loc = idx & 15;
        int r = n_base + r_loc;
        if (r < N) {
            float sum = s_red[0][m][r_loc] + s_red[1][m][r_loc] + s_red[2][m][r_loc] + s_red[3][m][r_loc];
            a.part_buf[plane_off + (int64_t)m * N + r] = sum * __ldg(w_sc + r);
        }
    }
    lf_pdl_launch();
}

// 3c. Zero-smem Pure FP8 GEMV for `m == 1` HC Down (`N = 256 or 260, K = 8192`):
//     Each warp computes 1 row across `K / 2 = 4096` cols (`grid = [ceil(N/4) (65), 2, 1] = 130 CTAs`, `block = [128, 1, 1]`).
//     Cuts `m=1` `hc_down` from `6.4 us -> ~2.0 us` (`-0.36 ms/tok` across 81 calls)!
LF_KERNEL(q4_hc_down_m1_fp8, Q4HcMixArgs) {
    lf_pdl_wait();
    int N = a.lr + (a.has_inject ? a.hc : 0);
    int K = a.hc * a.hidden; // 8192
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int row = (int)blockIdx.x * 4 + wid;
    int sk = (int)blockIdx.y; // 0..1
    if (row >= N || K != 8192) {
        lf_pdl_launch();
        return;
    }
    int k_beg = sk * 4096;
    const uint8_t* w_row = ((const uint8_t*)a.w_down_codes) + (int64_t)row * K + k_beg;
    const bf16_t* x_ptr = a.xn_bf16 + (int64_t)blockIdx.z * K + k_beg;
    float acc = 0.f;
    for (int s = 0; s < 8; ++s) {
        int c = (s * 32 + lane) * 16;
        uint4 wu = __ldg((const uint4*)(w_row + c));
        uint4 x0 = __ldg((const uint4*)(x_ptr + c));
        uint4 x1 = __ldg((const uint4*)(x_ptr + c + 8));
        const uint16_t* wp = (const uint16_t*)&wu;
        const bf16_t* xb0 = (const bf16_t*)&x0;
        const bf16_t* xb1 = (const bf16_t*)&x1;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t h2 = q4_e4m3x2_to_f16x2(wp[p]);
            const __half* hp = (const __half*)&h2;
            acc = fmaf(__half2float(hp[0]), lf_bf(xb0[2 * p + 0]), acc);
            acc = fmaf(__half2float(hp[1]), lf_bf(xb0[2 * p + 1]), acc);
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t h2 = q4_e4m3x2_to_f16x2(wp[4 + p]);
            const __half* hp = (const __half*)&h2;
            acc = fmaf(__half2float(hp[0]), lf_bf(xb1[2 * p + 0]), acc);
            acc = fmaf(__half2float(hp[1]), lf_bf(xb1[2 * p + 1]), acc);
        }
    }
    acc = lf_warp_sum(acc);
    if (lane == 0) {
        const float* w_sc = (const float*)a.w_down_scales;
        a.part_buf[((int64_t)sk * a.m + blockIdx.z) * N + row] = acc * __ldg(w_sc + row);
    }
    lf_pdl_launch();
}

template<int T>
__device__ __forceinline__ void q4_hc_down_tiled(const Q4HcMixArgs& a) {
    constexpr int R = 2;
    lf_pdl_wait();
    const int n = a.lr + (a.has_inject ? a.hc : 0);
    const int row = (blockIdx.x * 4 + (threadIdx.x >> 5)) * R;
    const int m = blockIdx.z * T;
    const int lane = threadIdx.x & 31;
    const int sk = blockIdx.y;
    constexpr int K = 8192;
    if (row + R > n || m + T > a.m || a.hc * a.hidden != K) {
        lf_pdl_launch();
        return;
    }
    const uint8_t* w = ((const uint8_t*)a.w_down_codes) + (int64_t)row * K + sk * 4096;
    const bf16_t* x = a.xn_bf16 + (int64_t)m * K + sk * 4096;
    float sum[R][T] = {};
#pragma unroll 1
    for (int stripe = 0; stripe < 8; ++stripe) {
        int col = (stripe * 32 + lane) * 16;
        uint4 packed[R], in[T][2];
#pragma unroll
        for (int r = 0; r < R; ++r)
            packed[r] = __ldg((const uint4*)(w + r * K + col));
#pragma unroll
        for (int t = 0; t < T; ++t) {
            in[t][0] = __ldg((const uint4*)(x + t * K + col));
            in[t][1] = __ldg((const uint4*)(x + t * K + col + 8));
        }
#pragma unroll
        for (int p = 0; p < 8; ++p) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                uint32_t hv = q4_e4m3x2_to_f16x2(((const uint16_t*)&packed[r])[p]);
                const __half* pair = (const __half*)&hv;
                float a0 = __half2float(pair[0]);
                float a1 = __half2float(pair[1]);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const bf16_t* xi = (const bf16_t*)&in[t][p >> 2] + 2 * (p & 3);
                    sum[r][t] = fmaf(a0, lf_bf(xi[0]), sum[r][t]);
                    sum[r][t] = fmaf(a1, lf_bf(xi[1]), sum[r][t]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float sc = __ldg((const float*)a.w_down_scales + row + r);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = lf_warp_sum(sum[r][t]);
            if (lane == 0) a.part_buf[((int64_t)sk * a.m + m + t) * n + row + r] = v * sc;
        }
    }
    lf_pdl_launch();
}

LF_KERNEL(q4_hc_down_4x2_fp8, Q4HcMixArgs) {
    q4_hc_down_tiled<4>(a);
}

LF_KERNEL(q4_hc_down_2x2_fp8, Q4HcMixArgs) {
    q4_hc_down_tiled<2>(a);
}

// 4. HC Gate-Mix (prefill or general path when `gate_f32` is already materialized `[M, hc * H]` BF16):
//    `mixed_out[m, i] = (1/hc) * sum_c xn[m, c*H + i] * sigmoid(gate[m, c*H + i])`.
//    Optionally writes DFlash2 tap `tap_out[m * tap_stride + tap_col_off + i] = mixed_out[m, i]`.
//    grid = [ceil(H / 256), M, 1], block = [256, 1, 1].
LF_KERNEL(q4_hc_gate_mix, Q4HcMixArgs) {
    lf_pdl_wait();
    int m = (int)blockIdx.y;
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (m >= a.m || i >= a.hidden) {
        lf_pdl_launch();
        return;
    }
    int h = a.hidden;
    int hc = a.hc;
    int hc_dim = hc * h;
    const bf16_t* xn_m = a.xn_bf16 + (int64_t)m * hc_dim;
    const bf16_t* g_m = ((const bf16_t*)a.gate_f32) + (int64_t)m * hc_dim;
    float acc = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < hc) {
            float xv = lf_bf(xn_m[c * h + i]);
            float gv = lf_bf(g_m[c * h + i]);
            acc = fmaf(xv, lf_sigmoid(gv), acc);
        }
    }
    bf16_t out_v = lf_tobf(acc * (1.f / (float)hc));
    a.mixed_out[(int64_t)m * h + i] = out_v;
    if (a.tap_out) {
        a.tap_out[(int64_t)m * a.tap_stride + a.tap_col_off + i] = out_v;
    }
    lf_pdl_launch();
}

// 5. Fused HC Up + Sigmoid + Stream-Mean (zero `[M, 8192]` gate DRAM write for decode/verify `M <= 8`!):
//    `STACK:0`, `8 KiB` smem (`4` CTAs/SM!), 8 warps/CTA = 8 hidden cols/CTA (`256` CTAs for `H = 2048`).
LF_KERNEL(q4_hc_up_mix_fused, Q4HcMixArgs) {
    __shared__ __align__(16) float s_lo[8][256];
    lf_pdl_wait();
    int M = a.m;
    int H = a.hidden;
    int hc = a.hc;
    int lr = a.lr;
    if (M <= 0 || M > 8 || lr != 256) {
        lf_pdl_launch();
        return;
    }
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = (int)blockIdx.x * 8 + wid;

    for (int idx = tid; idx < M * 256; idx += 256) {
        s_lo[idx >> 8][idx & 255] = lf_bf(a.lo_bf16[idx]);
    }
    __syncthreads();

    if (col < H) {
        float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
        float acc4 = 0.f, acc5 = 0.f, acc6 = 0.f, acc7 = 0.f;

        const uint8_t* w_u8 = (const uint8_t*)a.w_up_codes;
        const bf16_t* w_bf = (const bf16_t*)a.w_up_codes;
        const float* w_row_sc = (const float*)a.w_up_scales;
        const uint8_t* w_mx_sc = a.w_up_scales;
        int c_off = lane * 8;

        for (int c = 0; c < hc; ++c) {
            int row = c * H + col;
            float wv[8];
            if (a.w_up_scales == nullptr) {
                uint4 wu = __ldg((const uint4*)(w_bf + (int64_t)row * 256 + c_off));
                const bf16_t* wb = (const bf16_t*)&wu;
#pragma unroll
                for (int j = 0; j < 8; ++j) wv[j] = lf_bf(wb[j]);
            } else {
                uint2 wu = __ldg((const uint2*)(w_u8 + (int64_t)row * 256 + c_off));
                const uint16_t* wp = (const uint16_t*)&wu;
                float sc = a.is_mxfp8
                    ? lf_e8m0_value(__ldg(w_mx_sc + (int64_t)row * 8 + (c_off >> 5)))
                    : __ldg(w_row_sc + row);
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    uint32_t h2 = q4_e4m3x2_to_f16x2(wp[p]);
                    const __half* hp = (const __half*)&h2;
                    wv[2 * p + 0] = __half2float(hp[0]) * sc;
                    wv[2 * p + 1] = __half2float(hp[1]) * sc;
                }
            }
            auto step_m = [&](int m, float& acc) {
                if (m < M) {
                    const float* lm = s_lo[m] + c_off;
                    float d = 0.f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) d = fmaf(wv[j], lm[j], d);
                    float g = lf_warp_sum(d);
                    if (lane == 0) {
                        float xv = lf_bf(a.xn_bf16[((int64_t)m * hc + c) * H + col]);
                        acc = fmaf(xv, lf_sigmoid(g), acc);
                    }
                }
            };
            step_m(0, acc0);
            if (M > 1) {
                step_m(1, acc1); step_m(2, acc2); step_m(3, acc3);
                step_m(4, acc4); step_m(5, acc5); step_m(6, acc6); step_m(7, acc7);
            }
        }
        if (lane == 0) {
            float inv_hc = 1.f / (float)hc;
            auto write_m = [&](int m, float acc) {
                if (m < M) {
                    bf16_t ov = lf_tobf(acc * inv_hc);
                    a.mixed_out[(int64_t)m * H + col] = ov;
                    if (a.tap_out) a.tap_out[(int64_t)m * a.tap_stride + a.tap_col_off + col] = ov;
                }
            };
            write_m(0, acc0);
            if (M > 1) {
                write_m(1, acc1); write_m(2, acc2); write_m(3, acc3);
                write_m(4, acc4); write_m(5, acc5); write_m(6, acc6); write_m(7, acc7);
            }
        }
    }
    lf_pdl_launch();
}

// 5b. Fused Tensor-Core HC Up + Sigmoid + Stream-Mean (`q4_hc_up_mix_tc`) for `1 <= M <= 16, lr == 256, FP8 row-scaled`:
//     Eliminates ALL 81 `[M, 8192]` DRAM round-trips and ALL 81 `q4_hc_gate_mix` launches per step!
//     100% row-invariant bit-exact across `M = 1..16` (hardware `cvt.rn.f16x2.e4m3x2` + `mma.m16n8k16.f16`).
//     grid = [H / 16 (128), 1, 1], block = [128, 1, 1] (`4` warps = `4` HC streams, `12 KiB` smem -> 8 CTAs/SM!).
LF_KERNEL(q4_hc_up_mix_tc, Q4HcMixArgs) {
    __shared__ __align__(16) __half s_lo[16][256]; // 8 KiB
    __shared__ __align__(16) float s_mix[4][16][16]; // 4 KiB: [c][m][col_loc]

    lf_pdl_wait();
    int M = a.m;
    int H = a.hidden;
    int col_base = (int)blockIdx.x * 16;
    if (M <= 0 || M > 16 || col_base >= H || a.lr != 256 || a.hc != 4) {
        lf_pdl_launch();
        return;
    }
    int tid = (int)threadIdx.x;
    int c = tid >> 5;     // 0..3 (HC stream!)
    int lane = tid & 31;
    int g = lane >> 2;    // 0..7
    int t = lane & 3;     // 0..3

    // Load `lo_bf16 [M, 256]` -> `s_lo [M, 256]` (F16) cooperatively across all 128 threads
    int total_v8 = M * 32; // 256 / 8 = 32 uint4s per row
    for (int idx = tid; idx < total_v8; idx += 128) {
        int m = idx >> 5;
        int col8 = (idx & 31) * 8;
        uint4 bu = __ldg((const uint4*)(a.lo_bf16 + (int64_t)m * 256 + col8));
        const bf16_t* bp = (const bf16_t*)&bu;
        __half2* hp = (__half2*)&s_lo[m][col8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            hp[j] = __floats2half2_rn(lf_bf(bp[2 * j]), lf_bf(bp[2 * j + 1]));
        }
    }
    __syncthreads();

    int row0 = c * H + col_base + g;
    int row1 = c * H + col_base + 8 + g;
    const uint8_t* w0 = ((const uint8_t*)a.w_up_codes) + (int64_t)row0 * 256;
    const uint8_t* w1 = ((const uint8_t*)a.w_up_codes) + (int64_t)row1 * 256;
    const float* w_sc = (const float*)a.w_up_scales;
    float sc0 = __ldg(w_sc + row0);
    float sc1 = __ldg(w_sc + row1);

    float d0[4] = {0.f, 0.f, 0.f, 0.f};
    float d1[4] = {0.f, 0.f, 0.f, 0.f};

    for (int ks = 0; ks < 16; ++ks) {
        int k_off = ks * 16;
        uint16_t p0 = __ldg((const uint16_t*)(w0 + k_off + 2 * t));
        uint16_t p1 = __ldg((const uint16_t*)(w1 + k_off + 2 * t));
        uint16_t p2 = __ldg((const uint16_t*)(w0 + k_off + 8 + 2 * t));
        uint16_t p3 = __ldg((const uint16_t*)(w1 + k_off + 8 + 2 * t));
        uint32_t fa[4] = {
            q4_e4m3x2_to_f16x2(p0),
            q4_e4m3x2_to_f16x2(p1),
            q4_e4m3x2_to_f16x2(p2),
            q4_e4m3x2_to_f16x2(p3),
        };
        uint32_t b0 = (g < M) ? *(const uint32_t*)&s_lo[g][k_off + 2 * t] : 0u;
        uint32_t b1 = (g < M) ? *(const uint32_t*)&s_lo[g][k_off + 8 + 2 * t] : 0u;
        q4_mma_f16_m16n8k16(d0, fa, b0, b1);
        if (M > 8) {
            uint32_t b2 = (8 + g < M) ? *(const uint32_t*)&s_lo[8 + g][k_off + 2 * t] : 0u;
            uint32_t b3 = (8 + g < M) ? *(const uint32_t*)&s_lo[8 + g][k_off + 8 + 2 * t] : 0u;
            q4_mma_f16_m16n8k16(d1, fa, b2, b3);
        }
    }

    int m0 = 2 * t;
    int m1 = 2 * t + 1;
    int hc_dim = 4 * H;
    if (m0 < M) {
        float x0 = lf_bf(a.xn_bf16[(int64_t)m0 * hc_dim + row0]);
        float x1 = lf_bf(a.xn_bf16[(int64_t)m0 * hc_dim + row1]);
        s_mix[c][m0][g]     = x0 * lf_sigmoid(lf_rbf(d0[0] * sc0));
        s_mix[c][m0][8 + g] = x1 * lf_sigmoid(lf_rbf(d0[2] * sc1));
    }
    if (m1 < M) {
        float x0 = lf_bf(a.xn_bf16[(int64_t)m1 * hc_dim + row0]);
        float x1 = lf_bf(a.xn_bf16[(int64_t)m1 * hc_dim + row1]);
        s_mix[c][m1][g]     = x0 * lf_sigmoid(lf_rbf(d0[1] * sc0));
        s_mix[c][m1][8 + g] = x1 * lf_sigmoid(lf_rbf(d0[3] * sc1));
    }
    if (M > 8) {
        int m2 = 8 + m0;
        int m3 = 8 + m1;
        if (m2 < M) {
            float x0 = lf_bf(a.xn_bf16[(int64_t)m2 * hc_dim + row0]);
            float x1 = lf_bf(a.xn_bf16[(int64_t)m2 * hc_dim + row1]);
            s_mix[c][m2][g]     = x0 * lf_sigmoid(lf_rbf(d1[0] * sc0));
            s_mix[c][m2][8 + g] = x1 * lf_sigmoid(lf_rbf(d1[2] * sc1));
        }
        if (m3 < M) {
            float x0 = lf_bf(a.xn_bf16[(int64_t)m3 * hc_dim + row0]);
            float x1 = lf_bf(a.xn_bf16[(int64_t)m3 * hc_dim + row1]);
            s_mix[c][m3][g]     = x0 * lf_sigmoid(lf_rbf(d1[1] * sc0));
            s_mix[c][m3][8 + g] = x1 * lf_sigmoid(lf_rbf(d1[3] * sc1));
        }
    }
    __syncthreads();

    int total_out = M * 16;
    for (int idx = tid; idx < total_out; idx += 128) {
        int m = idx >> 4;
        int cl = idx & 15;
        float sum = s_mix[0][m][cl] + s_mix[1][m][cl] + s_mix[2][m][cl] + s_mix[3][m][cl];
        bf16_t ov = lf_tobf(sum * 0.25f);
        a.mixed_out[(int64_t)m * H + col_base + cl] = ov;
        if (a.tap_out) {
            a.tap_out[(int64_t)m * a.tap_stride + a.tap_col_off + col_base + cl] = ov;
        }
    }
    lf_pdl_launch();
}

// 6. PLE Gate + Conv-Norm:
//    `ple_kv [M, (hc + 1) * H]` holds `[key_raw (hc*H) | val (H)]`.
//    Computes grouped RMSNorm(key_raw, norm_key), grouped RMSNorm(res_hc, norm_query),
//    per-stream dot `s = dot(k_c, q_c) / sqrt(H)`, `g = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))`,
//    `gated[m, c, i] = val[m, i] * g`, `normed[m, c, i] = rms_norm(gated[m, c], norm_conv[c], eps)`.
//    grid = [hc, M, 1], block = [256, 1, 1].
LF_KERNEL(q4_ple_gate_norm, Q4PleArgs) {
    lf_pdl_wait();
    int c = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    if (c >= a.hc || m >= a.m) {
        lf_pdl_launch();
        return;
    }
    int tid = (int)threadIdx.x;
    int h = a.hidden;
    int hc = a.hc;
    int hc_dim = hc * h;
    int kv_stride = (hc + 1) * h;

    const bf16_t* k_raw = a.ple_kv + (int64_t)m * kv_stride + (int64_t)c * h;
    const bf16_t* val_p = a.ple_kv + (int64_t)m * kv_stride + (int64_t)hc_dim;
    const bf16_t* q_raw = a.res_hc + (int64_t)m * hc_dim + (int64_t)c * h;
    const float* nk = a.norm_key + (int64_t)c * h;
    const float* nq = a.norm_query + (int64_t)c * h;
    const float* nc = a.norm_conv + (int64_t)c * h;
    bf16_t* g_out = a.gated_buf + (int64_t)m * hc_dim + (int64_t)c * h;
    bf16_t* n_out = a.normed_buf + (int64_t)m * hc_dim + (int64_t)c * h;

    __shared__ float s_buf[8];
    float k_ss = 0.f, q_ss = 0.f, v_ss = 0.f;
    for (int i = tid; i < h; i += (int)blockDim.x) {
        float kv = lf_bf(k_raw[i]);
        float qv = lf_bf(q_raw[i]);
        float vv = lf_bf(val_p[i]);
        k_ss = fmaf(kv, kv, k_ss);
        q_ss = fmaf(qv, qv, q_ss);
        v_ss = fmaf(vv, vv, v_ss);
    }
    float k_rrms = rsqrtf(lf_block_sum<8>(k_ss, s_buf) / (float)h + a.eps);
    float q_rrms = rsqrtf(lf_block_sum<8>(q_ss, s_buf) / (float)h + a.eps);

    float dot = 0.f;
    for (int i = tid; i < h; i += (int)blockDim.x) {
        float kn = lf_bf(k_raw[i]) * k_rrms * nk[i];
        float qn = lf_bf(q_raw[i]) * q_rrms * nq[i];
        dot = fmaf(kn, qn, dot);
    }
    float s = lf_block_sum<8>(dot, s_buf) * rsqrtf((float)h);
    float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    float sgn = (s > 0.f) ? 1.f : ((s < 0.f) ? -1.f : 0.f);
    float gate = lf_sigmoid(sgn * mag);

    float g_rrms = rsqrtf((lf_block_sum<8>(v_ss, s_buf) * gate * gate) / (float)h + a.eps);
    for (int i = tid; i < h; i += (int)blockDim.x) {
        float gv = lf_bf(val_p[i]) * gate;
        g_out[i] = lf_tobf(gv);
        n_out[i] = lf_tobf(gv * g_rrms * nc[i]);
    }
    lf_pdl_launch();
}

// 7. PLE Dilated Depthwise Causal Conv1d + Residual Add:
//    `out[t, ch] = silu(sum_{k=0..kern-1} w[ch, k] * x[t - (kern-1-k)*dil, ch])`,
//    `res_hc[t, ch] += gated[t, ch] + out[t, ch]`.
//    Single-slot (`slot_hist_ptrs == 0`): processes sequence `t = 0..M-1` and optionally shifts `conv_hist`.
//    Multi-slot (`slot_hist_ptrs != 0`): processes `B = M` independent slots (1 token each) and updates each slot's hist!
//    grid = [ceil(hc * H / 256), 1, 1], block = [256, 1, 1].
LF_KERNEL(q4_ple_conv_add, Q4PleArgs) {
    lf_pdl_wait();
    int ch = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int hc_dim = a.hc * a.hidden;
    if (ch >= hc_dim) {
        lf_pdl_launch();
        return;
    }
    int kern = a.kern;
    int dil = a.dil;
    int hist = (kern - 1) * dil; // 9 for kern=4, dil=3
    float w[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        w[k] = (k < kern) ? __ldg(a.conv1d_w + (int64_t)ch * kern + k) : 0.f;
    }

    if (a.slot_hist_ptrs != nullptr) {
        // Multi-slot batched decode (`B` independent slots x `seq_w` tokens per slot; `seq_w == 1` for plain batching)
        int seq_w = (a.accepted > 1) ? a.accepted : 1;
        int B = a.m / seq_w;
        for (int b = 0; b < B; ++b) {
            bf16_t* hbuf = (bf16_t*)a.slot_hist_ptrs[b];
            float ring[16];
            for (int s = 0; s < hist; ++s) {
                ring[s] = lf_bf(hbuf[(int64_t)s * hc_dim + ch]);
            }
            int head = 0;
            for (int t = 0; t < seq_w; ++t) {
                int m_idx = b * seq_w + t;
                float cur_n = lf_bf(a.normed_buf[(int64_t)m_idx * hc_dim + ch]);
                float acc = 0.f;
                for (int k = 0; k < kern; ++k) {
                    int lag = (kern - 1 - k) * dil;
                    float xv = (lag == 0) ? cur_n : ring[(head + hist - lag) % hist];
                    acc = fmaf(w[k], xv, acc);
                }
                float r = lf_bf(a.res_hc[(int64_t)m_idx * hc_dim + ch])
                        + lf_bf(a.gated_buf[(int64_t)m_idx * hc_dim + ch])
                        + lf_silu(acc);
                a.res_hc[(int64_t)m_idx * hc_dim + ch] = lf_tobf(r);
                if (hist > 0) {
                    ring[head] = cur_n;
                    head = (head + 1) % hist;
                }
            }
            if (a.update_hist && hist > 0) {
                for (int s = 0; s < hist; ++s) {
                    hbuf[(int64_t)s * hc_dim + ch] = lf_tobf(ring[(head + s) % hist]);
                }
            }
        }
        lf_pdl_launch();
        return;
    }

    // Single-slot sequential (M = 1, M = 8 verify, or M = prefill chunk)
    float ring[16];
    for (int s = 0; s < hist; ++s) {
        ring[s] = lf_bf(a.conv_hist[(int64_t)s * hc_dim + ch]);
    }
    int head = 0;
    for (int t = 0; t < a.m; ++t) {
        float cur_n = lf_bf(a.normed_buf[(int64_t)t * hc_dim + ch]);
        float acc = 0.f;
        for (int k = 0; k < kern; ++k) {
            int lag = (kern - 1 - k) * dil;
            float xv = (lag == 0) ? cur_n : ring[(head + hist - lag) % hist];
            acc = fmaf(w[k], xv, acc);
        }
        float r = lf_bf(a.res_hc[(int64_t)t * hc_dim + ch])
                + lf_bf(a.gated_buf[(int64_t)t * hc_dim + ch])
                + lf_silu(acc);
        a.res_hc[(int64_t)t * hc_dim + ch] = lf_tobf(r);
        if (hist > 0) {
            ring[head] = cur_n;
            head = (head + 1) % hist;
        }
    }
    if (a.update_hist && hist > 0) {
        for (int s = 0; s < hist; ++s) {
            a.conv_hist[(int64_t)s * hc_dim + ch] = lf_tobf(ring[(head + s) % hist]);
        }
    }
    lf_pdl_launch();
}

// 8. PLE Speculative Commit (`conv_hist` advance by `accepted` tokens from `normed_buf`).
//    Supports single-slot (`slot_hist_ptrs == nullptr`, `grid.y = 1`) and batched (`slot_hist_ptrs != nullptr`, `grid.y = B`, `a.m = seq_w`).
//    grid = [ceil(hc * H / 256), B, 1], block = [256, 1, 1].
LF_KERNEL(q4_ple_commit_hist, Q4PleArgs) {
    lf_pdl_wait();
    int ch = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int b = (int)blockIdx.y;
    int hc_dim = a.hc * a.hidden;
    int hist = (a.kern - 1) * a.dil;
    int acc_n = a.d_accepted ? a.d_accepted[b] : a.accepted;
    if (ch >= hc_dim || hist <= 0 || acc_n <= 0) {
        lf_pdl_launch();
        return;
    }
    bf16_t* hbuf = a.slot_hist_ptrs ? (bf16_t*)a.slot_hist_ptrs[b] : a.conv_hist;
    int seq_w = a.slot_hist_ptrs ? a.m : 0;
    const bf16_t* nbuf = a.normed_buf + (int64_t)(b * seq_w) * hc_dim;
    if (acc_n >= hist) {
        int base = acc_n - hist;
        for (int s = 0; s < hist; ++s) {
            hbuf[(int64_t)s * hc_dim + ch] = nbuf[(int64_t)(base + s) * hc_dim + ch];
        }
    } else {
        for (int s = 0; s < hist - acc_n; ++s) {
            hbuf[(int64_t)s * hc_dim + ch] = hbuf[(int64_t)(s + acc_n) * hc_dim + ch];
        }
        for (int s = 0; s < acc_n; ++s) {
            hbuf[(int64_t)(hist - acc_n + s) * hc_dim + ch] = nbuf[(int64_t)s * hc_dim + ch];
        }
    }
    lf_pdl_launch();
}

// 9. Shared-Expert SwiGLU + scalar gate:
//    `w13_out [M, 2 * inter]` holds `[gate (inter) | up (inter)]` in BF16.
//    Also computes `sh_gate = sigmoid(dot(x_in[m], gate_inp_w))` and scales `mid_out[m, i] = silu(gate) * up * sh_gate`!
//    (Scaling before `down_proj` is mathematically identical to scaling `down_proj(mid)` since `down_proj` is linear!)
//    grid = [M, 1, 1], block = [256, 1, 1].
LF_KERNEL(q4_shexp_swiglu_gated, Q4ShexpArgs) {
    lf_pdl_wait();
    int m = (int)blockIdx.x;
    if (m >= a.m) {
        lf_pdl_launch();
        return;
    }
    int tid = (int)threadIdx.x;
    int h = a.hidden;
    int inter = a.inter;

    __shared__ float s_buf[8];
    float dot = 0.f;
    const bf16_t* xm = a.x_in + (int64_t)m * h;
    for (int i = tid; i < h; i += (int)blockDim.x) {
        dot = fmaf(lf_bf(xm[i]), lf_bf(a.gate_inp_w[i]), dot);
    }
    float sh_gate = lf_sigmoid(lf_block_sum<8>(dot, s_buf));

    const bf16_t* w13 = ((const bf16_t*)a.w13_out) + (int64_t)m * (2 * inter);
    bf16_t* mid = a.mid_out + (int64_t)m * inter;
    for (int i = tid; i < inter; i += (int)blockDim.x) {
        float g = lf_bf(w13[i]);
        float u = lf_bf(w13[inter + i]);
        mid[i] = lf_tobf(lf_silu(g) * u * sh_gate);
    }
    lf_pdl_launch();
}

// 10. Combine MoE `partials [M * top_k, H]` (F32) + optional `shexp_out [M, H]` (BF16) -> `ffn_out [M, H]` (BF16).
//     grid = [ceil(H / 256), M, 1], block = [256, 1, 1].
LF_KERNEL(q4_moe_shexp_merge, Q4ShexpArgs) {
    lf_pdl_wait();
    int m = (int)blockIdx.y;
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (m >= a.m || i >= a.hidden) {
        lf_pdl_launch();
        return;
    }
    float sum = a.shexp_out ? lf_bf(a.shexp_out[(int64_t)m * a.hidden + i]) : 0.f;
    int base = m * a.top_k;
    for (int k = 0; k < a.top_k; ++k) {
        sum += a.moe_partials[(int64_t)(base + k) * a.hidden + i];
    }
    a.ffn_out[(int64_t)m * a.hidden + i] = lf_tobf(sum);
    lf_pdl_launch();
}

// 11. GPU Load-Time NVFP4 Quantizer (for `Qwen/Qwen4-35B-A3B-FP8` 128x128 FP8 experts or BF16 MTP experts):
//     Pass 1: `q4_quant_nvfp4_max` finds global max abs -> `dst_amax[0] = max_abs`.
//     Pass 2: `q4_quant_nvfp4_pack` quantizes into E2M1 nibbles + F8_E4M3 per-16 scales using `outer = max_abs / 1536.0`.
LF_DEV float q4_read_quant_src(const Q4QuantNvfp4Args& a, int r, int c) {
    if (a.src_scale == nullptr) {
        return lf_bf(((const bf16_t*)a.src)[(int64_t)r * a.cols + c]);
    }
    uint8_t code = ((const uint8_t*)a.src)[(int64_t)r * a.cols + c];
    float v = lf_e4m3_to_f32(code);
    float sc = (a.blk_size > 0)
        ? a.src_scale[(int64_t)(r / a.blk_size) * a.scale_cols + (c / a.blk_size)]
        : a.src_scale[0];
    return v * sc;
}

LF_KERNEL(q4_quant_nvfp4_max, Q4QuantNvfp4Args) {
    int r = (int)blockIdx.x;
    if (r >= a.rows) return;
    float lmax = 0.f;
    for (int c = (int)threadIdx.x; c < a.cols; c += (int)blockDim.x) {
        lmax = fmaxf(lmax, fabsf(q4_read_quant_src(a, r, c)));
    }
    lmax = lf_warp_max(lmax);
    __shared__ float s_m[8];
    int wid = (int)threadIdx.x >> 5;
    if (((int)threadIdx.x & 31) == 0) s_m[wid] = lmax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float bm = 0.f;
        for (int w = 0; w < ((int)blockDim.x >> 5); ++w) bm = fmaxf(bm, s_m[w]);
        if (bm > 0.f) atomicMax(a.scratch_max, __float_as_uint(bm));
    }
}

LF_KERNEL(q4_quant_nvfp4_pack, Q4QuantNvfp4Args) {
    int r = (int)blockIdx.x;
    if (r >= a.rows) return;
    float amax = __uint_as_float(a.scratch_max[0]);
    if (r == 0 && threadIdx.x == 0) {
        a.dst_amax[0] = amax;
    }
    int n_blks = a.cols >> 4;
    float enc = (amax > 0.f) ? fminf(__fdiv_rn(1536.f, amax), FLT_MAX) : 0.f;
    float dec = (enc > 0.f) ? __fdiv_rn(1.f, enc) : 0.f;
    float out_s = amax * (1.f / 1536.f);
    uint64_t* dst_p = (uint64_t*)(a.dst_codes + (int64_t)r * (a.cols >> 1));
    uint8_t* dst_s = a.dst_scales + (int64_t)r * n_blks;

    for (int b = (int)threadIdx.x; b < n_blks; b += (int)blockDim.x) {
        float v[16];
        float bmax = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            float x = q4_read_quant_src(a, r, b * 16 + j);
            v[j] = x;
            bmax = fmaxf(bmax, fabsf(x));
        }
        uint8_t sc = 0;
        uint64_t p64 = 0;
        if (amax > 0.f && bmax > 0.f) {
            float s_enc = (bmax / 6.f) * enc;
            sc = lf_e4m3_from_f32(s_enc);
            float s_val = lf_e4m3_to_f32(sc) * out_s;
            float inv = (s_val > 0.f) ? (1.f / s_val) : 0.f;
            (void)dec;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint8_t nib = lf_e2m1_from_f32(v[j] * inv);
                p64 |= ((uint64_t)(nib & 0xFu)) << (4 * j);
            }
        }
        dst_p[b] = p64;
        dst_s[b] = sc;
    }
}

// 12. Built-in Qwen4 MTP Prep:
//     `e_norm = rms_norm(embed[tok], enorm_w, eps)`,
//     `h_norm = rms_norm(h_in [hc * H], hnorm_w, eps)` (one RMS over the full `hc * H` vector!),
//     `eh_cat_out[m * hc + c] = [e_norm (H) ; h_norm[c] (H)]` (BF16).
//     grid = [M, 1, 1], block = [256, 1, 1].
LF_KERNEL(q4_mtp_prep, Q4MtpPrepArgs) {
    lf_pdl_wait();
    int m = (int)blockIdx.x;
    if (m >= a.m) {
        lf_pdl_launch();
        return;
    }
    int tid = (int)threadIdx.x;
    int h = a.hidden;
    int hc = a.hc;
    int hc_dim = hc * h;
    int tok = a.tok_ids[m];
    const bf16_t* emb = a.embed_w + (int64_t)tok * h;
    const bf16_t* hm = a.h_in + (int64_t)m * hc_dim;

    __shared__ float s_buf[8];
    float e_ss = 0.f;
    for (int i = tid; i < h; i += (int)blockDim.x) {
        float v = lf_bf(__ldg(emb + i));
        e_ss = fmaf(v, v, e_ss);
    }
    float e_rrms = rsqrtf(lf_block_sum<8>(e_ss, s_buf) / (float)h + a.eps);

    float h_ss = 0.f;
    for (int i = tid; i < hc_dim; i += (int)blockDim.x) {
        float v = lf_bf(hm[i]);
        h_ss = fmaf(v, v, h_ss);
    }
    float h_rrms = rsqrtf(lf_block_sum<8>(h_ss, s_buf) / (float)hc_dim + a.eps);

    for (int c = 0; c < hc; ++c) {
        bf16_t* dst = a.eh_cat_out + ((int64_t)m * hc + c) * (2 * h);
        for (int i = tid; i < h; i += (int)blockDim.x) {
            dst[i] = lf_tobf(lf_bf(__ldg(emb + i)) * e_rrms * a.enorm_w[i]);
            dst[h + i] = lf_tobf(lf_bf(hm[c * h + i]) * h_rrms * a.hnorm_w[c * h + i]);
        }
    }
    lf_pdl_launch();
}

// 13. Multi-slot device pointer binder (1 CTA, 128 threads, CUDA-Graph safe!).
LF_KERNEL(q4_mslot_bind, Q4MslotBindArgs) {
    lf_pdl_wait();
    int tid = (int)threadIdx.x;
    int B = a.batch_b;
    int S = a.max_slots;
    for (int b = tid; b < B; b += (int)blockDim.x) {
        int sl = a.slot_ids[b];
        a.out_ple[b] = a.table_ple[sl];
    }
    int tot_gdn = a.n_gdn * B;
    for (int idx = tid; idx < tot_gdn; idx += (int)blockDim.x) {
        int l = idx / B;
        int b = idx % B;
        int sl = a.slot_ids[b];
        a.out_gdn_s[idx] = a.table_gdn_s[l * S + sl];
        a.out_gdn_c[idx] = a.table_gdn_c[l * S + sl];
    }
    int tot_qsa = a.n_qsa * B;
    for (int idx = tid; idx < tot_qsa; idx += (int)blockDim.x) {
        int l = idx / B;
        int b = idx % B;
        int sl = a.slot_ids[b];
        const uint64_t* src = a.table_qsa + ((int64_t)l * S + sl) * 5;
        uint64_t* dst = a.out_qsa + (int64_t)idx * 5;
#pragma unroll
        for (int k = 0; k < 5; ++k) dst[k] = src[k];
    }
    lf_pdl_launch();
}

// 13b. GPU-side Batched Speculative Slot Pointer Binder (`grid = [1, W, 1]`, `block = [256, 1, 1]`):
//      Eliminates host Vec allocations & HtoD copies so `step_batched_spec_slots` is 100% CUDA-Graph capturable!
LF_KERNEL(q4_mslot_bind_spec, Q4MslotBindArgs) {
    lf_pdl_wait();
    int tid = (int)threadIdx.x;
    int t = (int)blockIdx.y;
    int W = (int)gridDim.y;
    int B = a.batch_b;
    int S = a.max_slots;
    if (t == 0) {
        for (int b = tid; b < B; b += (int)blockDim.x) {
            int sl = a.slot_ids[b];
            a.out_ple[b] = a.table_ple[sl];
        }
        int tot_gdn = a.n_gdn * B;
        for (int idx = tid; idx < tot_gdn; idx += (int)blockDim.x) {
            int l = idx / B;
            int b = idx % B;
            int sl = a.slot_ids[b];
            a.out_gdn_s[idx] = a.table_gdn_s[l * S + sl];
            a.out_gdn_c[idx] = a.table_gdn_c[l * S + sl];
        }
    }
    int M = B * W;
    int tot_qsa = a.n_qsa * B;
    for (int idx = tid; idx < tot_qsa; idx += (int)blockDim.x) {
        int l = idx / B;
        int b = idx % B;
        int sl = a.slot_ids[b];
        const uint64_t* src = a.table_qsa + ((int64_t)l * S + sl) * 5;
        uint64_t* dst = a.out_qsa + ((int64_t)l * M + b * W + t) * 5;
#pragma unroll
        for (int k = 0; k < 5; ++k) dst[k] = src[k];
    }
    lf_pdl_launch();
}

// 13c. GPU-side Batched Speculative Position Expander (`out[b * W + t] = d_pos[b] + t`):
//      Reuses Q4Df2SelectArgs (`a.d_pos` = per-slot pos `[B]`, `a.d_verify_toks` = expanded `[B * W]`, `a.steps` = W, `a.top_k` = B).
LF_KERNEL(q4_mslot_pos_expand, Q4Df2SelectArgs) {
    lf_pdl_wait();
    int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int B = a.top_k;
    int W = a.steps;
    if (idx < B * W) {
        int b = idx / W;
        int t = idx % W;
        a.d_verify_toks[idx] = a.d_pos[b] + t;
    }
    lf_pdl_launch();
}

// 14. GPU-Resident Sharded Engram PLE N-Gram Hash & BF16 Gather (`grid = [m, 1, 1]`, `block = [256, 1, 1]`):
//     Eliminates CPU `mmap` page faults and inter-chunk `stream.synchronize()` stalls on 128 GB UMA (`GB10`).
struct Q4PleDevGatherArgs {
    uint64_t multipliers[8];
    const uint64_t* shard_ptrs;
    const uint32_t* prefix_rows;
    const int32_t* tok_ids;
    int32_t* d_prev;
    const uint16_t* fp8_lut;
    uint16_t* out_bf16;
    const int32_t* d_accepted;
    uint32_t head_offsets[32];
    uint32_t head_vocab_sizes[32];
    int32_t m;
    int32_t n_shards;
    int32_t ngram_size;
    int32_t heads_per_ngram;
    int32_t n_heads;
    int32_t head_dim;
    uint32_t eos_token_id;
    int32_t is_fp8;
};
static_assert(sizeof(Q4PleDevGatherArgs) == 408, "Q4PleDevGatherArgs ABI mismatch");

LF_KERNEL(q4_ple_ngram_gather_dev, Q4PleDevGatherArgs) {
    __shared__ uint16_t s_lut[256];
    __shared__ uint64_t s_ptrs[256];
    __shared__ uint32_t s_prefix[256];
    __shared__ uint64_t s_ctx[8];
    __shared__ uint32_t s_rows[32];
    lf_pdl_wait();
    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (row >= a.m) {
        lf_pdl_launch();
        return;
    }
    if (a.is_fp8) {
        s_lut[tid] = __ldg(a.fp8_lut + tid);
    }
    if (tid < a.n_shards && tid < 256) {
        s_ptrs[tid] = __ldg(a.shard_ptrs + tid);
        s_prefix[tid] = __ldg(a.prefix_rows + tid);
    }
    if (tid == 0) {
        s_ctx[0] = (uint64_t)(uint32_t)a.tok_ids[row];
        bool cut = false;
        const int hist_cap = a.ngram_size - 1;
        for (int s = 1; s < a.ngram_size && s < 8; ++s) {
            int32_t prev_t = -1;
            if ((uintptr_t)a.d_accepted == 1u) {
                if (s <= 2) prev_t = a.d_prev[row * 2 + (s - 1)];
            } else if (row >= s) {
                prev_t = a.tok_ids[row - s];
            } else {
                const int pidx = (s - 1) - row;
                if (pidx < hist_cap) prev_t = a.d_prev[pidx];
            }
            if (!cut && prev_t >= 0 && (uint32_t)prev_t != a.eos_token_id) {
                s_ctx[s] = (uint64_t)(uint32_t)prev_t;
            } else {
                cut = true;
                s_ctx[s] = (uint64_t)a.eos_token_id;
            }
        }
    }
    __syncthreads();

    if (tid < a.n_heads && tid < 32) {
        const int n = 2 + (tid / a.heads_per_ngram);
        uint64_t mixed = s_ctx[0] * a.multipliers[0];
        for (int j = 1; j < n && j < 8; ++j) {
            mixed ^= s_ctx[j] * a.multipliers[j];
        }
        const uint64_t vsz = (uint64_t)a.head_vocab_sizes[tid];
        s_rows[tid] = (uint32_t)(mixed % vsz) + a.head_offsets[tid];
    }
    __syncthreads();

    const int hd = a.head_dim;
    const int total = a.n_heads * hd;
    const int nsh = min(a.n_shards, 256);
    uint16_t* row_dst = a.out_bf16 + (int64_t)row * total;
    auto find_shard = [&](uint32_t r) -> int {
        int lo = 0, hi = nsh - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (s_prefix[mid] <= r) lo = mid;
            else hi = mid - 1;
        }
        return lo;
    };
    if ((hd & 7) == 0) {
        const int total8 = total >> 3;
        for (int i8 = tid; i8 < total8; i8 += 256) {
            const int elem = i8 << 3;
            const int h = elem / hd;
            const int d = elem - h * hd;
            const uint32_t r = s_rows[h];
            const int si = find_shard(r);
            const uint32_t local_r = r - s_prefix[si];
            if (a.is_fp8) {
                const uint8_t* base = (const uint8_t*)s_ptrs[si];
                const uint2 raw8 = __ldg((const uint2*)(base + (int64_t)local_r * hd + d));
                const uint8_t* bytes = (const uint8_t*)&raw8;
                uint16_t out8[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) out8[k] = s_lut[bytes[k]];
                *(uint4*)(row_dst + elem) = *(const uint4*)out8;
            } else {
                const uint16_t* base = (const uint16_t*)s_ptrs[si];
                *(uint4*)(row_dst + elem) = __ldg((const uint4*)(base + (int64_t)local_r * hd + d));
            }
        }
    } else {
        for (int elem = tid; elem < total; elem += 256) {
            const int h = elem / hd;
            const int d = elem - h * hd;
            const uint32_t r = s_rows[h];
            const int si = find_shard(r);
            const uint32_t local_r = r - s_prefix[si];
            if (a.is_fp8) {
                const uint8_t* base = (const uint8_t*)s_ptrs[si];
                row_dst[elem] = s_lut[__ldg(base + (int64_t)local_r * hd + d)];
            } else {
                const uint16_t* base = (const uint16_t*)s_ptrs[si];
                row_dst[elem] = __ldg(base + (int64_t)local_r * hd + d);
            }
        }
    }
    lf_pdl_launch();
}

LF_KERNEL(q4_ple_advance_prev, Q4PleDevGatherArgs) {
    lf_pdl_wait();
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const int hist_len = a.ngram_size - 1;
        int count = a.d_accepted ? a.d_accepted[0] : a.m;
        if (count > a.m) count = a.m;
        if (count < 0) count = 0;
        int32_t next_prev[8];
        for (int s = 0; s < hist_len && s < 8; ++s) {
            const int step_back = s + 1;
            next_prev[s] = (count >= step_back) ? a.tok_ids[count - step_back] : a.d_prev[s - count];
        }
        for (int s = 0; s < hist_len && s < 8; ++s) {
            a.d_prev[s] = next_prev[s];
        }
    }
    lf_pdl_launch();
}
