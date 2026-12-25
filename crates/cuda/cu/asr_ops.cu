// Native zero-cuBLAS CUDA (`sm_86` + `sm_120a`) kernels for all supported audio / ASR models:
//   1. Cohere Transcribe 2.0 (`cohere_asr_v2`, Nano 0.45B & Full 2.15B):
//      - Tensor-Core `HMMA.16816.F32.F16` double-buffered `cp.async.cg` encoder GEMM (all 6 formats:
//        F16, BF16, Q8_0, Q5_0, Q4_1, Q4_0; `BN=32` & `BN=64` tiles)
//      - Subsampler Conv2D, Fused RMSNorm+ResAdd+Bias, SwiGLU+Bias, QKV Norm+RoPE
//      - Register-only Softmax Tensor-Core FlashAttention-2 (`Dh=96` Nano & `Dh=160` Full)
//      - Fused Conformer Conv (GLU + k=9 Depthwise Conv1D with folded BN + SiLU) & Cross-KV prep
//      - Autoregressive Decoder (Embed, RMSNorm+Q8, GQA 8Q/4KV Self-Attn, 8Q/8KV Cross-Attn,
//        SwiGLU+Q8, QuantQ8, Argmax, and 2-row/warp `L2::256B` GEMVs for all 6 weight formats)
//   2. NVIDIA Nemotron 3.5 ASR Streaming 0.6B (`nemotron3_5_asr`):
//      - Causal Subsampler (left_pad=2 + ReLU), Fused LayerNorm+ResAdd, SiLU, Causal Conformer Conv,
//        LayerNorm+SiLU, Transformer-XL Relative-Pos Chunked Sliding-Window Attention (`Dh=128`),
//        Prompt/Encoder projector bias+ReLU, GPU 2L LSTM (`F16` & `Q4_1`), Batched RNN-T Joint Head (`F16` & `Q4_1`)
//   3. NVIDIA Nemotron 3.5 Transcribe 30B-A4B (`nemo_speechlm`) foundation:
//      - Native Mamba-2 SSM single-token decode step (`asr_nem_mamba2_step`)

#include "common.cuh"

struct AsrGemmArgs {
    uint64_t w_codes;
    uint64_t w_params;
    uint64_t x_f16;
    uint64_t out_f16;
    int32_t m_rows;
    int32_t n_tok;
    int32_t k;
    int32_t _pad;
};

struct DiarMelArgs {
    uint64_t pcm, out, window, tw_re, tw_im, bit_rev, unpack_re, unpack_im, fb, ranges;
    int64_t pcm_lo;
    int32_t pcm_len, f0, rows, _pad;
};

struct AsrOpArgs {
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

enum AsrWeightFmt : int {
    ASR_FMT_F16  = 0,
    ASR_FMT_BF16 = 1,
    ASR_FMT_Q8_0 = 2,
    ASR_FMT_Q5_0 = 3,
    ASR_FMT_Q4_1 = 4,
    ASR_FMT_Q4_0 = 5,
};

// GPU log-mel (pre-emphasis, centred pad, Hann window, packed 256-pt rFFT, Slaney mel, log, f16).
// One warp per mel frame; 8 frames per 256-thread block. Mirrors `MelFrontend::mel_frames`.
extern "C" __global__ __launch_bounds__(256, 2) void diar_mel_f16(const __grid_constant__ DiarMelArgs a) {
    constexpr int M = 256, NFFT = 512, HB = 257, N_MELS = 128, NW = 8;
    __shared__ float s_re[NW][M];
    __shared__ float s_im[NW][M];
    __shared__ float s_pw[NW][HB];
    int tid = (int)threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    int lf = (int)blockIdx.x * NW + wid;
    if (lf >= a.rows) return;
    uint16_t* out_row = (uint16_t*)a.out + (size_t)lf * N_MELS;
    // Rows past the recording's `mel_frame_count(pcm_len) = pcm_len / 160` are zero-padded
    // (mirrors `mel_chunk_f16`'s `stage.resize(rows * N_MELS, 0.0)`).
    if (a.f0 + lf >= a.pcm_len / 160) {
        for (int m = lane; m < N_MELS; m += 32) out_row[m] = 0;
        return;
    }
    const float* pcm = (const float*)a.pcm;
    const float* window = (const float*)a.window;
    const float* tw_re = (const float*)a.tw_re;
    const float* tw_im = (const float*)a.tw_im;
    const uint16_t* bitrev = (const uint16_t*)a.bit_rev;
    const float* up_re = (const float*)a.unpack_re;
    const float* up_im = (const float*)a.unpack_im;
    const float* fb = (const float*)a.fb;
    const uint16_t* ranges = (const uint16_t*)a.ranges;
    float* re = s_re[wid];
    float* im = s_im[wid];
    float* pw = s_pw[wid];
    int64_t base_p = (int64_t)(a.f0 + lf) * 160;
    // padded_global(p) = pcm[i] - 0.97*pcm[i-1] with i = p - 256 (pcm[0] at i == 0, 0 outside).
    auto padded = [&](int64_t p) -> float {
        int64_t gi = p - 256;
        if (gi < 0 || gi >= (int64_t)a.pcm_len) return 0.0f;
        int64_t i = gi - a.pcm_lo;
        float cur = pcm[i];
        if (gi == 0) return cur;
        return __fsub_rn(cur, __fmul_rn(0.97f, pcm[i - 1]));
    };
    for (int i = lane; i < M; i += 32) {
        int j = (int)bitrev[i];
        float e = padded(base_p + 2 * j);
        float o = padded(base_p + 2 * j + 1);
        re[i] = __fmul_rn(e, window[2 * j]);
        im[i] = __fmul_rn(o, window[2 * j + 1]);
    }
    __syncwarp();
    int tw_off = 0;
    for (int len = 2; len <= M; len <<= 1) {
        int half = len >> 1;
        for (int idx = lane; idx < (M >> 1); idx += 32) {
            int blk = idx / half;
            int k = idx - blk * half;
            int i0 = blk * len + k;
            int i1 = i0 + half;
            float wr = tw_re[tw_off + k], wi = tw_im[tw_off + k];
            float u_re = re[i0], u_im = im[i0];
            float v_re = __fsub_rn(__fmul_rn(re[i1], wr), __fmul_rn(im[i1], wi));
            float v_im = __fadd_rn(__fmul_rn(re[i1], wi), __fmul_rn(im[i1], wr));
            re[i0] = __fadd_rn(u_re, v_re);
            im[i0] = __fadd_rn(u_im, v_im);
            re[i1] = __fsub_rn(u_re, v_re);
            im[i1] = __fsub_rn(u_im, v_im);
        }
        __syncwarp();
        tw_off += half;
    }
    for (int k = lane; k < HB; k += 32) {
        float p;
        if (k == 0) {
            float s = __fadd_rn(re[0], im[0]);
            p = __fmul_rn(s, s);
        } else if (k == M) {
            float s = __fsub_rn(re[0], im[0]);
            p = __fmul_rn(s, s);
        } else {
            int mk = M - k;
            float zr = re[k], zi = im[k];
            float cr = re[mk], ci = -im[mk];
            float e_re = __fmul_rn(0.5f, __fadd_rn(zr, cr));
            float e_im = __fmul_rn(0.5f, __fadd_rn(zi, ci));
            float o_re = __fmul_rn(0.5f, __fsub_rn(zi, ci));
            float o_im = __fmul_rn(-0.5f, __fsub_rn(zr, cr));
            float wr = up_re[k], wi = up_im[k];
            float x_re = __fadd_rn(e_re, __fsub_rn(__fmul_rn(wr, o_re), __fmul_rn(wi, o_im)));
            float x_im = __fadd_rn(e_im, __fadd_rn(__fmul_rn(wr, o_im), __fmul_rn(wi, o_re)));
            p = __fadd_rn(__fmul_rn(x_re, x_re), __fmul_rn(x_im, x_im));
        }
        pw[k] = p;
    }
    __syncwarp();
    for (int m = lane; m < N_MELS; m += 32) {
        int sb = (int)ranges[m * 2], eb = (int)ranges[m * 2 + 1];
        const float* row = fb + (size_t)m * HB;
        float acc = 0.0f;
        for (int b = sb; b < eb; ++b) acc = __fadd_rn(acc, __fmul_rn(row[b], pw[b]));
        float lg = logf(__fadd_rn(acc, 1.0f / 16777216.0f));
        out_row[m] = __half_as_ushort(__float2half_rn(lg));
    }
}

// ===================== Shared Device Helpers =====================

LF_DEV float asr_silu(float x) {
    return x / (1.0f + __expf(-x));
}

// L1-cached 16B async copy: encoder GEMM tiles are re-read by several CTAs on the same SM
// (activation rows by every weight block, weight rows by every token block), so `.ca` beats `.cg`
// on GB10 (sm_121a) where `.cg` bypasses L1 and caps staging at ~25 GB/s/SM.
LF_DEV void asr_cp_async16_ca(void* smem, const void* g) {
#if LF_ARCH >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(lf_smem_u32(smem)), "l"(g) : "memory");
#else
    *(int4*)smem = *(const int4*)g;
#endif
}

LF_DEV uint32_t asr_pack_half2(float a, float b) {
    __half2 h2 = __floats2half2_rn(a, b);
    return *(const uint32_t*)&h2;
}

LF_DEV float2 asr_unpack_half2(uint32_t u) {
    return __half22float2(*(const __half2*)&u);
}

LF_DEV uint4 asr_ldcs_l2_256_u4(const void* p) {
    uint4 v;
#if LF_ARCH >= 800
    asm volatile("ld.global.cs.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
    v = __ldcs((const uint4*)p);
#endif
    return v;
}

LF_DEV void asr_mma_f16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if LF_ARCH >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

// Full-rate (2x on GeForce sm_86 / sm_120a) FP16-accumulate tensor-core MMA!
// Used per-BK=64 chunk then folded into FP32 outer accumulators -> 2x TFLOPS with FP32 dynamic range!
LF_DEV void asr_mma_f16_acc16_m16n8k16(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if LF_ARCH >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

LF_DEV void asr_ldsm4_a_u16(uint32_t (&r)[4], const uint16_t* base, int stride, int row_base, int col_base) {
#if LF_ARCH >= 800
    int lane = threadIdx.x & 31;
    int lm = lane >> 3;
    int lr = lane & 7;
    const void* p = base + (row_base + (lm & 1) * 8 + lr) * stride + col_base + (lm >> 1) * 8;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lf_smem_u32(p)));
#else
    r[0] = r[1] = r[2] = r[3] = 0; (void)base; (void)stride; (void)row_base; (void)col_base;
#endif
}

LF_DEV void asr_ldsm4_b_u16(uint32_t (&r)[4], const uint16_t* base, int stride, int row_base, int col_base) {
#if LF_ARCH >= 800
    int lane = threadIdx.x & 31;
    int lm = lane >> 3;
    int lr = lane & 7;
    const void* p = base + (row_base + (lm >> 1) * 8 + lr) * stride + col_base + (lm & 1) * 8;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lf_smem_u32(p)));
#else
    r[0] = r[1] = r[2] = r[3] = 0; (void)base; (void)stride; (void)row_base; (void)col_base;
#endif
}

// Loads 16(k) x 16(d) from row-major s_kv[k][d] and transposes into 2 column-major B fragments (16x8 each) for HMMA!
LF_DEV void asr_ldsm4_bt_u16(uint32_t (&r)[4], const uint16_t* base, int stride, int k_base, int d_base) {
#if LF_ARCH >= 800
    int lane = threadIdx.x & 31;
    int lm = lane >> 3;
    int lr = lane & 7;
    const void* p = base + (k_base + (lm & 1) * 8 + lr) * stride + d_base + (lm >> 1) * 8;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lf_smem_u32(p)));
#else
    r[0] = r[1] = r[2] = r[3] = 0; (void)base; (void)stride; (void)k_base; (void)d_base;
#endif
}

LF_DEV void asr_warp_quant_q8(float y, int lane, int grp_idx, int32_t* q8_out, float2* ds_out) {
    float amax = lf_warp_max(fabsf(y));
    float d = amax * (1.0f / 127.0f);
    float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int q_s = max(-127, min(127, __float2int_rn(y * inv_d)));
    int s32 = lf_warp_sum(q_s);
    int q = q_s & 0xFF;
    uint32_t q0 = __shfl_sync(0xffffffffu, (uint32_t)q, (lane & ~3) + 0);
    uint32_t q1 = __shfl_sync(0xffffffffu, (uint32_t)q, (lane & ~3) + 1);
    uint32_t q2 = __shfl_sync(0xffffffffu, (uint32_t)q, (lane & ~3) + 2);
    uint32_t q3 = __shfl_sync(0xffffffffu, (uint32_t)q, (lane & ~3) + 3);
    if ((lane & 3) == 0) {
        q8_out[(int64_t)grp_idx * 8 + (lane >> 2)] = (int32_t)(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    }
    if (lane == 0) {
        ds_out[grp_idx] = make_float2(d, d * (float)s32);
    }
}

// ============================================================================
// 1. Universal Native Zero-cuBLAS Encoder Tensor-Core GEMM (`HMMA.16816.F32.F16`)
//    Computes `out[n, m] = sum_k X[n, k] * W[m, k]` (A=X[BN,BK], B=W[BM,BK] -> coalesced half2 stores!)
//    Double-buffered `cp.async` (`ca` for F16), `BM=64`, `BN in {32, 64}`, `BK=64`, `128` threads (`4` warps).
//    Supports ALL 6 ASR WeightFmts (`F16, BF16, Q8_0, Q5_0, Q4_1, Q4_0`) and any `k % 32 == 0`!
//    `grid = [ceil(m_rows / 64), ceil(n_tok / BN), 1], block = [128, 1, 1]`.
// ============================================================================
template <int FMT, int BN>
LF_DEV void asr_gemm_hmma_f16_impl(const AsrGemmArgs& a) {
#if LF_ARCH >= 800
    constexpr int BM = 64;
    constexpr int BK = 64;
    constexpr int STR = 72; // bank-conflict-free stride in uint16_t
    constexpr int NT_M = BN / 32; // 1 (BN=32 -> 16 rows/warp) or 2 (BN=64 -> 32 rows/warp)

    int m_cta = (int)blockIdx.x * BM;
    int n_cta = (int)blockIdx.y * BN;
    if (m_cta >= a.m_rows || n_cta >= a.n_tok || a.k <= 0) return;

    __shared__ __align__(128) uint16_t s_x[2][BN][STR];
    __shared__ __align__(128) uint16_t s_w[2][BM][STR];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;

    // 4 warps = 2 along N (`wn = wid >> 1`, 16 or 32 tokens) x 2 along M (`wm = wid & 1`, 32 weight rows)
    int wn = wid >> 1;
    int wm = wid & 1;

    // Weight staging thread mapping: 128 threads = 64 rows x 2 blocks of 32 weights
    int wr = tid >> 1;
    int wb = tid & 1;
    int m_row = m_cta + wr;
    bool m_ok = (m_row < a.m_rows);
    int nb32 = a.k >> 5;

    // Activation staging thread mapping: 128 threads -> 16 rows x 8 uint4s (64 halves = 128B/row)
    int xr0 = tid >> 3;
    int xc8 = (tid & 7) << 3;

    const uint16_t* x_base = (const uint16_t*)a.x_f16;
    const uint8_t* wc_base = (const uint8_t*)a.w_codes;
    const uint8_t* wp_base = (const uint8_t*)a.w_params;

    auto stage_tile = [&](int buf, int k0) {
        // 1. Async-copy X[n_cta..n_cta+BN, k0..k0+64] into s_x[buf]
        constexpr int X_STEPS = BN / 16;
#pragma unroll
        for (int s = 0; s < X_STEPS; ++s) {
            int xr = s * 16 + xr0;
            int n_row = n_cta + xr;
            uint16_t* dst = &s_x[buf][xr][xc8];
            if (n_row < a.n_tok && (k0 + xc8) < a.k) {
                if constexpr (FMT == ASR_FMT_F16) asr_cp_async16_ca(dst, x_base + (int64_t)n_row * a.k + k0 + xc8);
                else lf_cp_async16(dst, x_base + (int64_t)n_row * a.k + k0 + xc8);
            } else {
                *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        // For non-F16 formats, commit X DMA right away so GDDR6X DMA overlaps W unpack!
        if constexpr (FMT != ASR_FMT_F16) {
            lf_cp_async_commit();
        }
        // 2. Load/dequant W[m_cta..m_cta+64, k0..k0+64] into s_w[buf]
        if constexpr (FMT == ASR_FMT_F16) {
            // 128B-coalesced cp.async.cg staging: 8 threads/row x 16B = 128B/row, 4 steps x 16 rows = 64 rows!
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                int wrow_l = s * 16 + xr0;
                int m_r = m_cta + wrow_l;
                uint16_t* dst = &s_w[buf][wrow_l][xc8];
                if (m_r < a.m_rows && (k0 + xc8) < a.k) {
                    asr_cp_async16_ca(dst, ((const uint16_t*)wc_base) + (int64_t)m_r * a.k + k0 + xc8);
                } else {
                    *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            lf_cp_async_commit();
        } else if constexpr (FMT == ASR_FMT_BF16) {
            // 128B-coalesced BF16 -> F16 staging!
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                int wrow_l = s * 16 + xr0;
                int m_r = m_cta + wrow_l;
                uint16_t* dst = &s_w[buf][wrow_l][xc8];
                if (m_r < a.m_rows && (k0 + xc8) < a.k) {
                    uint4 u = __ldg((const uint4*)(((const uint16_t*)wc_base) + (int64_t)m_r * a.k + k0 + xc8));
                    uint32_t h0 = asr_pack_half2(__uint_as_float((u.x & 0xFFFFu) << 16), __uint_as_float(u.x & 0xFFFF0000u));
                    uint32_t h1 = asr_pack_half2(__uint_as_float((u.y & 0xFFFFu) << 16), __uint_as_float(u.y & 0xFFFF0000u));
                    uint32_t h2 = asr_pack_half2(__uint_as_float((u.z & 0xFFFFu) << 16), __uint_as_float(u.z & 0xFFFF0000u));
                    uint32_t h3 = asr_pack_half2(__uint_as_float((u.w & 0xFFFFu) << 16), __uint_as_float(u.w & 0xFFFF0000u));
                    *(uint4*)dst = make_uint4(h0, h1, h2, h3);
                } else {
                    *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
        int k_blk = k0 + wb * 32;
        uint16_t* wdst = &s_w[buf][wr][wb * 32];
        if (m_ok && k_blk < a.k) {
            int bi = (m_row * nb32) + (k_blk >> 5);
            if constexpr (FMT == ASR_FMT_Q8_0) {
                __half2 hd = __half2half2(__ushort_as_half(__ldg(((const uint16_t*)wp_base) + bi)));
                const uint4* src4 = (const uint4*)(wc_base + (int64_t)bi * 32);
                uint4 v0 = __ldg(src4 + 0);
                uint4 v1 = __ldg(src4 + 1);
                uint32_t arr[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    uint32_t w = arr[q];
                    __half2 h0 = __hmul2(__halves2half2(__int2half_rn((int)(int8_t)(w & 0xFFu)), __int2half_rn((int)(int8_t)((w >> 8) & 0xFFu))), hd);
                    __half2 h1 = __hmul2(__halves2half2(__int2half_rn((int)(int8_t)((w >> 16) & 0xFFu)), __int2half_rn((int)(int8_t)((w >> 24) & 0xFFu))), hd);
                    *(uint2*)(wdst + q * 4) = make_uint2(*(const uint32_t*)&h0, *(const uint32_t*)&h1);
                }
            } else if constexpr (FMT == ASR_FMT_Q4_0) {
                __half dh = __ushort_as_half(__ldg(((const uint16_t*)wp_base) + bi));
                __half2 hd = __half2half2(dh);
                __half2 hm = __half2half2(__hmul(dh, __float2half(-8.f)));
                uint4 q = __ldg(((const uint4*)wc_base) + bi);
                uint32_t arr[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t w = arr[i];
                    __half2 lo0 = __hfma2(__halves2half2(__uint2half_rn(w & 0xFu), __uint2half_rn((w >> 8) & 0xFu)), hd, hm);
                    __half2 lo1 = __hfma2(__halves2half2(__uint2half_rn((w >> 16) & 0xFu), __uint2half_rn((w >> 24) & 0xFu)), hd, hm);
                    __half2 hi0 = __hfma2(__halves2half2(__uint2half_rn((w >> 4) & 0xFu), __uint2half_rn((w >> 12) & 0xFu)), hd, hm);
                    __half2 hi1 = __hfma2(__halves2half2(__uint2half_rn((w >> 20) & 0xFu), __uint2half_rn((w >> 28) & 0xFu)), hd, hm);
                    *(uint2*)(wdst + i * 4)      = make_uint2(*(const uint32_t*)&lo0, *(const uint32_t*)&lo1);
                    *(uint2*)(wdst + 16 + i * 4) = make_uint2(*(const uint32_t*)&hi0, *(const uint32_t*)&hi1);
                }
            } else if constexpr (FMT == ASR_FMT_Q4_1) {
                uint32_t dm_u = __ldg(((const uint32_t*)wp_base) + bi);
                __half2 dm_h = *(const __half2*)&dm_u;
                __half2 hd = __low2half2(dm_h);
                __half2 hm = __high2half2(dm_h);
                uint4 q = __ldg(((const uint4*)wc_base) + bi);
                uint32_t arr[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t w = arr[i];
                    __half2 lo0 = __hfma2(__halves2half2(__uint2half_rn(w & 0xFu), __uint2half_rn((w >> 8) & 0xFu)), hd, hm);
                    __half2 lo1 = __hfma2(__halves2half2(__uint2half_rn((w >> 16) & 0xFu), __uint2half_rn((w >> 24) & 0xFu)), hd, hm);
                    __half2 hi0 = __hfma2(__halves2half2(__uint2half_rn((w >> 4) & 0xFu), __uint2half_rn((w >> 12) & 0xFu)), hd, hm);
                    __half2 hi1 = __hfma2(__halves2half2(__uint2half_rn((w >> 20) & 0xFu), __uint2half_rn((w >> 28) & 0xFu)), hd, hm);
                    *(uint2*)(wdst + i * 4)      = make_uint2(*(const uint32_t*)&lo0, *(const uint32_t*)&lo1);
                    *(uint2*)(wdst + 16 + i * 4) = make_uint2(*(const uint32_t*)&hi0, *(const uint32_t*)&hi1);
                }
            } else if constexpr (FMT == ASR_FMT_Q5_0) {
                const uint16_t* p16 = ((const uint16_t*)wp_base) + (int64_t)bi * 3;
                __half dh = __ushort_as_half(__ldg(p16 + 0));
                __half2 hd = __half2half2(dh);
                __half2 hm = __half2half2(__hmul(dh, __float2half(-16.f)));
                uint32_t qh = (uint32_t)__ldg(p16 + 1) | ((uint32_t)__ldg(p16 + 2) << 16);
                uint4 q = __ldg(((const uint4*)wc_base) + bi);
                uint32_t arr[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t w = arr[i];
                    int s0 = i * 4;
                    int s1 = 16 + i * 4;
                    uint32_t a0 = (w & 0xFu)         | (((qh >> (s0 + 0)) & 1u) << 4);
                    uint32_t a1 = ((w >> 8) & 0xFu)  | (((qh >> (s0 + 1)) & 1u) << 4);
                    uint32_t a2 = ((w >> 16) & 0xFu) | (((qh >> (s0 + 2)) & 1u) << 4);
                    uint32_t a3 = ((w >> 24) & 0xFu) | (((qh >> (s0 + 3)) & 1u) << 4);
                    uint32_t b0 = ((w >> 4) & 0xFu)  | (((qh >> (s1 + 0)) & 1u) << 4);
                    uint32_t b1 = ((w >> 12) & 0xFu) | (((qh >> (s1 + 1)) & 1u) << 4);
                    uint32_t b2 = ((w >> 20) & 0xFu) | (((qh >> (s1 + 2)) & 1u) << 4);
                    uint32_t b3 = ((w >> 28) & 0xFu) | (((qh >> (s1 + 3)) & 1u) << 4);
                    __half2 lo0 = __hfma2(__halves2half2(__uint2half_rn(a0), __uint2half_rn(a1)), hd, hm);
                    __half2 lo1 = __hfma2(__halves2half2(__uint2half_rn(a2), __uint2half_rn(a3)), hd, hm);
                    __half2 hi0 = __hfma2(__halves2half2(__uint2half_rn(b0), __uint2half_rn(b1)), hd, hm);
                    __half2 hi1 = __hfma2(__halves2half2(__uint2half_rn(b2), __uint2half_rn(b3)), hd, hm);
                    *(uint2*)(wdst + s0) = make_uint2(*(const uint32_t*)&lo0, *(const uint32_t*)&lo1);
                    *(uint2*)(wdst + s1) = make_uint2(*(const uint32_t*)&hi0, *(const uint32_t*)&hi1);
                }
            }
        } else {
            *(uint4*)(wdst + 0)  = make_uint4(0u, 0u, 0u, 0u);
            *(uint4*)(wdst + 8)  = make_uint4(0u, 0u, 0u, 0u);
            *(uint4*)(wdst + 16) = make_uint4(0u, 0u, 0u, 0u);
            *(uint4*)(wdst + 24) = make_uint4(0u, 0u, 0u, 0u);
        }
        }
    };

    float acc[NT_M][4][4];
#pragma unroll
    for (int ni = 0; ni < NT_M; ++ni)
#pragma unroll
        for (int mi = 0; mi < 4; ++mi)
            acc[ni][mi][0] = acc[ni][mi][1] = acc[ni][mi][2] = acc[ni][mi][3] = 0.f;

    int n_tiles_k = (a.k + BK - 1) / BK;
    stage_tile(0, 0);
    for (int kt = 0; kt < n_tiles_k; ++kt) {
        int cur = kt & 1;
        if (kt + 1 < n_tiles_k) {
            stage_tile(cur ^ 1, (kt + 1) * BK);
            lf_cp_async_wait<1>();
        } else {
            lf_cp_async_wait<0>();
        }
        __syncthreads();

        // Full FP32-accumulate HMMA.16816.F32.F16 across all K (zero overflow, low REG -> high occupancy!)
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t af[NT_M][4];
#pragma unroll
            for (int ni = 0; ni < NT_M; ++ni) {
                asr_ldsm4_a_u16(af[ni], &s_x[cur][0][0], STR, wn * (NT_M * 16) + ni * 16, ks * 16);
            }
            uint32_t bf0[4], bf1[4];
            asr_ldsm4_b_u16(bf0, &s_w[cur][0][0], STR, wm * 32 + 0,  ks * 16);
            asr_ldsm4_b_u16(bf1, &s_w[cur][0][0], STR, wm * 32 + 16, ks * 16);
#pragma unroll
            for (int ni = 0; ni < NT_M; ++ni) {
                asr_mma_f16_m16n8k16(acc[ni][0], af[ni], bf0[0], bf0[1]);
                asr_mma_f16_m16n8k16(acc[ni][1], af[ni], bf0[2], bf0[3]);
                asr_mma_f16_m16n8k16(acc[ni][2], af[ni], bf1[0], bf1[1]);
                asr_mma_f16_m16n8k16(acc[ni][3], af[ni], bf1[2], bf1[3]);
            }
        }
        __syncthreads();
    }

    uint16_t* out = (uint16_t*)a.out_f16;
    bool even_m = ((a.m_rows & 1) == 0);
#pragma unroll
    for (int ni = 0; ni < NT_M; ++ni) {
        int r0 = n_cta + wn * (NT_M * 16) + ni * 16 + g;
        int r1 = r0 + 8;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int c0 = m_cta + wm * 32 + mi * 8 + 2 * t0;
            if (r0 < a.n_tok) {
                if (c0 + 1 < a.m_rows && even_m) {
                    *(uint32_t*)(out + (int64_t)r0 * a.m_rows + c0) = asr_pack_half2(acc[ni][mi][0], acc[ni][mi][1]);
                } else {
                    if (c0 < a.m_rows)     out[(int64_t)r0 * a.m_rows + c0]     = __half_as_ushort(__float2half(acc[ni][mi][0]));
                    if (c0 + 1 < a.m_rows) out[(int64_t)r0 * a.m_rows + c0 + 1] = __half_as_ushort(__float2half(acc[ni][mi][1]));
                }
            }
            if (r1 < a.n_tok) {
                if (c0 + 1 < a.m_rows && even_m) {
                    *(uint32_t*)(out + (int64_t)r1 * a.m_rows + c0) = asr_pack_half2(acc[ni][mi][2], acc[ni][mi][3]);
                } else {
                    if (c0 < a.m_rows)     out[(int64_t)r1 * a.m_rows + c0]     = __half_as_ushort(__float2half(acc[ni][mi][2]));
                    if (c0 + 1 < a.m_rows) out[(int64_t)r1 * a.m_rows + c0 + 1] = __half_as_ushort(__float2half(acc[ni][mi][3]));
                }
            }
        }
    }
#else
    (void)a;
#endif
}

extern "C" __global__ __launch_bounds__(128, 3) void asr_gemm_hmma_f16_bn32(const __grid_constant__ AsrGemmArgs a)  { asr_gemm_hmma_f16_impl<ASR_FMT_F16,  32>(a); }
extern "C" __global__ __launch_bounds__(128, 2) void asr_gemm_hmma_f16_bn64(const __grid_constant__ AsrGemmArgs a)  { asr_gemm_hmma_f16_impl<ASR_FMT_F16,  64>(a); }
extern "C" __global__ __launch_bounds__(128, 3) void asr_gemm_hmma_bf16_bn32(const __grid_constant__ AsrGemmArgs a) { asr_gemm_hmma_f16_impl<ASR_FMT_BF16, 32>(a); }
extern "C" __global__ __launch_bounds__(128, 2) void asr_gemm_hmma_bf16_bn64(const __grid_constant__ AsrGemmArgs a) { asr_gemm_hmma_f16_impl<ASR_FMT_BF16, 64>(a); }
extern "C" __global__ __launch_bounds__(128, 3) void asr_gemm_hmma_q8_0_bn32(const __grid_constant__ AsrGemmArgs a) { asr_gemm_hmma_f16_impl<ASR_FMT_Q8_0, 32>(a); }
extern "C" __global__ __launch_bounds__(128, 2) void asr_gemm_hmma_q8_0_bn64(const __grid_constant__ AsrGemmArgs a) { asr_gemm_hmma_f16_impl<ASR_FMT_Q8_0, 64>(a); }
extern "C" __global__ __launch_bounds__(128, 3) void asr_gemm_hmma_q5_0_bn32(const __grid_constant__ AsrGemmArgs a) { asr_gemm_hmma_f16_impl<ASR_FMT_Q5_0, 32>(a); }
extern "C" __global__ __launch_bounds__(128, 2) void asr_gemm_hmma_q5_0_bn64(const __grid_constant__ AsrGemmArgs a) { asr_gemm_hmma_f16_impl<ASR_FMT_Q5_0, 64>(a); }
extern "C" __global__ __launch_bounds__(128, 3) void asr_gemm_hmma_q4_1_bn32(const __grid_constant__ AsrGemmArgs a) { asr_gemm_hmma_f16_impl<ASR_FMT_Q4_1, 32>(a); }
extern "C" __global__ __launch_bounds__(128, 2) void asr_gemm_hmma_q4_1_bn64(const __grid_constant__ AsrGemmArgs a) { asr_gemm_hmma_f16_impl<ASR_FMT_Q4_1, 64>(a); }
extern "C" __global__ __launch_bounds__(128, 3) void asr_gemm_hmma_q4_0_bn32(const __grid_constant__ AsrGemmArgs a) { asr_gemm_hmma_f16_impl<ASR_FMT_Q4_0, 32>(a); }
extern "C" __global__ __launch_bounds__(128, 2) void asr_gemm_hmma_q4_0_bn64(const __grid_constant__ AsrGemmArgs a) { asr_gemm_hmma_f16_impl<ASR_FMT_Q4_0, 64>(a); }

// ============================================================================
// 2. Cohere Transcribe 2.0 Encoder Kernels (`asr_cohere_*`)
// ============================================================================

// Subsampler Conv2D layer 0 (pad=1, stride=2, SiLU): mel [T0, 128] F32 -> [256, T1, F1] F16.
// `grid = [T1, F1, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_cohere_sub_conv0(const __grid_constant__ AsrOpArgs a) {
    __shared__ float patch[9];
    uint32_t tid = threadIdx.x;
    uint32_t t1 = blockIdx.x, f1 = blockIdx.y;
    uint32_t T0 = a.a0, F0 = a.a1, T1 = a.a2, F1 = a.a3;
    const float* mel = (const float*)a.b0;
    if (tid < 9u) {
        int kt = (int)(tid / 3u) - 1;
        int kf = (int)(tid % 3u) - 1;
        int it = (int)(t1 * 2u) + kt;
        int if_ = (int)(f1 * 2u) + kf;
        patch[tid] = (it >= 0 && it < (int)T0 && if_ >= 0 && if_ < (int)F0)
            ? __ldg(mel + (int64_t)it * F0 + if_) : 0.f;
    }
    __syncthreads();
    const float* w = ((const float*)a.b1) + (int64_t)tid * 9;
    float acc = __ldg(((const float*)a.b2) + tid);
#pragma unroll
    for (int k = 0; k < 9; ++k) acc = fmaf(__ldg(w + k), patch[k], acc);
    __half* out_h = (__half*)a.b3;
    out_h[((int64_t)tid * T1 + t1) * F1 + f1] = __float2half(asr_silu(acc));
}

// Subsampler Depthwise Conv2D (k=3, s=2, pad=1) -> pixel-major [T_out * F_out, 256] F16.
// `grid = [T_out, F_out, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_cohere_sub_dw(const __grid_constant__ AsrOpArgs a) {
    uint32_t c = threadIdx.x;
    uint32_t to = blockIdx.x, fo = blockIdx.y;
    uint32_t Ti = a.a0, Fi = a.a1, Fo = a.a3;
    const __half* in_h = (const __half*)a.b0;
    const float* dw = ((const float*)a.b1) + (int64_t)c * 9;
    float acc = __ldg(((const float*)a.b2) + c);
#pragma unroll
    for (int kt = 0; kt < 3; ++kt) {
        int it = (int)(to * 2u) + kt - 1;
        if (it >= 0 && it < (int)Ti) {
            int64_t row = ((int64_t)c * Ti + it) * Fi;
#pragma unroll
            for (int kf = 0; kf < 3; ++kf) {
                int if_ = (int)(fo * 2u) + kf - 1;
                if (if_ >= 0 && if_ < (int)Fi) {
                    acc = fmaf(__ldg(dw + kt * 3 + kf), __half2float(__ldg(in_h + row + if_)), acc);
                }
            }
        }
    }
    __half* out_h = (__half*)a.b3;
    out_h[((int64_t)to * Fo + fo) * 256 + c] = __float2half(acc);
}

// Subsampler Pointwise Bias + SiLU + Layout Transpose (`a4==0`: [256, To, Fo] F16, `a4==1`: [To, 256*Fo] F16).
// `grid = [T_out, F_out, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_cohere_sub_bias_silu(const __grid_constant__ AsrOpArgs a) {
    uint32_t c = threadIdx.x;
    uint32_t to = blockIdx.x, fo = blockIdx.y;
    uint32_t To = a.a2, Fo = a.a3;
    const __half* inp = (const __half*)a.b0;
    float v = __half2float(inp[((int64_t)to * Fo + fo) * 256 + c]) + __ldg(((const float*)a.b1) + c);
    __half y = __float2half(asr_silu(v));
    __half* out_h = (__half*)a.b2;
    if (a.a4 == 0u) out_h[((int64_t)c * To + to) * Fo + fo] = y;
    else            out_h[(int64_t)to * (256u * Fo) + (int64_t)c * Fo + fo] = y;
}

// Encoder RMSNorm F32 -> F16 (or F32 if `a1==1`), with optional fused `h += f1 * (res_f16 + bias)` (`a2!=0`).
// `grid = [T, 1, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_cohere_rms_norm_f16(const __grid_constant__ AsrOpArgs a) {
    __shared__ float sm[8];
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t t = blockIdx.x, D = a.a0;
    float* x = ((float*)a.b0) + (int64_t)t * D;
    const float* w = (const float*)a.b1;
    float ss = 0.f;
    if (a.a2 != 0u) {
        const __half* rh = ((const __half*)a.b3) + (int64_t)t * D;
        const float* bias = (const float*)a.b4;
        for (uint32_t i = tid; i < D; i += 256u) {
            float v = x[i] + a.f1 * (__half2float(rh[i]) + __ldg(bias + i));
            x[i] = v;
            ss = fmaf(v, v, ss);
        }
    } else {
        for (uint32_t i = tid; i < D; i += 256u) {
            float v = x[i];
            ss = fmaf(v, v, ss);
        }
    }
    ss = lf_warp_sum(ss);
    if (lane == 0u) sm[wid] = ss;
    __syncthreads();
    float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]) + (sm[4] + sm[5]) + (sm[6] + sm[7]);
    float sc = rsqrtf(tot / (float)D + a.f0);
    if (a.a1 == 0u) {
        __half* out_h = ((__half*)a.b2) + (int64_t)t * D;
        for (uint32_t i = tid; i < D; i += 256u) out_h[i] = __float2half(x[i] * sc * __ldg(w + i));
    } else {
        float* out_f = ((float*)a.b2) + (int64_t)t * D;
        for (uint32_t i = tid; i < D; i += 256u) out_f[i] = x[i] * sc * __ldg(w + i);
    }
}

// Encoder SwiGLU + Bias: [T, 2*I] F16 -> [T, I] F16. `grid = [ceil(I/256), T, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_cohere_swiglu_bias_f16(const __grid_constant__ AsrOpArgs a) {
    uint32_t i = blockIdx.x * 256u + threadIdx.x;
    uint32_t t = blockIdx.y, I = a.a0;
    if (i < I) {
        const __half* gu = ((const __half*)a.b0) + (int64_t)t * (2u * I);
        const float* bias = (const float*)a.b1;
        __half* out_h = ((__half*)a.b2) + (int64_t)t * I;
        float g = __half2float(gu[i]) + __ldg(bias + i);
        float u = __half2float(gu[I + i]) + __ldg(bias + I + i);
        out_h[i] = __float2half(asr_silu(g) * u);
    }
}

// Encoder Residual Add + Bias: `h = (a3 ? 0 : h) + f0 * (x_f16 + (a2 ? bias : 0))`.
// `grid = [ceil(D/256), T, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_cohere_res_add_bias(const __grid_constant__ AsrOpArgs a) {
    uint32_t i = blockIdx.x * 256u + threadIdx.x;
    uint32_t t = blockIdx.y, D = a.a0;
    if (i < D) {
        int64_t idx = (int64_t)t * D + i;
        float v = __half2float(((const __half*)a.b1)[idx]);
        if (a.a2 != 0u) v += __ldg(((const float*)a.b2) + i);
        v *= a.f0;
        float* h = (float*)a.b0;
        h[idx] = (a.a3 != 0u) ? v : (h[idx] + v);
    }
}

// Encoder QKV split + per-head QK RMSNorm + precomputed split-half RoPE -> Q/K/V [H, T, Dh] F16.
// `grid = [T, H, 1], block = [256, 1, 1]` (`Dh <= 192`).
extern "C" __global__ __launch_bounds__(256, 4) void asr_cohere_enc_qkv_norm_rope(const __grid_constant__ AsrOpArgs a) {
    __shared__ float sh_q[192];
    __shared__ float sh_k[192];
    __shared__ float sm_q[8];
    __shared__ float sm_k[8];
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t t = blockIdx.x, h = blockIdx.y;
    uint32_t T = a.a0, H = a.a1, Dh = a.a2, D = H * Dh;
    const __half* qkv = ((const __half*)a.b0) + (int64_t)t * (3u * D);
    __half* qo = ((__half*)a.b3) + ((int64_t)h * T + t) * Dh;
    __half* ko = ((__half*)a.b4) + ((int64_t)h * T + t) * Dh;
    __half* vo = ((__half*)a.b5) + ((int64_t)h * T + t) * Dh;

    float qv = 0.f, kv = 0.f;
    if (tid < Dh) {
        qv = __half2float(qkv[h * Dh + tid]);
        kv = __half2float(qkv[D + h * Dh + tid]);
        vo[tid] = qkv[2u * D + h * Dh + tid];
    }
    float qss = lf_warp_sum(qv * qv);
    float kss = lf_warp_sum(kv * kv);
    if (lane == 0u) { sm_q[wid] = qss; sm_k[wid] = kss; }
    __syncthreads();
    float q_sc = rsqrtf(((sm_q[0]+sm_q[1]) + (sm_q[2]+sm_q[3]) + (sm_q[4]+sm_q[5]) + (sm_q[6]+sm_q[7])) / (float)Dh + a.f0);
    float k_sc = rsqrtf(((sm_k[0]+sm_k[1]) + (sm_k[2]+sm_k[3]) + (sm_k[4]+sm_k[5]) + (sm_k[6]+sm_k[7])) / (float)Dh + a.f0);
    if (tid < Dh) {
        sh_q[tid] = qv * q_sc * __ldg(((const float*)a.b1) + tid);
        sh_k[tid] = kv * k_sc * __ldg(((const float*)a.b2) + tid);
    }
    __syncthreads();
    uint32_t half_d = Dh >> 1;
    if (tid < half_d) {
        float2 cs = __ldg(((const float2*)a.b6) + (int64_t)t * half_d + tid);
        float c = cs.x, s = cs.y;
        float q0 = sh_q[tid], q1 = sh_q[tid + half_d];
        float k0 = sh_k[tid], k1 = sh_k[tid + half_d];
        qo[tid]          = __float2half(q0 * c - q1 * s);
        qo[tid + half_d] = __float2half(q1 * c + q0 * s);
        ko[tid]          = __float2half(k0 * c - k1 * s);
        ko[tid + half_d] = __float2half(k1 * c + k0 * s);
    }
}

// Register-Only Softmax Tensor-Core (`HMMA.16816.F32.F16`) Bidirectional FlashAttention-2 (`Dh=96` Nano & `Dh=160` Full)!
// `BQ=32, BK=32, block=64` (2 warps x 16 Q rows), ZERO SMEM for `S`/`P`/epilogue, only 2 barriers/tile!
// `grid = [ceil(T / 32), H, 1], block = [64, 1, 1]`.
template <int D_MAX>
LF_DEV void asr_cohere_enc_attn_impl(const AsrOpArgs& a) {
#if LF_ARCH >= 800
    constexpr int BQ = 32;
    constexpr int BK = 32;
    constexpr int D_STR = D_MAX + 8;
    constexpr int D_MAX8 = D_MAX >> 3;
    constexpr int ND8 = D_MAX >> 3; // 12 (Dh=96) or 20 (Dh=160)

    __shared__ __align__(128) uint16_t s_q[BQ][D_STR];
    __shared__ __align__(128) uint16_t s_kv[BK][D_STR];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    uint32_t q0 = blockIdx.x * (uint32_t)BQ;
    uint32_t h  = blockIdx.y;
    uint32_t T  = a.a0;
    uint32_t H  = a.a1;
    uint32_t D  = a.a2;
    if (q0 >= T || h >= H || D != (uint32_t)D_MAX) return;

    const uint16_t* q_in = ((const uint16_t*)a.b0) + (int64_t)h * T * D;
    const uint16_t* k_in = ((const uint16_t*)a.b1) + (int64_t)h * T * D;
    const uint16_t* v_in = ((const uint16_t*)a.b2) + (int64_t)h * T * D;
    uint16_t* o_out = (uint16_t*)a.b3;

    // 1. Load Q[32, D] pre-scaled by `f0 = 1/sqrt(D)` into `s_q`
    __half2 h2_sc = __float2half2_rn(a.f0);
    for (int idx8 = tid; idx8 < BQ * D_MAX8; idx8 += 64) {
        int r = idx8 / D_MAX8;
        int c8 = (idx8 - r * D_MAX8) * 8;
        uint32_t qt = q0 + (uint32_t)r;
        if (qt < T) {
            uint4 u = __ldg((const uint4*)(q_in + (int64_t)qt * D + c8));
            __half2 p0 = __hmul2(*(const __half2*)&u.x, h2_sc);
            __half2 p1 = __hmul2(*(const __half2*)&u.y, h2_sc);
            __half2 p2 = __hmul2(*(const __half2*)&u.z, h2_sc);
            __half2 p3 = __hmul2(*(const __half2*)&u.w, h2_sc);
            *(uint4*)&s_q[r][c8] = make_uint4(
                *(const uint32_t*)&p0, *(const uint32_t*)&p1,
                *(const uint32_t*)&p2, *(const uint32_t*)&p3
            );
        } else {
            *(uint4*)&s_q[r][c8] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    int qr0 = wid * 16;
    float m_lo = -FLT_MAX, l_lo = 0.f;
    float m_hi = -FLT_MAX, l_hi = 0.f;
    float o[ND8][4];
#pragma unroll
    for (int dt = 0; dt < ND8; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.f;

    for (uint32_t k0 = 0u; k0 < T; k0 += (uint32_t)BK) {
        uint32_t k_len = min((uint32_t)BK, T - k0);
        // Load K[k0..k0+31, D] into s_kv via cp.async.cg
        for (int idx8 = tid; idx8 < BK * D_MAX8; idx8 += 64) {
            int r = idx8 / D_MAX8;
            int c8 = (idx8 - r * D_MAX8) * 8;
            if ((uint32_t)r < k_len) lf_cp_async16(&s_kv[r][c8], k_in + (int64_t)(k0 + (uint32_t)r) * D + c8);
            else                     *(uint4*)&s_kv[r][c8] = make_uint4(0u, 0u, 0u, 0u);
        }
        lf_cp_async_commit();
        lf_cp_async_wait<0>();
        __syncthreads();

        // S[16, 32] = Q[16, D] @ K[32, D]^T
        float s[4][4] = {{0.f}};
#pragma unroll
        for (int ks = 0; ks < D_MAX / 16; ++ks) {
            uint32_t af[4];
            asr_ldsm4_a_u16(af, &s_q[0][0], D_STR, qr0, ks * 16);
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                uint32_t bf[4];
                asr_ldsm4_b_u16(bf, &s_kv[0][0], D_STR, np * 16, ks * 16);
                asr_mma_f16_m16n8k16(s[2 * np + 0], af, bf[0], bf[1]);
                asr_mma_f16_m16n8k16(s[2 * np + 1], af, bf[2], bf[3]);
            }
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            uint32_t kc0 = (uint32_t)(nt * 8 + 2 * t);
            if (kc0 >= k_len)      { s[nt][0] = -FLT_MAX; s[nt][2] = -FLT_MAX; }
            if (kc0 + 1u >= k_len) { s[nt][1] = -FLT_MAX; s[nt][3] = -FLT_MAX; }
        }

        // In-register online softmax & direct `P` A-fragment packing (0 SMEM!)
        float mx_lo = fmaxf(fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1])),
                            fmaxf(fmaxf(s[2][0], s[2][1]), fmaxf(s[3][0], s[3][1])));
        float mx_hi = fmaxf(fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3])),
                            fmaxf(fmaxf(s[2][2], s[2][3]), fmaxf(s[3][2], s[3][3])));
        mx_lo = fmaxf(mx_lo, __shfl_xor_sync(0xffffffffu, mx_lo, 2));
        mx_lo = fmaxf(mx_lo, __shfl_xor_sync(0xffffffffu, mx_lo, 1));
        mx_hi = fmaxf(mx_hi, __shfl_xor_sync(0xffffffffu, mx_hi, 2));
        mx_hi = fmaxf(mx_hi, __shfl_xor_sync(0xffffffffu, mx_hi, 1));

        float mn_lo = fmaxf(m_lo, mx_lo);
        float mn_hi = fmaxf(m_hi, mx_hi);
        float a_lo = (m_lo > -1e30f) ? __expf(m_lo - mn_lo) : 0.f;
        float a_hi = (m_hi > -1e30f) ? __expf(m_hi - mn_hi) : 0.f;
        m_lo = mn_lo;
        m_hi = mn_hi;

        float lb_lo = 0.f, lb_hi = 0.f;
        uint32_t pf[2][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float p0 = (s[nt][0] > -1e30f) ? __expf(s[nt][0] - mn_lo) : 0.f;
            float p1 = (s[nt][1] > -1e30f) ? __expf(s[nt][1] - mn_lo) : 0.f;
            float p2 = (s[nt][2] > -1e30f) ? __expf(s[nt][2] - mn_hi) : 0.f;
            float p3 = (s[nt][3] > -1e30f) ? __expf(s[nt][3] - mn_hi) : 0.f;
            lb_lo += p0 + p1;
            lb_hi += p2 + p3;
            int kt = nt >> 1;
            int kh = (nt & 1) * 2;
            pf[kt][kh + 0] = asr_pack_half2(p0, p1);
            pf[kt][kh + 1] = asr_pack_half2(p2, p3);
        }
        lb_lo += __shfl_xor_sync(0xffffffffu, lb_lo, 2);
        lb_lo += __shfl_xor_sync(0xffffffffu, lb_lo, 1);
        lb_hi += __shfl_xor_sync(0xffffffffu, lb_hi, 2);
        lb_hi += __shfl_xor_sync(0xffffffffu, lb_hi, 1);
        l_lo = fmaf(l_lo, a_lo, lb_lo);
        l_hi = fmaf(l_hi, a_hi, lb_hi);
        if (k0 > 0u) {
#pragma unroll
            for (int dt = 0; dt < ND8; ++dt) {
                o[dt][0] *= a_lo; o[dt][1] *= a_lo;
                o[dt][2] *= a_hi; o[dt][3] *= a_hi;
            }
        }
        __syncthreads();

        // Load V[k0..k0+31, D] into s_kv via cp.async.cg
        for (int idx8 = tid; idx8 < BK * D_MAX8; idx8 += 64) {
            int r = idx8 / D_MAX8;
            int c8 = (idx8 - r * D_MAX8) * 8;
            if ((uint32_t)r < k_len) lf_cp_async16(&s_kv[r][c8], v_in + (int64_t)(k0 + (uint32_t)r) * D + c8);
            else                     *(uint4*)&s_kv[r][c8] = make_uint4(0u, 0u, 0u, 0u);
        }
        lf_cp_async_commit();
        lf_cp_async_wait<0>();
        __syncthreads();

        // O[16, D] += P[16, 32] @ V[32, D]
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
#pragma unroll
            for (int dp = 0; dp < D_MAX / 16; ++dp) {
                uint32_t vf[4];
                asr_ldsm4_bt_u16(vf, &s_kv[0][0], D_STR, kt * 16, dp * 16);
                asr_mma_f16_m16n8k16(o[2 * dp + 0], pf[kt], vf[0], vf[1]);
                asr_mma_f16_m16n8k16(o[2 * dp + 1], pf[kt], vf[2], vf[3]);
            }
        }
        __syncthreads();
    }

    // Normalize & store directly from registers as coalesced half2!
    float il_lo = (l_lo > 0.f) ? (1.f / l_lo) : 0.f;
    float il_hi = (l_hi > 0.f) ? (1.f / l_hi) : 0.f;
    uint32_t qt0 = q0 + (uint32_t)(qr0 + g);
    uint32_t qt1 = qt0 + 8u;
#pragma unroll
    for (int dt = 0; dt < ND8; ++dt) {
        uint32_t d0 = (uint32_t)(dt * 8 + 2 * t);
        if (qt0 < T) *(uint32_t*)(o_out + (int64_t)qt0 * (H * D) + h * D + d0) = asr_pack_half2(o[dt][0] * il_lo, o[dt][1] * il_lo);
        if (qt1 < T) *(uint32_t*)(o_out + (int64_t)qt1 * (H * D) + h * D + d0) = asr_pack_half2(o[dt][2] * il_hi, o[dt][3] * il_hi);
    }
#else
    (void)a;
#endif
}

extern "C" __global__ __launch_bounds__(64, 4) void asr_cohere_enc_attn_d96(const __grid_constant__ AsrOpArgs a)  { asr_cohere_enc_attn_impl<96>(a); }
extern "C" __global__ __launch_bounds__(64, 4) void asr_cohere_enc_attn_d160(const __grid_constant__ AsrOpArgs a) { asr_cohere_enc_attn_impl<160>(a); }

// Fused Conformer Conv Module: GLU(pw1_out + bias) -> Depthwise Conv1D (k=9, folded BN) -> SiLU.
// `grid = [D, 1, 1], block = [256, 1, 1]` (supports `T <= 512`).
extern "C" __global__ __launch_bounds__(256, 4) void asr_cohere_conv_glu_dw_silu(const __grid_constant__ AsrOpArgs a) {
    __shared__ float sh_glu[520];
    uint32_t tid = threadIdx.x;
    uint32_t c = blockIdx.x, T = a.a0, D = a.a1;
    const __half* pw1 = (const __half*)a.b0;
    const float* pw1_b = (const float*)a.b1;
    __half* out_h = (__half*)a.b4;
    float ba = __ldg(pw1_b + c);
    float bb = __ldg(pw1_b + D + c);
    if (tid < 4u) {
        sh_glu[tid] = 0.f;
        sh_glu[4u + T + tid] = 0.f;
    }
    for (uint32_t t = tid; t < T; t += 256u) {
        float va = __half2float(pw1[(int64_t)t * (2u * D) + c]) + ba;
        float vb = __half2float(pw1[(int64_t)t * (2u * D) + D + c]) + bb;
        sh_glu[4u + t] = va / (1.f + __expf(-vb));
    }
    __syncthreads();
    const float* w = ((const float*)a.b2) + (int64_t)c * 9;
    float w0=w[0], w1=w[1], w2=w[2], w3=w[3], w4=w[4], w5=w[5], w6=w[6], w7=w[7], w8=w[8];
    float db = __ldg(((const float*)a.b3) + c);
    for (uint32_t t = tid; t < T; t += 256u) {
        float s = db;
        s = fmaf(w0, sh_glu[t + 0u], s);
        s = fmaf(w1, sh_glu[t + 1u], s);
        s = fmaf(w2, sh_glu[t + 2u], s);
        s = fmaf(w3, sh_glu[t + 3u], s);
        s = fmaf(w4, sh_glu[t + 4u], s);
        s = fmaf(w5, sh_glu[t + 5u], s);
        s = fmaf(w6, sh_glu[t + 6u], s);
        s = fmaf(w7, sh_glu[t + 7u], s);
        s = fmaf(w8, sh_glu[t + 8u], s);
        out_h[(int64_t)t * D + c] = __float2half(asr_silu(s));
    }
}

// Cross-Attention KV prep: [T, 2*D_dec] F16 -> cross_K [H, T, 128] (k_norm!) & cross_V [H, T, 128] F16.
// `grid = [T, H, 1], block = [128, 1, 1]`.
extern "C" __global__ __launch_bounds__(128, 6) void asr_cohere_cross_kv_prep(const __grid_constant__ AsrOpArgs a) {
    __shared__ float sm[4];
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t t = blockIdx.x, h = blockIdx.y;
    uint32_t T = a.a0, H = a.a1, Dh = a.a2, D = H * Dh;
    const __half* kv = ((const __half*)a.b0) + (int64_t)t * (2u * D);
    __half* ko = ((__half*)a.b2) + ((int64_t)h * T + t) * Dh;
    __half* vo = ((__half*)a.b3) + ((int64_t)h * T + t) * Dh;
    float k_val = __half2float(kv[h * Dh + tid]);
    vo[tid] = kv[D + h * Dh + tid];
    float ss = lf_warp_sum(k_val * k_val);
    if (lane == 0u) sm[wid] = ss;
    __syncthreads();
    float sc = rsqrtf(((sm[0] + sm[1]) + (sm[2] + sm[3])) / (float)Dh + a.f0);
    ko[tid] = __float2half(k_val * sc * __ldg(((const float*)a.b1) + tid));
}

// ============================================================================
// 3. Cohere Transcribe 2.0 Decoder Kernels (`asr_cohere_dec_*`)
// ============================================================================

// Decoder Embed Lookup (`grid = [ceil(D_dec / 256), 1, 1], block = [256, 1, 1]`).
extern "C" __global__ __launch_bounds__(256, 4) void asr_cohere_dec_embed(const __grid_constant__ AsrOpArgs a) {
    uint32_t i = blockIdx.x * 256u + threadIdx.x;
    uint32_t D = a.a0;
    if (a.a2 != 0u && i == 0u) ((uint32_t*)a.b1)[1] = a.a1;
    if (i < D) {
        uint32_t tok = (a.a2 != 0u) ? ((const uint32_t*)a.b3)[a.a1] : ((const uint32_t*)a.b1)[0];
        const __half* emb = (const __half*)a.b0;
        ((float*)a.b2)[i] = __half2float(emb[(int64_t)tok * D + i]);
    }
}

// Decoder RMSNorm (+ optional residual add `a1!=0`) -> F32 + optional Q8_0 (`a2!=0`, float2(d, sum) in b4).
// `grid = [1, 1, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_cohere_dec_rms_norm_q8(const __grid_constant__ AsrOpArgs a) {
    __shared__ float sm[8];
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t D = a.a0;
    float* h = (float*)a.b0;
    const float* w = (const float*)a.b1;
    float* out_f = (float*)a.b2;
    int32_t* q8_out = (int32_t*)a.b3;
    float2* ds_out = (float2*)a.b4;
    const float* res = (const float*)a.b5;
    float ss = 0.f;
    for (uint32_t i = tid; i < D; i += 256u) {
        float v = h[i];
        if (a.a1 != 0u) { v += res[i]; h[i] = v; }
        ss = fmaf(v, v, ss);
    }
    ss = lf_warp_sum(ss);
    if (lane == 0u) sm[wid] = ss;
    __syncthreads();
    float sc = rsqrtf(((sm[0]+sm[1]) + (sm[2]+sm[3]) + (sm[4]+sm[5]) + (sm[6]+sm[7])) / (float)D + a.f0);
    uint32_t n_grp = D >> 5;
    for (uint32_t g = wid; g < n_grp; g += 8u) {
        uint32_t i = g * 32u + lane;
        float y = h[i] * sc * __ldg(w + i);
        out_f[i] = y;
        if (a.a2 != 0u) asr_warp_quant_q8(y, (int)lane, (int)g, q8_out, ds_out);
    }
}

// Decoder Causal Self-Attention (8Q / 4KV, Dh=128, QK-RMSNorm + precomputed RoPE + KV write).
// `grid = [4, 1, 1], block = [256, 1, 1]`: 1 CTA per KV head (`kvh=blockIdx.x`) handles BOTH Q heads
// (`2*kvh`, `2*kvh+1`), 4 warps/Q-head splitting `0..=pos` in parallel with vectorized `half2` loads!
extern "C" __global__ __launch_bounds__(256, 4) void asr_cohere_dec_self_attn(const __grid_constant__ AsrOpArgs a) {
    __shared__ float sh_m[2][4];
    __shared__ float sh_l[2][4];
    __shared__ float sh_o[2][4][128];
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t kvh = blockIdx.x; // 0..3
    uint32_t pos = ((const uint32_t*)a.b5)[1];
    uint32_t max_dec = a.a0;
    const float* qkv = (const float*)a.b0;
    const float* qn = (const float*)a.b1;
    const float* kn = (const float*)a.b2;
    uint32_t* k_cache2 = (uint32_t*)a.b3;
    uint32_t* v_cache2 = (uint32_t*)a.b4;
    float* out = (float*)a.b6;

    // Contiguous half2 pairs for split-half RoPE: (2*lane, 2*lane+1) and (64+2*lane, 64+2*lane+1)!
    uint32_t d0 = lane * 2u;
    uint32_t d2 = d0 + 64u;
    const float2* rope_row = ((const float2*)(((const float*)a.b5) + 4)) + (int64_t)pos * 64;
    float2 cs0 = __ldg(rope_row + d0);
    float2 cs1 = __ldg(rope_row + d0 + 1u);

    // 1. Warp 0 normalizes + RoPEs K[kvh] and stores K[kvh, pos] & V[kvh, pos] into cache
    if (wid == 0u) {
        uint32_t kb = 1024u + kvh * 128u;
        uint32_t vb = 1536u + kvh * 128u;
        float2 ka = __ldg((const float2*)(qkv + kb + d0));
        float2 kb2 = __ldg((const float2*)(qkv + kb + d2));
        float kss = lf_warp_sum(ka.x*ka.x + ka.y*ka.y + kb2.x*kb2.x + kb2.y*kb2.y);
        float ksc = rsqrtf(kss * (1.f / 128.f) + a.f0);
        float2 kna = __ldg((const float2*)(kn + d0));
        float2 knb = __ldg((const float2*)(kn + d2));
        ka.x *= ksc * kna.x; ka.y *= ksc * kna.y;
        kb2.x *= ksc * knb.x; kb2.y *= ksc * knb.y;
        int64_t c_off2 = ((int64_t)kvh * max_dec + pos) * 64;
        k_cache2[c_off2 + lane]      = asr_pack_half2(ka.x * cs0.x - kb2.x * cs0.y, ka.y * cs1.x - kb2.y * cs1.y);
        k_cache2[c_off2 + 32 + lane] = asr_pack_half2(kb2.x * cs0.x + ka.x * cs0.y, kb2.y * cs1.x + ka.y * cs1.y);
        float2 va = __ldg((const float2*)(qkv + vb + d0));
        float2 vb2 = __ldg((const float2*)(qkv + vb + d2));
        v_cache2[c_off2 + lane]      = asr_pack_half2(va.x, va.y);
        v_cache2[c_off2 + 32 + lane] = asr_pack_half2(vb2.x, vb2.y);
    }
    __syncthreads();

    // 2. Warps 0..3 -> Q head (2*kvh), Warps 4..7 -> Q head (2*kvh + 1)
    uint32_t q_loc = wid >> 2; // 0 or 1
    uint32_t w4 = wid & 3u;    // 0..3
    uint32_t h = kvh * 2u + q_loc;
    uint32_t qb = h * 128u;
    float2 qa = __ldg((const float2*)(qkv + qb + d0));
    float2 qb2 = __ldg((const float2*)(qkv + qb + d2));
    float qss = lf_warp_sum(qa.x*qa.x + qa.y*qa.y + qb2.x*qb2.x + qb2.y*qb2.y);
    float qsc = rsqrtf(qss * (1.f / 128.f) + a.f0) * 0.0883883476f;
    float2 qna = __ldg((const float2*)(qn + d0));
    float2 qnb = __ldg((const float2*)(qn + d2));
    qa.x *= qsc * qna.x; qa.y *= qsc * qna.y;
    qb2.x *= qsc * qnb.x; qb2.y *= qsc * qnb.y;
    float rq0 = qa.x * cs0.x - qb2.x * cs0.y;
    float rq1 = qa.y * cs1.x - qb2.y * cs1.y;
    float rq2 = qb2.x * cs0.x + qa.x * cs0.y;
    float rq3 = qb2.y * cs1.x + qa.y * cs1.y;

    const uint32_t* kc2 = k_cache2 + (int64_t)kvh * max_dec * 64;
    const uint32_t* vc2 = v_cache2 + (int64_t)kvh * max_dec * 64;
    float m_cur = -FLT_MAX, l_cur = 0.f;
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
    for (uint32_t p = w4; p <= pos; p += 4u) {
        int64_t off2 = (int64_t)p * 64;
        float2 k0 = asr_unpack_half2(__ldg(kc2 + off2 + lane));
        float2 k1 = asr_unpack_half2(__ldg(kc2 + off2 + 32 + lane));
        float dot = lf_warp_sum(rq0 * k0.x + rq1 * k0.y + rq2 * k1.x + rq3 * k1.y);
        float m_new = fmaxf(m_cur, dot);
        float al = (m_cur > -1e30f) ? __expf(m_cur - m_new) : 0.f;
        float w = __expf(dot - m_new);
        l_cur = fmaf(l_cur, al, w);
        m_cur = m_new;
        float2 v0 = asr_unpack_half2(__ldg(vc2 + off2 + lane));
        float2 v1 = asr_unpack_half2(__ldg(vc2 + off2 + 32 + lane));
        o0 = fmaf(o0, al, w * v0.x);
        o1 = fmaf(o1, al, w * v0.y);
        o2 = fmaf(o2, al, w * v1.x);
        o3 = fmaf(o3, al, w * v1.y);
    }
    if (lane == 0u) { sh_m[q_loc][w4] = m_cur; sh_l[q_loc][w4] = l_cur; }
    sh_o[q_loc][w4][d0] = o0; sh_o[q_loc][w4][d0 + 1u] = o1;
    sh_o[q_loc][w4][d2] = o2; sh_o[q_loc][w4][d2 + 1u] = o3;
    __syncthreads();
    // Fused Q8_0 quant epilogue when `a.a1 != 0`: all 4 warps per Q head quantize their 32-elem block straight from sh_o!
    // (`b6` holds `[q8_codes, ..., ds_float2]` with `ds` at byte offset `a.a1`, eliminating separate `quant_q8` launch!)
    if (a.a1 != 0u) {
        float gm = fmaxf(fmaxf(sh_m[q_loc][0], sh_m[q_loc][1]), fmaxf(sh_m[q_loc][2], sh_m[q_loc][3]));
        float w0 = (sh_m[q_loc][0] > -1e30f) ? __expf(sh_m[q_loc][0] - gm) : 0.f;
        float w1 = (sh_m[q_loc][1] > -1e30f) ? __expf(sh_m[q_loc][1] - gm) : 0.f;
        float w2 = (sh_m[q_loc][2] > -1e30f) ? __expf(sh_m[q_loc][2] - gm) : 0.f;
        float w3 = (sh_m[q_loc][3] > -1e30f) ? __expf(sh_m[q_loc][3] - gm) : 0.f;
        float inv_l = 1.f / (sh_l[q_loc][0]*w0 + sh_l[q_loc][1]*w1 + sh_l[q_loc][2]*w2 + sh_l[q_loc][3]*w3);
        uint32_t dim = w4 * 32u + lane;
        float y = (sh_o[q_loc][0][dim]*w0 + sh_o[q_loc][1][dim]*w1 + sh_o[q_loc][2][dim]*w2 + sh_o[q_loc][3][dim]*w3) * inv_l;
        int32_t* q8_out = (int32_t*)a.b6;
        float2* ds_out = (float2*)(((uint8_t*)a.b6) + a.a1);
        asr_warp_quant_q8(y, (int)lane, (int)(h * 4u + w4), q8_out, ds_out);
    } else if (w4 == 0u) {
        float gm = fmaxf(fmaxf(sh_m[q_loc][0], sh_m[q_loc][1]), fmaxf(sh_m[q_loc][2], sh_m[q_loc][3]));
        float w0 = (sh_m[q_loc][0] > -1e30f) ? __expf(sh_m[q_loc][0] - gm) : 0.f;
        float w1 = (sh_m[q_loc][1] > -1e30f) ? __expf(sh_m[q_loc][1] - gm) : 0.f;
        float w2 = (sh_m[q_loc][2] > -1e30f) ? __expf(sh_m[q_loc][2] - gm) : 0.f;
        float w3 = (sh_m[q_loc][3] > -1e30f) ? __expf(sh_m[q_loc][3] - gm) : 0.f;
        float inv_l = 1.f / (sh_l[q_loc][0]*w0 + sh_l[q_loc][1]*w1 + sh_l[q_loc][2]*w2 + sh_l[q_loc][3]*w3);
        *(float2*)(out + qb + d0) = make_float2(
            (sh_o[q_loc][0][d0]*w0 + sh_o[q_loc][1][d0]*w1 + sh_o[q_loc][2][d0]*w2 + sh_o[q_loc][3][d0]*w3) * inv_l,
            (sh_o[q_loc][0][d0+1u]*w0 + sh_o[q_loc][1][d0+1u]*w1 + sh_o[q_loc][2][d0+1u]*w2 + sh_o[q_loc][3][d0+1u]*w3) * inv_l
        );
        *(float2*)(out + qb + d2) = make_float2(
            (sh_o[q_loc][0][d2]*w0 + sh_o[q_loc][1][d2]*w1 + sh_o[q_loc][2][d2]*w2 + sh_o[q_loc][3][d2]*w3) * inv_l,
            (sh_o[q_loc][0][d2+1u]*w0 + sh_o[q_loc][1][d2+1u]*w1 + sh_o[q_loc][2][d2+1u]*w2 + sh_o[q_loc][3][d2+1u]*w3) * inv_l
        );
    }
}

// Decoder Cross-Attention (8Q / 8KV, Dh=128, Q-RMSNorm, 16 warps/head + vectorized `uint2` half4 loads!).
// `grid = [8, 1, 1], block = [512, 1, 1]` (128 warps across 8 heads, 100% coalesced 256B loads!).
extern "C" __global__ __launch_bounds__(512, 2) void asr_cohere_dec_cross_attn(const __grid_constant__ AsrOpArgs a) {
    __shared__ float sh_m[16];
    __shared__ float sh_l[16];
    __shared__ float4 sh_o[16][32];
    __shared__ float sh_dots[512];
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t h = blockIdx.x;
    uint32_t T_enc = ((const uint32_t*)a.b4)[2];
    uint32_t qb4 = h * 32u;

    float4 qv = __ldg(((const float4*)a.b0) + qb4 + lane);
    float qss = lf_warp_sum(qv.x*qv.x + qv.y*qv.y + qv.z*qv.z + qv.w*qv.w);
    float qsc = rsqrtf(qss * (1.f / 128.f) + a.f0) * 0.0883883476f;
    float4 qn = __ldg(((const float4*)a.b1) + lane);
    qv.x *= qsc * qn.x; qv.y *= qsc * qn.y; qv.z *= qsc * qn.z; qv.w *= qsc * qn.w;

    const uint2* kc4 = ((const uint2*)a.b2) + (int64_t)h * T_enc * 32;
    const uint2* vc4 = ((const uint2*)a.b3) + (int64_t)h * T_enc * 32;
    float m_cur = -FLT_MAX, l_cur = 0.f;
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    for (uint32_t p = wid; p < T_enc; p += 16u) {
        int64_t off4 = (int64_t)p * 32 + lane;
        uint2 ku = __ldg(kc4 + off4);
        float2 k0 = asr_unpack_half2(ku.x), k1 = asr_unpack_half2(ku.y);
        float dot = lf_warp_sum(qv.x * k0.x + qv.y * k0.y + qv.z * k1.x + qv.w * k1.y);
        if (a.b6 != 0 && lane == 0u && p < 512u) sh_dots[p] = dot;
        float m_new = fmaxf(m_cur, dot);
        float al = (m_cur > -1e30f) ? __expf(m_cur - m_new) : 0.f;
        float w = __expf(dot - m_new);
        l_cur = fmaf(l_cur, al, w);
        m_cur = m_new;
        uint2 vu = __ldg(vc4 + off4);
        float2 v0 = asr_unpack_half2(vu.x), v1 = asr_unpack_half2(vu.y);
        o.x = fmaf(o.x, al, w * v0.x);
        o.y = fmaf(o.y, al, w * v0.y);
        o.z = fmaf(o.z, al, w * v1.x);
        o.w = fmaf(o.w, al, w * v1.y);
    }
    if (lane == 0u) { sh_m[wid] = m_cur; sh_l[wid] = l_cur; }
    sh_o[wid][lane] = o;
    __syncthreads();
    if (wid == 0u) {
        float gm = -FLT_MAX;
#pragma unroll
        for (int s = 0; s < 16; ++s) gm = fmaxf(gm, sh_m[s]);
        float lsum = 0.f;
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            float ws = (sh_m[s] > -1e30f) ? __expf(sh_m[s] - gm) : 0.f;
            lsum = fmaf(sh_l[s], ws, lsum);
            float4 os = sh_o[s][lane];
            acc.x = fmaf(os.x, ws, acc.x);
            acc.y = fmaf(os.y, ws, acc.y);
            acc.z = fmaf(os.z, ws, acc.z);
            acc.w = fmaf(os.w, ws, acc.w);
        }
        float inv_l = (lsum > 0.f) ? (1.f / lsum) : 0.f;
        float y0 = acc.x * inv_l, y1 = acc.y * inv_l, y2 = acc.z * inv_l, y3 = acc.w * inv_l;
        if (a.a1 != 0u) {
            // Fused 4-elem/lane Q8_0 quant (8 lanes = 32-elem block!): eliminates separate `quant_q8` launch!
            float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            float d = amax * (1.f / 127.f);
            float inv_d = (d > 0.f) ? (127.f / amax) : 0.f;
            int q0 = max(-127, min(127, __float2int_rn(y0 * inv_d)));
            int q1 = max(-127, min(127, __float2int_rn(y1 * inv_d)));
            int q2 = max(-127, min(127, __float2int_rn(y2 * inv_d)));
            int q3 = max(-127, min(127, __float2int_rn(y3 * inv_d)));
            uint32_t qpack = ((uint32_t)(uint8_t)(int8_t)q0)
                           | (((uint32_t)(uint8_t)(int8_t)q1) << 8)
                           | (((uint32_t)(uint8_t)(int8_t)q2) << 16)
                           | (((uint32_t)(uint8_t)(int8_t)q3) << 24);
            ((uint32_t*)a.b5)[qb4 + lane] = qpack;
            int s32 = q0 + q1 + q2 + q3;
            s32 += __shfl_xor_sync(0xffffffffu, s32, 4);
            s32 += __shfl_xor_sync(0xffffffffu, s32, 2);
            s32 += __shfl_xor_sync(0xffffffffu, s32, 1);
            if ((lane & 7u) == 0u) {
                float2* ds_out = (float2*)(((uint8_t*)a.b5) + a.a1);
                ds_out[h * 4u + (lane >> 3)] = make_float2(d, d * (float)s32);
            }
        } else {
            ((float4*)a.b5)[qb4 + lane] = make_float4(y0, y1, y2, y3);
        }
        if (a.b6 != 0 && lane == 0u) {
            sh_m[0] = gm;
            sh_l[0] = inv_l;
        }
    }
    if (a.b6 != 0) {
        __syncthreads();
        uint32_t pos = ((const uint32_t*)a.b4)[1];
        uint32_t stride = a.a0;
        float gm_all = sh_m[0];
        float inv_l_all = sh_l[0];
        float* dst = ((float*)a.b6) + (int64_t)(pos * 8u + h) * stride;
        for (uint32_t p = tid; p < T_enc && p < 512u; p += 512u) {
            float w = __expf(sh_dots[p] - gm_all) * inv_l_all;
            dst[p] = (a.a2 == 1u) ? w : (dst[p] + w);
        }
    }
}

// Decoder SwiGLU -> F32 + optional Q8_0 (`a1!=0`, float2(d, sum) in b3). `grid = [ceil(I/256), 1, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_cohere_dec_swiglu_q8(const __grid_constant__ AsrOpArgs a) {
    uint32_t I = a.a0;
    uint32_t wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint32_t g = blockIdx.x * 8u + wid;
    uint32_t i = g * 32u + lane;
    if (i < I) {
        const float* gu = (const float*)a.b0;
        float y = asr_silu(gu[i]) * gu[I + i];
        ((float*)a.b1)[i] = y;
        if (a.a1 != 0u) asr_warp_quant_q8(y, (int)lane, (int)g, (int32_t*)a.b2, (float2*)a.b3);
    }
}

// Decoder Quantize F32 -> Q8_0 (float2(d, sum) in b2). `grid = [ceil(D/256), 1, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_cohere_dec_quant_q8(const __grid_constant__ AsrOpArgs a) {
    uint32_t D = a.a0;
    uint32_t wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint32_t g = blockIdx.x * 8u + wid;
    uint32_t i = g * 32u + lane;
    if (i < D) asr_warp_quant_q8(((const float*)a.b0)[i], (int)lane, (int)g, (int32_t*)a.b1, (float2*)a.b2);
}

// Decoder Argmax over vocab (`float4` vectorized!), optionally advancing `state[0]=best, state[1]+=1` (`a1!=0`),
// writing chosen token logprob to `b2[a3]` (`a3!=0, a4==0`), or probing softmax probability of token `a4-1`
// into `b2[a3]` without modifying `b2[a2]` or `state` (`a4!=0`).
// `grid = [1, 1, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_cohere_dec_argmax(const __grid_constant__ AsrOpArgs a) {
    __shared__ float sm_v[8];
    __shared__ uint32_t sm_i[8];
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t V = a.a0;
    uint32_t V4 = V >> 2;
    const float4* l4 = (const float4*)a.b0;
    float best_v = -FLT_MAX;
    uint32_t best_i = 0u;
    for (uint32_t i4 = tid; i4 < V4; i4 += 256u) {
        float4 v = __ldg(l4 + i4);
        uint32_t b = i4 << 2;
        if (!isnan(v.x) && v.x > best_v) { best_v = v.x; best_i = b; }
        if (!isnan(v.y) && v.y > best_v) { best_v = v.y; best_i = b + 1u; }
        if (!isnan(v.z) && v.z > best_v) { best_v = v.z; best_i = b + 2u; }
        if (!isnan(v.w) && v.w > best_v) { best_v = v.w; best_i = b + 3u; }
    }
    const float* logits = (const float*)a.b0;
    for (uint32_t i = (V4 << 2) + tid; i < V; i += 256u) {
        float v = logits[i];
        if (!isnan(v) && v > best_v) { best_v = v; best_i = i; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        uint32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0u) { sm_v[wid] = best_v; sm_i[wid] = best_i; }
    __syncthreads();
    if (a.a3 == 0u && a.a4 == 0u) {
        if (tid == 0u) {
            float gv = sm_v[0]; uint32_t gi = sm_i[0];
            for (int s = 1; s < 8; ++s) {
                if (sm_v[s] > gv || (sm_v[s] == gv && sm_i[s] < gi)) { gv = sm_v[s]; gi = sm_i[s]; }
            }
            ((uint32_t*)a.b2)[a.a2] = gi;
            if (a.a1 != 0u) {
                uint32_t* st = (uint32_t*)a.b1;
                st[0] = gi;
                st[1] += 1u;
            }
        }
        return;
    }
    if (tid == 0u) {
        float gv = sm_v[0]; uint32_t gi = sm_i[0];
        for (int s = 1; s < 8; ++s) {
            if (sm_v[s] > gv || (sm_v[s] == gv && sm_i[s] < gi)) { gv = sm_v[s]; gi = sm_i[s]; }
        }
        sm_v[0] = gv;
        sm_i[0] = gi;
    }
    __syncthreads();
    float gv = sm_v[0];
    uint32_t gi = sm_i[0];
    float se = 0.0f;
    for (uint32_t i4 = tid; i4 < V4; i4 += 256u) {
        float4 v = __ldg(l4 + i4);
        if (!isnan(v.x)) se += expf(v.x - gv);
        if (!isnan(v.y)) se += expf(v.y - gv);
        if (!isnan(v.z)) se += expf(v.z - gv);
        if (!isnan(v.w)) se += expf(v.w - gv);
    }
    for (uint32_t i = (V4 << 2) + tid; i < V; i += 256u) {
        float v = logits[i];
        if (!isnan(v)) se += expf(v - gv);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        se += __shfl_down_sync(0xffffffffu, se, off);
    }
    __syncthreads();
    if (lane == 0u) { sm_v[wid] = se; }
    __syncthreads();
    if (tid == 0u) {
        float total_se = 0.0f;
        for (int s = 0; s < 8; ++s) { total_se += sm_v[s]; }
        if (a.a4 != 0u) {
            uint32_t pid = a.a4 - 1u;
            float prob = (pid < V && total_se > 0.0f) ? (expf(logits[pid] - gv) / total_se) : 0.0f;
            ((uint32_t*)a.b2)[a.a3] = __float_as_uint(prob);
        } else {
            ((uint32_t*)a.b2)[a.a2] = gi;
            if (a.a3 != 0u) {
                float lp = (total_se > 0.0f) ? -logf(total_se) : 0.0f;
                ((uint32_t*)a.b2)[a.a3] = __float_as_uint(lp);
            }
            if (a.a1 != 0u) {
                uint32_t* st = (uint32_t*)a.b1;
                st[0] = gi;
                st[1] += 1u;
            }
        }
    }
}

// ============================================================================
// 4. Cohere Transcribe 2.0 Decoder 2-Row/Warp Streaming GEMVs (`L2::256B`, All 6 Formats!)
//    `grid = [ceil(N / 8), 1, 1], block = [128, 1, 1]` (4 warps x 2 rows = 8 rows/CTA).
// ============================================================================

extern "C" __global__ __launch_bounds__(128, 6) void asr_dec_gemv_f16(const __grid_constant__ AsrOpArgs a) {
    uint32_t wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint32_t row0 = (blockIdx.x * 4u + wid) * 2u;
    uint32_t N = a.a0, K = a.a1;
    if (row0 >= N) return;
    bool has1 = (row0 + 1u < N);
    uint32_t k8 = K >> 3;
    const uint4* w0 = ((const uint4*)a.b0) + (int64_t)row0 * k8;
    const uint4* w1 = has1 ? (w0 + k8) : w0;
    const float4* x4 = (const float4*)a.b1;
    float acc0 = 0.f, acc1 = 0.f;
    for (uint32_t i = lane; i < k8; i += 32u) {
        float4 xa = __ldg(x4 + i * 2u + 0u);
        float4 xb = __ldg(x4 + i * 2u + 1u);
        uint4 u0 = asr_ldcs_l2_256_u4(w0 + i);
        float2 f0 = asr_unpack_half2(u0.x), f1 = asr_unpack_half2(u0.y);
        float2 f2 = asr_unpack_half2(u0.z), f3 = asr_unpack_half2(u0.w);
        acc0 = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w, acc0))));
        acc0 = fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, acc0))));
        if (has1) {
            uint4 u1 = asr_ldcs_l2_256_u4(w1 + i);
            float2 g0 = asr_unpack_half2(u1.x), g1 = asr_unpack_half2(u1.y);
            float2 g2 = asr_unpack_half2(u1.z), g3 = asr_unpack_half2(u1.w);
            acc1 = fmaf(g0.x, xa.x, fmaf(g0.y, xa.y, fmaf(g1.x, xa.z, fmaf(g1.y, xa.w, acc1))));
            acc1 = fmaf(g2.x, xb.x, fmaf(g2.y, xb.y, fmaf(g3.x, xb.z, fmaf(g3.y, xb.w, acc1))));
        }
    }
    acc0 = lf_warp_sum(acc0);
    if (lane == 0u) {
        if (a.b3 != 0ull) acc0 += __ldg(((const float*)a.b3) + row0);
        ((float*)a.b2)[row0] = acc0;
    }
    if (has1) {
        acc1 = lf_warp_sum(acc1);
        if (lane == 0u) {
            if (a.b3 != 0ull) acc1 += __ldg(((const float*)a.b3) + row0 + 1u);
            ((float*)a.b2)[row0 + 1u] = acc1;
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void asr_dec_gemv_bf16(const __grid_constant__ AsrOpArgs a) {
    uint32_t wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint32_t row0 = (blockIdx.x * 4u + wid) * 2u;
    uint32_t N = a.a0, K = a.a1;
    if (row0 >= N) return;
    bool has1 = (row0 + 1u < N);
    uint32_t k8 = K >> 3;
    const uint4* w0 = ((const uint4*)a.b0) + (int64_t)row0 * k8;
    const uint4* w1 = has1 ? (w0 + k8) : w0;
    const float4* x4 = (const float4*)a.b1;
    float acc0 = 0.f, acc1 = 0.f;
    for (uint32_t i = lane; i < k8; i += 32u) {
        float4 xa = __ldg(x4 + i * 2u + 0u);
        float4 xb = __ldg(x4 + i * 2u + 1u);
        uint4 u0 = asr_ldcs_l2_256_u4(w0 + i);
        acc0 = fmaf(__uint_as_float((u0.x & 0xFFFFu) << 16), xa.x, fmaf(__uint_as_float(u0.x & 0xFFFF0000u), xa.y, acc0));
        acc0 = fmaf(__uint_as_float((u0.y & 0xFFFFu) << 16), xa.z, fmaf(__uint_as_float(u0.y & 0xFFFF0000u), xa.w, acc0));
        acc0 = fmaf(__uint_as_float((u0.z & 0xFFFFu) << 16), xb.x, fmaf(__uint_as_float(u0.z & 0xFFFF0000u), xb.y, acc0));
        acc0 = fmaf(__uint_as_float((u0.w & 0xFFFFu) << 16), xb.z, fmaf(__uint_as_float(u0.w & 0xFFFF0000u), xb.w, acc0));
        if (has1) {
            uint4 u1 = asr_ldcs_l2_256_u4(w1 + i);
            acc1 = fmaf(__uint_as_float((u1.x & 0xFFFFu) << 16), xa.x, fmaf(__uint_as_float(u1.x & 0xFFFF0000u), xa.y, acc1));
            acc1 = fmaf(__uint_as_float((u1.y & 0xFFFFu) << 16), xa.z, fmaf(__uint_as_float(u1.y & 0xFFFF0000u), xa.w, acc1));
            acc1 = fmaf(__uint_as_float((u1.z & 0xFFFFu) << 16), xb.x, fmaf(__uint_as_float(u1.z & 0xFFFF0000u), xb.y, acc1));
            acc1 = fmaf(__uint_as_float((u1.w & 0xFFFFu) << 16), xb.z, fmaf(__uint_as_float(u1.w & 0xFFFF0000u), xb.w, acc1));
        }
    }
    acc0 = lf_warp_sum(acc0);
    if (lane == 0u) {
        if (a.b3 != 0ull) acc0 += __ldg(((const float*)a.b3) + row0);
        ((float*)a.b2)[row0] = acc0;
    }
    if (has1) {
        acc1 = lf_warp_sum(acc1);
        if (lane == 0u) {
            if (a.b3 != 0ull) acc1 += __ldg(((const float*)a.b3) + row0 + 1u);
            ((float*)a.b2)[row0 + 1u] = acc1;
        }
    }
}

// Q8_0 `__dp4a` GEMV: b0=w_codes [N, K] i8, b1=w_params [N, K/32] f16, b2=x_q8 [K] i8, b3=x_ds [K/32] float2(d,sum), b4=y [N] f32, b5=opt bias [N] f32.
extern "C" __global__ __launch_bounds__(128, 6) void asr_dec_gemv_q8_0(const __grid_constant__ AsrOpArgs a) {
    uint32_t wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint32_t row0 = (blockIdx.x * 4u + wid) * 2u;
    uint32_t N = a.a0, nb = a.a1;
    if (row0 >= N) return;
    bool has1 = (row0 + 1u < N);
    const uint4* c0 = ((const uint4*)a.b0) + (int64_t)row0 * nb * 2;
    const uint16_t* s0 = ((const uint16_t*)a.b1) + (int64_t)row0 * nb;
    const uint4* c1 = has1 ? (c0 + (int64_t)nb * 2) : c0;
    const uint16_t* s1 = has1 ? (s0 + nb) : s0;
    const int4* xq4 = (const int4*)a.b2;
    const float2* xds = (const float2*)a.b3;
    float acc0 = 0.f, acc1 = 0.f;
    for (uint32_t b = lane; b < nb; b += 32u) {
        int4 xlo = __ldg(xq4 + b * 2u + 0u);
        int4 xhi = __ldg(xq4 + b * 2u + 1u);
        float dx = __ldg(xds + b).x;
        uint4 v0a = asr_ldcs_l2_256_u4(c0 + b * 2u + 0u);
        uint4 v0b = asr_ldcs_l2_256_u4(c0 + b * 2u + 1u);
        float d0 = __half2float(__ushort_as_half(__ldcs(s0 + b)));
        int id0 = __dp4a((int)v0a.x, xlo.x, __dp4a((int)v0a.y, xlo.y, __dp4a((int)v0a.z, xlo.z, __dp4a((int)v0a.w, xlo.w, 0))));
        id0     = __dp4a((int)v0b.x, xhi.x, __dp4a((int)v0b.y, xhi.y, __dp4a((int)v0b.z, xhi.z, __dp4a((int)v0b.w, xhi.w, id0))));
        acc0 = fmaf(d0 * dx, (float)id0, acc0);
        if (has1) {
            uint4 v1a = asr_ldcs_l2_256_u4(c1 + b * 2u + 0u);
            uint4 v1b = asr_ldcs_l2_256_u4(c1 + b * 2u + 1u);
            float d1 = __half2float(__ushort_as_half(__ldcs(s1 + b)));
            int id1 = __dp4a((int)v1a.x, xlo.x, __dp4a((int)v1a.y, xlo.y, __dp4a((int)v1a.z, xlo.z, __dp4a((int)v1a.w, xlo.w, 0))));
            id1     = __dp4a((int)v1b.x, xhi.x, __dp4a((int)v1b.y, xhi.y, __dp4a((int)v1b.z, xhi.z, __dp4a((int)v1b.w, xhi.w, id1))));
            acc1 = fmaf(d1 * dx, (float)id1, acc1);
        }
    }
    acc0 = lf_warp_sum(acc0);
    if (lane == 0u) {
        if (a.b5 != 0ull) acc0 += __ldg(((const float*)a.b5) + row0);
        ((float*)a.b4)[row0] = acc0;
    }
    if (has1) {
        acc1 = lf_warp_sum(acc1);
        if (lane == 0u) {
            if (a.b5 != 0ull) acc1 += __ldg(((const float*)a.b5) + row0 + 1u);
            ((float*)a.b4)[row0 + 1u] = acc1;
        }
    }
}

// Pure `__dp4a` Q4_0 / Q4_1 2-Row/Warp Streaming GEMV (`ZERO` per-weight I2F!):
// b0=codes [N, nb, 16B], b1=params, b2=x_q8 [K] i8, b3=x_ds [nb] float2(d,sum), b4=y [N] f32, b5=opt bias [N] f32.
template <bool IS_Q4_1>
LF_DEV void asr_dec_gemv_q4_impl(const AsrOpArgs& a) {
    uint32_t wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint32_t row0 = (blockIdx.x * 4u + wid) * 2u;
    uint32_t N = a.a0, nb = a.a1;
    if (row0 >= N) return;
    bool has1 = (row0 + 1u < N);
    const int4* xq4 = (const int4*)a.b2;
    const float2* xds = (const float2*)a.b3;
    const uint4* c0 = ((const uint4*)a.b0) + (int64_t)row0 * nb;
    const uint4* c1 = has1 ? (c0 + nb) : c0;
    const uint16_t* s0_16 = ((const uint16_t*)a.b1) + (int64_t)row0 * nb;
    const uint16_t* s1_16 = has1 ? (s0_16 + nb) : s0_16;
    const uint32_t* p0_32 = ((const uint32_t*)a.b1) + (int64_t)row0 * nb;
    const uint32_t* p1_32 = has1 ? (p0_32 + nb) : p0_32;

    float acc0 = 0.f, acc1 = 0.f;
    for (uint32_t b = lane; b < nb; b += 32u) {
        int4 xlo = __ldg(xq4 + b * 2u + 0u);
        int4 xhi = __ldg(xq4 + b * 2u + 1u);
        float2 ds = __ldg(xds + b);
        auto dp4_q4 = [&](uint4 q) -> int {
            int id = __dp4a((int)(q.x & 0x0F0F0F0Fu), xlo.x,
                     __dp4a((int)(q.y & 0x0F0F0F0Fu), xlo.y,
                     __dp4a((int)(q.z & 0x0F0F0F0Fu), xlo.z,
                     __dp4a((int)(q.w & 0x0F0F0F0Fu), xlo.w, 0))));
            return   __dp4a((int)((q.x >> 4) & 0x0F0F0F0Fu), xhi.x,
                     __dp4a((int)((q.y >> 4) & 0x0F0F0F0Fu), xhi.y,
                     __dp4a((int)((q.z >> 4) & 0x0F0F0F0Fu), xhi.z,
                     __dp4a((int)((q.w >> 4) & 0x0F0F0F0Fu), xhi.w, id))));
        };
        uint4 q0 = asr_ldcs_l2_256_u4(c0 + b);
        int id0 = dp4_q4(q0);
        if constexpr (IS_Q4_1) {
            float2 dm0 = asr_unpack_half2(__ldcs(p0_32 + b));
            acc0 = fmaf(dm0.x * ds.x, (float)id0, fmaf(dm0.y, ds.y, acc0));
        } else {
            float d0 = __half2float(__ushort_as_half(__ldcs(s0_16 + b)));
            acc0 = fmaf(d0, fmaf(ds.x, (float)id0, -8.f * ds.y), acc0);
        }
        if (has1) {
            uint4 q1 = asr_ldcs_l2_256_u4(c1 + b);
            int id1 = dp4_q4(q1);
            if constexpr (IS_Q4_1) {
                float2 dm1 = asr_unpack_half2(__ldcs(p1_32 + b));
                acc1 = fmaf(dm1.x * ds.x, (float)id1, fmaf(dm1.y, ds.y, acc1));
            } else {
                float d1 = __half2float(__ushort_as_half(__ldcs(s1_16 + b)));
                acc1 = fmaf(d1, fmaf(ds.x, (float)id1, -8.f * ds.y), acc1);
            }
        }
    }
    acc0 = lf_warp_sum(acc0);
    if (lane == 0u) {
        if (a.b5 != 0ull) acc0 += __ldg(((const float*)a.b5) + row0);
        ((float*)a.b4)[row0] = acc0;
    }
    if (has1) {
        acc1 = lf_warp_sum(acc1);
        if (lane == 0u) {
            if (a.b5 != 0ull) acc1 += __ldg(((const float*)a.b5) + row0 + 1u);
            ((float*)a.b4)[row0 + 1u] = acc1;
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void asr_dec_gemv_q4_0(const __grid_constant__ AsrOpArgs a) { asr_dec_gemv_q4_impl<false>(a); }
extern "C" __global__ __launch_bounds__(128, 6) void asr_dec_gemv_q4_1(const __grid_constant__ AsrOpArgs a) { asr_dec_gemv_q4_impl<true>(a); }

// Pure `__dp4a` Q5_0 2-Row/Warp Streaming GEMV (no-carry bit-scatter multiply `0x00204081u`!):
// b0=codes [N, nb, 16B], b1=params [N, nb, 6B], b2=x_q8 [K] i8, b3=x_ds [nb] float2(d,sum), b4=y [N] f32, b5=opt bias [N] f32.
extern "C" __global__ __launch_bounds__(128, 6) void asr_dec_gemv_q5_0(const __grid_constant__ AsrOpArgs a) {
    uint32_t wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint32_t row0 = (blockIdx.x * 4u + wid) * 2u;
    uint32_t N = a.a0, nb = a.a1;
    if (row0 >= N) return;
    bool has1 = (row0 + 1u < N);
    const int4* xq4 = (const int4*)a.b2;
    const float2* xds = (const float2*)a.b3;
    const uint4* c0 = ((const uint4*)a.b0) + (int64_t)row0 * nb;
    const uint4* c1 = has1 ? (c0 + nb) : c0;
    const uint16_t* p0 = ((const uint16_t*)a.b1) + (int64_t)row0 * nb * 3;
    const uint16_t* p1 = has1 ? (p0 + (int64_t)nb * 3) : p0;

    auto hi4_b = [](uint32_t qh, int sh) -> uint32_t {
        return ((((qh >> sh) & 0xFu) * 0x00204081u) & 0x01010101u) << 4;
    };
    float acc0 = 0.f, acc1 = 0.f;
    for (uint32_t b = lane; b < nb; b += 32u) {
        int4 xlo = __ldg(xq4 + b * 2u + 0u);
        int4 xhi = __ldg(xq4 + b * 2u + 1u);
        float2 ds = __ldg(xds + b);
        auto dp4_q5 = [&](uint4 q, uint32_t qh) -> int {
            int id = __dp4a((int)((q.x & 0x0F0F0F0Fu) | hi4_b(qh, 0)),  xlo.x,
                     __dp4a((int)((q.y & 0x0F0F0F0Fu) | hi4_b(qh, 4)),  xlo.y,
                     __dp4a((int)((q.z & 0x0F0F0F0Fu) | hi4_b(qh, 8)),  xlo.z,
                     __dp4a((int)((q.w & 0x0F0F0F0Fu) | hi4_b(qh, 12)), xlo.w, 0))));
            return   __dp4a((int)(((q.x >> 4) & 0x0F0F0F0Fu) | hi4_b(qh, 16)), xhi.x,
                     __dp4a((int)(((q.y >> 4) & 0x0F0F0F0Fu) | hi4_b(qh, 20)), xhi.y,
                     __dp4a((int)(((q.z >> 4) & 0x0F0F0F0Fu) | hi4_b(qh, 24)), xhi.z,
                     __dp4a((int)(((q.w >> 4) & 0x0F0F0F0Fu) | hi4_b(qh, 28)), xhi.w, id))));
        };
        uint4 q0 = asr_ldcs_l2_256_u4(c0 + b);
        float d0 = __half2float(__ushort_as_half(__ldcs(p0 + b * 3u)));
        uint32_t qh0 = (uint32_t)__ldcs(p0 + b * 3u + 1u) | ((uint32_t)__ldcs(p0 + b * 3u + 2u) << 16);
        acc0 = fmaf(d0, fmaf(ds.x, (float)dp4_q5(q0, qh0), -16.f * ds.y), acc0);
        if (has1) {
            uint4 q1 = asr_ldcs_l2_256_u4(c1 + b);
            float d1 = __half2float(__ushort_as_half(__ldcs(p1 + b * 3u)));
            uint32_t qh1 = (uint32_t)__ldcs(p1 + b * 3u + 1u) | ((uint32_t)__ldcs(p1 + b * 3u + 2u) << 16);
            acc1 = fmaf(d1, fmaf(ds.x, (float)dp4_q5(q1, qh1), -16.f * ds.y), acc1);
        }
    }
    acc0 = lf_warp_sum(acc0);
    if (lane == 0u) {
        if (a.b5 != 0ull) acc0 += __ldg(((const float*)a.b5) + row0);
        ((float*)a.b4)[row0] = acc0;
    }
    if (has1) {
        acc1 = lf_warp_sum(acc1);
        if (lane == 0u) {
            if (a.b5 != 0ull) acc1 += __ldg(((const float*)a.b5) + row0 + 1u);
            ((float*)a.b4)[row0 + 1u] = acc1;
        }
    }
}

// ============================================================================
// 5. NVIDIA Nemotron 3.5 ASR Streaming 0.6B Kernels (`asr_nem_*`)
// ============================================================================

// Causal Subsampler Conv2D layer 0 (left_pad=2 on BOTH T and F, ReLU!).
// `grid = [T1, F1, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_nem_sub_conv0(const __grid_constant__ AsrOpArgs a) {
    __shared__ float patch[9];
    uint32_t tid = threadIdx.x;
    uint32_t t1 = blockIdx.x, f1 = blockIdx.y;
    uint32_t T0 = a.a0, F0 = a.a1, T1 = a.a2, F1 = a.a3;
    const float* mel = (const float*)a.b0;
    if (tid < 9u) {
        int kt = (int)(tid / 3u) - 2;
        int kf = (int)(tid % 3u) - 2;
        int it = (int)(t1 * 2u) + kt;
        int if_ = (int)(f1 * 2u) + kf;
        patch[tid] = (it >= 0 && it < (int)T0 && if_ >= 0 && if_ < (int)F0)
            ? __ldg(mel + (int64_t)it * F0 + if_) : 0.f;
    }
    __syncthreads();
    const float* w = ((const float*)a.b1) + (int64_t)tid * 9;
    float acc = __ldg(((const float*)a.b2) + tid);
#pragma unroll
    for (int k = 0; k < 9; ++k) acc = fmaf(__ldg(w + k), patch[k], acc);
    ((__half*)a.b3)[((int64_t)tid * T1 + t1) * F1 + f1] = __float2half(fmaxf(acc, 0.f));
}

// Causal Subsampler Depthwise Conv2D (left_pad=2 on T & F) -> [T_out * F_out, 256] F16.
// `grid = [T_out, F_out, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_nem_sub_dw(const __grid_constant__ AsrOpArgs a) {
    uint32_t c = threadIdx.x;
    uint32_t to = blockIdx.x, fo = blockIdx.y;
    uint32_t Ti = a.a0, Fi = a.a1, Fo = a.a3;
    const __half* in_h = (const __half*)a.b0;
    const float* dw = ((const float*)a.b1) + (int64_t)c * 9;
    float acc = __ldg(((const float*)a.b2) + c);
#pragma unroll
    for (int kt = 0; kt < 3; ++kt) {
        int it = (int)(to * 2u) + kt - 2;
        if (it >= 0 && it < (int)Ti) {
            int64_t row = ((int64_t)c * Ti + it) * Fi;
#pragma unroll
            for (int kf = 0; kf < 3; ++kf) {
                int if_ = (int)(fo * 2u) + kf - 2;
                if (if_ >= 0 && if_ < (int)Fi) {
                    acc = fmaf(__ldg(dw + kt * 3 + kf), __half2float(__ldg(in_h + row + if_)), acc);
                }
            }
        }
    }
    ((__half*)a.b3)[((int64_t)to * Fo + fo) * 256 + c] = __float2half(acc);
}

// Subsampler Pointwise Bias + ReLU + Layout Transpose (`a4==0`: [256, To, Fo], `a4==1`: [To, 256*Fo]).
// `grid = [T_out, F_out, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_nem_sub_bias_relu(const __grid_constant__ AsrOpArgs a) {
    uint32_t c = threadIdx.x;
    uint32_t to = blockIdx.x, fo = blockIdx.y;
    uint32_t To = a.a2, Fo = a.a3;
    float v = __half2float(((const __half*)a.b0)[((int64_t)to * Fo + fo) * 256 + c]) + __ldg(((const float*)a.b1) + c);
    __half y = __float2half(fmaxf(v, 0.f));
    __half* out_h = (__half*)a.b2;
    if (a.a4 == 0u) out_h[((int64_t)c * To + to) * Fo + fo] = y;
    else            out_h[(int64_t)to * (256u * Fo) + (int64_t)c * Fo + fo] = y;
}

// LayerNorm F32 -> F16 (or in-place F32 when `a3!=0`), with optional fused `h += f1 * res_f16` (`a1!=0`).
// `grid = [T, 1, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_nem_layernorm_f16(const __grid_constant__ AsrOpArgs a) {
    __shared__ float sm_s[8];
    __shared__ float sm_sq[8];
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t t = blockIdx.x, D = a.a0;
    float* x = ((float*)a.b0) + (int64_t)t * D;
    const float* w = (const float*)a.b1;
    const float* b = (const float*)a.b2;
    float s = 0.f, sq = 0.f;
    if (a.a1 != 0u) {
        const __half* rh = ((const __half*)a.b4) + (int64_t)t * D;
        for (uint32_t i = tid; i < D; i += 256u) {
            float v = x[i] + a.f1 * __half2float(rh[i]);
            x[i] = v;
            s += v;
            sq = fmaf(v, v, sq);
        }
    } else {
        for (uint32_t i = tid; i < D; i += 256u) {
            float v = x[i];
            s += v;
            sq = fmaf(v, v, sq);
        }
    }
    s = lf_warp_sum(s);
    sq = lf_warp_sum(sq);
    if (lane == 0u) { sm_s[wid] = s; sm_sq[wid] = sq; }
    __syncthreads();
    float mean = ((sm_s[0]+sm_s[1]) + (sm_s[2]+sm_s[3]) + (sm_s[4]+sm_s[5]) + (sm_s[6]+sm_s[7])) / (float)D;
    float var  = ((sm_sq[0]+sm_sq[1]) + (sm_sq[2]+sm_sq[3]) + (sm_sq[4]+sm_sq[5]) + (sm_sq[6]+sm_sq[7])) / (float)D - mean * mean;
    float inv_std = rsqrtf(fmaxf(var, 0.f) + a.f0);
    if (a.a3 != 0u) {
        for (uint32_t i = tid; i < D; i += 256u) x[i] = (x[i] - mean) * inv_std * __ldg(w + i) + __ldg(b + i);
    } else {
        __half* out_h = ((__half*)a.b3) + (int64_t)t * D;
        for (uint32_t i = tid; i < D; i += 256u) out_h[i] = __float2half((x[i] - mean) * inv_std * __ldg(w + i) + __ldg(b + i));
    }
}

// In-place SiLU on [T, I] F16. `grid = [ceil(I/256), T, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_nem_silu_f16(const __grid_constant__ AsrOpArgs a) {
    uint32_t i = blockIdx.x * 256u + threadIdx.x;
    uint32_t t = blockIdx.y, I = a.a0;
    if (i < I) {
        __half* xh = ((__half*)a.b0) + (int64_t)t * I;
        xh[i] = __float2half(asr_silu(__half2float(xh[i])));
    }
}

// Causal Conformer Conv: GLU(pw1_out) -> Causal Depthwise Conv1D (k=9, left_pad=8) -> F32.
// `grid = [D, 1, 1], block = [256, 1, 1]` (supports `T <= 512`).
extern "C" __global__ __launch_bounds__(256, 4) void asr_nem_conv_glu_causal(const __grid_constant__ AsrOpArgs a) {
    __shared__ float sh_glu[520];
    uint32_t tid = threadIdx.x;
    uint32_t c = blockIdx.x, T = a.a0, D = a.a1;
    const __half* pw1 = (const __half*)a.b0;
    if (tid < 8u) sh_glu[tid] = 0.f;
    for (uint32_t t = tid; t < T; t += 256u) {
        float va = __half2float(pw1[(int64_t)t * (2u * D) + c]);
        float vb = __half2float(pw1[(int64_t)t * (2u * D) + D + c]);
        sh_glu[8u + t] = va / (1.f + __expf(-vb));
    }
    __syncthreads();
    const float* w = ((const float*)a.b1) + (int64_t)c * 9;
    float w0=w[0], w1=w[1], w2=w[2], w3=w[3], w4=w[4], w5=w[5], w6=w[6], w7=w[7], w8=w[8];
    float* out = (float*)a.b2;
    for (uint32_t t = tid; t < T; t += 256u) {
        float s = 0.f;
        s = fmaf(w0, sh_glu[t + 0u], s);
        s = fmaf(w1, sh_glu[t + 1u], s);
        s = fmaf(w2, sh_glu[t + 2u], s);
        s = fmaf(w3, sh_glu[t + 3u], s);
        s = fmaf(w4, sh_glu[t + 4u], s);
        s = fmaf(w5, sh_glu[t + 5u], s);
        s = fmaf(w6, sh_glu[t + 6u], s);
        s = fmaf(w7, sh_glu[t + 7u], s);
        s = fmaf(w8, sh_glu[t + 8u], s);
        out[(int64_t)t * D + c] = s;
    }
}

// LayerNorm + SiLU: [T, D] F32 -> [T, D] F16. `grid = [T, 1, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_nem_ln_silu_f16(const __grid_constant__ AsrOpArgs a) {
    __shared__ float sm_s[8];
    __shared__ float sm_sq[8];
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t t = blockIdx.x, D = a.a0;
    const float* x = ((const float*)a.b0) + (int64_t)t * D;
    const float* w = (const float*)a.b1;
    const float* b = (const float*)a.b2;
    float s = 0.f, sq = 0.f;
    for (uint32_t i = tid; i < D; i += 256u) {
        float v = x[i];
        s += v;
        sq = fmaf(v, v, sq);
    }
    s = lf_warp_sum(s);
    sq = lf_warp_sum(sq);
    if (lane == 0u) { sm_s[wid] = s; sm_sq[wid] = sq; }
    __syncthreads();
    float mean = ((sm_s[0]+sm_s[1]) + (sm_s[2]+sm_s[3]) + (sm_s[4]+sm_s[5]) + (sm_s[6]+sm_s[7])) / (float)D;
    float var  = ((sm_sq[0]+sm_sq[1]) + (sm_sq[2]+sm_sq[3]) + (sm_sq[4]+sm_sq[5]) + (sm_sq[6]+sm_sq[7])) / (float)D - mean * mean;
    float inv_std = rsqrtf(fmaxf(var, 0.f) + a.f0);
    __half* out_h = ((__half*)a.b3) + (int64_t)t * D;
    for (uint32_t i = tid; i < D; i += 256u) {
        float ln = (x[i] - mean) * inv_std * __ldg(w + i) + __ldg(b + i);
        out_h[i] = __float2half(asr_silu(ln));
    }
}

// Transformer-XL Relative-Position Chunked Sliding-Window Attention (`Dh=128`, `H=8`).
// `grid = [T, H, 1], block = [128, 1, 1]` (4 warps split attended keys in parallel, coalesced 4-half loads!).
extern "C" __global__ __launch_bounds__(128, 6) void asr_nem_rel_attn(const __grid_constant__ AsrOpArgs a) {
    __shared__ float sh_m[4];
    __shared__ float sh_l[4];
    __shared__ float4 sh_o[4][32];
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t t = blockIdx.x, h = blockIdx.y;
    uint32_t T = a.a0, D = a.a1 * 128u, csz = a.a2, lchunks = a.a3, rel_center = a.a4;

    uint32_t q_chunk = t / csz;
    uint32_t kv_start = (q_chunk > lchunks) ? ((q_chunk - lchunks) * csz) : 0u;
    uint32_t kv_end = min(T, (q_chunk + 1u) * csz);

    uint32_t hb4 = (h * 128u) >> 2;
    uint32_t d4_stride = D >> 2;
    const uint2* qkv4 = (const uint2*)a.b0;
    const uint2* rel_k4 = (const uint2*)a.b1;
    const float4* bu4 = ((const float4*)a.b2) + hb4;
    const float4* bv4 = ((const float4*)a.b3) + hb4;

    auto ld_h4 = [](const uint2* p) -> float4 {
        uint2 u = __ldg(p);
        float2 lo = asr_unpack_half2(u.x);
        float2 hi = asr_unpack_half2(u.y);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    };

    float4 q4 = ld_h4(qkv4 + (int64_t)t * (3u * d4_stride) + hb4 + lane);
    float4 bu = __ldg(bu4 + lane);
    float4 bv = __ldg(bv4 + lane);
    float sc = a.f0;
    float4 qu = make_float4((q4.x + bu.x) * sc, (q4.y + bu.y) * sc, (q4.z + bu.z) * sc, (q4.w + bu.w) * sc);
    float4 qv = make_float4((q4.x + bv.x) * sc, (q4.y + bv.y) * sc, (q4.z + bv.z) * sc, (q4.w + bv.w) * sc);

    float m_cur = -FLT_MAX, l_cur = 0.f;
    float4 o4 = make_float4(0.f, 0.f, 0.f, 0.f);
    for (uint32_t p = kv_start + wid; p < kv_end; p += 4u) {
        float4 k4 = ld_h4(qkv4 + (int64_t)p * (3u * d4_stride) + d4_stride + hb4 + lane);
        float4 v4 = ld_h4(qkv4 + (int64_t)p * (3u * d4_stride) + 2u * d4_stride + hb4 + lane);
        uint32_t rel_idx = rel_center + p - t;
        float4 r4 = ld_h4(rel_k4 + (int64_t)rel_idx * d4_stride + hb4 + lane);
        float score = qu.x*k4.x + qu.y*k4.y + qu.z*k4.z + qu.w*k4.w
                    + qv.x*r4.x + qv.y*r4.y + qv.z*r4.z + qv.w*r4.w;
        score = lf_warp_sum(score);
        float m_new = fmaxf(m_cur, score);
        float al = (m_cur > -1e30f) ? __expf(m_cur - m_new) : 0.f;
        float w = __expf(score - m_new);
        l_cur = fmaf(l_cur, al, w);
        m_cur = m_new;
        o4.x = fmaf(o4.x, al, w * v4.x);
        o4.y = fmaf(o4.y, al, w * v4.y);
        o4.z = fmaf(o4.z, al, w * v4.z);
        o4.w = fmaf(o4.w, al, w * v4.w);
    }
    if (lane == 0u) { sh_m[wid] = m_cur; sh_l[wid] = l_cur; }
    sh_o[wid][lane] = o4;
    __syncthreads();
    if (wid == 0u) {
        float gm = fmaxf(fmaxf(sh_m[0], sh_m[1]), fmaxf(sh_m[2], sh_m[3]));
        float w0 = (sh_m[0] > -1e30f) ? __expf(sh_m[0] - gm) : 0.f;
        float w1 = (sh_m[1] > -1e30f) ? __expf(sh_m[1] - gm) : 0.f;
        float w2 = (sh_m[2] > -1e30f) ? __expf(sh_m[2] - gm) : 0.f;
        float w3 = (sh_m[3] > -1e30f) ? __expf(sh_m[3] - gm) : 0.f;
        float inv_l = 1.f / (sh_l[0]*w0 + sh_l[1]*w1 + sh_l[2]*w2 + sh_l[3]*w3);
        float4 a0 = sh_o[0][lane], a1 = sh_o[1][lane], a2 = sh_o[2][lane], a3 = sh_o[3][lane];
        float r0 = (a0.x*w0 + a1.x*w1 + a2.x*w2 + a3.x*w3) * inv_l;
        float r1 = (a0.y*w0 + a1.y*w1 + a2.y*w2 + a3.y*w3) * inv_l;
        float r2 = (a0.z*w0 + a1.z*w1 + a2.z*w2 + a3.z*w3) * inv_l;
        float r3 = (a0.w*w0 + a1.w*w1 + a2.w*w2 + a3.w*w3) * inv_l;
        ((uint2*)a.b4)[(int64_t)t * d4_stride + hb4 + lane] = make_uint2(asr_pack_half2(r0, r1), asr_pack_half2(r2, r3));
    }
}

// Add bias (+ optional ReLU if `a1!=0`) in-place on [T, D] F16. `grid = [ceil(D/256), T, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_nem_bias_relu_f16(const __grid_constant__ AsrOpArgs a) {
    uint32_t i = blockIdx.x * 256u + threadIdx.x;
    uint32_t t = blockIdx.y, D = a.a0;
    if (i < D) {
        __half* xh = ((__half*)a.b0) + (int64_t)t * D;
        float v = __half2float(xh[i]) + __ldg(((const float*)a.b1) + i);
        if (a.a1 != 0u) v = fmaxf(v, 0.f);
        xh[i] = __float2half(v);
    }
}

// Convert [T, D] F16 + bias F32 -> [T, D] F32. `grid = [ceil(D/256), T, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_nem_bias_f32(const __grid_constant__ AsrOpArgs a) {
    uint32_t i = blockIdx.x * 256u + threadIdx.x;
    uint32_t t = blockIdx.y, D = a.a0;
    if (i < D) {
        int64_t idx = (int64_t)t * D + i;
        ((float*)a.b2)[idx] = __half2float(((const __half*)a.b0)[idx]) + __ldg(((const float*)a.b1) + i);
    }
}

// Batched RNN-T Joint Head (F16 weight, K=1..8 frames):
// `grid = [ceil(V/8), 1, 1], block = [256, 1, 1]` (8 rows/CTA).
// b0=W [V, D] F16, b1=bias [V] F32, b2=enc_all [T_enc, D] F32, b3=dec_u [D] F32, b4=logits [K, V] F32, b5=state [4] u32.
extern "C" __global__ __launch_bounds__(256, 3) void asr_nem_joint_head_f16(const __grid_constant__ AsrOpArgs a) {
    __shared__ __align__(16) float sh_j[8][640];
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t V = a.a0, D = a.a1;
    uint32_t t0 = ((const uint32_t*)a.b5)[0];
    uint32_t K  = ((const uint32_t*)a.b5)[1];
    const float* enc_all = (const float*)a.b2;
    const float* dec_u = (const float*)a.b3;
    for (uint32_t k = 0u; k < K; ++k) {
        const float* enc_k = enc_all + (int64_t)(t0 + k) * D;
        for (uint32_t i = tid; i < D; i += 256u) sh_j[k][i] = fmaxf(enc_k[i] + dec_u[i], 0.f);
    }
    __syncthreads();
    uint32_t row = blockIdx.x * 8u + wid;
    if (row < V) {
        uint32_t d8 = D >> 3;
        const uint4* w8 = ((const uint4*)a.b0) + (int64_t)row * d8;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint32_t i = lane; i < d8; i += 32u) {
            uint4 u = asr_ldcs_l2_256_u4(w8 + i);
            float2 f0 = asr_unpack_half2(u.x), f1 = asr_unpack_half2(u.y);
            float2 f2 = asr_unpack_half2(u.z), f3 = asr_unpack_half2(u.w);
            for (uint32_t k = 0u; k < K; ++k) {
                float4 ja = ((const float4*)sh_j[k])[i * 2u + 0u];
                float4 jb = ((const float4*)sh_j[k])[i * 2u + 1u];
                acc[k] = fmaf(f0.x, ja.x, fmaf(f0.y, ja.y, fmaf(f1.x, ja.z, fmaf(f1.y, ja.w, acc[k]))));
                acc[k] = fmaf(f2.x, jb.x, fmaf(f2.y, jb.y, fmaf(f3.x, jb.z, fmaf(f3.y, jb.w, acc[k]))));
            }
        }
        float bias = __ldg(((const float*)a.b1) + row);
        float* logits = (float*)a.b4;
        for (uint32_t k = 0u; k < K; ++k) {
            float v = lf_warp_sum(acc[k]);
            if (lane == 0u) logits[(int64_t)k * V + row] = v + bias;
        }
    }
}

// Pure `__dp4a` Batched RNN-T Joint Head (Q4_1 weight, K=1..8 frames, 8 lanes/row = 32 rows/CTA, 5.7 KiB SMEM!):
// Quantizes `sh_j[K][640]` to `int8_t` + `float2(d,sum)` in SMEM -> 10x less ALU, 4x higher occupancy, 3.2x less DRAM!
// `grid = [ceil(V/32), 1, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_nem_joint_head_q4_1(const __grid_constant__ AsrOpArgs a) {
    __shared__ __align__(16) int8_t sh_jq[8][640];
    __shared__ float2 sh_jds[8][20];
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t V = a.a0, D = a.a1, nb = D >> 5; // nb = 20
    uint32_t t0 = ((const uint32_t*)a.b6)[0];
    uint32_t K  = ((const uint32_t*)a.b6)[1];
    const float* enc_all = (const float*)a.b3;
    const float* dec_u = (const float*)a.b4;
    for (uint32_t k = 0u; k < K; ++k) {
        const float* enc_k = enc_all + (int64_t)(t0 + k) * D;
        for (uint32_t b = wid; b < nb; b += 8u) {
            float v = fmaxf(enc_k[b * 32u + lane] + dec_u[b * 32u + lane], 0.f);
            float amax = lf_warp_max(v);
            float d = amax * (1.f / 127.f);
            float inv_d = (d > 0.f) ? (127.f / amax) : 0.f;
            int q_s = min(127, __float2int_rn(v * inv_d));
            sh_jq[k][b * 32u + lane] = (int8_t)q_s;
            int s32 = lf_warp_sum(q_s);
            if (lane == 0u) sh_jds[k][b] = make_float2(d, d * (float)s32);
        }
    }
    __syncthreads();
    uint32_t grp = tid >> 3;   // 0..31 -> 32 rows/CTA!
    uint32_t gl = tid & 7u;    // 0..7  -> 8 lanes/row (nb=20 -> 2..3 blocks/lane!)
    uint32_t row = blockIdx.x * 32u + grp;
    if (row < V) {
        const uint4* c0 = ((const uint4*)a.b0) + (int64_t)row * nb;
        const uint32_t* p0 = ((const uint32_t*)a.b1) + (int64_t)row * nb;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint32_t b = gl; b < nb; b += 8u) {
            uint4 q = asr_ldcs_l2_256_u4(c0 + b);
            float2 dm = asr_unpack_half2(__ldcs(p0 + b));
            int l0 = (int)(q.x & 0x0F0F0F0Fu), l1 = (int)(q.y & 0x0F0F0F0Fu);
            int l2 = (int)(q.z & 0x0F0F0F0Fu), l3 = (int)(q.w & 0x0F0F0F0Fu);
            int h0 = (int)((q.x >> 4) & 0x0F0F0F0Fu), h1 = (int)((q.y >> 4) & 0x0F0F0F0Fu);
            int h2 = (int)((q.z >> 4) & 0x0F0F0F0Fu), h3 = (int)((q.w >> 4) & 0x0F0F0F0Fu);
            for (uint32_t k = 0u; k < K; ++k) {
                const int4* jq4 = (const int4*)(sh_jq[k] + b * 32u);
                int4 xlo = jq4[0], xhi = jq4[1];
                float2 ds = sh_jds[k][b];
                int id = __dp4a(l0, xlo.x, __dp4a(l1, xlo.y, __dp4a(l2, xlo.z, __dp4a(l3, xlo.w, 0))));
                id     = __dp4a(h0, xhi.x, __dp4a(h1, xhi.y, __dp4a(h2, xhi.z, __dp4a(h3, xhi.w, id))));
                acc[k] = fmaf(dm.x * ds.x, (float)id, fmaf(dm.y, ds.y, acc[k]));
            }
        }
        float bias = __ldg(((const float*)a.b2) + row);
        float* logits = (float*)a.b5;
        for (uint32_t k = 0u; k < K; ++k) {
            float v = acc[k];
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (gl == 0u) logits[(int64_t)k * V + row] = v + bias;
        }
    }
}

// Batched Joint Argmax: [K, V] -> out_tok[0..K]. `grid = [8, 1, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_nem_joint_argmax(const __grid_constant__ AsrOpArgs a) {
    __shared__ float sm_v[8];
    __shared__ uint32_t sm_i[8];
    uint32_t k = blockIdx.x;
    uint32_t K = ((const uint32_t*)a.b2)[1];
    if (k >= K) return;
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t V = a.a0;
    const float* row = ((const float*)a.b0) + (int64_t)k * V;
    float best_v = -FLT_MAX;
    uint32_t best_i = 0u;
    for (uint32_t i = tid; i < V; i += 256u) {
        float v = row[i];
        if (!isnan(v) && v > best_v) { best_v = v; best_i = i; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        uint32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0u) { sm_v[wid] = best_v; sm_i[wid] = best_i; }
    __syncthreads();
    if (tid == 0u) {
        float gv = sm_v[0]; uint32_t gi = sm_i[0];
        for (int s = 1; s < 8; ++s) {
            if (sm_v[s] > gv || (sm_v[s] == gv && sm_i[s] < gi)) { gv = sm_v[s]; gi = sm_i[s]; }
        }
        ((uint32_t*)a.b1)[k] = gi;
    }
}

// LSTM Gates GEMV (F16 W_both [4*D, 2*D] -> gates [4*D] F32).
// `grid = [ceil(4*D/8), 1, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_nem_lstm_gates_f16(const __grid_constant__ AsrOpArgs a) {
    __shared__ __align__(16) float sh_ih[1280];
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t D = a.a0, N = a.a1;
    const float* h_prev = (const float*)a.b3;
    if (a.a2 != 0u) {
        uint32_t tok = ((const uint32_t*)a.b5)[0];
        const __half* emb = ((const __half*)a.b2) + (int64_t)tok * D;
        for (uint32_t i = tid; i < D; i += 256u) {
            sh_ih[i] = __half2float(emb[i]);
            sh_ih[D + i] = h_prev[i];
        }
    } else {
        const float* inp = (const float*)a.b2;
        for (uint32_t i = tid; i < D; i += 256u) {
            sh_ih[i] = inp[i];
            sh_ih[D + i] = h_prev[i];
        }
    }
    __syncthreads();
    uint32_t row = blockIdx.x * 8u + wid;
    if (row < N) {
        uint32_t k8 = (2u * D) >> 3;
        const uint4* w8 = ((const uint4*)a.b0) + (int64_t)row * k8;
        const float4* x4 = (const float4*)sh_ih;
        float acc = 0.f;
        for (uint32_t i = lane; i < k8; i += 32u) {
            uint4 u = asr_ldcs_l2_256_u4(w8 + i);
            float2 f0 = asr_unpack_half2(u.x), f1 = asr_unpack_half2(u.y);
            float2 f2 = asr_unpack_half2(u.z), f3 = asr_unpack_half2(u.w);
            float4 xa = x4[i * 2u + 0u], xb = x4[i * 2u + 1u];
            acc = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w, acc))));
            acc = fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, acc))));
        }
        acc = lf_warp_sum(acc);
        if (lane == 0u) ((float*)a.b4)[row] = acc + __ldg(((const float*)a.b1) + row);
    }
}

// Pure `__dp4a` LSTM Gates GEMV (Q4_1 W_both [4*D, 2*D] -> gates [4*D] F32, 1.6 KiB SMEM!).
// `grid = [ceil(4*D/16), 1, 1], block = [256, 1, 1]` (8 warps x 2 rows = 16 rows/CTA).
extern "C" __global__ __launch_bounds__(256, 4) void asr_nem_lstm_gates_q4_1(const __grid_constant__ AsrOpArgs a) {
    __shared__ __align__(16) int8_t sh_xq[1280];
    __shared__ float2 sh_xds[40];
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t D = a.a0, N = a.a1, nb = (2u * D) >> 5;
    const float* h_prev = (const float*)a.b4;
    if (a.a2 != 0u) {
        uint32_t tok = ((const uint32_t*)a.b6)[0];
        const __half* emb = ((const __half*)a.b3) + (int64_t)tok * D;
        for (uint32_t b = wid; b < nb; b += 8u) {
            uint32_t idx = b * 32u + lane;
            float v = (idx < D) ? __half2float(emb[idx]) : h_prev[idx - D];
            float amax = lf_warp_max(fabsf(v));
            float d = amax * (1.f / 127.f);
            float inv_d = (d > 0.f) ? (127.f / amax) : 0.f;
            int q_s = max(-127, min(127, __float2int_rn(v * inv_d)));
            sh_xq[idx] = (int8_t)q_s;
            int s32 = lf_warp_sum(q_s);
            if (lane == 0u) sh_xds[b] = make_float2(d, d * (float)s32);
        }
    } else {
        const float* inp = (const float*)a.b3;
        for (uint32_t b = wid; b < nb; b += 8u) {
            uint32_t idx = b * 32u + lane;
            float v = (idx < D) ? inp[idx] : h_prev[idx - D];
            float amax = lf_warp_max(fabsf(v));
            float d = amax * (1.f / 127.f);
            float inv_d = (d > 0.f) ? (127.f / amax) : 0.f;
            int q_s = max(-127, min(127, __float2int_rn(v * inv_d)));
            sh_xq[idx] = (int8_t)q_s;
            int s32 = lf_warp_sum(q_s);
            if (lane == 0u) sh_xds[b] = make_float2(d, d * (float)s32);
        }
    }
    __syncthreads();
    uint32_t row0 = (blockIdx.x * 8u + wid) * 2u;
    if (row0 >= N) return;
    bool has1 = (row0 + 1u < N);
    const uint4* c0 = ((const uint4*)a.b0) + (int64_t)row0 * nb;
    const uint32_t* p0 = ((const uint32_t*)a.b1) + (int64_t)row0 * nb;
    const uint4* c1 = has1 ? (c0 + nb) : c0;
    const uint32_t* p1 = has1 ? (p0 + nb) : p0;
    float acc0 = 0.f, acc1 = 0.f;
    for (uint32_t b = lane; b < nb; b += 32u) {
        const int4* xq4 = (const int4*)(sh_xq + b * 32u);
        int4 xlo = xq4[0], xhi = xq4[1];
        float2 ds = sh_xds[b];
        auto dp4_q4 = [&](uint4 q) -> int {
            int id = __dp4a((int)(q.x & 0x0F0F0F0Fu), xlo.x,
                     __dp4a((int)(q.y & 0x0F0F0F0Fu), xlo.y,
                     __dp4a((int)(q.z & 0x0F0F0F0Fu), xlo.z,
                     __dp4a((int)(q.w & 0x0F0F0F0Fu), xlo.w, 0))));
            return   __dp4a((int)((q.x >> 4) & 0x0F0F0F0Fu), xhi.x,
                     __dp4a((int)((q.y >> 4) & 0x0F0F0F0Fu), xhi.y,
                     __dp4a((int)((q.z >> 4) & 0x0F0F0F0Fu), xhi.z,
                     __dp4a((int)((q.w >> 4) & 0x0F0F0F0Fu), xhi.w, id))));
        };
        uint4 q0 = asr_ldcs_l2_256_u4(c0 + b);
        float2 dm0 = asr_unpack_half2(__ldcs(p0 + b));
        acc0 = fmaf(dm0.x * ds.x, (float)dp4_q4(q0), fmaf(dm0.y, ds.y, acc0));
        if (has1) {
            uint4 q1 = asr_ldcs_l2_256_u4(c1 + b);
            float2 dm1 = asr_unpack_half2(__ldcs(p1 + b));
            acc1 = fmaf(dm1.x * ds.x, (float)dp4_q4(q1), fmaf(dm1.y, ds.y, acc1));
        }
    }
    const float* bias = (const float*)a.b2;
    float* gates = (float*)a.b5;
    acc0 = lf_warp_sum(acc0);
    if (lane == 0u) gates[row0] = acc0 + __ldg(bias + row0);
    if (has1) {
        acc1 = lf_warp_sum(acc1);
        if (lane == 0u) gates[row0 + 1u] = acc1 + __ldg(bias + row0 + 1u);
    }
}

// LSTM State Update (i, f, g, o) -> h_new, c_new. `grid = [ceil(D/256), 1, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_nem_lstm_update(const __grid_constant__ AsrOpArgs a) {
    uint32_t j = blockIdx.x * 256u + threadIdx.x;
    uint32_t D = a.a0;
    if (j < D) {
        const float* g = (const float*)a.b0;
        float* h = (float*)a.b1;
        float* c = (float*)a.b2;
        float gi = 1.f / (1.f + __expf(-g[j]));
        float gf = 1.f / (1.f + __expf(-g[D + j]));
        float gg = tanhf(g[2u * D + j]);
        float go = 1.f / (1.f + __expf(-g[3u * D + j]));
        float c_new = fmaf(gf, c[j], gi * gg);
        c[j] = c_new;
        h[j] = go * tanhf(c_new);
    }
}

// Decoder Projector GEMV (F16 [D, D] + bias -> dec_out [D] F32). `grid = [ceil(D/8), 1, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_nem_dec_proj_f16(const __grid_constant__ AsrOpArgs a) {
    __shared__ __align__(16) float sh_h[640];
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t D = a.a0;
    const float* h_last = (const float*)a.b2;
    for (uint32_t i = tid; i < D; i += 256u) sh_h[i] = h_last[i];
    __syncthreads();
    uint32_t row = blockIdx.x * 8u + wid;
    if (row < D) {
        uint32_t d8 = D >> 3;
        const uint4* w8 = ((const uint4*)a.b0) + (int64_t)row * d8;
        const float4* h4 = (const float4*)sh_h;
        float acc = 0.f;
        for (uint32_t i = lane; i < d8; i += 32u) {
            uint4 u = asr_ldcs_l2_256_u4(w8 + i);
            float2 f0 = asr_unpack_half2(u.x), f1 = asr_unpack_half2(u.y);
            float2 f2 = asr_unpack_half2(u.z), f3 = asr_unpack_half2(u.w);
            float4 ha = h4[i * 2u + 0u], hb = h4[i * 2u + 1u];
            acc = fmaf(f0.x, ha.x, fmaf(f0.y, ha.y, fmaf(f1.x, ha.z, fmaf(f1.y, ha.w, acc))));
            acc = fmaf(f2.x, hb.x, fmaf(f2.y, hb.y, fmaf(f3.x, hb.z, fmaf(f3.y, hb.w, acc))));
        }
        acc = lf_warp_sum(acc);
        if (lane == 0u) ((float*)a.b3)[row] = acc + __ldg(((const float*)a.b1) + row);
    }
}

// ============================================================================
// 6. Mamba-2 SSM Single-Token Decode Step for `NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` (`nemo_speechlm`)
//    `grid = [H, 1, 1], block = [P, 1, 1]` (e.g. H=64, P=64, N_state=128, G=8).
//    Stages shared `B[g, 0..N]` and `C[g, 0..N]` into SMEM once per head (64x fewer global loads!).
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 6) void asr_nem_mamba2_step(const __grid_constant__ AsrOpArgs a) {
    __shared__ float s_b[256];
    __shared__ float s_c[256];
    uint32_t h = blockIdx.x;
    uint32_t p = threadIdx.x;
    uint32_t H = a.a0, P = a.a1, N = a.a2, G = a.a3;
    if (h >= H || N > 256u) return;
    uint32_t g = h / (H / G);
    const float* Bp = ((const float*)a.b1) + (int64_t)g * N;
    const float* Cp = ((const float*)a.b2) + (int64_t)g * N;
    for (uint32_t n = p; n < N; n += blockDim.x) {
        s_b[n] = __ldg(Bp + n);
        s_c[n] = __ldg(Cp + n);
    }
    __syncthreads();
    if (p >= P) return;

    const float* dt_a_d = (const float*)a.b3;
    float dt = __ldg(dt_a_d + h);
    float A  = __ldg(dt_a_d + H + h);
    float D_skip = __ldg(dt_a_d + 2u * H + h);
    float dA = expf(dt * A);
    float xp = ((const float*)a.b0)[(int64_t)h * P + p];
    float dt_xp = dt * xp;
    float* st = ((float*)a.b4) + ((int64_t)h * P + p) * N;
    float y = D_skip * xp;
    for (uint32_t n = 0u; n < N; ++n) {
        float s = fmaf(dA, st[n], s_b[n] * dt_xp);
        st[n] = s;
        y = fmaf(s, s_c[n], y);
    }
    ((float*)a.b5)[(int64_t)h * P + p] = y;
}

// ============================================================================
// 7. OpenAI Whisper Large v3 & Large v3 Turbo Kernels (`asr_whisp_*`)
// ============================================================================

LF_DEV float asr_gelu(float x) {
    // Clamped tanh argument avoids exp(2c) -> inf/inf = NaN on late Whisper v3 encoder layers!
    float c = fminf(fmaxf(0.7978845608f * (x + 0.044715f * x * x * x), -10.f), 10.f);
    return 0.5f * x * (1.f + tanhf(c));
}

// 1D im2col (k=3, pad=1, stride=a2) -> [T_out, 3*C] F16 (`a3==0`: F32 input, `a3==1`: F16 input, optional F32 bias in `b2`).
// `grid = [ceil(C / 256), T_out, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_whisp_im2col_f16(const __grid_constant__ AsrOpArgs a) {
    uint32_t c = blockIdx.x * 256u + threadIdx.x;
    uint32_t to = blockIdx.y;
    uint32_t Ti = a.a0, C = a.a1, stride = a.a2;
    if (c < C) {
        __half* out_h = ((__half*)a.b1) + (int64_t)to * (3u * C);
        float bias = (a.b2 != 0ull) ? __ldg(((const float*)a.b2) + c) : 0.f;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            int it = (int)(to * stride) + k - 1;
            __half v = __float2half(0.f);
            if (it >= 0 && it < (int)Ti) {
                if (a.b2 != 0ull) {
                    float x = (a.a3 == 0u) ? __ldg(((const float*)a.b0) + (int64_t)it * C + c)
                                           : __half2float(__ldg(((const __half*)a.b0) + (int64_t)it * C + c));
                    v = __float2half(x + bias);
                } else if (a.a3 == 0u) {
                    v = __float2half(__ldg(((const float*)a.b0) + (int64_t)it * C + c));
                } else {
                    v = __ldg(((const __half*)a.b0) + (int64_t)it * C + c);
                }
            }
            out_h[(int64_t)k * C + c] = v;
        }
    }
}

// In-place vectorized half4 bias + GELU: x[t, i] = gelu(x[t, i] + bias[i]).
// `grid = [ceil(D/4 / 256), T, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_whisp_bias_gelu_f16(const __grid_constant__ AsrOpArgs a) {
    uint32_t i4 = blockIdx.x * 256u + threadIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t D4 = a.a0 >> 2;
    if (i4 < D4) {
        uint2* xh4 = ((uint2*)a.b0) + (int64_t)t * D4;
        uint2 u = xh4[i4];
        float2 lo = asr_unpack_half2(u.x);
        float2 hi = asr_unpack_half2(u.y);
        float4 bv = __ldg(((const float4*)a.b1) + i4);
        xh4[i4] = make_uint2(
            asr_pack_half2(asr_gelu(lo.x + bv.x), asr_gelu(lo.y + bv.y)),
            asr_pack_half2(asr_gelu(hi.x + bv.z), asr_gelu(hi.y + bv.w))
        );
    }
}

// Conv2 output (F16) + bias (F32) -> GELU + embed_positions (F16) -> enc_h [T, D] F32.
// `grid = [ceil(D / 256), T, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_whisp_conv2_pos_init(const __grid_constant__ AsrOpArgs a) {
    uint32_t i = blockIdx.x * 256u + threadIdx.x;
    uint32_t t = blockIdx.y, D = a.a0;
    if (i < D) {
        int64_t idx = (int64_t)t * D + i;
        float v = asr_gelu(__half2float(((const __half*)a.b0)[idx]) + __ldg(((const float*)a.b1) + i));
        ((float*)a.b3)[idx] = v + __half2float(__ldg(((const __half*)a.b2) + idx));
    }
}

// Vectorized float4/half4 Encoder LayerNorm F32 -> F16, with optional fused `h += res_f16 + bias` (`a1!=0`).
// `grid = [T, 1, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_whisp_enc_layernorm_f16(const __grid_constant__ AsrOpArgs a) {
    __shared__ float sm_s[8];
    __shared__ float sm_sq[8];
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t D = a.a0, D4 = D >> 2;
    // Two rows per 256-thread block: warps 0-3 handle row 2*blockIdx.x, warps 4-7 row +1 (a.a2 = rows).
    // Each row keeps the original 4-warp (128-thread, one float4 per thread) reduction, `((w0+w1)+(w2+w3))`,
    // so results are bit-identical to the 8-warp-per-row form whose upper 4 warps summed zeros.
    bool active = blockIdx.x * 2u + (wid >> 2) < a.a2;
    uint32_t t = active ? blockIdx.x * 2u + (wid >> 2) : a.a2 - 1u;
    uint32_t tid4 = tid & 127u;
    uint32_t wb = wid & 4u;
    float4* x4 = ((float4*)a.b0) + (int64_t)t * D4;
    float s = 0.f, sq = 0.f;
    if (a.a1 != 0u) {
        const uint2* rh4 = ((const uint2*)a.b4) + (int64_t)t * D4;
        const float4* rb4 = (const float4*)a.b5;
        for (uint32_t i = tid4; i < D4; i += 128u) {
            uint2 ru = rh4[i];
            float2 rlo = asr_unpack_half2(ru.x), rhi = asr_unpack_half2(ru.y);
            float4 b = __ldg(rb4 + i);
            float4 v = x4[i];
            v.x += rlo.x + b.x; v.y += rlo.y + b.y; v.z += rhi.x + b.z; v.w += rhi.y + b.w;
            x4[i] = v;
            s += (v.x + v.y) + (v.z + v.w);
            sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
        }
    } else {
        for (uint32_t i = tid4; i < D4; i += 128u) {
            float4 v = x4[i];
            s += (v.x + v.y) + (v.z + v.w);
            sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
        }
    }
    s = lf_warp_sum(s);
    sq = lf_warp_sum(sq);
    if (lane == 0u) { sm_s[wid] = s; sm_sq[wid] = sq; }
    __syncthreads();
    float mean = ((sm_s[wb] + sm_s[wb + 1]) + (sm_s[wb + 2] + sm_s[wb + 3])) / (float)D;
    float var  = ((sm_sq[wb] + sm_sq[wb + 1]) + (sm_sq[wb + 2] + sm_sq[wb + 3])) / (float)D - mean * mean;
    float inv_std = rsqrtf(fmaxf(var, 0.f) + a.f0);
    if (!active) return;
    uint2* out4 = ((uint2*)a.b3) + (int64_t)t * D4;
    const float4* w4 = (const float4*)a.b1;
    const float4* bb4 = (const float4*)a.b2;
    for (uint32_t i = tid4; i < D4; i += 128u) {
        float4 x = x4[i], w = __ldg(w4 + i), b = __ldg(bb4 + i);
        out4[i] = make_uint2(
            asr_pack_half2((x.x - mean) * inv_std * w.x + b.x, (x.y - mean) * inv_std * w.y + b.y),
            asr_pack_half2((x.z - mean) * inv_std * w.z + b.z, (x.w - mean) * inv_std * w.w + b.w)
        );
    }
}

// Vectorized half4 Encoder QKV add bias + transpose [T, 3*D] F16 -> Q, K, V [H, T, 64] F16.
// `grid = [T, 1, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_whisp_enc_qkv_bias_split(const __grid_constant__ AsrOpArgs a) {
    uint32_t t = blockIdx.x, tid = threadIdx.x;
    uint32_t T = a.a0, H = a.a1, Dh = a.a2;
    uint32_t D4 = (H * Dh) >> 2, Dh4 = Dh >> 2;
    const uint2* qkv4 = ((const uint2*)a.b0) + (int64_t)t * (3u * D4);
    const float4* qb4 = (const float4*)a.b1;
    const float4* vb4 = (const float4*)a.b2;
    uint2* qo4 = (uint2*)a.b3;
    uint2* ko4 = (uint2*)a.b4;
    uint2* vo4 = (uint2*)a.b5;
    for (uint32_t i4 = tid; i4 < D4; i4 += 256u) {
        uint32_t h = i4 / Dh4;
        uint32_t d4 = i4 - h * Dh4;
        int64_t oidx = ((int64_t)h * T + t) * Dh4 + d4;
        uint2 qu = qkv4[i4];
        float2 qlo = asr_unpack_half2(qu.x), qhi = asr_unpack_half2(qu.y);
        float4 qb = __ldg(qb4 + i4);
        qo4[oidx] = make_uint2(asr_pack_half2(qlo.x + qb.x, qlo.y + qb.y), asr_pack_half2(qhi.x + qb.z, qhi.y + qb.w));
        ko4[oidx] = qkv4[D4 + i4];
        uint2 vu = qkv4[2u * D4 + i4];
        float2 vlo = asr_unpack_half2(vu.x), vhi = asr_unpack_half2(vu.y);
        float4 vb = __ldg(vb4 + i4);
        vo4[oidx] = make_uint2(asr_pack_half2(vlo.x + vb.x, vlo.y + vb.y), asr_pack_half2(vhi.x + vb.z, vhi.y + vb.w));
    }
}

// Double-Buffered `cp.async.cg` Register-Resident-Q & Register-Only-Softmax Tensor-Core FlashAttention-2 (`Dh = 64`)!
// `BQ=64, BK=32, D=64, block=128` (`4` warps x `16` Q rows = `64` Q rows/CTA, `18.4 KiB` SMEM -> 4+ CTAs/SM!).
// `grid = [ceil(T / 64), H, 1], block = [128, 1, 1]`.
extern "C" __global__ __launch_bounds__(128, 4) void asr_whisp_enc_attn_d64(const __grid_constant__ AsrOpArgs a) {
#if LF_ARCH >= 800
    constexpr int BQ = 64;
    constexpr int BK = 32;
    constexpr int D  = 64;
    constexpr int D_STR = 72;

    union SharedWhispAttn {
        uint16_t q[BQ][D_STR];
        struct {
            uint16_t k[2][BK][D_STR];
            uint16_t v[2][BK][D_STR];
        } kv;
    };
    __shared__ __align__(128) SharedWhispAttn sm;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    uint32_t q0 = blockIdx.x * (uint32_t)BQ;
    uint32_t h  = blockIdx.y;
    uint32_t T  = a.a0;
    uint32_t H  = a.a1;
    uint32_t K_len = (a.a3 != 0u && a.a3 < T) ? a.a3 : T;
    if (q0 >= T || h >= H) return;

    const uint16_t* q_in = ((const uint16_t*)a.b0) + (int64_t)h * T * D;
    const uint16_t* k_in = ((const uint16_t*)a.b1) + (int64_t)h * T * D;
    const uint16_t* v_in = ((const uint16_t*)a.b2) + (int64_t)h * T * D;
    uint16_t* o_out = (uint16_t*)a.b3;

    // 1. Load Q[64, 64] pre-scaled by `scale * log2(e)` into sm.q, then pin each warp's 16 rows in `qf[4][4]`!
    __half2 h2_sc = __float2half2_rn(a.f0 * 1.4426950408889634f);
    for (int idx8 = tid; idx8 < BQ * (D >> 3); idx8 += 128) {
        int r = idx8 >> 3;
        int c8 = (idx8 & 7) << 3;
        uint32_t qt = q0 + (uint32_t)r;
        if (qt < T) {
            uint4 u = __ldg((const uint4*)(q_in + (int64_t)qt * D + c8));
            __half2 p0 = __hmul2(*(const __half2*)&u.x, h2_sc);
            __half2 p1 = __hmul2(*(const __half2*)&u.y, h2_sc);
            __half2 p2 = __hmul2(*(const __half2*)&u.z, h2_sc);
            __half2 p3 = __hmul2(*(const __half2*)&u.w, h2_sc);
            *(uint4*)&sm.q[r][c8] = make_uint4(
                *(const uint32_t*)&p0, *(const uint32_t*)&p1,
                *(const uint32_t*)&p2, *(const uint32_t*)&p3
            );
        } else {
            *(uint4*)&sm.q[r][c8] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    uint32_t qf[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        asr_ldsm4_a_u16(qf[ks], &sm.q[0][0], D_STR, wid * 16, ks * 16);
    }
    __syncthreads();

    auto stage_kv = [&](int buf, uint32_t k0) {
        uint32_t k_len = min((uint32_t)BK, K_len - k0);
#pragma unroll
        for (int step = 0; step < 2; ++step) {
            int idx8 = step * 128 + tid;
            int r = idx8 >> 3;
            int c8 = (idx8 & 7) << 3;
            if ((uint32_t)r < k_len) {
                int64_t off = (int64_t)(k0 + (uint32_t)r) * D + c8;
                asr_cp_async16_ca(&sm.kv.k[buf][r][c8], k_in + off);
                asr_cp_async16_ca(&sm.kv.v[buf][r][c8], v_in + off);
            } else {
                *(uint4*)&sm.kv.k[buf][r][c8] = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)&sm.kv.v[buf][r][c8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        lf_cp_async_commit();
    };

    float m_lo = -FLT_MAX, l_lo = 0.f;
    float m_hi = -FLT_MAX, l_hi = 0.f;
    float o[8][4];
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.f;

    uint32_t n_tiles = (K_len + (uint32_t)BK - 1u) / (uint32_t)BK;
    stage_kv(0, 0u);
    for (uint32_t kt = 0u; kt < n_tiles; ++kt) {
        int cur = (int)(kt & 1u);
        uint32_t k0 = kt * (uint32_t)BK;
        uint32_t k_len = min((uint32_t)BK, K_len - k0);
        if (kt + 1u < n_tiles) {
            stage_kv(cur ^ 1, k0 + (uint32_t)BK);
            lf_cp_async_wait<1>();
        } else {
            lf_cp_async_wait<0>();
        }
        __syncthreads();

        // S[16, 32] = Q_reg[16, 64] @ K[cur][32, 64]^T
        float s[4][4] = {{0.f}};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t bf0[4], bf1[4];
            asr_ldsm4_b_u16(bf0, &sm.kv.k[cur][0][0], D_STR, 0,  ks * 16);
            asr_ldsm4_b_u16(bf1, &sm.kv.k[cur][0][0], D_STR, 16, ks * 16);
            asr_mma_f16_m16n8k16(s[0], qf[ks], bf0[0], bf0[1]);
            asr_mma_f16_m16n8k16(s[1], qf[ks], bf0[2], bf0[3]);
            asr_mma_f16_m16n8k16(s[2], qf[ks], bf1[0], bf1[1]);
            asr_mma_f16_m16n8k16(s[3], qf[ks], bf1[2], bf1[3]);
        }
        if (k_len < (uint32_t)BK) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t kc0 = (uint32_t)(nt * 8 + 2 * t);
                if (kc0 >= k_len)      { s[nt][0] = -FLT_MAX; s[nt][2] = -FLT_MAX; }
                if (kc0 + 1u >= k_len) { s[nt][1] = -FLT_MAX; s[nt][3] = -FLT_MAX; }
            }
        }

        // In-register online softmax (`exp2f` with pre-folded log2(e)) -> direct `P` A-fragment packing!
        float mx_lo = fmaxf(fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1])),
                            fmaxf(fmaxf(s[2][0], s[2][1]), fmaxf(s[3][0], s[3][1])));
        float mx_hi = fmaxf(fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3])),
                            fmaxf(fmaxf(s[2][2], s[2][3]), fmaxf(s[3][2], s[3][3])));
        mx_lo = fmaxf(mx_lo, __shfl_xor_sync(0xffffffffu, mx_lo, 2));
        mx_lo = fmaxf(mx_lo, __shfl_xor_sync(0xffffffffu, mx_lo, 1));
        mx_hi = fmaxf(mx_hi, __shfl_xor_sync(0xffffffffu, mx_hi, 2));
        mx_hi = fmaxf(mx_hi, __shfl_xor_sync(0xffffffffu, mx_hi, 1));

        float mn_lo = fmaxf(m_lo, mx_lo);
        float mn_hi = fmaxf(m_hi, mx_hi);
        float a_lo = (m_lo > -1e30f) ? exp2f(m_lo - mn_lo) : 0.f;
        float a_hi = (m_hi > -1e30f) ? exp2f(m_hi - mn_hi) : 0.f;
        m_lo = mn_lo;
        m_hi = mn_hi;

        float lb_lo = 0.f, lb_hi = 0.f;
        uint32_t pf[2][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float p0 = (s[nt][0] > -1e30f) ? exp2f(s[nt][0] - mn_lo) : 0.f;
            float p1 = (s[nt][1] > -1e30f) ? exp2f(s[nt][1] - mn_lo) : 0.f;
            float p2 = (s[nt][2] > -1e30f) ? exp2f(s[nt][2] - mn_hi) : 0.f;
            float p3 = (s[nt][3] > -1e30f) ? exp2f(s[nt][3] - mn_hi) : 0.f;
            lb_lo += p0 + p1;
            lb_hi += p2 + p3;
            int kp = nt >> 1;
            int kh = (nt & 1) * 2;
            pf[kp][kh + 0] = asr_pack_half2(p0, p1);
            pf[kp][kh + 1] = asr_pack_half2(p2, p3);
        }
        lb_lo += __shfl_xor_sync(0xffffffffu, lb_lo, 2);
        lb_lo += __shfl_xor_sync(0xffffffffu, lb_lo, 1);
        lb_hi += __shfl_xor_sync(0xffffffffu, lb_hi, 2);
        lb_hi += __shfl_xor_sync(0xffffffffu, lb_hi, 1);
        l_lo = fmaf(l_lo, a_lo, lb_lo);
        l_hi = fmaf(l_hi, a_hi, lb_hi);
        if (kt > 0u) {
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                o[dt][0] *= a_lo; o[dt][1] *= a_lo;
                o[dt][2] *= a_hi; o[dt][3] *= a_hi;
            }
        }

        // O[16, 64] += P_reg[16, 32] @ V[cur][32, 64]
#pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
#pragma unroll
            for (int dp = 0; dp < 4; ++dp) {
                uint32_t vf[4];
                asr_ldsm4_bt_u16(vf, &sm.kv.v[cur][0][0], D_STR, kp * 16, dp * 16);
                asr_mma_f16_m16n8k16(o[2 * dp + 0], pf[kp], vf[0], vf[1]);
                asr_mma_f16_m16n8k16(o[2 * dp + 1], pf[kp], vf[2], vf[3]);
            }
        }
        if (kt + 1u < n_tiles) __syncthreads();
    }

    float il_lo = (l_lo > 0.f) ? (1.f / l_lo) : 0.f;
    float il_hi = (l_hi > 0.f) ? (1.f / l_hi) : 0.f;
    uint32_t qt0 = q0 + (uint32_t)(wid * 16 + g);
    uint32_t qt1 = qt0 + 8u;
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        uint32_t d0 = (uint32_t)(dt * 8 + 2 * t);
        if (qt0 < T) *(uint32_t*)(o_out + (int64_t)qt0 * (H * D) + h * D + d0) = asr_pack_half2(o[dt][0] * il_lo, o[dt][1] * il_lo);
        if (qt1 < T) *(uint32_t*)(o_out + (int64_t)qt1 * (H * D) + h * D + d0) = asr_pack_half2(o[dt][2] * il_hi, o[dt][3] * il_hi);
    }
#else
    (void)a;
#endif
}

// Diariser QKV split + RoPE: [T, 3*64] F16 -> Q, K, V [H, T, 64] F16 with the precomputed [T][32]
// (cos, sin) table built by `diar_rope_table`. One warp per (t, head): lane i rotates the pair (i, i+32)
// with the same f32 expressions as `nt_pee_qkv_norm_rope` (FMA contraction can differ by 1 f16 ULP), copies V verbatim.
// `grid = [ceil(T*H / 4), 1, 1], block = [128, 1, 1]`. a0=T, a1=H, a2=Dh.
extern "C" __global__ __launch_bounds__(128, 4) void diar_qkv_rope(const __grid_constant__ AsrOpArgs a) {
    uint32_t wid = (uint32_t)threadIdx.x >> 5, lane = (uint32_t)threadIdx.x & 31;
    uint32_t unit = blockIdx.x * 4u + wid;
    uint32_t T = a.a0, H = a.a1, Dh = a.a2;
    if (unit >= T * H) return;
    uint32_t t = unit / H, h = unit - t * H;
    uint32_t half_r = Dh >> 1;
    uint32_t D = H * Dh;
    const uint16_t* row = (const uint16_t*)a.b0 + (int64_t)t * (3u * D);
    int64_t out_base = ((int64_t)h * T + t) * Dh;
    uint32_t hd = h * Dh + lane;
    float q0 = __half2float(__ushort_as_half(row[hd]));
    float q1 = __half2float(__ushort_as_half(row[hd + half_r]));
    float k0 = __half2float(__ushort_as_half(row[D + hd]));
    float k1 = __half2float(__ushort_as_half(row[D + hd + half_r]));
    float2 cs = ((const float2*)a.b1)[(size_t)t * half_r + lane];
    ((uint16_t*)a.b2)[out_base + lane]             = __half_as_ushort(__float2half(q0 * cs.x - q1 * cs.y));
    ((uint16_t*)a.b2)[out_base + lane + half_r]    = __half_as_ushort(__float2half(q0 * cs.y + q1 * cs.x));
    ((uint16_t*)a.b3)[out_base + lane]             = __half_as_ushort(__float2half(k0 * cs.x - k1 * cs.y));
    ((uint16_t*)a.b3)[out_base + lane + half_r]    = __half_as_ushort(__float2half(k0 * cs.y + k1 * cs.x));
    uint32_t v = ((const uint32_t*)(row + 2u * D + h * Dh))[lane];
    ((uint32_t*)((uint16_t*)a.b4 + out_base))[lane] = v;
}

// RoPE cos/sin table for `diar_qkv_rope`: [max_t][rot/2] float2 (cos, sin), built once on the GPU with
// the same f32 `powf` + `__sincosf` that `nt_pee_qkv_norm_rope` evaluates per element, so RoPE stays
// bit-identical while skipping the per-layer SFU work. `grid = [max_t, rot/2, 1], block = [1, 1, 1]`.
extern "C" __global__ void diar_rope_table(const __grid_constant__ AsrOpArgs a) {
    uint32_t t = blockIdx.x, j = blockIdx.y;
    uint32_t rot = a.a1;
    uint32_t half_r = rot >> 1;
    float inv_freq = powf(a.f1, -(2.f * (float)j) / (float)rot);
    float ang = (float)t * inv_freq;
    float cs, sn;
    __sincosf(ang, &sn, &cs);
    ((float2*)a.b0)[(size_t)t * half_r + j] = make_float2(cs, sn);
}

// Cross-Attention KV split: [T, 2*D] F16 -> cross_K [H, T, 64] & cross_V [H, T, 64] F16 (+ v_bias).
// `grid = [T, H, 1], block = [64, 1, 1]`.
extern "C" __global__ __launch_bounds__(64, 8) void asr_whisp_cross_kv_split(const __grid_constant__ AsrOpArgs a) {
    uint32_t t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    uint32_t T = a.a0, H = a.a1, Dh = a.a2, D = H * Dh;
    uint32_t hd = h * Dh + tid;
    const __half* kv = ((const __half*)a.b0) + (int64_t)t * (2u * D);
    int64_t out_idx = ((int64_t)h * T + t) * Dh + tid;
    ((__half*)a.b2)[out_idx] = kv[hd];
    ((__half*)a.b3)[out_idx] = __float2half(__half2float(kv[D + hd]) + __ldg(((const float*)a.b1) + hd));
}

// Decoder Embed + Learned Pos Embed: h[i] = embed[tok, i] + pos_emb[pos, i].
// `grid = [ceil(D / 256), 1, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_whisp_dec_embed(const __grid_constant__ AsrOpArgs a) {
    uint32_t i = blockIdx.x * 256u + threadIdx.x;
    uint32_t D = a.a0;
    if (a.a2 != 0u && i == 0u) ((uint32_t*)a.b2)[1] = a.a1;
    if (i < D) {
        uint32_t pos = (a.a2 != 0u) ? a.a1 : ((const uint32_t*)a.b2)[1];
        uint32_t tok = (a.a2 != 0u) ? ((const uint32_t*)a.b4)[a.a1] : ((const uint32_t*)a.b2)[0];
        const __half* emb = (const __half*)a.b0;
        const __half* pemb = (const __half*)a.b1;
        ((float*)a.b3)[i] = __half2float(emb[(int64_t)tok * D + i]) + __half2float(pemb[(int64_t)pos * D + i]);
    }
}

// Decoder LayerNorm (+ optional residual add `a1!=0`) -> F32 (when a2==0) or Q8_0 (when a2!=0, float2(d,sum) in b5).
// Uses warp-stride groups, zero dead F32 store when quantized, and STACK:0 LOCAL:0.
// `grid = [1, 1, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_whisp_dec_layernorm_q8(const __grid_constant__ AsrOpArgs a) {
    __shared__ float sm_s[8];
    __shared__ float sm_sq[8];
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t D = a.a0;
    float* h = (float*)a.b0;
    const float* w = (const float*)a.b1;
    const float* b = (const float*)a.b2;
    float* out_f = (float*)a.b3;
    int32_t* q8_out = (int32_t*)a.b4;
    float2* ds_out = (float2*)a.b5;
    const float* res = (const float*)a.b6;
    uint32_t n_grp = D >> 5;
    float s = 0.f, sq = 0.f;
    // Specialize D == 1280 (Whisper Large v3 / Turbo: exact 5 groups/warp -> 5 scalar regs, STACK:0!)
    if (D == 1280u) {
        float v0, v1, v2, v3, v4;
        uint32_t i0 = (wid +  0u) * 32u + lane;
        uint32_t i1 = (wid +  8u) * 32u + lane;
        uint32_t i2 = (wid + 16u) * 32u + lane;
        uint32_t i3 = (wid + 24u) * 32u + lane;
        uint32_t i4 = (wid + 32u) * 32u + lane;
        v0 = h[i0]; v1 = h[i1]; v2 = h[i2]; v3 = h[i3]; v4 = h[i4];
        if (a.a1 != 0u) {
            v0 += res[i0]; h[i0] = v0;
            v1 += res[i1]; h[i1] = v1;
            v2 += res[i2]; h[i2] = v2;
            v3 += res[i3]; h[i3] = v3;
            v4 += res[i4]; h[i4] = v4;
        }
        s  = v0 + v1 + v2 + v3 + v4;
        sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3, v4 * v4))));
        s  = lf_warp_sum(s);
        sq = lf_warp_sum(sq);
        if (lane == 0u) { sm_s[wid] = s; sm_sq[wid] = sq; }
        __syncthreads();
        float mean = ((sm_s[0]+sm_s[1]) + (sm_s[2]+sm_s[3]) + (sm_s[4]+sm_s[5]) + (sm_s[6]+sm_s[7])) * (1.f / 1280.f);
        float var  = ((sm_sq[0]+sm_sq[1]) + (sm_sq[2]+sm_sq[3]) + (sm_sq[4]+sm_sq[5]) + (sm_sq[6]+sm_sq[7])) * (1.f / 1280.f) - mean * mean;
        float inv_std = rsqrtf(fmaxf(var, 0.f) + a.f0);
        float y0 = (v0 - mean) * inv_std * __ldg(w + i0) + __ldg(b + i0);
        float y1 = (v1 - mean) * inv_std * __ldg(w + i1) + __ldg(b + i1);
        float y2 = (v2 - mean) * inv_std * __ldg(w + i2) + __ldg(b + i2);
        float y3 = (v3 - mean) * inv_std * __ldg(w + i3) + __ldg(b + i3);
        float y4 = (v4 - mean) * inv_std * __ldg(w + i4) + __ldg(b + i4);
        if (a.a2 != 0u) {
            asr_warp_quant_q8(y0, (int)lane, (int)(wid +  0u), q8_out, ds_out);
            asr_warp_quant_q8(y1, (int)lane, (int)(wid +  8u), q8_out, ds_out);
            asr_warp_quant_q8(y2, (int)lane, (int)(wid + 16u), q8_out, ds_out);
            asr_warp_quant_q8(y3, (int)lane, (int)(wid + 24u), q8_out, ds_out);
            asr_warp_quant_q8(y4, (int)lane, (int)(wid + 32u), q8_out, ds_out);
        } else {
            out_f[i0] = y0; out_f[i1] = y1; out_f[i2] = y2; out_f[i3] = y3; out_f[i4] = y4;
        }
        return;
    }
    for (uint32_t g = wid; g < n_grp; g += 8u) {
        uint32_t i = g * 32u + lane;
        float v = h[i];
        if (a.a1 != 0u) { v += res[i]; h[i] = v; }
        s += v;
        sq = fmaf(v, v, sq);
    }
    s = lf_warp_sum(s);
    sq = lf_warp_sum(sq);
    if (lane == 0u) { sm_s[wid] = s; sm_sq[wid] = sq; }
    __syncthreads();
    float mean = ((sm_s[0]+sm_s[1]) + (sm_s[2]+sm_s[3]) + (sm_s[4]+sm_s[5]) + (sm_s[6]+sm_s[7])) / (float)D;
    float var  = ((sm_sq[0]+sm_sq[1]) + (sm_sq[2]+sm_sq[3]) + (sm_sq[4]+sm_sq[5]) + (sm_sq[6]+sm_sq[7])) / (float)D - mean * mean;
    float inv_std = rsqrtf(fmaxf(var, 0.f) + a.f0);
    for (uint32_t g = wid; g < n_grp; g += 8u) {
        uint32_t i = g * 32u + lane;
        float y = (h[i] - mean) * inv_std * __ldg(w + i) + __ldg(b + i);
        if (a.a2 != 0u) {
            asr_warp_quant_q8(y, (int)lane, (int)g, q8_out, ds_out);
        } else {
            out_f[i] = y;
        }
    }
}

// Decoder Causal Self-Attention (`Dh = 64`, NO RoPE, NO QK-norm, 4 warps/head + fused inline `Q8_0` quant when `a2!=0`!).
// `grid = [H, 1, 1], block = [128, 1, 1]`.
// b0=qkv [3*D] F32, b1=k_cache [H, max_dec, 64] F16, b2=v_cache [H, max_dec, 64] F16,
// b3=state [4] u32 (pos = state[1]), b4=out (F32 [D] if a2==0 else packed [q8_codes, ds_at_a2]).
// a0=max_dec(448), a1=D(1280), a2=q8_ds_off (0 => F32 out), f0=scale(0.125).
extern "C" __global__ __launch_bounds__(128, 6) void asr_whisp_dec_self_attn_d64(const __grid_constant__ AsrOpArgs a) {
    __shared__ float sh_m[4];
    __shared__ float sh_l[4];
    __shared__ float sh_o[4][64];
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t h = blockIdx.x;
    uint32_t pos = ((const uint32_t*)a.b3)[1];
    uint32_t max_dec = a.a0, D = a.a1;
    uint32_t hb = h * 64u, d0 = lane * 2u;
    const float* qkv = (const float*)a.b0;
    float2 q = __ldg((const float2*)(qkv + hb + d0));
    q.x *= a.f0; q.y *= a.f0;

    uint32_t* kc2 = ((uint32_t*)a.b1) + (int64_t)h * max_dec * 32;
    uint32_t* vc2 = ((uint32_t*)a.b2) + (int64_t)h * max_dec * 32;
    if (wid == 0u) {
        float2 kc = __ldg((const float2*)(qkv + D + hb + d0));
        float2 vc = __ldg((const float2*)(qkv + 2u * D + hb + d0));
        kc2[(int64_t)pos * 32 + lane] = asr_pack_half2(kc.x, kc.y);
        vc2[(int64_t)pos * 32 + lane] = asr_pack_half2(vc.x, vc.y);
    }
    __syncthreads();

    float m_cur = -FLT_MAX, l_cur = 0.f;
    float2 o = make_float2(0.f, 0.f);
    for (uint32_t p = wid; p <= pos; p += 4u) {
        float2 kv = asr_unpack_half2(__ldg(kc2 + (int64_t)p * 32 + lane));
        float2 vv = asr_unpack_half2(__ldg(vc2 + (int64_t)p * 32 + lane));
        float score = lf_warp_sum(q.x * kv.x + q.y * kv.y);
        float m_new = fmaxf(m_cur, score);
        float al = (m_cur > -1e30f) ? __expf(m_cur - m_new) : 0.f;
        float w = __expf(score - m_new);
        l_cur = fmaf(l_cur, al, w);
        m_cur = m_new;
        o.x = fmaf(o.x, al, w * vv.x);
        o.y = fmaf(o.y, al, w * vv.y);
    }
    if (lane == 0u) { sh_m[wid] = m_cur; sh_l[wid] = l_cur; }
    sh_o[wid][d0] = o.x;
    sh_o[wid][d0 + 1u] = o.y;
    __syncthreads();

    if (a.a2 != 0u) {
        if (wid < 2u) {
            float gm = fmaxf(fmaxf(sh_m[0], sh_m[1]), fmaxf(sh_m[2], sh_m[3]));
            float w0 = (sh_m[0] > -1e30f) ? __expf(sh_m[0] - gm) : 0.f;
            float w1 = (sh_m[1] > -1e30f) ? __expf(sh_m[1] - gm) : 0.f;
            float w2 = (sh_m[2] > -1e30f) ? __expf(sh_m[2] - gm) : 0.f;
            float w3 = (sh_m[3] > -1e30f) ? __expf(sh_m[3] - gm) : 0.f;
            float inv_l = 1.f / (sh_l[0]*w0 + sh_l[1]*w1 + sh_l[2]*w2 + sh_l[3]*w3);
            uint32_t dim = wid * 32u + lane;
            float y = (sh_o[0][dim]*w0 + sh_o[1][dim]*w1 + sh_o[2][dim]*w2 + sh_o[3][dim]*w3) * inv_l;
            int32_t* q8_out = (int32_t*)a.b4;
            float2* ds_out = (float2*)(((uint8_t*)a.b4) + a.a2);
            asr_warp_quant_q8(y, (int)lane, (int)(h * 2u + wid), q8_out, ds_out);
        }
    } else if (wid == 0u) {
        float gm = fmaxf(fmaxf(sh_m[0], sh_m[1]), fmaxf(sh_m[2], sh_m[3]));
        float w0 = (sh_m[0] > -1e30f) ? __expf(sh_m[0] - gm) : 0.f;
        float w1 = (sh_m[1] > -1e30f) ? __expf(sh_m[1] - gm) : 0.f;
        float w2 = (sh_m[2] > -1e30f) ? __expf(sh_m[2] - gm) : 0.f;
        float w3 = (sh_m[3] > -1e30f) ? __expf(sh_m[3] - gm) : 0.f;
        float inv_l = 1.f / (sh_l[0]*w0 + sh_l[1]*w1 + sh_l[2]*w2 + sh_l[3]*w3);
        *(float2*)(((float*)a.b4) + hb + d0) = make_float2(
            (sh_o[0][d0]*w0 + sh_o[1][d0]*w1 + sh_o[2][d0]*w2 + sh_o[3][d0]*w3) * inv_l,
            (sh_o[0][d0+1u]*w0 + sh_o[1][d0+1u]*w1 + sh_o[2][d0+1u]*w2 + sh_o[3][d0+1u]*w3) * inv_l
        );
    }
}

// Decoder Cross-Attention (`Dh = 64`, `T_enc <= 1500`, 8 warps/head + fused inline `Q8_0` quant when `a1!=0`!).
// `grid = [H, 1, 1], block = [256, 1, 1]`.
// b0=q [D] F32, b1=cross_K [H, T_enc, 64] F16, b2=cross_V [H, T_enc, 64] F16,
// b3=state [4] u32 (t_enc = state[2]), b4=out (F32 [D] if a1==0 else packed [q8_codes, ds_at_a1]).
// a0=D(1280), a1=q8_ds_off (0 => F32 out), f0=scale(0.125).
extern "C" __global__ __launch_bounds__(256, 4) void asr_whisp_dec_cross_attn_d64(const __grid_constant__ AsrOpArgs a) {
    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ float sh_o[8][64];
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t h = blockIdx.x;
    uint32_t T_enc = ((const uint32_t*)a.b3)[2];
    uint32_t hb = h * 64u, d0 = lane * 2u;
    float2 q = __ldg((const float2*)(((const float*)a.b0) + hb + d0));
    q.x *= a.f0; q.y *= a.f0;

    const uint32_t* kc2 = ((const uint32_t*)a.b1) + (int64_t)h * T_enc * 32;
    const uint32_t* vc2 = ((const uint32_t*)a.b2) + (int64_t)h * T_enc * 32;
    float m_cur = -FLT_MAX, l_cur = 0.f;
    float2 o = make_float2(0.f, 0.f);
    for (uint32_t p = wid; p < T_enc; p += 8u) {
        float2 kv = asr_unpack_half2(__ldg(kc2 + (int64_t)p * 32 + lane));
        float2 vv = asr_unpack_half2(__ldg(vc2 + (int64_t)p * 32 + lane));
        float score = lf_warp_sum(q.x * kv.x + q.y * kv.y);
        float m_new = fmaxf(m_cur, score);
        float al = (m_cur > -1e30f) ? __expf(m_cur - m_new) : 0.f;
        float w = __expf(score - m_new);
        l_cur = fmaf(l_cur, al, w);
        m_cur = m_new;
        o.x = fmaf(o.x, al, w * vv.x);
        o.y = fmaf(o.y, al, w * vv.y);
    }
    if (lane == 0u) { sh_m[wid] = m_cur; sh_l[wid] = l_cur; }
    sh_o[wid][d0] = o.x;
    sh_o[wid][d0 + 1u] = o.y;
    __syncthreads();

    if (a.a1 != 0u) {
        if (wid < 2u) {
            float gm = fmaxf(fmaxf(fmaxf(sh_m[0], sh_m[1]), fmaxf(sh_m[2], sh_m[3])),
                             fmaxf(fmaxf(sh_m[4], sh_m[5]), fmaxf(sh_m[6], sh_m[7])));
            float l_tot = 0.f, y = 0.f;
            uint32_t dim = wid * 32u + lane;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                float w = (sh_m[s] > -1e30f) ? __expf(sh_m[s] - gm) : 0.f;
                l_tot = fmaf(sh_l[s], w, l_tot);
                y = fmaf(sh_o[s][dim], w, y);
            }
            y *= (l_tot > 0.f) ? (1.f / l_tot) : 0.f;
            int32_t* q8_out = (int32_t*)a.b4;
            float2* ds_out = (float2*)(((uint8_t*)a.b4) + a.a1);
            asr_warp_quant_q8(y, (int)lane, (int)(h * 2u + wid), q8_out, ds_out);
        }
    } else if (wid == 0u) {
        float gm = fmaxf(fmaxf(fmaxf(sh_m[0], sh_m[1]), fmaxf(sh_m[2], sh_m[3])),
                         fmaxf(fmaxf(sh_m[4], sh_m[5]), fmaxf(sh_m[6], sh_m[7])));
        float l_tot = 0.f, ox = 0.f, oy = 0.f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            float w = (sh_m[s] > -1e30f) ? __expf(sh_m[s] - gm) : 0.f;
            l_tot = fmaf(sh_l[s], w, l_tot);
            ox = fmaf(sh_o[s][d0], w, ox);
            oy = fmaf(sh_o[s][d0 + 1u], w, oy);
        }
        float inv_l = (l_tot > 0.f) ? (1.f / l_tot) : 0.f;
        *(float2*)(((float*)a.b4) + hb + d0) = make_float2(ox * inv_l, oy * inv_l);
    }
}

// Split-K FlashDecoding Cross-Attention Stage 1 (`Dh = 64`, `SPLITS = a0` e.g. 8 -> 160 CTAs saturating all 82 SMs!).
// 16 lanes = 1 token (`uint2` = 4 halves = 8B/lane -> 128B full cacheline coalesced!), 2 tokens/warp = 8 half-warps/CTA.
// `grid = [H, SPLITS, 1], block = [128, 1, 1]`.
// b0=q [D] F32, b1=cross_K [H, T_enc, 64] F16, b2=cross_V [H, T_enc, 64] F16,
// b3=state [4] u32 (t_enc = state[2]), b4=partials [H, SPLITS, 66] F32 (m, l, o[64]).
// a0=SPLITS, f0=scale(0.125).
extern "C" __global__ __launch_bounds__(128, 6) void asr_whisp_dec_cross_attn_d64_split(const __grid_constant__ AsrOpArgs a) {
    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ float sh_o[8][64];
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t lane16 = lane & 15u, sub = lane >> 4, hw = wid * 2u + sub;
    uint32_t h = blockIdx.x, sp = blockIdx.y, n_sp = a.a0;
    uint32_t T_enc = ((const uint32_t*)a.b3)[2];
    uint32_t chunk = (T_enc + n_sp - 1u) / n_sp;
    uint32_t t0 = sp * chunk;
    uint32_t t1 = (t0 + chunk < T_enc) ? (t0 + chunk) : T_enc;

    uint32_t d0 = lane16 * 4u;
    float4 q = __ldg((const float4*)(((const float*)a.b0) + h * 64u + d0));
    q.x *= a.f0; q.y *= a.f0; q.z *= a.f0; q.w *= a.f0;

    const uint2* kc4 = ((const uint2*)a.b1) + (int64_t)h * T_enc * 16;
    const uint2* vc4 = ((const uint2*)a.b2) + (int64_t)h * T_enc * 16;
    float m_cur = -FLT_MAX, l_cur = 0.f;
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
    uint32_t hw_mask = (sub == 0u) ? 0x0000FFFFu : 0xFFFF0000u;
    for (uint32_t p = t0 + hw; p < t1; p += 8u) {
        uint2 ku = __ldg(kc4 + (int64_t)p * 16 + lane16);
        uint2 vu = __ldg(vc4 + (int64_t)p * 16 + lane16);
        float2 k0 = asr_unpack_half2(ku.x), k1 = asr_unpack_half2(ku.y);
        float2 v0 = asr_unpack_half2(vu.x), v1 = asr_unpack_half2(vu.y);
        float dot = fmaf(q.x, k0.x, fmaf(q.y, k0.y, fmaf(q.z, k1.x, q.w * k1.y)));
        dot += __shfl_xor_sync(hw_mask, dot, 8);
        dot += __shfl_xor_sync(hw_mask, dot, 4);
        dot += __shfl_xor_sync(hw_mask, dot, 2);
        dot += __shfl_xor_sync(hw_mask, dot, 1);
        float m_new = fmaxf(m_cur, dot);
        float al = (m_cur > -1e30f) ? __expf(m_cur - m_new) : 0.f;
        float w = __expf(dot - m_new);
        l_cur = fmaf(l_cur, al, w);
        m_cur = m_new;
        o0 = fmaf(o0, al, w * v0.x);
        o1 = fmaf(o1, al, w * v0.y);
        o2 = fmaf(o2, al, w * v1.x);
        o3 = fmaf(o3, al, w * v1.y);
    }
    if (lane16 == 0u) { sh_m[hw] = m_cur; sh_l[hw] = l_cur; }
    sh_o[hw][d0 + 0u] = o0; sh_o[hw][d0 + 1u] = o1;
    sh_o[hw][d0 + 2u] = o2; sh_o[hw][d0 + 3u] = o3;
    __syncthreads();

    if (tid < 64u) {
        float gm = fmaxf(fmaxf(fmaxf(sh_m[0], sh_m[1]), fmaxf(sh_m[2], sh_m[3])),
                         fmaxf(fmaxf(sh_m[4], sh_m[5]), fmaxf(sh_m[6], sh_m[7])));
        float l_tot = 0.f, ov = 0.f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            float w = (sh_m[s] > -1e30f) ? __expf(sh_m[s] - gm) : 0.f;
            l_tot = fmaf(sh_l[s], w, l_tot);
            ov = fmaf(sh_o[s][tid], w, ov);
        }
        float* dst = ((float*)a.b4) + (int64_t)(h * n_sp + sp) * 66;
        if (tid == 0u) { dst[0] = gm; dst[1] = l_tot; }
        dst[2u + tid] = ov;
    }
}

// Split-K FlashDecoding Cross-Attention Stage 2 (L2-resident combine + optional fused inline Q8_0 quant!).
// `grid = [H, 1, 1], block = [64, 1, 1]`.
// b0=partials [H, SPLITS, 66] F32, b1=out (F32 [D] if a1==0 else packed [q8_codes, ds_at_a1]).
// a0=SPLITS (<=16), a1=q8_ds_off (0 => F32 out).
extern "C" __global__ __launch_bounds__(64, 8) void asr_whisp_dec_cross_attn_d64_reduce(const __grid_constant__ AsrOpArgs a) {
    uint32_t h = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t n_sp = a.a0;
    const float* base = ((const float*)a.b0) + (int64_t)(h * n_sp) * 66;
    float gm = -FLT_MAX;
    for (uint32_t s = 0u; s < n_sp; ++s) {
        gm = fmaxf(gm, base[(int64_t)s * 66]);
    }
    float l_tot = 0.f, ov = 0.f;
    for (uint32_t s = 0u; s < n_sp; ++s) {
        const float* p = base + (int64_t)s * 66;
        float ms = p[0];
        float w = (ms > -1e30f) ? __expf(ms - gm) : 0.f;
        l_tot = fmaf(p[1], w, l_tot);
        ov = fmaf(p[2u + tid], w, ov);
    }
    float y = ov * ((l_tot > 0.f) ? (1.f / l_tot) : 0.f);
    if (a.a1 != 0u) {
        int32_t* q8_out = (int32_t*)a.b1;
        float2* ds_out = (float2*)(((uint8_t*)a.b1) + a.a1);
        asr_warp_quant_q8(y, (int)lane, (int)(h * 2u + wid), q8_out, ds_out);
    } else {
        ((float*)a.b1)[h * 64u + tid] = y;
    }
}

// Decoder in-place (+ optional bias `a2!=0`) + GELU -> F32 (when a1==0) or Q8_0 (when a1!=0, float2(d,sum) in b3).
// `grid = [ceil(I / 256), 1, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void asr_whisp_dec_bias_gelu_q8(const __grid_constant__ AsrOpArgs a) {
    uint32_t I = a.a0;
    uint32_t wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint32_t g = blockIdx.x * 8u + wid;
    uint32_t i = g * 32u + lane;
    if (i < I) {
        float* x = (float*)a.b0;
        float v = x[i] + ((a.a2 != 0u) ? __ldg(((const float*)a.b1) + i) : 0.f);
        float y = asr_gelu(v);
        if (a.a1 != 0u) {
            asr_warp_quant_q8(y, (int)lane, (int)g, (int32_t*)a.b2, (float2*)a.b3);
        } else {
            x[i] = y;
        }
    }
}

// ============================================================================
// Nemotron-3-Diarization (Streaming Sortformer) ops
// ============================================================================

// Gather rows (src[t] >= 0: F16 embeds row, -1: F32 silence_embeds) -> two-pass F32 LayerNorm -> residual h F32.
// `grid = [L, 1, 1], block = [128, 1, 1]`.
// b0=embeds [n_enc, D] F16, b1=silence [D] F32, b2=src [L] I32, b3=ln_w [D] F32, b4=ln_b [D] F32, b5=h [L, D] F32.
// a0=L, a1=D (multiple of 4), f0=eps.
extern "C" __global__ __launch_bounds__(128, 6) void diar_gather_ln_f32(const __grid_constant__ AsrOpArgs a) {
    __shared__ float sm[4];
    uint32_t t = blockIdx.x;
    if (t >= a.a0) return;
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t D = a.a1, D4 = D >> 2;
    int s = ((const int*)a.b2)[t];
    const uint2* e4 = (s >= 0) ? (((const uint2*)a.b0) + (int64_t)s * D4) : nullptr;
    const float4* sil4 = (const float4*)a.b1;
    auto load4 = [&](uint32_t i) -> float4 {
        if (s >= 0) {
            uint2 u = __ldg(e4 + i);
            float2 lo = asr_unpack_half2(u.x), hi = asr_unpack_half2(u.y);
            return make_float4(lo.x, lo.y, hi.x, hi.y);
        }
        return __ldg(sil4 + i);
    };

    float sum = 0.f;
    for (uint32_t i = tid; i < D4; i += 128u) {
        float4 v = load4(i);
        sum += (v.x + v.y) + (v.z + v.w);
    }
    sum = lf_warp_sum(sum);
    if (lane == 0u) sm[wid] = sum;
    __syncthreads();
    float mean = ((sm[0] + sm[1]) + (sm[2] + sm[3])) / (float)D;
    __syncthreads();

    float sq = 0.f;
    for (uint32_t i = tid; i < D4; i += 128u) {
        float4 v = load4(i);
        float dx = v.x - mean, dy = v.y - mean, dz = v.z - mean, dw = v.w - mean;
        sq = fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, fmaf(dw, dw, sq))));
    }
    sq = lf_warp_sum(sq);
    if (lane == 0u) sm[wid] = sq;
    __syncthreads();
    float var = ((sm[0] + sm[1]) + (sm[2] + sm[3])) / (float)D;
    float inv_std = rsqrtf(var + a.f0);

    const float4* w4 = (const float4*)a.b3;
    const float4* bb4 = (const float4*)a.b4;
    float4* h4 = ((float4*)a.b5) + (int64_t)t * D4;
    for (uint32_t i = tid; i < D4; i += 128u) {
        float4 v = load4(i);
        float4 w = __ldg(w4 + i);
        float4 b = __ldg(bb4 + i);
        h4[i] = make_float4(
            (v.x - mean) * inv_std * w.x + b.x,
            (v.y - mean) * inv_std * w.y + b.y,
            (v.z - mean) * inv_std * w.z + b.z,
            (v.w - mean) * inv_std * w.w + b.w
        );
    }
}

// Head tail for encoder frame t: warp wid takes sub-frame r = 8*t + wid,
// logits10[r, j] = out_b[j] + sum_k relu(dense[r, k] + dense_b[k]) * out_w[j, k] (8 speakers),
// probs80[t, j] = mean_s sigmoid(logits10[8*t + s, j]).
// `grid = [L, 1, 1], block = [256, 1, 1]` (8 warps = 8 sub-frames).
// b0=dense [8L, Hd] F16, b1=dense_b [Hd] F32, b2=out_w [8, Hd] F32, b3=out_b [8] F32,
// b4=logits10 [8L, 8] F32, b5=probs80 [L, 8] F32. a0=L, a1=Hd.
extern "C" __global__ __launch_bounds__(256, 4) void diar_head_out_f32(const __grid_constant__ AsrOpArgs a) {
    constexpr uint32_t NS = 8u;
    __shared__ float sm_p[NS * NS];
    uint32_t t = blockIdx.x;
    if (t >= a.a0) return;
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t Hd = a.a1;
    uint32_t r = t * NS + wid;
    const __half* x = ((const __half*)a.b0) + (int64_t)r * Hd;
    const float* db = (const float*)a.b1;
    const float* ow = (const float*)a.b2;
    const float* ob = (const float*)a.b3;
    float acc[NS];
#pragma unroll
    for (uint32_t j = 0u; j < NS; ++j) acc[j] = 0.f;
    for (uint32_t k = lane; k < Hd; k += 32u) {
        float v = fmaxf(__half2float(__ldg(x + k)) + __ldg(db + k), 0.f);
#pragma unroll
        for (uint32_t j = 0u; j < NS; ++j) {
            acc[j] = fmaf(v, __ldg(ow + (int64_t)j * Hd + k), acc[j]);
        }
    }
#pragma unroll
    for (uint32_t j = 0u; j < NS; ++j) acc[j] = lf_warp_sum(acc[j]);
    if (lane == 0u) {
        float* logits = ((float*)a.b4) + (int64_t)r * NS;
#pragma unroll
        for (uint32_t j = 0u; j < NS; ++j) {
            float lg = acc[j] + __ldg(ob + j);
            logits[j] = lg;
            sm_p[wid * NS + j] = 1.f / (1.f + expf(-lg));
        }
    }
    __syncthreads();
    if (tid < NS) {
        float p = 0.f;
#pragma unroll
        for (uint32_t s = 0u; s < NS; ++s) p += sm_p[s * NS + tid];
        ((float*)a.b5)[(int64_t)t * NS + tid] = p * 0.125f;
    }
}
