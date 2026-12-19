// Native zero-cuBLAS dual-arch (sm_86 + sm_120a) CUDA kernels for
// **NVIDIA-Nemotron-3.5-Transcribe-30B-A4B**:
//   1. Parallel Expert Encoder (`pee`: 32L ASR Transformer + 31L Diarizer + Speaker Fusion)
//   2. 52-Layer Hybrid `nemotron_h_moe` LLM (23L Mamba-2 + 23L ReLU^2 MoE + 6L NoPE GQA Attention)
//
// All kernels target `STACK:0 LOCAL:0` and `0` compute-sanitizer racecheck hazards.

#include "qsc_common.cuh"
#include <cuda_fp16.h>
#include <float.h>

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

// ============================================================================
// Helpers (shared with PEE + Nemotron-H)
// ============================================================================

LF_DEV uint32_t nt_pack_half2(float a, float b) {
    __half2 h = __halves2half2(__float2half(a), __float2half(b));
    return *(const uint32_t*)&h;
}

LF_DEV float2 nt_unpack_half2(uint32_t u) {
    return __half22float2(*(const __half2*)&u);
}

LF_DEV void nt_mma_f16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if LF_ARCH >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

LF_DEV void nt_ldsm4_a_u16(uint32_t (&r)[4], const uint16_t* base, int stride, int row_base, int col_base) {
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

LF_DEV void nt_ldsm4_b_u16(uint32_t (&r)[4], const uint16_t* base, int stride, int row_base, int col_base) {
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

LF_DEV void nt_ldsm4_bt_u16(uint32_t (&r)[4], const uint16_t* base, int stride, int k_base, int d_base) {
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

// ============================================================================
// PART 1: PEE AUDIO ENCODER KERNELS (32L ASR + 31L Diarizer + Speaker Fusion)
// ============================================================================

// QKV split + optional per-head LayerNorm (q_norm, k_norm) + NeoX half-split partial RoPE!
// Input: qkv [T, 3*D] F16 (D = H * Dh). Outputs: Q, K, V [H, T, Dh] F16.
// `grid = [T, H, 1], block = [128, 1, 1]` (works for Dh=128 ASR & Dh=64 Diarizer!).
// b0=qkv, b1=qk_ln_4xDh (0 if !qk_norm; packed [q_w(Dh), q_b(Dh), k_w(Dh), k_b(Dh)] F32),
// b2=Q_out, b3=K_out, b4=V_out.
// a0=T, a1=H, a2=Dh (64 or 128), a3=rotary_dims (64), f0=eps (1e-5), f1=rope_theta (10000.0).
extern "C" __global__ __launch_bounds__(128, 6) void nt_pee_qkv_norm_rope(const __grid_constant__ AsrOpArgs a) {
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float sm_s[4];
    __shared__ float sm_sq[4];
    uint32_t t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    uint32_t T = a.a0, H = a.a1, Dh = a.a2, rot = a.a3;
    uint32_t D = H * Dh;
    uint32_t wid = tid >> 5, lane = tid & 31;
    uint32_t n_warps = Dh >> 5; // 2 (Dh=64) or 4 (Dh=128)

    const __half* row = ((const __half*)a.b0) + (int64_t)t * (3u * D);
    int64_t dst_base = ((int64_t)h * T + t) * Dh;
    float qv = 0.f, kv = 0.f;
    if (tid < Dh) {
        uint32_t hd = h * Dh + tid;
        qv = __half2float(row[hd]);
        kv = __half2float(row[D + hd]);
        ((__half*)a.b4)[dst_base + tid] = row[2u * D + hd];
    }

    if (a.b1 != 0ull) {
        const float* ln_p = (const float*)a.b1;
        // Per-head LayerNorm on Q
        float qs = lf_warp_sum(qv), qsq = lf_warp_sum(qv * qv);
        if (lane == 0u && wid < n_warps) { sm_s[wid] = qs; sm_sq[wid] = qsq; }
        __syncthreads();
        float ms = 0.f, msq = 0.f;
        for (uint32_t w = 0u; w < n_warps; ++w) { ms += sm_s[w]; msq += sm_sq[w]; }
        float qm = ms / (float)Dh;
        float qis = rsqrtf(fmaxf(msq / (float)Dh - qm * qm, 0.f) + a.f0);
        if (tid < Dh) {
            qv = (qv - qm) * qis * __ldg(ln_p + tid) + __ldg(ln_p + Dh + tid);
        }
        __syncthreads();
        // Per-head LayerNorm on K
        float ks = lf_warp_sum(kv), ksq = lf_warp_sum(kv * kv);
        if (lane == 0u && wid < n_warps) { sm_s[wid] = ks; sm_sq[wid] = ksq; }
        __syncthreads();
        ms = 0.f; msq = 0.f;
        for (uint32_t w = 0u; w < n_warps; ++w) { ms += sm_s[w]; msq += sm_sq[w]; }
        float km = ms / (float)Dh;
        float kis = rsqrtf(fmaxf(msq / (float)Dh - km * km, 0.f) + a.f0);
        if (tid < Dh) {
            kv = (kv - km) * kis * __ldg(ln_p + 2u * Dh + tid) + __ldg(ln_p + 3u * Dh + tid);
        }
    }
    if (tid < Dh) { s_q[tid] = qv; s_k[tid] = kv; }
    __syncthreads();

    // NeoX half-split partial RoPE on [0 .. rot)
    uint32_t half_r = rot >> 1;
    if (tid < Dh) {
        float qo = s_q[tid], ko = s_k[tid];
        if (tid < rot) {
            uint32_t j = (tid < half_r) ? tid : (tid - half_r);
            float inv_freq = powf(a.f1, -(2.f * (float)j) / (float)rot);
            float ang = (float)t * inv_freq;
            float cs, sn;
            __sincosf(ang, &sn, &cs);
            if (tid < half_r) {
                float q1 = s_q[tid + half_r], k1 = s_k[tid + half_r];
                qo = qo * cs - q1 * sn;
                ko = ko * cs - k1 * sn;
            } else {
                float q0 = s_q[j], k0 = s_k[j];
                qo = q0 * sn + qo * cs;
                ko = k0 * sn + ko * cs;
            }
        }
        ((__half*)a.b2)[dst_base + tid] = __float2half(qo);
        ((__half*)a.b3)[dst_base + tid] = __float2half(ko);
    }
}

// Bidirectional Tensor-Core FlashAttention-2 for `Dh = 128` (PEE 32L ASR Encoder, H=10, Dh=128).
// `BQ = 64, BK = 32, 128` threads (`4` warps -> 16 queries/warp), double-buffered `cp.async.cg`, register-only softmax!
// `grid = [ceil(T / 64), H, 1], block = [128, 1, 1]`.
// b0=Q [H, T, 128] F16, b1=K [H, T, 128] F16, b2=V [H, T, 128] F16, b3=out [T, H*128] F16.
// a0=T, a1=H, f0=scale (1/sqrt(128)).
extern "C" __global__ __launch_bounds__(128, 2) void nt_pee_enc_attn_d128(const __grid_constant__ AsrOpArgs a) {
#if LF_ARCH >= 800
    constexpr int BQ = 64;
    constexpr int BK = 32;
    constexpr int D = 128;
    constexpr int D_STR = 136; // bank-conflict-free stride in uint16_t

    uint32_t q_tile = blockIdx.x;
    uint32_t h = blockIdx.y;
    uint32_t T = a.a0, H = a.a1;
    uint32_t q0 = q_tile * BQ;
    if (q0 >= T) return;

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

    const uint16_t* q_h = ((const uint16_t*)a.b0) + (int64_t)h * T * D;
    const uint16_t* k_h = ((const uint16_t*)a.b1) + (int64_t)h * T * D;
    const uint16_t* v_h = ((const uint16_t*)a.b2) + (int64_t)h * T * D;
    uint16_t* o_out = (uint16_t*)a.b3;

    // 128 threads -> 8 rows x 16 uint4s (128 halves = 256B/row)
    int lr0 = tid >> 4;
    int lc8 = (tid & 15) << 3;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int r = s * 8 + lr0;
        uint32_t gr = q0 + (uint32_t)r;
        uint16_t* dst = &sm.q[r][lc8];
        if (gr < T) lf_cp_async16(dst, q_h + (int64_t)gr * D + lc8);
        else *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
    }
    lf_cp_async_commit();
    lf_cp_async_wait<0>();
    __syncthreads();

    uint32_t qf[8][4];
#pragma unroll
    for (int di = 0; di < 8; ++di) {
        nt_ldsm4_a_u16(qf[di], &sm.q[0][0], D_STR, wid * 16, di * 16);
    }
    __syncthreads();

    auto stage_kv = [&](int buf, uint32_t k0) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int r = s * 8 + lr0;
            uint32_t gr = k0 + (uint32_t)r;
            uint16_t* dk = &sm.kv.k[buf][r][lc8];
            uint16_t* dv = &sm.kv.v[buf][r][lc8];
            if (gr < T) {
                lf_cp_async16(dk, k_h + (int64_t)gr * D + lc8);
                lf_cp_async16(dv, v_h + (int64_t)gr * D + lc8);
            } else {
                *(uint4*)dk = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)dv = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        lf_cp_async_commit();
    };

    float o[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.f;
    float m_lo = -FLT_MAX, l_lo = 0.f;
    float m_hi = -FLT_MAX, l_hi = 0.f;
    float scale_log2 = a.f0 * 1.4426950408889634f;

    uint32_t n_tiles = (T + BK - 1u) / BK;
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
        for (int di = 0; di < 8; ++di) {
            uint32_t kf0[4], kf1[4];
            nt_ldsm4_b_u16(kf0, &sm.kv.k[cur][0][0], D_STR, 0,  di * 16);
            nt_ldsm4_b_u16(kf1, &sm.kv.k[cur][0][0], D_STR, 16, di * 16);
            nt_mma_f16_m16n8k16(s_reg[0], qf[di], kf0[0], kf0[1]);
            nt_mma_f16_m16n8k16(s_reg[1], qf[di], kf0[2], kf0[3]);
            nt_mma_f16_m16n8k16(s_reg[2], qf[di], kf1[0], kf1[1]);
            nt_mma_f16_m16n8k16(s_reg[3], qf[di], kf1[2], kf1[3]);
        }

        float mb_lo = -FLT_MAX, mb_hi = -FLT_MAX;
        bool has_tail = (k0 + BK > T);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            uint32_t c0 = k0 + (uint32_t)(nt * 8 + 2 * t);
            float v0 = (!has_tail || c0 < T)      ? (s_reg[nt][0] * scale_log2) : -1e30f;
            float v1 = (!has_tail || c0 + 1u < T) ? (s_reg[nt][1] * scale_log2) : -1e30f;
            float v2 = (!has_tail || c0 < T)      ? (s_reg[nt][2] * scale_log2) : -1e30f;
            float v3 = (!has_tail || c0 + 1u < T) ? (s_reg[nt][3] * scale_log2) : -1e30f;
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
            pf[kp][kh * 2 + 0] = nt_pack_half2(p0, p1);
            pf[kp][kh * 2 + 1] = nt_pack_half2(p2, p3);
        }
        lb_lo += __shfl_xor_sync(0xffffffffu, lb_lo, 1);
        lb_lo += __shfl_xor_sync(0xffffffffu, lb_lo, 2);
        lb_hi += __shfl_xor_sync(0xffffffffu, lb_hi, 1);
        lb_hi += __shfl_xor_sync(0xffffffffu, lb_hi, 2);
        l_lo = fmaf(l_lo, a_lo, lb_lo);
        l_hi = fmaf(l_hi, a_hi, lb_hi);
        if (kt > 0u) {
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o[dt][0] *= a_lo; o[dt][1] *= a_lo;
                o[dt][2] *= a_hi; o[dt][3] *= a_hi;
            }
        }

#pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                uint32_t vf[4];
                nt_ldsm4_bt_u16(vf, &sm.kv.v[cur][0][0], D_STR, kp * 16, dp * 16);
                nt_mma_f16_m16n8k16(o[2 * dp + 0], pf[kp], vf[0], vf[1]);
                nt_mma_f16_m16n8k16(o[2 * dp + 1], pf[kp], vf[2], vf[3]);
            }
        }
        if (kt + 1u < n_tiles) __syncthreads();
    }

    float il_lo = (l_lo > 0.f) ? (1.f / l_lo) : 0.f;
    float il_hi = (l_hi > 0.f) ? (1.f / l_hi) : 0.f;
    uint32_t qt0 = q0 + (uint32_t)(wid * 16 + g);
    uint32_t qt1 = qt0 + 8u;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        uint32_t d0 = (uint32_t)(dt * 8 + 2 * t);
        if (qt0 < T) *(uint32_t*)(o_out + (int64_t)qt0 * (H * D) + h * D + d0) = nt_pack_half2(o[dt][0] * il_lo, o[dt][1] * il_lo);
        if (qt1 < T) *(uint32_t*)(o_out + (int64_t)qt1 * (H * D) + h * D + d0) = nt_pack_half2(o[dt][2] * il_hi, o[dt][3] * il_hi);
    }
#else
    (void)a;
#endif
}

// Vectorized in-place F16 Bias + Exact GELU(erf) (`0.5 * x * (1 + erff(x * 0.70710678f))`).
// `grid = [ceil((D/4)/256), T, 1], block = [256, 1, 1]`.
// b0=x [T, D] F16, b1=bias [D] F32, a0=D.
extern "C" __global__ __launch_bounds__(256, 4) void nt_pee_bias_gelu_erf_f16(const __grid_constant__ AsrOpArgs a) {
    uint32_t c4 = blockIdx.x * 256u + threadIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t D4 = a.a0 >> 2;
    if (c4 < D4) {
        uint2* xp = ((uint2*)a.b0) + (int64_t)t * D4 + c4;
        uint2 u = *xp;
        float4 bv = __ldg(((const float4*)a.b1) + c4);
        float2 p0 = nt_unpack_half2(u.x);
        float2 p1 = nt_unpack_half2(u.y);
        auto ge = [](float v) { return 0.5f * v * (1.f + erff(v * 0.7071067811865475f)); };
        *xp = make_uint2(nt_pack_half2(ge(p0.x + bv.x), ge(p0.y + bv.y)),
                         nt_pack_half2(ge(p1.x + bv.z), ge(p1.y + bv.w)));
    }
}

// Diarizer head `subpixel_upsample`: Conv1d(192 -> 1536, k=3, s=1, p=1) + bias + ReLU -> F16 [8*T, 192].
// Input: x [T, 192] F16 (+ bias_enc [192] F32 added inline!).
// Weight layout in GGUF `diar.head.subpixel_upsample.weight`: [ne0=3 (k), ne1=192 (c_in), ne2=1536 (c_out)] F16.
// Output reshape: out_c = sub * 192 + d (sub=0..7, d=0..191) -> out[t*8 + sub, d] = relu(sum + bias[out_c])!
// `grid = [T, 1536 / 32 = 48, 1], block = [256, 1, 1]` (8 warps, 4 out_c/warp -> wait: 1 warp per 4 out_c, or 1 warp per out_c with block=256 -> 8 out_c/CTA, grid=[T, 192, 1]).
extern "C" __global__ __launch_bounds__(256, 4) void nt_pee_diar_upsample_relu(const __grid_constant__ AsrOpArgs a) {
    __shared__ float s_x[3][192]; // x[t-1], x[t], x[t+1]
    uint32_t t = blockIdx.x;
    uint32_t oc_base = blockIdx.y * 8u;
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t T = a.a0;
    const __half* x = (const __half*)a.b0;
    const float* x_bias = (const float*)a.b1;
    for (uint32_t idx = tid; idx < 3u * 192u; idx += 256u) {
        uint32_t k = idx / 192u;
        uint32_t c = idx - k * 192u;
        int tt = (int)t + (int)k - 1;
        s_x[k][c] = (tt >= 0 && tt < (int)T) ? (__half2float(x[(int64_t)tt * 192 + c]) + __ldg(x_bias + c)) : 0.f;
    }
    __syncthreads();

    uint32_t oc = oc_base + wid;
    if (oc < 1536u) {
        const __half* w_oc = ((const __half*)a.b2) + (int64_t)oc * (192u * 3u);
        float acc = 0.f;
        for (uint32_t c = lane; c < 192u; c += 32u) {
            const __half* w_c = w_oc + c * 3u;
            acc = fmaf(__half2float(__ldg(w_c + 0)), s_x[0][c],
                  fmaf(__half2float(__ldg(w_c + 1)), s_x[1][c],
                  fmaf(__half2float(__ldg(w_c + 2)), s_x[2][c], acc)));
        }
        acc = lf_warp_sum(acc);
        if (lane == 0u) {
            float v = fmaxf(acc + __ldg(((const float*)a.b3) + oc), 0.f);
            uint32_t sub = oc / 192u;
            uint32_t d = oc - sub * 192u;
            ((__half*)a.b4)[(int64_t)(t * 8u + sub) * 192 + d] = __float2half(v);
        }
    }
}

// Vectorized Bias + ReLU in-place on F16 [N, D] (for diar.head.first_hidden_to_hidden D=192).
// `grid = [ceil(D / 64), N, 1], block = [64, 1, 1]`.
extern "C" __global__ __launch_bounds__(64, 8) void nt_pee_bias_relu_f16(const __grid_constant__ AsrOpArgs a) {
    uint32_t c = blockIdx.x * 64u + threadIdx.x;
    uint32_t r = blockIdx.y;
    uint32_t D = a.a0;
    if (c < D) {
        __half* p = ((__half*)a.b0) + (int64_t)r * D + c;
        float v = __half2float(*p) + __ldg(((const float*)a.b1) + c);
        *p = __float2half(fmaxf(v, 0.f));
    }
}

// Diarizer pool (10ms -> 80ms mask-weighted avg) + speaker threshold + fusion LayerNorm + diar_kernel + asr_norm!
// `grid = [T_enc, 1, 1], block = [256, 1, 1]`.
// b0=spk_logits [8*T_enc, 8] F16, b1=spk_bias [8] F32,
// b2=diar_norm_w [8] F32, b3=diar_norm_b [8] F32, b4=diar_kernel [8, 1280] F32,
// b5=asr_out [T_enc, 1280] F16, b6=asr_norm_w [1280] F32, b7=asr_norm_b [1280] F32,
// Wait: AsrOpArgs has b0..b7 (8 ptrs) -> pack (asr_norm_w, asr_norm_b, diar_norm_w, diar_norm_b, spk_bias)
// OR overwrite asr_out in-place with `fused [T_enc, 1280]` F16! Let's overwrite `b5` (asr_out) in-place!
// Packing: b1 = [spk_bias(8), diar_norm_w(8), diar_norm_b(8)] (24 floats!),
//          b2 = diar_kernel [8, 1280] F32, b3 = asr_norm_w [1280], b4 = asr_norm_b [1280],
//          b5 = asr_out_and_fused [T_enc, 1280] F16 (in-place!).
// a0=T_mel, a1=D_asr(1280), a2=n_spk(8), f0=threshold(0.5), f1=eps(1e-5).
extern "C" __global__ __launch_bounds__(256, 4) void nt_pee_fuse_inplace_f16(const __grid_constant__ AsrOpArgs a) {
    __shared__ float s_ln_spk[8];
    __shared__ float sm_s[8];
    __shared__ float sm_sq[8];
    uint32_t t = blockIdx.x;
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t T_mel = a.a0, D = a.a1, n_spk = a.a2;

    // 1. Mask-weighted 8-frame avg pool of sigmoid(spk_logits + spk_bias) -> threshold -> LayerNorm(8)
    if (tid < 8u) {
        const float* p24 = (const float*)a.b1;
        float sb = p24[tid];
        const __half* lg = (const __half*)a.b0;
        float num = 0.f, den = 0.f;
        for (uint32_t k = 0u; k < 8u; ++k) {
            uint32_t mf = t * 8u + k;
            if (mf < T_mel) {
                float logit = __half2float(lg[(int64_t)mf * n_spk + tid]) + sb;
                float prob = 1.f / (1.f + __expf(-logit));
                num += prob;
                den += 1.f;
            }
        }
        float p80 = (den > 0.f) ? (num / den) : 0.f;
        float bin = (p80 > a.f0) ? 1.f : 0.f;
        s_ln_spk[tid] = bin;
    }
    __syncthreads();
    if (tid == 0u) {
        const float* p24 = (const float*)a.b1;
        float s = 0.f, sq = 0.f;
        for (uint32_t j = 0u; j < 8u; ++j) { s += s_ln_spk[j]; sq += s_ln_spk[j] * s_ln_spk[j]; }
        float m = s * 0.125f;
        float is = rsqrtf(fmaxf(sq * 0.125f - m * m, 0.f) + a.f1);
        for (uint32_t j = 0u; j < 8u; ++j) {
            s_ln_spk[j] = (s_ln_spk[j] - m) * is * p24[8u + j] + p24[16u + j];
        }
    }
    __syncthreads();

    // 2. LayerNorm(D)(asr_out[t]) + sum_s(ln_spk[s] * diar_kernel[s, d]) -> in-place F16
    __half* row = ((__half*)a.b5) + (int64_t)t * D;
    float s = 0.f, sq = 0.f;
    for (uint32_t i = tid; i < D; i += 256u) {
        float v = __half2float(row[i]);
        s += v;
        sq = fmaf(v, v, sq);
    }
    s = lf_warp_sum(s);
    sq = lf_warp_sum(sq);
    if (lane == 0u) { sm_s[wid] = s; sm_sq[wid] = sq; }
    __syncthreads();
    float mean = ((sm_s[0]+sm_s[1]) + (sm_s[2]+sm_s[3]) + (sm_s[4]+sm_s[5]) + (sm_s[6]+sm_s[7])) / (float)D;
    float var  = ((sm_sq[0]+sm_sq[1]) + (sm_sq[2]+sm_sq[3]) + (sm_sq[4]+sm_sq[5]) + (sm_sq[6]+sm_sq[7])) / (float)D - mean * mean;
    float inv_std = rsqrtf(fmaxf(var, 0.f) + a.f1);

    const float* dk = (const float*)a.b2;
    const float* aw = (const float*)a.b3;
    const float* ab = (const float*)a.b4;
    for (uint32_t i = tid; i < D; i += 256u) {
        float v = (__half2float(row[i]) - mean) * inv_std * __ldg(aw + i) + __ldg(ab + i);
        float inf = 0.f;
#pragma unroll
        for (uint32_t sp = 0u; sp < 8u; ++sp) {
            inf = fmaf(s_ln_spk[sp], __ldg(dk + (int64_t)sp * D + i), inf);
        }
        row[i] = __float2half(v + inf);
    }
}

// Convert F16 [T, D] + bias [D] F32 -> F32 [T, D] (for PEE `fusion.proj` -> LLM hidden embeddings).
// `grid = [ceil(D / 256), T, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void nt_pee_f16_bias_to_f32(const __grid_constant__ AsrOpArgs a) {
    uint32_t c = blockIdx.x * 256u + threadIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t D = a.a0;
    if (c < D) {
        float v = __half2float(((const __half*)a.b0)[(int64_t)t * D + c]) + __ldg(((const float*)a.b1) + c);
        ((float*)a.b2)[(int64_t)t * D + c] = v;
    }
}

// ============================================================================
// PART 2: 52-LAYER HYBRID `nemotron_h_moe` LLM KERNELS
// ============================================================================

// Token embedding lookup (BF16 [V, D] -> F32 [T, D]).
// When `a1 != 0`: M=1 graphed decode reading `tok = ((const uint32_t*)b2)[0]`.
// When `a1 == 0`: T tokens reading `tok = ((const uint32_t*)b2)[blockIdx.y]`.
// `grid = [ceil(D / 256), T, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void nt_embed_bf16_to_f32(const __grid_constant__ AsrOpArgs a) {
    uint32_t c = blockIdx.x * 256u + threadIdx.x;
    uint32_t r = blockIdx.y;
    uint32_t D = a.a0;
    if (c < D) {
        uint32_t tok = (a.a1 != 0u) ? ((const uint32_t*)a.b2)[0] : ((const uint32_t*)a.b2)[r];
        bf16_t w = ((const bf16_t*)a.b0)[(int64_t)tok * D + c];
        ((float*)a.b1)[(int64_t)r * D + c] = __bfloat162float(w);
    }
}

// Warp-level inline Q8_1_32 quantization (32-elem shared scale `d` + separate lo16/hi16 sums ->
// 100% compatible with BOTH `IMMA32` 32-elem AND `dp4a` 16-elem kernels!).
LF_DEV void nt_warp_quant_q8_16(float y, uint32_t lane, int64_t g32, int8_t* q8_base, float2* ds_base) {
    float amax = lf_warp_max(fabsf(y));
    float d = amax * (1.f / 127.f);
    float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
    int q = max(-127, min(127, __float2int_rn(y * inv)));
    q8_base[g32 * 32 + (int64_t)lane] = (int8_t)q;
    uint32_t half_mask = (lane < 16u) ? 0x0000FFFFu : 0xFFFF0000u;
    int s16 = q;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) s16 += __shfl_xor_sync(half_mask, s16, off);
    if ((lane & 15u) == 0u) {
        ds_base[g32 * 2 + (int64_t)(lane >> 4)] = make_float2(d, d * (float)s16);
    }
}

// RMSNorm: F32 [T, D] -> BF16 [T, D] + optional fused Q8_1_16 (when `b4 != 0`!).
// Eliminates separate `qsc_quant_x_q8_1_16` launches across all 52 layers!
// `grid = [T, 1, 1], block = [256, 1, 1]`.
// b0=h [T, D] F32, b1=w [D] F32, b2=out [T, D] BF16, b4=x_q8 (or 0), b5=x_ds (or 0).
// a0=D (multiple of 32), f0=eps (1e-5).
extern "C" __global__ __launch_bounds__(256, 4) void nt_rmsnorm_f32_to_bf16(const __grid_constant__ AsrOpArgs a) {
    __shared__ float sm_sq[8];
    uint32_t t = blockIdx.x;
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t D = a.a0;
    const float* h = ((const float*)a.b0) + (int64_t)t * D;
    float sq = 0.f;
    for (uint32_t i = tid; i < D; i += 256u) {
        float v = h[i];
        sq = fmaf(v, v, sq);
    }
    sq = lf_warp_sum(sq);
    if (lane == 0u) sm_sq[wid] = sq;
    __syncthreads();
    float tot = (sm_sq[0]+sm_sq[1]) + (sm_sq[2]+sm_sq[3]) + (sm_sq[4]+sm_sq[5]) + (sm_sq[6]+sm_sq[7]);
    float inv = rsqrtf(tot / (float)D + a.f0);
    const float* w = (const float*)a.b1;
    bf16_t* out = ((bf16_t*)a.b2) + (int64_t)t * D;
    int8_t* q8_row = a.b4 ? (((int8_t*)a.b4) + (int64_t)t * D) : nullptr;
    float2* ds_row = a.b5 ? (((float2*)a.b5) + (int64_t)t * (D >> 4)) : nullptr;
    uint32_t n_grp = D >> 5;
    for (uint32_t g = wid; g < n_grp; g += 8u) {
        uint32_t i = g * 32u + lane;
        float y = h[i] * inv * __ldg(w + i);
        out[i] = __float2bfloat16(y);
        if (q8_row) nt_warp_quant_q8_16(y, lane, (int64_t)g, q8_row, ds_row);
    }
}

// Residual add: h[i] += __bfloat162float(sub[i]). `grid = [ceil(N / 256), 1, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void nt_add_bf16_to_f32(const __grid_constant__ AsrOpArgs a) {
    uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < a.a0) {
        ((float*)a.b0)[i] += __bfloat162float(((const bf16_t*)a.b1)[i]);
    }
}

// Mamba-2 Causal Depthwise Conv1d (k=4) + Bias + SiLU over `xBC` inside `zxBCdt [T, 10304]` BF16!
// Layout of `zxBCdt[t]`: z [0..4096], xBC [4096..10240] (6144 channels), dt [10240..10304].
// `conv_state` is [3, 6144] F32 (oldest at row 0, newest at row 2).
// `ssm_conv1d.weight` in GGUF is [ne0=4, ne1=6144] F32 -> w[c * 4 + k] (k=0 oldest, k=3 current!).
// Writes `xbc_out [T, 6144]` F32 AND updates `conv_state [3, 6144]` F32 in-place!
// `grid = [ceil(C / 256), 1, 1], block = [256, 1, 1]` (each thread processes all T tokens for 1 channel c -> zero races!).
// b0=zxBCdt [T, in_proj] BF16, b1=conv_w [C, 4] F32, b2=conv_b [C] F32, b3=conv_state [3, C] F32, b4=xbc_out [T, C] F32.
// a0=T, a1=C (6144), a2=in_proj_dim (10304), a3=xbc_off (4096).
extern "C" __global__ __launch_bounds__(256, 4) void nt_mamba2_conv1d_silu(const __grid_constant__ AsrOpArgs a) {
    uint32_t c = blockIdx.x * 256u + threadIdx.x;
    uint32_t T = a.a0, C = a.a1, stride = a.a2, xoff = a.a3;
    if (c >= C) return;

    const bf16_t* zxb = (const bf16_t*)a.b0;
    const float* cw = ((const float*)a.b1) + (int64_t)c * 4;
    float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
    float bias = __ldg(((const float*)a.b2) + c);
    float* cst = (float*)a.b3;
    float s0 = cst[(int64_t)0 * C + c];
    float s1 = cst[(int64_t)1 * C + c];
    float s2 = cst[(int64_t)2 * C + c];
    float* out = (float*)a.b4;

    for (uint32_t t = 0u; t < T; ++t) {
        float x = __bfloat162float(zxb[(int64_t)t * stride + xoff + c]);
        float v = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, fmaf(w3, x, bias))));
        float y = v / (1.f + __expf(-v)); // SiLU
        out[(int64_t)t * C + c] = y;
        s0 = s1; s1 = s2; s2 = x;
    }
    cst[(int64_t)0 * C + c] = s0;
    cst[(int64_t)1 * C + c] = s1;
    cst[(int64_t)2 * C + c] = s2;
}

// Register-Resident Warp-per-(head, p_dim) Mamba-2 SSM Scan + D-skip + SiLU(z) Gate!
// Exact match to `llama.cpp` `ggml_ssm_scan` + `y += x * D` + `y *= silu(z)`!
// `H = 64, P = 64 -> 4096` warps total (`grid = [512, 1, 1], block = [256, 1, 1]` = 8 warps/CTA -> 4096 warps!).
// Each warp holds all `N = 128` state floats in 4 registers (`state[4]` x 32 lanes) across all T prefill tokens!
// b0=zxBCdt [T, 10304] BF16 (reads z[0..4096] & dt_raw[10240..10304]),
// b1=xbc_out [T, 6144] F32 (reads x[0..4096], B[4096..5120], C[5120..6144]),
// b2=ssm_dt_bias [64] F32, b3=ssm_a [64] F32, b4=ssm_d [64] F32,
// b5=ssm_state [64, 64, 128] F32 (in-place!), b6=y_out [T, 4096] F32.
// a0=T, a1=in_proj_dim(10304), a2=dt_off(10240).
extern "C" __global__ __launch_bounds__(256, 4) void nt_mamba2_ssm_scan_f32(const __grid_constant__ AsrOpArgs a) {
    uint32_t wid_global = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (wid_global >= 4096u) return;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t h = wid_global >> 6;     // 0..63
    uint32_t g = h >> 3;              // 0..7 (8 heads/group)
    uint32_t T = a.a0, stride_in = a.a1, dt_off = a.a2;

    const bf16_t* zxb = (const bf16_t*)a.b0;
    const float* xbc = (const float*)a.b1;
    float dt_b = __ldg(((const float*)a.b2) + h);
    float a_val = __ldg(((const float*)a.b3) + h);
    float d_val = __ldg(((const float*)a.b4) + h);
    float* st_ptr = ((float*)a.b5) + (int64_t)wid_global * 128;
    float* y_out = (float*)a.b6;

    float s0 = st_ptr[lane +  0u];
    float s1 = st_ptr[lane + 32u];
    float s2 = st_ptr[lane + 64u];
    float s3 = st_ptr[lane + 96u];

    uint32_t b_off = 4096u + g * 128u;
    uint32_t c_off = 5120u + g * 128u;

    for (uint32_t t = 0u; t < T; ++t) {
        const float* xbc_t = xbc + (int64_t)t * 6144;
        float x_val = xbc_t[wid_global];
        float dt_in = __bfloat162float(zxb[(int64_t)t * stride_in + dt_off + h]) + dt_b;
        float dt = (dt_in <= 20.f) ? log1pf(__expf(dt_in)) : dt_in;
        float dA = __expf(dt * a_val);
        float x_dt = x_val * dt;

        float b0 = xbc_t[b_off + lane +  0u], c0 = xbc_t[c_off + lane +  0u];
        float b1 = xbc_t[b_off + lane + 32u], c1 = xbc_t[c_off + lane + 32u];
        float b2 = xbc_t[b_off + lane + 64u], c2 = xbc_t[c_off + lane + 64u];
        float b3 = xbc_t[b_off + lane + 96u], c3 = xbc_t[c_off + lane + 96u];

        s0 = fmaf(s0, dA, b0 * x_dt);
        s1 = fmaf(s1, dA, b1 * x_dt);
        s2 = fmaf(s2, dA, b2 * x_dt);
        s3 = fmaf(s3, dA, b3 * x_dt);

        float acc = fmaf(s0, c0, fmaf(s1, c1, fmaf(s2, c2, s3 * c3)));
        acc = lf_warp_sum(acc);
        if (lane == 0u) {
            float y = acc + x_val * d_val;
            float z = __bfloat162float(zxb[(int64_t)t * stride_in + wid_global]);
            float silu_z = z / (1.f + __expf(-z));
            y_out[(int64_t)t * 4096 + wid_global] = y * silu_z;
        }
    }
    st_ptr[lane +  0u] = s0;
    st_ptr[lane + 32u] = s1;
    st_ptr[lane + 64u] = s2;
    st_ptr[lane + 96u] = s3;
}

// Grouped RMSNorm (8 groups of 512, eps=1e-5) x ssm_norm [4096] -> BF16 [T, 4096] + optional fused Q8_1_16 (`b3 != 0`)!
// `grid = [T, 8, 1], block = [256, 1, 1]`.
// b0=y_in [T, 4096] F32, b1=ssm_norm [4096] F32, b2=out [T, 4096] BF16, b3=x_q8 (or 0), b4=x_ds (or 0), f0=eps(1e-5).
extern "C" __global__ __launch_bounds__(256, 4) void nt_mamba2_gnorm_to_bf16(const __grid_constant__ AsrOpArgs a) {
    __shared__ float sm_sq[8];
    uint32_t t = blockIdx.x, g = blockIdx.y;
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const float* row = ((const float*)a.b0) + (int64_t)t * 4096 + g * 512u;
    float v0 = row[tid], v1 = row[tid + 256u];
    float sq = lf_warp_sum(v0 * v0 + v1 * v1);
    if (lane == 0u) sm_sq[wid] = sq;
    __syncthreads();
    float tot = (sm_sq[0]+sm_sq[1]) + (sm_sq[2]+sm_sq[3]) + (sm_sq[4]+sm_sq[5]) + (sm_sq[6]+sm_sq[7]);
    float inv = rsqrtf(tot * (1.f / 512.f) + a.f0);
    const float* w = ((const float*)a.b1) + g * 512u;
    bf16_t* out = ((bf16_t*)a.b2) + (int64_t)t * 4096 + g * 512u;
    float y0 = v0 * inv * __ldg(w + tid);
    float y1 = v1 * inv * __ldg(w + tid + 256u);
    out[tid]        = __float2bfloat16(y0);
    out[tid + 256u] = __float2bfloat16(y1);
    if (a.b3 != 0ull) {
        int8_t* q8_row = ((int8_t*)a.b3) + (int64_t)t * 4096;
        float2* ds_row = ((float2*)a.b4) + (int64_t)t * 256;
        nt_warp_quant_q8_16(y0, lane, (int64_t)(g * 16u + wid),      q8_row, ds_row);
        nt_warp_quant_q8_16(y1, lane, (int64_t)(g * 16u + wid + 8u), q8_row, ds_row);
    }
}

// ReLU^2 in-place on BF16 + optional fused Q8_1_16 (`b1 != 0`) for shared expert `ffn_up_shexp` -> `ffn_down_shexp`!
// `grid = [ceil(D / 256), T, 1], block = [256, 1, 1]`.
// b0=x [T, D] BF16, b1=x_q8 (or 0), b2=x_ds (or 0), a0=D (multiple of 32).
extern "C" __global__ __launch_bounds__(256, 4) void nt_relu2_bf16(const __grid_constant__ AsrOpArgs a) {
    uint32_t t = blockIdx.y;
    uint32_t wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint32_t g = blockIdx.x * 8u + wid;
    uint32_t c = g * 32u + lane;
    uint32_t D = a.a0;
    if (c < D) {
        bf16_t* p = ((bf16_t*)a.b0) + (int64_t)t * D + c;
        float r = fmaxf(__bfloat162float(*p), 0.f);
        float y = r * r;
        *p = __float2bfloat16(y);
        if (a.b1 != 0ull) {
            nt_warp_quant_q8_16(y, lane, (int64_t)g, ((int8_t*)a.b1) + (int64_t)t * D, ((float2*)a.b2) + (int64_t)t * (D >> 4));
        }
    }
}

// MoE Sigmoid + exp_probs_b Top-6 Router + CSR Expert Sort!
// Stage 1 (`nt_moe_router_top6`): `grid = [T, 1, 1], block = [128, 1, 1]`.
// b0=logits [T, 128] F32 (from BF16/F32 router matmul), b1=exp_probs_b [128] F32,
// b2=top_ids [T, 6] i32, b3=weights [T, 6] F32, b4=expert_offsets [128 + 1 + 6] i32 (when T==1 writes O(1) slots too!).
// a0=T, a1=n_experts(128), a2=top_k(6), f0=routed_scaling_factor(2.5).
extern "C" __global__ __launch_bounds__(128, 4) void nt_moe_router_top6(const __grid_constant__ AsrOpArgs a) {
    __shared__ float s_prob[128];
    __shared__ float s_sel[128];
    uint32_t t = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t E = a.a1, K = a.a2;
    if (tid < E) {
        float lg = ((const float*)a.b0)[(int64_t)t * E + tid];
        float p = 1.f / (1.f + __expf(-lg));
        s_prob[tid] = p;
        s_sel[tid] = p + __ldg(((const float*)a.b1) + tid);
    }
    __syncthreads();
    if (tid == 0u) {
        int32_t* ids = ((int32_t*)a.b2) + (int64_t)t * K;
        float* ws = ((float*)a.b3) + (int64_t)t * K;
        float wsum = 0.f;
        for (uint32_t k = 0u; k < K; ++k) {
            float bv = -FLT_MAX;
            uint32_t bi = 0u;
            for (uint32_t e = 0u; e < E; ++e) {
                float v = s_sel[e];
                if (v > bv) { bv = v; bi = e; }
            }
            s_sel[bi] = -FLT_MAX;
            ids[k] = (int32_t)bi;
            float pk = s_prob[bi];
            ws[k] = pk;
            wsum += pk;
        }
        float inv = (wsum > 0.f) ? (a.f0 / wsum) : 0.f;
        for (uint32_t k = 0u; k < K; ++k) ws[k] *= inv;
        if (a.a0 == 1u && a.b4 != 0ull) {
            int32_t* eo = (int32_t*)a.b4;
            for (uint32_t k = 0u; k < K; ++k) eo[E + 1u + k] = ids[k];
        }
    }
}

// CSR Expert Grouping for prefill (`T >= 1`, `E = 128`, `K = 6`):
// Builds `expert_offsets[0..E+1]` and `dst2src[0..T*K]` (exact layout consumed by `qsc_moe_w2_*`!).
// `grid = [1, 1, 1], block = [128, 1, 1]`.
// b0=top_ids [T * K] i32, b1=expert_offsets [E + 1] i32, b2=dst2src [T * K] i32.
// a0=total_pairs (T * K), a1=E (128).
extern "C" __global__ __launch_bounds__(128, 2) void nt_moe_sort_csr(const __grid_constant__ AsrOpArgs a) {
    __shared__ int32_t s_cnt[128];
    __shared__ int32_t s_off[129];
    uint32_t tid = threadIdx.x;
    uint32_t N = a.a0, E = a.a1;
    const int32_t* ids = (const int32_t*)a.b0;
    s_cnt[tid] = 0;
    __syncthreads();
    for (uint32_t i = tid; i < N; i += 128u) {
        int32_t e = ids[i];
        if (e >= 0 && (uint32_t)e < E) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0u) {
        int32_t acc = 0;
        for (uint32_t e = 0u; e < E; ++e) {
            s_off[e] = acc;
            acc += s_cnt[e];
            s_cnt[e] = s_off[e]; // reuse s_cnt as write cursor!
        }
        s_off[E] = acc;
    }
    __syncthreads();
    int32_t* eo = (int32_t*)a.b1;
    eo[tid] = s_off[tid];
    if (tid == 0u) eo[E] = s_off[E];
    int32_t* dst2src = (int32_t*)a.b2;
    for (uint32_t i = tid; i < N; i += 128u) {
        int32_t e = ids[i];
        if (e >= 0 && (uint32_t)e < E) {
            int32_t pos = atomicAdd(&s_cnt[e], 1);
            dst2src[pos] = (int32_t)i;
        }
    }
}

// Router linear matmul: BF16 [T, D] @ F32 [E, D]^T -> F32 [T, E] (`E = 128, D = 2688`).
// `grid = [T, 16, 1], block = [256, 1, 1]` (8 warps = 8 expert rows/CTA).
// b0=x [T, D] BF16, b1=w [E, D] F32, b2=out [T, E] F32. a0=D, a1=E.
extern "C" __global__ __launch_bounds__(256, 4) void nt_router_matmul_f32(const __grid_constant__ AsrOpArgs a) {
    uint32_t t = blockIdx.x;
    uint32_t wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint32_t e = blockIdx.y * 8u + wid;
    uint32_t D = a.a0, E = a.a1;
    if (e >= E) return;
    const bf16_t* x = ((const bf16_t*)a.b0) + (int64_t)t * D;
    const float* w = ((const float*)a.b1) + (int64_t)e * D;
    float acc = 0.f;
    for (uint32_t i = lane; i < D; i += 32u) {
        acc = fmaf(__bfloat162float(x[i]), __ldg(w + i), acc);
    }
    acc = lf_warp_sum(acc);
    if (lane == 0u) ((float*)a.b2)[(int64_t)t * E + e] = acc;
}

// Fast `M == 1` Ungated `ReLU^2` MoE Up-Projection (`ffn_up_exps` [hidden, inter, E]) -> Q8_1 `(mid_q8, mid_ds)`!
// Exact `(mid_q8, mid_ds)` 16-element layout consumed directly by `qsc_moe_w2_*_m1`!
// `grid = [top_k, inter / 16, 1], block = [256, 1, 1]` (8 warps -> 2 rows/warp = 16 rows/CTA -> 1 Q8_1 sub-block!).
template <int FMT>
LF_DEV void nt_moe_up_relu2_m1_impl(const QscMoeArgs& a) {
    __shared__ float s_out[16];
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;   // 0..7
    int lane = tid & 31;
    int slot = (int)blockIdx.x;
    if (slot >= a.top_k) return;
    int exp_id = __ldg(a.expert_offsets + a.n_experts + 1 + slot);
    int inter_base = (int)blockIdx.y * 16;
    float exp_sc = a.w13_exp_scale ? __ldg(a.w13_exp_scale + exp_id) : 1.f;

    int be, cpb, ppb;
    qsc_fmt_geom(FMT < 0 ? a.w13_fmt : FMT, be, cpb, ppb);
    int n_blocks = a.hidden / be;
    int64_t rc_stride = (int64_t)n_blocks * cpb;
    int64_t rp_stride = (int64_t)n_blocks * ppb;
    const uint8_t* exp_c = a.w13_codes + (int64_t)exp_id * a.inter * rc_stride;
    const uint8_t* exp_p = a.w13_params + (int64_t)exp_id * a.inter * rp_stride;

    int n_b32 = a.hidden >> 5;
    int n_sub16 = a.hidden >> 4;
    const int32_t* xq4 = (const int32_t*)a.x_q8;

    int lc0 = wid;
    int lc1 = wid + 8;
    int ch0 = inter_base + lc0;
    int ch1 = inter_base + lc1;
    const uint8_t* rc0 = exp_c + (int64_t)ch0 * rc_stride;
    const uint8_t* rp0 = exp_p + (int64_t)ch0 * rp_stride;
    const uint8_t* rc1 = exp_c + (int64_t)ch1 * rc_stride;
    const uint8_t* rp1 = exp_p + (int64_t)ch1 * rp_stride;

    float a0 = 0.f, a1 = 0.f;
    if constexpr (FMT == QSC_FMT_IQ4NL) {
        for (int b32 = lane; b32 < n_b32; b32 += 32) {
            int s0 = b32 * 2;
            float2 ds0 = __ldg(a.x_ds + s0);
            float2 ds1 = __ldg(a.x_ds + s0 + 1);
            int xm[8];
            const int32_t* xbp = xq4 + b32 * 8;
            int4 xlo = __ldg((const int4*)(xbp + 0));
            int4 xhi = __ldg((const int4*)(xbp + 4));
            xm[0]=xlo.x; xm[1]=xlo.y; xm[2]=xlo.z; xm[3]=xlo.w;
            xm[4]=xhi.x; xm[5]=xhi.y; xm[6]=xhi.z; xm[7]=xhi.w;
            uint32_t w8[8]; float dl;
            qsc_iq4nl_sub32(rc0, rp0, b32, exp_sc, w8, dl);
            int id0 = __dp4a((int)w8[0], xm[0], __dp4a((int)w8[1], xm[1], __dp4a((int)w8[2], xm[2], __dp4a((int)w8[3], xm[3], 0))));
            int id1 = __dp4a((int)w8[4], xm[4], __dp4a((int)w8[5], xm[5], __dp4a((int)w8[6], xm[6], __dp4a((int)w8[7], xm[7], 0))));
            a0 += dl * fmaf(ds0.x, (float)id0, ds1.x * (float)id1);
            qsc_iq4nl_sub32(rc1, rp1, b32, exp_sc, w8, dl);
            id0 = __dp4a((int)w8[0], xm[0], __dp4a((int)w8[1], xm[1], __dp4a((int)w8[2], xm[2], __dp4a((int)w8[3], xm[3], 0))));
            id1 = __dp4a((int)w8[4], xm[4], __dp4a((int)w8[5], xm[5], __dp4a((int)w8[6], xm[6], __dp4a((int)w8[7], xm[7], 0))));
            a1 += dl * fmaf(ds0.x, (float)id0, ds1.x * (float)id1);
        }
    } else if constexpr (FMT == QSC_FMT_NVFP4) {
        for (int b32 = lane; b32 < n_b32; b32 += 32) {
            int s0 = b32 * 2;
            float2 ds0 = __ldg(a.x_ds + s0);
            float2 ds1 = __ldg(a.x_ds + s0 + 1);
            const int32_t* xbp = xq4 + b32 * 8;
            int4 xlo = __ldg((const int4*)(xbp + 0));
            int4 xhi = __ldg((const int4*)(xbp + 4));
            uint32_t w8[8]; float dl0, dl1;
            qsc_nvfp4_sub32(rc0, rp0, b32, exp_sc, w8, dl0, dl1);
            int id0 = __dp4a((int)w8[0], xlo.x, __dp4a((int)w8[1], xlo.y, __dp4a((int)w8[2], xlo.z, __dp4a((int)w8[3], xlo.w, 0))));
            int id1 = __dp4a((int)w8[4], xhi.x, __dp4a((int)w8[5], xhi.y, __dp4a((int)w8[6], xhi.z, __dp4a((int)w8[7], xhi.w, 0))));
            a0 += fmaf(dl0 * ds0.x, (float)id0, dl1 * ds1.x * (float)id1);
            qsc_nvfp4_sub32(rc1, rp1, b32, exp_sc, w8, dl0, dl1);
            id0 = __dp4a((int)w8[0], xlo.x, __dp4a((int)w8[1], xlo.y, __dp4a((int)w8[2], xlo.z, __dp4a((int)w8[3], xlo.w, 0))));
            id1 = __dp4a((int)w8[4], xhi.x, __dp4a((int)w8[5], xhi.y, __dp4a((int)w8[6], xhi.z, __dp4a((int)w8[7], xhi.w, 0))));
            a1 += fmaf(dl0 * ds0.x, (float)id0, dl1 * ds1.x * (float)id1);
        }
    } else {
        int fmt_rt = (FMT < 0) ? a.w13_fmt : FMT;
        for (int s16 = lane; s16 < n_sub16; s16 += 32) {
            float2 ds = __ldg(a.x_ds + s16);
            int4 xv = __ldg((const int4*)(xq4 + s16 * 4));
            uint32_t q4[4]; float d16, m16;
            qsc_unpack_sub16_s8(fmt_rt, rc0, rp0, s16, exp_sc, q4, d16, m16);
            int id = __dp4a((int)q4[0], xv.x, __dp4a((int)q4[1], xv.y, __dp4a((int)q4[2], xv.z, __dp4a((int)q4[3], xv.w, 0))));
            a0 += fmaf(d16 * ds.x, (float)id, -m16 * ds.y);
            qsc_unpack_sub16_s8(fmt_rt, rc1, rp1, s16, exp_sc, q4, d16, m16);
            id = __dp4a((int)q4[0], xv.x, __dp4a((int)q4[1], xv.y, __dp4a((int)q4[2], xv.z, __dp4a((int)q4[3], xv.w, 0))));
            a1 += fmaf(d16 * ds.x, (float)id, -m16 * ds.y);
        }
    }
    a0 = lf_warp_sum(a0);
    a1 = lf_warp_sum(a1);
    if (lane == 0) { s_out[lc0] = a0; s_out[lc1] = a1; }
    __syncthreads();

    if (wid == 0 && lane < 16) {
        int col = inter_base + lane;
        float r = fmaxf(s_out[lane], 0.f);
        float v = r * r; // ReLU^2!
        float amax = v;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFu, amax, off));
        float d = amax / 127.f;
        float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
        int q = max(-127, min(127, __float2int_rn(v * inv)));
        a.mid_q8[(int64_t)slot * a.inter + col] = (int8_t)q;
        int s16 = q;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) s16 += __shfl_xor_sync(0xFFFFu, s16, off);
        if (lane == 0) {
            a.mid_ds[(int64_t)slot * (a.inter >> 4) + (inter_base >> 4)] = make_float2(d, d * (float)s16);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void nt_moe_up_relu2_iq4nl_m1(const __grid_constant__ QscMoeArgs a)   { nt_moe_up_relu2_m1_impl<QSC_FMT_IQ4NL>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void nt_moe_up_relu2_nvfp4_m1(const __grid_constant__ QscMoeArgs a)   { nt_moe_up_relu2_m1_impl<QSC_FMT_NVFP4>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void nt_moe_up_relu2_generic_m1(const __grid_constant__ QscMoeArgs a) { nt_moe_up_relu2_m1_impl<-1>(a); }

// Batched Prefill Ungated `ReLU^2` MoE Up-Projection (grouped by expert, 8-token weight reuse!).
// Uses CSR `expert_offsets[0..n_experts]` + `dst2src` and 32-element group Q8_1 quantization
// (`mid_ds[2*b32].x == mid_ds[2*b32+1].x == d32`), matching `qsc_moe_w2_*_imma32` & `_dp4a`!
// `grid = [inter / 32, grid_batches, 1], block = [256, 1, 1]`.
template <int FMT>
LF_DEV void nt_moe_up_relu2_batch_impl(const QscMoeArgs& a) {
    __shared__ int32_t s_off[129];
    __shared__ int32_t s_tpf[129];
    __shared__ float s_out[8][32];
    __shared__ int32_t s_pids[8];
    __shared__ int32_t s_toks[8];
    int tid = (int)threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    int E = a.n_experts;
    if (tid <= E) s_off[tid] = __ldg(a.expert_offsets + tid);
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        for (int e = 0; e < E; ++e) {
            s_tpf[e] = acc;
            int cnt = s_off[e + 1] - s_off[e];
            acc += (cnt + 7) >> 3;
        }
        s_tpf[E] = acc;
    }
    __syncthreads();

    int total_tiles = s_tpf[E];
    int inter_base = (int)blockIdx.x * 32;
    int fmt_rt = (FMT < 0) ? a.w13_fmt : FMT;
    int be, cpb, ppb;
    qsc_fmt_geom(fmt_rt, be, cpb, ppb);
    int n_blocks = a.hidden / be;
    int64_t rc_stride = (int64_t)n_blocks * cpb;
    int64_t rp_stride = (int64_t)n_blocks * ppb;
    int n_b32 = a.hidden >> 5;
    int n_sub16 = a.hidden >> 4;
    int k4 = a.hidden >> 2;

    for (int tile_idx = (int)blockIdx.y; tile_idx < total_tiles; tile_idx += (int)gridDim.y) {
        int lo = 0, hi = E;
        while (lo + 1 < hi) {
            int mid = (lo + hi) >> 1;
            if (s_tpf[mid] <= tile_idx) lo = mid; else hi = mid;
        }
        int exp_id = lo;
        int local_tile = tile_idx - s_tpf[exp_id];
        int p0 = s_off[exp_id] + local_tile * 8;
        int p1 = min(p0 + 8, s_off[exp_id + 1]);
        int n_m = p1 - p0;
        if (n_m <= 0) continue;

        if (tid < 8) {
            int pid = (tid < n_m) ? __ldg(a.dst2src + p0 + tid) : 0;
            s_pids[tid] = pid;
            s_toks[tid] = pid / a.top_k;
        }
        __syncthreads();

        float exp_sc = a.w13_exp_scale ? __ldg(a.w13_exp_scale + exp_id) : 1.f;
        const uint8_t* exp_c = a.w13_codes + (int64_t)exp_id * a.inter * rc_stride;
        const uint8_t* exp_p = a.w13_params + (int64_t)exp_id * a.inter * rp_stride;

        // 8 warps x 4 passes = 32 output rows!
        for (int pass = 0; pass < 4; ++pass) {
            int lc = pass * 8 + wid;
            int ch = inter_base + lc;
            const uint8_t* rc = exp_c + (int64_t)ch * rc_stride;
            const uint8_t* rp = exp_p + (int64_t)ch * rp_stride;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;

            if constexpr (FMT == QSC_FMT_IQ4NL) {
                for (int b32 = lane; b32 < n_b32; b32 += 32) {
                    uint32_t w8[8]; float dl;
                    qsc_iq4nl_sub32(rc, rp, b32, exp_sc, w8, dl);
                    int s0 = b32 * 2;
                    auto dot_m = [&](int m, float& acc_ref) {
                        if (m >= n_m) return;
                        int tk = s_toks[m];
                        const float2* xds = a.x_ds + (int64_t)tk * n_sub16;
                        float2 ds0 = __ldg(xds + s0);
                        float2 ds1 = __ldg(xds + s0 + 1);
                        const int32_t* xbp = ((const int32_t*)a.x_q8) + (int64_t)tk * k4 + b32 * 8;
                        int4 xlo = __ldg((const int4*)(xbp + 0));
                        int4 xhi = __ldg((const int4*)(xbp + 4));
                        int id0 = __dp4a((int)w8[0], xlo.x, __dp4a((int)w8[1], xlo.y, __dp4a((int)w8[2], xlo.z, __dp4a((int)w8[3], xlo.w, 0))));
                        int id1 = __dp4a((int)w8[4], xhi.x, __dp4a((int)w8[5], xhi.y, __dp4a((int)w8[6], xhi.z, __dp4a((int)w8[7], xhi.w, 0))));
                        acc_ref += dl * fmaf(ds0.x, (float)id0, ds1.x * (float)id1);
                    };
                    dot_m(0, a0); dot_m(1, a1); dot_m(2, a2); dot_m(3, a3);
                    dot_m(4, a4); dot_m(5, a5); dot_m(6, a6); dot_m(7, a7);
                }
            } else {
                for (int s16 = lane; s16 < n_sub16; s16 += 32) {
                    uint32_t q4[4]; float d16, m16;
                    qsc_unpack_sub16_s8(fmt_rt, rc, rp, s16, exp_sc, q4, d16, m16);
                    auto dot_m = [&](int m, float& acc_ref) {
                        if (m >= n_m) return;
                        int tk = s_toks[m];
                        float2 ds = __ldg(a.x_ds + (int64_t)tk * n_sub16 + s16);
                        int4 xv = __ldg((const int4*)(((const int32_t*)a.x_q8) + (int64_t)tk * k4 + s16 * 4));
                        int id = __dp4a((int)q4[0], xv.x, __dp4a((int)q4[1], xv.y, __dp4a((int)q4[2], xv.z, __dp4a((int)q4[3], xv.w, 0))));
                        acc_ref += fmaf(d16 * ds.x, (float)id, -m16 * ds.y);
                    };
                    dot_m(0, a0); dot_m(1, a1); dot_m(2, a2); dot_m(3, a3);
                    dot_m(4, a4); dot_m(5, a5); dot_m(6, a6); dot_m(7, a7);
                }
            }
            a0 = lf_warp_sum(a0); a1 = lf_warp_sum(a1); a2 = lf_warp_sum(a2); a3 = lf_warp_sum(a3);
            a4 = lf_warp_sum(a4); a5 = lf_warp_sum(a5); a6 = lf_warp_sum(a6); a7 = lf_warp_sum(a7);
            if (lane == 0) {
                s_out[0][lc] = a0; s_out[1][lc] = a1; s_out[2][lc] = a2; s_out[3][lc] = a3;
                s_out[4][lc] = a4; s_out[5][lc] = a5; s_out[6][lc] = a6; s_out[7][lc] = a7;
            }
        }
        __syncthreads();

        // 8 warps quantize up to 8 tokens in parallel across ALL 32 lanes (exact 32-elem shared scale `d`!)
        if (wid < n_m) {
            int pid = s_pids[wid];
            int col = inter_base + lane;
            float r = fmaxf(s_out[wid][lane], 0.f);
            float v = r * r; // ReLU^2!
            float amax = lf_warp_max(v);
            float d = amax / 127.f;
            float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
            int q = max(-127, min(127, __float2int_rn(v * inv)));
            a.mid_q8[(int64_t)pid * a.inter + col] = (int8_t)q;
            uint32_t half_mask = (lane < 16) ? 0x0000FFFFu : 0xFFFF0000u;
            int s16 = q;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) s16 += __shfl_xor_sync(half_mask, s16, off);
            if ((lane & 15) == 0) {
                int sub16_idx = (inter_base >> 4) + (lane >> 4);
                a.mid_ds[(int64_t)pid * (a.inter >> 4) + sub16_idx] = make_float2(d, d * (float)s16);
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void nt_moe_up_relu2_iq4nl_batch(const __grid_constant__ QscMoeArgs a)   { nt_moe_up_relu2_batch_impl<QSC_FMT_IQ4NL>(a); }
extern "C" __global__ __launch_bounds__(256, 3) void nt_moe_up_relu2_generic_batch(const __grid_constant__ QscMoeArgs a) { nt_moe_up_relu2_batch_impl<-1>(a); }

// MoE Reduce + Shared Expert + Residual Add:
// h[t, d] += bf16_to_f32(shexp[t, d]) + sum_{k=0..top_k-1} partials[(t * top_k + k) * D + d].
// `grid = [ceil(D / 256), T, 1], block = [256, 1, 1]`.
// b0=h [T, D] F32, b1=partials [T*K, D] F32, b2=shexp [T, D] BF16. a0=D, a1=top_k(6).
extern "C" __global__ __launch_bounds__(256, 4) void nt_moe_reduce_add_f32(const __grid_constant__ AsrOpArgs a) {
    uint32_t d = blockIdx.x * 256u + threadIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t D = a.a0, K = a.a1;
    if (d >= D) return;
    const float* part = (const float*)a.b1;
    float sum = __bfloat162float(((const bf16_t*)a.b2)[(int64_t)t * D + d]);
    for (uint32_t k = 0u; k < K; ++k) {
        sum += part[((int64_t)t * K + k) * D + d];
    }
    ((float*)a.b0)[(int64_t)t * D + d] += sum;
}

// ============================================================================
// 6-Layer NoPE Causal GQA Attention (`32Q / 2KV`, `Dh = 128`, NO RoPE, FP16 KV)
// ============================================================================

// Store K, V [T, 2, 128] BF16 -> FP16 KV Cache [2, max_ctx, 128] at [pos0 .. pos0 + T).
// When `a3 != 0`: M=1 graphed decode reading `pos0 = ((const uint32_t*)b4)[1]`.
// `grid = [T, 2, 1], block = [128, 1, 1]`.
// b0=K_in [T, 256] BF16, b1=V_in [T, 256] BF16, b2=K_cache [2, max_ctx, 128] F16, b3=V_cache, b4=state_u32.
// a0=max_ctx, a1=pos0 (when a3==0), a2=n_kv(2), a3=use_state_pos.
extern "C" __global__ __launch_bounds__(128, 6) void nt_kv_store_f16(const __grid_constant__ AsrOpArgs a) {
    uint32_t t = blockIdx.x, kh = blockIdx.y, d = threadIdx.x;
    uint32_t pos0 = (a.a3 != 0u) ? ((const uint32_t*)a.b4)[1] : a.a1;
    uint32_t max_ctx = a.a0, n_kv = a.a2;
    int64_t src_idx = (int64_t)t * (n_kv * 128u) + kh * 128u + d;
    int64_t dst_idx = ((int64_t)kh * max_ctx + (pos0 + t)) * 128u + d;
    ((__half*)a.b2)[dst_idx] = __float2half(__bfloat162float(((const bf16_t*)a.b0)[src_idx]));
    ((__half*)a.b3)[dst_idx] = __float2half(__bfloat162float(((const bf16_t*)a.b1)[src_idx]));
}

// Causal NoPE GQA Attention (`32Q / 2KV`, `Dh = 128`, FP16 KV Cache) -> BF16 [T_q, 4096].
// Works for BOTH Prefill (`T_q >= 1`, `pos0 = a1`) AND Graphed Decode (`T_q = 1`, `a3 != 0` reads `pos0 = state[1]`).
// `grid = [32, T_q, 1], block = [256, 1, 1]` (8 warps/query, 4 dims/lane -> 128B coalesced half4 reads!).
// b0=Q [T_q, 4096] BF16, b1=K_cache [2, max_ctx, 128] F16, b2=V_cache [2, max_ctx, 128] F16,
// b3=out [T_q, 4096] BF16, b4=state_u32 (when a3!=0).
// a0=max_ctx, a1=pos0 (when a3==0), a2=gqa_ratio(16), a3=use_state_pos, f0=scale(1/sqrt(128)).
extern "C" __global__ __launch_bounds__(256, 4) void nt_attn_nope_gqa_d128(const __grid_constant__ AsrOpArgs a) {
    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ float sh_o[8][128];
    uint32_t h = blockIdx.x, qt = blockIdx.y;
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t pos0 = (a.a3 != 0u) ? ((const uint32_t*)a.b4)[1] : a.a1;
    uint32_t seq_end = pos0 + qt + 1u; // causal: attend to 0 .. pos0 + qt inclusive
    uint32_t max_ctx = a.a0;
    uint32_t kh = h / a.a2;
    uint32_t d0 = lane * 4u;

    const bf16_t* qp = ((const bf16_t*)a.b0) + (int64_t)qt * 4096 + h * 128u + d0;
    float q0 = __bfloat162float(qp[0]) * a.f0;
    float q1 = __bfloat162float(qp[1]) * a.f0;
    float q2 = __bfloat162float(qp[2]) * a.f0;
    float q3 = __bfloat162float(qp[3]) * a.f0;

    const uint2* kc4 = ((const uint2*)a.b1) + (int64_t)kh * max_ctx * 32;
    const uint2* vc4 = ((const uint2*)a.b2) + (int64_t)kh * max_ctx * 32;

    float m_cur = -FLT_MAX, l_cur = 0.f;
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
    for (uint32_t p = wid; p < seq_end; p += 8u) {
        uint2 ku = __ldg(kc4 + (int64_t)p * 32 + lane);
        uint2 vu = __ldg(vc4 + (int64_t)p * 32 + lane);
        float2 k0 = nt_unpack_half2(ku.x), k1 = nt_unpack_half2(ku.y);
        float2 v0 = nt_unpack_half2(vu.x), v1 = nt_unpack_half2(vu.y);
        float dot = lf_warp_sum(fmaf(q0, k0.x, fmaf(q1, k0.y, fmaf(q2, k1.x, q3 * k1.y))));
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
    if (lane == 0u) { sh_m[wid] = m_cur; sh_l[wid] = l_cur; }
    sh_o[wid][d0 + 0u] = o0; sh_o[wid][d0 + 1u] = o1;
    sh_o[wid][d0 + 2u] = o2; sh_o[wid][d0 + 3u] = o3;
    __syncthreads();

    if (tid < 128u) {
        float gm = fmaxf(fmaxf(fmaxf(sh_m[0], sh_m[1]), fmaxf(sh_m[2], sh_m[3])),
                         fmaxf(fmaxf(sh_m[4], sh_m[5]), fmaxf(sh_m[6], sh_m[7])));
        float l_tot = 0.f, ov = 0.f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            float w = (sh_m[s] > -1e30f) ? __expf(sh_m[s] - gm) : 0.f;
            l_tot = fmaf(sh_l[s], w, l_tot);
            ov = fmaf(sh_o[s][tid], w, ov);
        }
        float y = ov * ((l_tot > 0.f) ? (1.f / l_tot) : 0.f);
        ((bf16_t*)a.b3)[(int64_t)qt * 4096 + h * 128u + tid] = __float2bfloat16(y);
        if (a.b5 != 0ull) {
            nt_warp_quant_q8_16(y, lane, (int64_t)(h * 4u + wid), ((int8_t*)a.b5) + (int64_t)qt * 4096, ((float2*)a.b6) + (int64_t)qt * 256);
        }
    }
}

// 2-Stage Parallel Exact NVIDIA `greedy_pick` (BF16-rounded argmax with lowest-index tie break, ~10 us!):
// Stage 1: `grid = [64, 1, 1], block = [256, 1, 1]` -> writes 64 (float val, u32 idx) partials to b1/b2.
extern "C" __global__ __launch_bounds__(256, 4) void nt_argmax_bf16_s1(const __grid_constant__ AsrOpArgs a) {
    __shared__ float sm_v[8];
    __shared__ uint32_t sm_i[8];
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t V = a.a0;
    uint32_t stride = 64u * 256u;
    uint32_t start = blockIdx.x * 256u + tid;
    float bv = -FLT_MAX;
    uint32_t bi = 0u;
    const float* lg = (const float*)a.b0;
    for (uint32_t i = start; i < V; i += stride) {
        float v = __bfloat162float(__float2bfloat16_rn(lg[i]));
        if (!isnan(v) && (v > bv || (v == bv && i < bi))) { bv = v; bi = i; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, bv, off);
        uint32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) { sm_v[wid] = bv; sm_i[wid] = bi; }
    __syncthreads();
    if (tid == 0u) {
        float gv = sm_v[0]; uint32_t gi = sm_i[0];
        for (int s = 1; s < 8; ++s) {
            if (sm_v[s] > gv || (sm_v[s] == gv && sm_i[s] < gi)) { gv = sm_v[s]; gi = sm_i[s]; }
        }
        ((float*)a.b1)[blockIdx.x] = gv;
        ((uint32_t*)a.b2)[blockIdx.x] = gi;
    }
}

// Stage 2: `grid = [1, 1, 1], block = [64, 1, 1]` -> reduces 64 partials, updates state[0]=gi, state[1]+=1, out_tok[0]=gi.
extern "C" __global__ __launch_bounds__(64, 4) void nt_argmax_bf16_s2(const __grid_constant__ AsrOpArgs a) {
    __shared__ float sm_v[2];
    __shared__ uint32_t sm_i[2];
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    float bv = ((const float*)a.b0)[tid];
    uint32_t bi = ((const uint32_t*)a.b1)[tid];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, bv, off);
        uint32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) { sm_v[wid] = bv; sm_i[wid] = bi; }
    __syncthreads();
    if (tid == 0u) {
        float gv = sm_v[0]; uint32_t gi = sm_i[0];
        if (sm_v[1] > gv || (sm_v[1] == gv && sm_i[1] < gi)) { gv = sm_v[1]; gi = sm_i[1]; }
        uint32_t* st = (uint32_t*)a.b2;
        st[0] = gi;
        st[1] = st[1] + 1u;
        if (a.b3 != 0ull) ((uint32_t*)a.b3)[0] = gi;
    }
}

// Exact NVIDIA `greedy_pick`: BF16-rounded argmax with lowest-index tie break!
// Updates `state[0] = best_tok`, `state[1] += 1`, writes `out_tok[slot] = best_tok`.
// `grid = [1, 1, 1], block = [256, 1, 1]`.
// b0=logits [V] BF16 (when a2==0) or F32 (when a2==1), b1=state [4] u32, b2=out_toks u32.
// a0=V (131072), a1=slot, a2=is_f32.
extern "C" __global__ __launch_bounds__(256, 2) void nt_argmax_bf16(const __grid_constant__ AsrOpArgs a) {
    __shared__ float sm_v[8];
    __shared__ uint32_t sm_i[8];
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t V = a.a0;
    float bv = -FLT_MAX;
    uint32_t bi = 0u;
    if (a.a2 != 0u) {
        const float* lg = (const float*)a.b0;
        for (uint32_t i = tid; i < V; i += 256u) {
            float v = __bfloat162float(__float2bfloat16_rn(lg[i]));
            if (!isnan(v) && (v > bv || (v == bv && i < bi))) { bv = v; bi = i; }
        }
    } else {
        const bf16_t* lg = (const bf16_t*)a.b0;
        for (uint32_t i = tid; i < V; i += 256u) {
            float v = __bfloat162float(lg[i]);
            if (!isnan(v) && (v > bv || (v == bv && i < bi))) { bv = v; bi = i; }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, bv, off);
        uint32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) { sm_v[wid] = bv; sm_i[wid] = bi; }
    __syncthreads();
    if (tid == 0u) {
        float gv = sm_v[0]; uint32_t gi = sm_i[0];
        for (int s = 1; s < 8; ++s) {
            if (sm_v[s] > gv || (sm_v[s] == gv && sm_i[s] < gi)) { gv = sm_v[s]; gi = sm_i[s]; }
        }
        uint32_t* st = (uint32_t*)a.b1;
        st[0] = gi;
        st[1] = st[1] + 1u;
        if (a.b2 != 0ull) ((uint32_t*)a.b2)[a.a1] = gi;
    }
}
