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

// CSR Expert Grouping for prefill (`T >= 1`, `E <= 512`, any `K`):
// Builds `expert_offsets[0..E+1]` and `dst2src[0..T*K]` (exact layout consumed by `qsc_moe_w2_*`!).
// `grid = [1, 1, 1], block = [256, 1, 1]`.
// b0=top_ids [T * K] i32, b1=expert_offsets [E + 1] i32, b2=dst2src [T * K] i32.
// a0=total_pairs (T * K), a1=E (<= 512).
extern "C" __global__ __launch_bounds__(256, 2) void nt_moe_sort_csr(const __grid_constant__ AsrOpArgs a) {
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_off[513];
    uint32_t tid = threadIdx.x;
    uint32_t N = a.a0, E = a.a1;
    const int32_t* ids = (const int32_t*)a.b0;
    for (uint32_t e = tid; e < E; e += 256u) s_cnt[e] = 0;
    __syncthreads();
    for (uint32_t i = tid; i < N; i += 256u) {
        int32_t e = ids[i];
        if (e >= 0 && (uint32_t)e < E) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0u) {
        int32_t acc = 0;
        int32_t n_act = 0;
        int32_t* eo = (int32_t*)a.b1;
        for (uint32_t e = 0u; e < E; ++e) {
            s_off[e] = acc;
            if (a.a2 != 0u && s_cnt[e] > 0) eo[E + 2u + (uint32_t)(n_act++)] = (int32_t)e;
            acc += s_cnt[e];
            s_cnt[e] = s_off[e];
        }
        s_off[E] = acc;
        if (a.a2 != 0u) eo[E + 1u] = n_act;
    }
    __syncthreads();
    int32_t* eo = (int32_t*)a.b1;
    for (uint32_t e = tid; e <= E; e += 256u) eo[e] = s_off[e];
    int32_t* dst2src = (int32_t*)a.b2;
    for (uint32_t i = tid; i < N; i += 256u) {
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

// Clamped `ReLU^2` up-projection activation: `relu(bf16(clamp * tanh(x / clamp)))^2` (NemoChonk
// `squared_relu_tanh_clamp_scale`, passed through `QscMoeArgs.gate_cap`; `0` = plain `ReLU^2`).
template <bool CLAMP>
LF_DEV float qsc_up_relu2_act(float x, float clamp) {
    if (x <= 0.f) return 0.f;
    if constexpr (CLAMP) x = lf_bf(lf_tobf(clamp * __tanhf(x / clamp)));
    return x * x;
}

// Fast `M == 1` Ungated `ReLU^2` MoE Up-Projection (`ffn_up_exps` [hidden, inter, E]) -> Q8_1 `(mid_q8, mid_ds)`!
// Exact `(mid_q8, mid_ds)` 16-element layout consumed directly by `qsc_moe_w2_*_m1`!
// `grid = [top_k, inter / 16, 1], block = [256, 1, 1]` (8 warps -> 2 rows/warp = 16 rows/CTA -> 1 Q8_1 sub-block!).
template <int FMT, bool CLAMP = false>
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
        float v = qsc_up_relu2_act<CLAMP>(s_out[lane], a.gate_cap);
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
extern "C" __global__ LF_LB_SM121(256, 4, 2) void nt_moe_up_relu2_generic_m1(const __grid_constant__ QscMoeArgs a) { nt_moe_up_relu2_m1_impl<-1>(a); }
extern "C" __global__ LF_LB_SM121(256, 4, 2) void nt_moe_up_relu2c_generic_m1(const __grid_constant__ QscMoeArgs a) { nt_moe_up_relu2_m1_impl<-1, true>(a); }

// 32-row/CTA (`8 warps x 4 rows/warp`) M=1 Ungated ReLU^2 MoE Up-Projection with exact 32-element
// group Q8_1 quantization (`nt_warp_quant_q8_16`): 2x less x_q8 L1 traffic AND 100% bit-exact parity
// with `nt_moe_up_relu2_*_batch` for lossless MTP / ShadowBurst speculative verification!
// `grid = [top_k, inter / 32, 1], block = [256, 1, 1]`.
template <int FMT, bool CLAMP = false>
LF_DEV void nh_moe_up_relu2_m1_32_impl(const QscMoeArgs& a) {
    __shared__ float s_out[32];
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int slot = (int)blockIdx.x;
    if (slot >= a.top_k) return;
    int exp_id = __ldg(a.expert_offsets + a.n_experts + 1 + slot);
    int inter_base = (int)blockIdx.y * 32;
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

    const uint8_t* rc[4];
    const uint8_t* rp[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        int ch = inter_base + r * 8 + wid;
        rc[r] = exp_c + (int64_t)ch * rc_stride;
        rp[r] = exp_p + (int64_t)ch * rp_stride;
    }

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    if constexpr (FMT == QSC_FMT_IQ4NL) {
        for (int b32 = lane; b32 < n_b32; b32 += 32) {
            int s0 = b32 * 2;
            float2 ds0 = __ldg(a.x_ds + s0);
            float2 ds1 = __ldg(a.x_ds + s0 + 1);
            const int32_t* xbp = xq4 + b32 * 8;
            int4 xlo = __ldg((const int4*)(xbp + 0));
            int4 xhi = __ldg((const int4*)(xbp + 4));
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint32_t w8[8]; float dl;
                qsc_iq4nl_sub32(rc[r], rp[r], b32, exp_sc, w8, dl);
                int id0 = __dp4a((int)w8[0], xlo.x, __dp4a((int)w8[1], xlo.y, __dp4a((int)w8[2], xlo.z, __dp4a((int)w8[3], xlo.w, 0))));
                int id1 = __dp4a((int)w8[4], xhi.x, __dp4a((int)w8[5], xhi.y, __dp4a((int)w8[6], xhi.z, __dp4a((int)w8[7], xhi.w, 0))));
                acc[r] += dl * fmaf(ds0.x, (float)id0, ds1.x * (float)id1);
            }
        }
    } else if constexpr (FMT == QSC_FMT_NVFP4) {
        for (int b32 = lane; b32 < n_b32; b32 += 32) {
            int s0 = b32 * 2;
            float2 ds0 = __ldg(a.x_ds + s0);
            float2 ds1 = __ldg(a.x_ds + s0 + 1);
            const int32_t* xbp = xq4 + b32 * 8;
            int4 xlo = __ldg((const int4*)(xbp + 0));
            int4 xhi = __ldg((const int4*)(xbp + 4));
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint32_t w8[8]; float dl0, dl1;
                qsc_nvfp4_sub32(rc[r], rp[r], b32, exp_sc, w8, dl0, dl1);
                int id0 = __dp4a((int)w8[0], xlo.x, __dp4a((int)w8[1], xlo.y, __dp4a((int)w8[2], xlo.z, __dp4a((int)w8[3], xlo.w, 0))));
                int id1 = __dp4a((int)w8[4], xhi.x, __dp4a((int)w8[5], xhi.y, __dp4a((int)w8[6], xhi.z, __dp4a((int)w8[7], xhi.w, 0))));
                acc[r] += fmaf(dl0 * ds0.x, (float)id0, dl1 * ds1.x * (float)id1);
            }
        }
    } else if constexpr (FMT == QSC_FMT_Q5_0) {
        for (int b32 = lane; b32 < n_b32; b32 += 32) {
            int s0 = b32 * 2;
            float2 ds0 = __ldg(a.x_ds + s0);
            float2 ds1 = __ldg(a.x_ds + s0 + 1);
            const int32_t* xbp = xq4 + b32 * 8;
            int4 xlo = __ldg((const int4*)(xbp + 0));
            int4 xhi = __ldg((const int4*)(xbp + 4));
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint32_t w8[8]; float dl;
                qsc_q5_0_sub32(rc[r], rp[r], b32, exp_sc, w8, dl);
                int id0 = __dp4a((int)w8[0], xlo.x, __dp4a((int)w8[1], xlo.y, __dp4a((int)w8[2], xlo.z, __dp4a((int)w8[3], xlo.w, 0))));
                int id1 = __dp4a((int)w8[4], xhi.x, __dp4a((int)w8[5], xhi.y, __dp4a((int)w8[6], xhi.z, __dp4a((int)w8[7], xhi.w, 0))));
                acc[r] += dl * fmaf(ds0.x, (float)id0, ds1.x * (float)id1);
            }
        }
    } else {
        int fmt_rt = (FMT < 0) ? a.w13_fmt : FMT;
        for (int s16 = lane; s16 < n_sub16; s16 += 32) {
            float2 ds = __ldg(a.x_ds + s16);
            int4 xv = __ldg((const int4*)(xq4 + s16 * 4));
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint32_t q4[4]; float d16, m16;
                qsc_unpack_sub16_s8(fmt_rt, rc[r], rp[r], s16, exp_sc, q4, d16, m16);
                int id = __dp4a((int)q4[0], xv.x, __dp4a((int)q4[1], xv.y, __dp4a((int)q4[2], xv.z, __dp4a((int)q4[3], xv.w, 0))));
                acc[r] += fmaf(d16 * ds.x, (float)id, -m16 * ds.y);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        acc[r] = lf_warp_sum(acc[r]);
        if (lane == 0) s_out[r * 8 + wid] = acc[r];
    }
    __syncthreads();

    if (wid == 0) {
        float v = qsc_up_relu2_act<CLAMP>(s_out[lane], a.gate_cap);
        int64_t g32 = (int64_t)slot * (a.inter >> 5) + (int64_t)(inter_base >> 5);
        nt_warp_quant_q8_16(v, (uint32_t)lane, g32, a.mid_q8, a.mid_ds);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void nh_moe_up_relu2_iq4nl_m1(const __grid_constant__ QscMoeArgs a)   { nh_moe_up_relu2_m1_32_impl<QSC_FMT_IQ4NL>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void nh_moe_up_relu2_q4_0_m1(const __grid_constant__ QscMoeArgs a)    { nh_moe_up_relu2_m1_32_impl<QSC_FMT_Q4_0>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void nh_moe_up_relu2_q5_0_m1(const __grid_constant__ QscMoeArgs a)    { nh_moe_up_relu2_m1_32_impl<QSC_FMT_Q5_0>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void nh_moe_up_relu2_q5_1_m1(const __grid_constant__ QscMoeArgs a)    { nh_moe_up_relu2_m1_32_impl<QSC_FMT_Q5_1>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void nh_moe_up_relu2_nvfp4_m1(const __grid_constant__ QscMoeArgs a)   { nh_moe_up_relu2_m1_32_impl<QSC_FMT_NVFP4>(a); }
extern "C" __global__ LF_LB_SM121(256, 4, 2) void nh_moe_up_relu2_generic_m1(const __grid_constant__ QscMoeArgs a) { nh_moe_up_relu2_m1_32_impl<-1>(a); }
extern "C" __global__ LF_LB_SM121(256, 4, 2) void nh_moe_up_relu2c_iq4nl_m1(const __grid_constant__ QscMoeArgs a)   { nh_moe_up_relu2_m1_32_impl<QSC_FMT_IQ4NL, true>(a); }
extern "C" __global__ LF_LB_SM121(256, 4, 2) void nh_moe_up_relu2c_q4_0_m1(const __grid_constant__ QscMoeArgs a)    { nh_moe_up_relu2_m1_32_impl<QSC_FMT_Q4_0, true>(a); }
extern "C" __global__ LF_LB_SM121(256, 4, 2) void nh_moe_up_relu2c_q5_0_m1(const __grid_constant__ QscMoeArgs a)    { nh_moe_up_relu2_m1_32_impl<QSC_FMT_Q5_0, true>(a); }
extern "C" __global__ LF_LB_SM121(256, 4, 2) void nh_moe_up_relu2c_q5_1_m1(const __grid_constant__ QscMoeArgs a)    { nh_moe_up_relu2_m1_32_impl<QSC_FMT_Q5_1, true>(a); }
extern "C" __global__ LF_LB_SM121(256, 4, 2) void nh_moe_up_relu2c_nvfp4_m1(const __grid_constant__ QscMoeArgs a)   { nh_moe_up_relu2_m1_32_impl<QSC_FMT_NVFP4, true>(a); }
extern "C" __global__ LF_LB_SM121(256, 4, 2) void nh_moe_up_relu2c_generic_m1(const __grid_constant__ QscMoeArgs a) { nh_moe_up_relu2_m1_32_impl<-1, true>(a); }

// Batched Prefill Ungated `ReLU^2` MoE Up-Projection (grouped by expert, 8-token weight reuse!).
// Uses CSR `expert_offsets[0..n_experts]` + `dst2src` and 32-element group Q8_1 quantization
// (`mid_ds[2*b32].x == mid_ds[2*b32+1].x == d32`), matching `qsc_moe_w2_*_imma32` & `_dp4a`!
// `grid = [inter / 32, grid_batches, 1], block = [256, 1, 1]`.
template <int FMT, bool CLAMP = false>
LF_DEV void nt_moe_up_relu2_batch_impl(const QscMoeArgs& a) {
    __shared__ int32_t s_off[513];
    __shared__ int32_t s_tpf[513];
    __shared__ float s_out[8][32];
    __shared__ int32_t s_pids[8];
    __shared__ int32_t s_toks[8];
    int tid = (int)threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    int E = a.n_experts;
    for (int e = tid; e <= E; e += 256) s_off[e] = __ldg(a.expert_offsets + e);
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

            if constexpr (FMT == QSC_FMT_NVFP4) {
                for (int b32 = lane; b32 < n_b32; b32 += 32) {
                    uint32_t w8[8]; float dl0, dl1;
                    qsc_nvfp4_sub32(rc, rp, b32, exp_sc, w8, dl0, dl1);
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
                        acc_ref += fmaf(dl0 * ds0.x, (float)id0, dl1 * ds1.x * (float)id1);
                    };
                    dot_m(0, a0); dot_m(1, a1); dot_m(2, a2); dot_m(3, a3);
                    dot_m(4, a4); dot_m(5, a5); dot_m(6, a6); dot_m(7, a7);
                }
            } else if constexpr (FMT == QSC_FMT_IQ4NL || FMT == QSC_FMT_Q5_0) {
                for (int b32 = lane; b32 < n_b32; b32 += 32) {
                    uint32_t w8[8]; float dl;
                    if constexpr (FMT == QSC_FMT_IQ4NL) qsc_iq4nl_sub32(rc, rp, b32, exp_sc, w8, dl);
                    else                                qsc_q5_0_sub32(rc, rp, b32, exp_sc, w8, dl);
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
            float v = qsc_up_relu2_act<CLAMP>(s_out[wid][lane], a.gate_cap);
            float amax = lf_warp_max(v);
            float d = amax * (1.f / 127.f);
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
extern "C" __global__ __launch_bounds__(256, 3) void nt_moe_up_relu2_q4_0_batch(const __grid_constant__ QscMoeArgs a)    { nt_moe_up_relu2_batch_impl<QSC_FMT_Q4_0>(a); }
extern "C" __global__ __launch_bounds__(256, 3) void nt_moe_up_relu2_q5_0_batch(const __grid_constant__ QscMoeArgs a)    { nt_moe_up_relu2_batch_impl<QSC_FMT_Q5_0>(a); }
extern "C" __global__ __launch_bounds__(256, 3) void nt_moe_up_relu2_q5_1_batch(const __grid_constant__ QscMoeArgs a)    { nt_moe_up_relu2_batch_impl<QSC_FMT_Q5_1>(a); }
extern "C" __global__ __launch_bounds__(256, 3) void nt_moe_up_relu2_nvfp4_batch(const __grid_constant__ QscMoeArgs a)   { nt_moe_up_relu2_batch_impl<QSC_FMT_NVFP4>(a); }
extern "C" __global__ __launch_bounds__(256, 3) void nt_moe_up_relu2_generic_batch(const __grid_constant__ QscMoeArgs a) { nt_moe_up_relu2_batch_impl<-1>(a); }
extern "C" __global__ __launch_bounds__(256, 3) void nt_moe_up_relu2c_iq4nl_batch(const __grid_constant__ QscMoeArgs a)   { nt_moe_up_relu2_batch_impl<QSC_FMT_IQ4NL, true>(a); }
extern "C" __global__ __launch_bounds__(256, 3) void nt_moe_up_relu2c_q4_0_batch(const __grid_constant__ QscMoeArgs a)    { nt_moe_up_relu2_batch_impl<QSC_FMT_Q4_0, true>(a); }
extern "C" __global__ __launch_bounds__(256, 3) void nt_moe_up_relu2c_q5_0_batch(const __grid_constant__ QscMoeArgs a)    { nt_moe_up_relu2_batch_impl<QSC_FMT_Q5_0, true>(a); }
extern "C" __global__ __launch_bounds__(256, 3) void nt_moe_up_relu2c_q5_1_batch(const __grid_constant__ QscMoeArgs a)    { nt_moe_up_relu2_batch_impl<QSC_FMT_Q5_1, true>(a); }
extern "C" __global__ __launch_bounds__(256, 3) void nt_moe_up_relu2c_nvfp4_batch(const __grid_constant__ QscMoeArgs a)   { nt_moe_up_relu2_batch_impl<QSC_FMT_NVFP4, true>(a); }
extern "C" __global__ __launch_bounds__(256, 3) void nt_moe_up_relu2c_generic_batch(const __grid_constant__ QscMoeArgs a) { nt_moe_up_relu2_batch_impl<-1, true>(a); }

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

// ============================================================================
// Nemotron 3 / 3.5 Hybrid LLM Kernels (`nemotron_h`, `nemotron_h_moe`, MTP, 4-Bank Rollback)
// Frame buffer `d_frame [8] u32`:
//   frame[0] = pos0        (KV cache start position)
//   frame[1] = src_bank    (0..3)
//   frame[2] = dst_mode    (0..3 = write single final state to bank dst_mode; 4 = read-only)
//   frame[3] = ring_save   (1 = write post-tok state to `(src_bank + tok + 1) & bank_mask`)
//   frame[4] = bank_mask   (3 for 4-bank ring, 1 for 2-bank)
//   frame[5] = n_mamba     (total Mamba-2 layers)
// ============================================================================

// 1. 4-Bank Rollbackable Mamba-2 Causal Conv1D (k=4, hist=3) + Bias + SiLU (supports segmented batch!).
// `grid = [ceil(d_xbc / 256), n_segs_or_1, 1], block = [256, 1, 1]`.
// b0=in_proj [T, d_in] F32, b1=conv_w [d_xbc, 4] F32, b2=conv_b [d_xbc] F32,
// b3=conv_state [n_banks, n_mamba, d_xbc, 3] F32, b4=xbc_out [T, d_xbc] F32,
// b5=d_frame [8] u32, b6=seg_bounds [n_segs * 2] u32 (or 0 for single [0, T)).
// a0=T, a1=d_inner, a2=d_xbc, a3=d_in, a4=m_idx.
extern "C" __global__ __launch_bounds__(256, 4) void nh_mamba2_conv1d_silu_bank(const __grid_constant__ AsrOpArgs a) {
    uint32_t c = blockIdx.x * 256u + threadIdx.x;
    uint32_t d_xbc = a.a2;
    if (c >= d_xbc) return;

    const uint32_t* fr = (const uint32_t*)a.b5;
    uint32_t src_bank  = fr[1];
    uint32_t dst_mode  = fr[2];
    uint32_t ring_save = fr[3];
    uint32_t bank_mask = fr[4];
    uint32_t n_mamba   = fr[5];
    uint32_t m_idx     = a.a4;

    uint32_t t_beg = 0u, t_end = a.a0;
    if (a.b6 != 0ull) {
        const uint32_t* sb = (const uint32_t*)a.b6;
        t_beg = sb[blockIdx.y * 2u];
        t_end = sb[blockIdx.y * 2u + 1u];
        dst_mode = 4u;
        ring_save = 0u;
    }

    int64_t bank_stride = (int64_t)n_mamba * d_xbc * 3;
    int64_t lyr_off = ((int64_t)m_idx * d_xbc + c) * 3;
    float* st_all = (float*)a.b3;
    const float* s_in = st_all + (int64_t)src_bank * bank_stride + lyr_off;
    float h0 = s_in[0], h1 = s_in[1], h2 = s_in[2];

    const float4 w4 = ((const float4*)a.b1)[c];
    float bias = ((const float*)a.b2)[c];
    const float* inp = (const float*)a.b0;
    float* out = (float*)a.b4;
    uint32_t d_inner = a.a1, d_in = a.a3;

    for (uint32_t t = t_beg; t < t_end; ++t) {
        float x = inp[(int64_t)t * d_in + d_inner + c];
        float y = fmaf(h0, w4.x, fmaf(h1, w4.y, fmaf(h2, w4.z, fmaf(x, w4.w, bias))));
        out[(int64_t)t * d_xbc + c] = y / (1.f + expf(-y));
        h0 = h1; h1 = h2; h2 = x;
        if (ring_save != 0u) {
            uint32_t db = (src_bank + (t - t_beg) + 1u) & bank_mask;
            float* s_out = st_all + (int64_t)db * bank_stride + lyr_off;
            s_out[0] = h0; s_out[1] = h1; s_out[2] = h2;
        }
    }
    if (ring_save == 0u && dst_mode < 4u) {
        float* s_out = st_all + (int64_t)dst_mode * bank_stride + lyr_off;
        s_out[0] = h0; s_out[1] = h1; s_out[2] = h2;
    }
}

// 2. 4-Bank Rollbackable Vectorized-float4 Mamba-2 SSM Scan + z-SiLU Gate (supports P=64, P=80, N=128, segmented!).
// `grid = [H, ceil(P / 8), n_segs_or_1], block = [256, 1, 1]` (8 warps = 8 head_dims/CTA, 1 warp/hp, float4 coalesced!).
// b0=in_proj [T, d_in] F32, b1=xbc_conv [T, d_xbc] F32, b2=params_cat [3 * H] F32 (dt_bias | ssm_a | ssm_d),
// b3=ssm_state [n_banks, n_mamba, d_inner, 128] F32, b4=y_gated [T, d_inner] F32,
// b5=d_frame [8] u32, b6=seg_bounds [n_segs * 2] u32 (or 0).
// a0=T, a1=d_inner, a2=H | (P << 16), a3=G | (m_idx << 16), a4=d_xbc | (d_in << 16).
extern "C" __global__ __launch_bounds__(256, 4) void nh_mamba2_ssm_scan_bank_f32(const __grid_constant__ AsrOpArgs a) {
    __shared__ float s_b[128];
    __shared__ float s_c[128];
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t h = blockIdx.x;
    uint32_t H = a.a2 & 0xFFFFu;
    uint32_t P = a.a2 >> 16;
    uint32_t G = a.a3 & 0xFFFFu;
    uint32_t m_idx = a.a3 >> 16;
    uint32_t d_inner = a.a1;
    uint32_t d_xbc = a.a4 & 0xFFFFu;
    uint32_t d_in  = a.a4 >> 16;
    if (h >= H) return;

    uint32_t p = blockIdx.y * 8u + wid;
    bool p_ok = (p < P);
    uint32_t hp = h * P + p;
    uint32_t g_idx = h / (H / G);

    const uint32_t* fr = (const uint32_t*)a.b5;
    uint32_t src_bank  = fr[1];
    uint32_t dst_mode  = fr[2];
    uint32_t ring_save = fr[3];
    uint32_t bank_mask = fr[4];
    uint32_t n_mamba   = fr[5];

    uint32_t t_beg = 0u, t_end = a.a0;
    if (a.b6 != 0ull) {
        const uint32_t* sb = (const uint32_t*)a.b6;
        t_beg = sb[blockIdx.z * 2u];
        t_end = sb[blockIdx.z * 2u + 1u];
        dst_mode = 4u;
        ring_save = 0u;
    }

    int64_t bank_stride4 = (int64_t)n_mamba * d_inner * 32;
    int64_t lyr_hp_off4  = ((int64_t)m_idx * d_inner + hp) * 32;
    float4* st4_all = (float4*)a.b3;

    float4 st = make_float4(0.f, 0.f, 0.f, 0.f);
    if (p_ok) st = st4_all[(int64_t)src_bank * bank_stride4 + lyr_hp_off4 + lane];

    const float* pcat = (const float*)a.b2;
    float dt_b   = __ldg(pcat + h);
    float ssm_a  = __ldg(pcat + H + h);
    float d_skip = __ldg(pcat + 2u * H + h);

    const float* inp = (const float*)a.b0;
    const float* xbc = (const float*)a.b1;
    float* y_out = (float*)a.b4;

    for (uint32_t t = t_beg; t < t_end; ++t) {
        int64_t xbc_row = (int64_t)t * d_xbc;
        if (tid < 128u) {
            s_b[tid] = xbc[xbc_row + d_inner + (int64_t)g_idx * 128 + tid];
            s_c[tid] = xbc[xbc_row + d_inner + (int64_t)(G + g_idx) * 128 + tid];
        }
        __syncthreads();

        if (p_ok) {
            int64_t in_row = (int64_t)t * d_in;
            float dt_in = inp[in_row + d_inner + d_xbc + h] + dt_b;
            float dt = (dt_in > 20.f) ? dt_in : log1pf(expf(dt_in));
            float dA = expf(dt * ssm_a);
            float xp = xbc[xbc_row + hp];
            float zv = inp[in_row + hp];
            float dtx = dt * xp;
            float4 b4 = ((const float4*)s_b)[lane];
            float4 c4 = ((const float4*)s_c)[lane];
            st.x = fmaf(dA, st.x, b4.x * dtx);
            st.y = fmaf(dA, st.y, b4.y * dtx);
            st.z = fmaf(dA, st.z, b4.z * dtx);
            st.w = fmaf(dA, st.w, b4.w * dtx);
            float acc = fmaf(st.x, c4.x, fmaf(st.y, c4.y, fmaf(st.z, c4.z, st.w * c4.w)));
            float y_ssm = lf_warp_sum(acc) + d_skip * xp;
            if (lane == 0u) {
                y_out[(int64_t)t * d_inner + hp] = (zv / (1.f + expf(-zv))) * y_ssm;
            }
            if (ring_save != 0u) {
                uint32_t db = (src_bank + (t - t_beg) + 1u) & bank_mask;
                st4_all[(int64_t)db * bank_stride4 + lyr_hp_off4 + lane] = st;
            }
        }
        if (t + 1u < t_end) __syncthreads();
    }
    if (p_ok && ring_save == 0u && dst_mode < 4u) {
        st4_all[(int64_t)dst_mode * bank_stride4 + lyr_hp_off4 + lane] = st;
    }
}

// 3. Fused Grouped RMSNorm -> BF16 + 32-elem-scale Q8_1_16 (supports grp_dim=512, 960, etc., multiple of 32!).
// `grid = [n_group, T, 1], block = [256, 1, 1]`.
// b0=y_gated [T, d_inner] F32, b1=ssm_norm [d_inner] F32, b2=out_bf16, b3=out_q8, b4=out_ds.
// a0=d_inner, a1=grp_dim, f0=eps.
extern "C" __global__ __launch_bounds__(256, 4) void nh_mamba2_gnorm_q8(const __grid_constant__ AsrOpArgs a) {
    __shared__ float sm[8];
    uint32_t grp = blockIdx.x, tok = blockIdx.y;
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t d_inner = a.a0, gdim = a.a1;
    int64_t base = (int64_t)tok * d_inner + (int64_t)grp * gdim;
    const float* src = ((const float*)a.b0) + base;
    const float* w = ((const float*)a.b1) + (int64_t)grp * gdim;

    float ss = 0.f;
    for (uint32_t i = tid; i < gdim; i += 256u) {
        float v = src[i];
        ss = fmaf(v, v, ss);
    }
    ss = lf_warp_sum(ss);
    if (lane == 0u) sm[wid] = ss;
    __syncthreads();
    float sc = rsqrtf(((sm[0]+sm[1]) + (sm[2]+sm[3]) + (sm[4]+sm[5]) + (sm[6]+sm[7])) / (float)gdim + a.f0);

    bf16_t* obf = ((bf16_t*)a.b2) + base;
    int8_t* oq8 = ((int8_t*)a.b3) + base;
    float2* ods = ((float2*)a.b4) + (base >> 4);
    uint32_t n_b32 = gdim >> 5;
    for (uint32_t b32 = wid; b32 < n_b32; b32 += 8u) {
        uint32_t idx = b32 * 32u + lane;
        float v = src[idx] * sc * __ldg(w + idx);
        obf[idx] = lf_tobf(v);
        nt_warp_quant_q8_16(v, lane, (int64_t)b32, oq8, ods);
    }
}

// 4. Fused ReLU^2 -> BF16 + 32-elem-scale Q8_1_16 (for Dense MLP & Shared Expert!).
// `grid = [min(ceil((dim/32)/8), 64), T, 1], block = [256, 1, 1]`.
// b0=in_f32 [T, dim], b1=out_bf16, b2=out_q8, b3=out_ds. a0=dim (multiple of 32).
extern "C" __global__ __launch_bounds__(256, 4) void nh_relu2_q8(const __grid_constant__ AsrOpArgs a) {
    uint32_t tok = blockIdx.y;
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t dim = a.a0, n_b32 = dim >> 5;
    uint32_t step = gridDim.x * 8u;
    int64_t base = (int64_t)tok * dim;
    const float* src = ((const float*)a.b0) + base;
    bf16_t* obf = ((bf16_t*)a.b1) + base;
    int8_t* oq8 = ((int8_t*)a.b2) + base;
    float2* ods = ((float2*)a.b3) + (base >> 4);
    for (uint32_t b32 = blockIdx.x * 8u + wid; b32 < n_b32; b32 += step) {
        uint32_t idx = b32 * 32u + lane;
        float r = fmaxf(src[idx], 0.f);
        float v = r * r;
        obf[idx] = lf_tobf(v);
        nt_warp_quant_q8_16(v, lane, (int64_t)b32, oq8, ods);
    }
}

// 5. Generalized Sigmoid + Optional Bias + Top-K (`1 <= K <= 32`, `E <= 512`) MoE Router.
// `grid = [T, 1, 1], block = [256, 1, 1]`.
// b0=logits [T, E] F32, b1=exp_bias [E] F32 (or 0), b2=top_ids [T, K] i32, b3=top_wts [T, K] f32,
// b4=expert_offsets [E + 1 + K] i32 (when M==1 and b4!=0, also stores top_ids at b4 + E + 1 for m1 MoE!).
// a0=E, a1=K, a2=norm_flag (1=normalize sum of sigmoids), f0=weight_scale.
extern "C" __global__ __launch_bounds__(256, 4) void nh_moe_router_topk(const __grid_constant__ AsrOpArgs a) {
    __shared__ float s_sig[512];
    __shared__ float s_scr[512];
    __shared__ int32_t s_top_id[32];
    __shared__ float s_top_sig[32];
    uint32_t tok = blockIdx.x, tid = threadIdx.x;
    uint32_t E = a.a0, K = a.a1;
    const float* lg = ((const float*)a.b0) + (int64_t)tok * E;
    const float* bias = (const float*)a.b1;
    for (uint32_t e = tid; e < E; e += 256u) {
        float sg = 1.f / (1.f + expf(-lg[e]));
        s_sig[e] = sg;
        s_scr[e] = bias ? (sg + __ldg(bias + e)) : sg;
    }
    __syncthreads();
    if (tid == 0u) {
        float sum_sig = 0.f;
        for (uint32_t k = 0u; k < K; ++k) {
            float bv = -1e30f;
            uint32_t bi = 0u;
            for (uint32_t e = 0u; e < E; ++e) {
                float sc = s_scr[e];
                if (sc > bv) { bv = sc; bi = e; }
            }
            s_top_id[k] = (int32_t)bi;
            s_top_sig[k] = s_sig[bi];
            sum_sig += s_sig[bi];
            s_scr[bi] = -1e30f;
        }
        float inv = (a.a2 != 0u && sum_sig > 0.f) ? (a.f0 / sum_sig) : a.f0;
        int32_t* oids = ((int32_t*)a.b2) + (int64_t)tok * K;
        float* owts = ((float*)a.b3) + (int64_t)tok * K;
        int32_t* eo_m1 = (a.b4 != 0ull && tok == 0u) ? (((int32_t*)a.b4) + E + 1u) : nullptr;
        for (uint32_t k = 0u; k < K; ++k) {
            oids[k] = s_top_id[k];
            owts[k] = s_top_sig[k] * inv;
            if (eo_m1) eo_m1[k] = s_top_id[k];
        }
    }
}

// 6. Graph-safe KV Cache Store reading `pos0 = d_frame[0]` -> `[layer, ctx, 2, n_kv, 128]` F16.
// `grid = [T, n_kv, 1], block = [128, 1, 1]`.
// b0=k_in [T, n_kv, 128] F32, b1=v_in [T, n_kv, 128] F32, b2=kv_cache F16, b3=d_frame [8] u32.
// a0=layer_idx, a1=ctx_cap, a2=n_kv.
extern "C" __global__ __launch_bounds__(128, 6) void nh_kv_store_f16_frame(const __grid_constant__ AsrOpArgs a) {
    uint32_t tok = blockIdx.x, kvh = blockIdx.y, d = threadIdx.x;
    uint32_t pos0 = ((const uint32_t*)a.b3)[0];
    uint32_t ctx = a.a1, n_kv = a.a2;
    uint32_t pos = pos0 + tok;
    if (pos >= ctx) return;
    int64_t src_off = ((int64_t)tok * n_kv + kvh) * 128 + d;
    int64_t base = ((int64_t)a.a0 * ctx + pos) * 2 * n_kv * 128;
    __half* kv = (__half*)a.b2;
    kv[base + (int64_t)kvh * 128 + d] = __float2half(((const float*)a.b0)[src_off]);
    kv[base + (int64_t)(n_kv + kvh) * 128 + d] = __float2half(((const float*)a.b1)[src_off]);
}

// 7. Causal NoPE Tensor-Core FlashAttention-2 Prefill (`D = 128`, `BQ = 64, BK = 32`, supports non-zero `pos0` & segmented batch!).
// Reads Q [T, H, 128] F32 and KV cache [layer, ctx, 2, n_kv, 128] F16 -> writes out [T, H * 128] F32.
// When `b4 == 0`: single sequence starting at `pos0 = d_frame[0]`, query `q_abs = pos0 + qt` attends to `[0 .. q_abs]`.
// When `b4 != 0`: segmented `eval_logits_batch`, `blockIdx.z = seg_idx`, `seg_bounds[seg*2 .. +2]` gives `[s_beg, s_end)`
//   inside `[0..T)`, and query `qt` attends to `[0 .. pos0)` U `[pos0 + s_beg .. pos0 + qt]`!
// `grid = [max_q_tiles, H, n_segs_or_1], block = [128, 1, 1]`.
// b0=Q [T, H, 128] F32, b1=kv_cache F16, b2=out [T, H*128] F32, b3=d_frame [8] u32, b4=seg_bounds (or 0).
// a0=T, a1=H | (n_kv << 16), a2=layer_idx, a3=ctx_cap, f0=attn_scale.
extern "C" __global__ __launch_bounds__(128, 2) void nh_attn_nope_prefill_tc_d128(const __grid_constant__ AsrOpArgs a) {
#if LF_ARCH >= 800
    constexpr int BQ = 64;
    constexpr int BK = 32;
    constexpr int D = 128;
    constexpr int D_STR = 136;

    uint32_t q_tile = blockIdx.x;
    uint32_t h = blockIdx.y;
    uint32_t H = a.a1 & 0xFFFFu;
    uint32_t KV = a.a1 >> 16;
    if (h >= H) return;
    uint32_t kvh = h / (H / KV);

    uint32_t pos0 = ((const uint32_t*)a.b3)[0];
    uint32_t s_beg = 0u, s_end = a.a0;
    if (a.b4 != 0ull) {
        const uint32_t* sb = (const uint32_t*)a.b4;
        s_beg = sb[blockIdx.z * 2u];
        s_end = sb[blockIdx.z * 2u + 1u];
    }
    uint32_t q0 = s_beg + q_tile * BQ;
    if (q0 >= s_end) return;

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

    // Load Q[q0..q0+64, h, 0..128] F32 -> F16 SMEM
    const float* q_all = (const float*)a.b0;
    for (int idx = tid; idx < BQ * D; idx += 128) {
        int r = idx >> 7;
        int d = idx & 127;
        uint32_t gr = q0 + (uint32_t)r;
        sm.q[r][d] = (gr < s_end) ? __half_as_ushort(__float2half(q_all[((int64_t)gr * H + h) * D + d])) : 0u;
    }
    __syncthreads();

    uint32_t qf[8][4];
#pragma unroll
    for (int di = 0; di < 8; ++di) {
        nt_ldsm4_a_u16(qf[di], &sm.q[0][0], D_STR, wid * 16, di * 16);
    }
    __syncthreads();

    uint32_t ctx = a.a3;
    int64_t slot_stride = (int64_t)2 * KV * D;
    const uint16_t* kv_layer = ((const uint16_t*)a.b1) + (int64_t)a.a2 * ctx * slot_stride;
    int64_t k_head_off = (int64_t)kvh * D;
    int64_t v_head_off = (int64_t)(KV + kvh) * D;

    float o[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.f;
    float m_lo = -FLT_MAX, l_lo = 0.f;
    float m_hi = -FLT_MAX, l_hi = 0.f;
    float scale_log2 = a.f0 * 1.4426950408889634f;
    bool first_tile = true;

    uint32_t q_tile_max_abs = pos0 + min(q0 + BQ, s_end);
    bool two_spans = (a.b4 != 0ull && s_beg > 0u);
    uint32_t n_spans = two_spans ? 2u : 1u;

    int lr0 = tid >> 4;
    int lc8 = (tid & 15) << 3;
    uint32_t qt0_abs = pos0 + q0 + (uint32_t)(wid * 16 + g);
    uint32_t qt1_abs = qt0_abs + 8u;

    for (uint32_t sp = 0u; sp < n_spans; ++sp) {
        uint32_t sb = (two_spans && sp == 1u) ? (pos0 + s_beg) : 0u;
        uint32_t se = (two_spans && sp == 0u) ? pos0 : q_tile_max_abs;
        if (se <= sb) continue;
        uint32_t n_tiles = (se - sb + BK - 1u) / BK;

        auto stage_kv = [&](int buf, uint32_t k0) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                int r = s * 8 + lr0;
                uint32_t gr = k0 + (uint32_t)r;
                uint16_t* dk = &sm.kv.k[buf][r][lc8];
                uint16_t* dv = &sm.kv.v[buf][r][lc8];
                if (gr < se) {
                    const uint16_t* slot = kv_layer + (int64_t)gr * slot_stride;
                    lf_cp_async16(dk, slot + k_head_off + lc8);
                    lf_cp_async16(dv, slot + v_head_off + lc8);
                } else {
                    *(uint4*)dk = make_uint4(0u, 0u, 0u, 0u);
                    *(uint4*)dv = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            lf_cp_async_commit();
        };

        stage_kv(0, sb);
        for (uint32_t kt = 0u; kt < n_tiles; ++kt) {
            int cur = (int)(kt & 1u);
            uint32_t k0 = sb + kt * BK;
            if (kt + 1u < n_tiles) {
                stage_kv(cur ^ 1, sb + (kt + 1u) * BK);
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
            bool need_mask = (k0 + BK > se) || (k0 + BK > pos0 + q0);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t c0 = k0 + (uint32_t)(nt * 8 + 2 * t);
                uint32_t c1 = c0 + 1u;
                bool ok0_lo = !need_mask || (c0 < se && c0 <= qt0_abs);
                bool ok1_lo = !need_mask || (c1 < se && c1 <= qt0_abs);
                bool ok0_hi = !need_mask || (c0 < se && c0 <= qt1_abs);
                bool ok1_hi = !need_mask || (c1 < se && c1 <= qt1_abs);
                float v0 = ok0_lo ? (s_reg[nt][0] * scale_log2) : -1e30f;
                float v1 = ok1_lo ? (s_reg[nt][1] * scale_log2) : -1e30f;
                float v2 = ok0_hi ? (s_reg[nt][2] * scale_log2) : -1e30f;
                float v3 = ok1_hi ? (s_reg[nt][3] * scale_log2) : -1e30f;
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
            float a_lo = (!first_tile && m_lo > -1e29f) ? exp2f(m_lo - m_lo_new) : 0.f;
            float a_hi = (!first_tile && m_hi > -1e29f) ? exp2f(m_hi - m_hi_new) : 0.f;
            m_lo = m_lo_new; m_hi = m_hi_new;

            float lb_lo = 0.f, lb_hi = 0.f;
            uint32_t pf[2][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                float p0 = (s_reg[nt][0] > -1e29f) ? exp2f(s_reg[nt][0] - m_lo) : 0.f;
                float p1 = (s_reg[nt][1] > -1e29f) ? exp2f(s_reg[nt][1] - m_lo) : 0.f;
                float p2 = (s_reg[nt][2] > -1e29f) ? exp2f(s_reg[nt][2] - m_hi) : 0.f;
                float p3 = (s_reg[nt][3] > -1e29f) ? exp2f(s_reg[nt][3] - m_hi) : 0.f;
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
            if (!first_tile) {
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    o[dt][0] *= a_lo; o[dt][1] *= a_lo;
                    o[dt][2] *= a_hi; o[dt][3] *= a_hi;
                }
            }
            first_tile = false;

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
            __syncthreads();
        }
    }

    float il_lo = (l_lo > 0.f) ? (1.f / l_lo) : 0.f;
    float il_hi = (l_hi > 0.f) ? (1.f / l_hi) : 0.f;
    uint32_t qt0 = q0 + (uint32_t)(wid * 16 + g);
    uint32_t qt1 = qt0 + 8u;
    float* o_out = (float*)a.b2;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        uint32_t d0 = (uint32_t)(dt * 8 + 2 * t);
        if (qt0 < s_end) *(float2*)(o_out + ((int64_t)qt0 * H + h) * D + d0) = make_float2(o[dt][0] * il_lo, o[dt][1] * il_lo);
        if (qt1 < s_end) *(float2*)(o_out + ((int64_t)qt1 * H + h) * D + d0) = make_float2(o[dt][2] * il_hi, o[dt][3] * il_hi);
    }
#else
    (void)a;
#endif
}

// 8. Split-K Causal NoPE GQA Decode/Verify (`M = 1..4`, `D = 128`, graph-safe via `d_frame[0]`)!
// Stage 1: `grid = [H, S, M], block = [128, 1, 1]` -> writes `part_o [M, H, S, 128]` F32 & `part_ml [M, H, S]` float2.
// b0=Q [M, H, 128] F32, b1=kv_cache F16, b2=part_o, b3=part_ml, b4=d_frame [8] u32.
// a0=H | (n_kv << 16), a1=layer_idx, a2=ctx_cap, a3=S (split_k), f0=attn_scale.
extern "C" __global__ __launch_bounds__(128, 4) void nh_attn_nope_decode_part_d128(const __grid_constant__ AsrOpArgs a) {
    __shared__ float sm[4];
    uint32_t h = blockIdx.x, sp = blockIdx.y, mi = blockIdx.z;
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t H = a.a0 & 0xFFFFu, KV = a.a0 >> 16;
    uint32_t kvh = h / (H / KV);
    uint32_t pos0 = ((const uint32_t*)a.b4)[0];
    uint32_t kv_len = pos0 + mi + 1u;
    uint32_t S = a.a3;
    uint32_t per = (kv_len + S - 1u) / S;
    uint32_t k_beg = sp * per;
    uint32_t k_end = min(kv_len, k_beg + per);

    int64_t ml_idx = ((int64_t)mi * H + h) * S + sp;
    float* po = ((float*)a.b2) + ml_idx * 128;
    float2* pml = (float2*)a.b3;
    if (k_beg >= k_end) {
        po[tid] = 0.f;
        if (tid == 0u) pml[ml_idx] = make_float2(-FLT_MAX, 0.f);
        return;
    }

    float qv = ((const float*)a.b0)[((int64_t)mi * H + h) * 128 + tid] * a.f0;
    uint32_t ctx = a.a2;
    int64_t slot_stride = (int64_t)2 * KV * 128;
    const __half* kv_layer = ((const __half*)a.b1) + (int64_t)a.a1 * ctx * slot_stride;
    int64_t k_off = (int64_t)kvh * 128 + tid;
    int64_t v_off = (int64_t)(KV + kvh) * 128 + tid;

    float m_max = -FLT_MAX, l_sum = 0.f, o_acc = 0.f;
    for (uint32_t kp = k_beg; kp < k_end; ++kp) {
        const __half* slot = kv_layer + (int64_t)kp * slot_stride;
        float kv = __half2float(slot[k_off]);
        float vv = __half2float(slot[v_off]);
        float d = lf_warp_sum(qv * kv);
        if (lane == 0u) sm[wid] = d;
        __syncthreads();
        float sc = (sm[0] + sm[1]) + (sm[2] + sm[3]);
        __syncthreads();
        float mn = fmaxf(m_max, sc);
        float alpha = (m_max > -1e29f) ? expf(m_max - mn) : 0.f;
        float w = expf(sc - mn);
        l_sum = fmaf(l_sum, alpha, w);
        o_acc = fmaf(o_acc, alpha, w * vv);
        m_max = mn;
    }
    po[tid] = o_acc;
    if (tid == 0u) pml[ml_idx] = make_float2(m_max, l_sum);
}

// GQA-shared vectorized Split-K NoPE decode attention (`d = 128`, `gqa = H / KV <= 16`):
// `grid = [KV, S, M], block = [256, 1, 1]` (8 warps).
// Loads 16 keys of K and V ONCE per KV head into 8 KiB SMEM via `uint4` (16 B/thread) with 1 barrier
// per 16 keys, then each warp reduces its 1..2 Q heads over all 16 keys using warp shuffles (0 barriers,
// `16x` less KV traffic and `32x` fewer barriers than `nh_attn_nope_decode_part_d128`!).
extern "C" __global__ __launch_bounds__(256, 4) void nh_attn_nope_decode_gqa_part_d128(const __grid_constant__ AsrOpArgs a) {
    __shared__ __align__(16) uint4 sm_k[16][16]; // [16 keys][128 half = 16 uint4] = 4 KiB
    __shared__ __align__(16) uint4 sm_v[16][16]; // 4 KiB

    uint32_t kvh = blockIdx.x, sp = blockIdx.y, mi = blockIdx.z;
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t H = a.a0 & 0xFFFFu, KV = a.a0 >> 16;
    uint32_t gqa = H / KV;
    uint32_t pos0 = ((const uint32_t*)a.b4)[0];
    uint32_t kv_len = pos0 + mi + 1u;
    uint32_t S = a.a3;
    uint32_t per = (kv_len + S - 1u) / S;
    uint32_t k_beg = sp * per;
    uint32_t k_end = min(kv_len, k_beg + per);

    uint32_t h_base = kvh * gqa;
    float2* pml = (float2*)a.b3;
    if (k_beg >= k_end) {
        for (uint32_t gh = wid; gh < gqa; gh += 8u) {
            uint32_t h = h_base + gh;
            int64_t ml_idx = ((int64_t)mi * H + h) * S + sp;
            float* po = ((float*)a.b2) + ml_idx * 128;
            ((float4*)po)[lane] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (lane == 0u) pml[ml_idx] = make_float2(-FLT_MAX, 0.f);
        }
        return;
    }

    constexpr float LOG2E = 1.4426950408889634074f;
    float q_sc = a.f0 * LOG2E;

    // Each warp handles up to 2 Q heads (`gh = wid` and `wid + 8` when `gqa > 8`).
    float4 q_reg[2];
    float m_max[2] = { -FLT_MAX, -FLT_MAX };
    float l_sum[2] = { 0.f, 0.f };
    float4 o_acc[2] = { make_float4(0.f, 0.f, 0.f, 0.f), make_float4(0.f, 0.f, 0.f, 0.f) };
    int n_qh = 0;
    uint32_t qh_id[2] = { 0u, 0u };
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint32_t gh = wid + (uint32_t)j * 8u;
        if (gh < gqa) {
            uint32_t h = h_base + gh;
            qh_id[n_qh] = h;
            float4 qv = ((const float4*)(((const float*)a.b0) + ((int64_t)mi * H + h) * 128))[lane];
            q_reg[n_qh] = make_float4(qv.x * q_sc, qv.y * q_sc, qv.z * q_sc, qv.w * q_sc);
            n_qh++;
        }
    }

    uint32_t ctx = a.a2;
    int64_t slot_stride = (int64_t)2 * KV * 128;
    const __half* kv_layer = ((const __half*)a.b1) + (int64_t)a.a1 * ctx * slot_stride;
    int64_t k_head_off = (int64_t)kvh * 128;
    int64_t v_head_off = (int64_t)(KV + kvh) * 128;
    uint32_t ld_k = tid >> 4;   // 0..15 (key in tile)
    uint32_t ld_u4 = tid & 15;  // 0..15 (8 halfs per thread = 128 halfs per key)
    uint32_t lane_u4 = lane >> 1; // 0..15
    uint32_t lane_hi = lane & 1;  // 0 or 1 (low or high 4 halfs of uint4)

    for (uint32_t kt = k_beg; kt < k_end; kt += 16u) {
        uint32_t cnt = min(16u, k_end - kt);
        if (ld_k < cnt) {
            const __half* slot = kv_layer + (int64_t)(kt + ld_k) * slot_stride;
            sm_k[ld_k][ld_u4] = __ldg(((const uint4*)(slot + k_head_off)) + ld_u4);
            sm_v[ld_k][ld_u4] = __ldg(((const uint4*)(slot + v_head_off)) + ld_u4);
        }
        __syncthreads();

        if (n_qh > 0) {
            for (uint32_t ki = 0u; ki < cnt; ++ki) {
                uint4 ku = sm_k[ki][lane_u4];
                uint4 vu = sm_v[ki][lane_u4];
                uint32_t k01 = lane_hi ? ku.z : ku.x;
                uint32_t k23 = lane_hi ? ku.w : ku.y;
                uint32_t v01 = lane_hi ? vu.z : vu.x;
                uint32_t v23 = lane_hi ? vu.w : vu.y;
                float2 kf0 = __half22float2(*(const __half2*)&k01);
                float2 kf1 = __half22float2(*(const __half2*)&k23);
                float2 vf0 = __half22float2(*(const __half2*)&v01);
                float2 vf1 = __half22float2(*(const __half2*)&v23);

#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    if (j >= n_qh) break;
                    float dot = fmaf(q_reg[j].x, kf0.x, fmaf(q_reg[j].y, kf0.y, fmaf(q_reg[j].z, kf1.x, q_reg[j].w * kf1.y)));
                    float sc = lf_warp_sum(dot);
                    float mn = fmaxf(m_max[j], sc);
                    float alpha = (m_max[j] > -1e29f) ? exp2f(m_max[j] - mn) : 0.f;
                    float w = exp2f(sc - mn);
                    l_sum[j] = fmaf(l_sum[j], alpha, w);
                    o_acc[j].x = fmaf(o_acc[j].x, alpha, w * vf0.x);
                    o_acc[j].y = fmaf(o_acc[j].y, alpha, w * vf0.y);
                    o_acc[j].z = fmaf(o_acc[j].z, alpha, w * vf1.x);
                    o_acc[j].w = fmaf(o_acc[j].w, alpha, w * vf1.y);
                    m_max[j] = mn;
                }
            }
        }
        __syncthreads();
    }

    constexpr float LN2 = 0.6931471805599453094f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j >= n_qh) break;
        uint32_t h = qh_id[j];
        int64_t ml_idx = ((int64_t)mi * H + h) * S + sp;
        float* po = ((float*)a.b2) + ml_idx * 128;
        ((float4*)po)[lane] = o_acc[j];
        if (lane == 0u) pml[ml_idx] = make_float2(m_max[j] * LN2, l_sum[j]);
    }
}

// Stage 2: Split-K Reduce -> BF16 + 32-elem-scale Q8_1_16 (`IMMA32` + `dp4a` compatible!)
// `grid = [H, M, 1], block = [128, 1, 1]` (4 warps -> 4 exact 32-elem blocks per head!).
// b0=part_o [M, H, S, 128], b1=part_ml [M, H, S], b2=out_bf16 [M, H*128], b3=out_q8, b4=out_ds.
// a0=H, a1=S.
extern "C" __global__ __launch_bounds__(128, 6) void nh_attn_nope_decode_reduce_q8(const __grid_constant__ AsrOpArgs a) {
    uint32_t h = blockIdx.x, mi = blockIdx.y;
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t H = a.a0, S = a.a1;
    int64_t base_ml = ((int64_t)mi * H + h) * S;
    const float2* pml = ((const float2*)a.b1) + base_ml;
    const float* po = ((const float*)a.b0) + base_ml * 128;

    float gm = -FLT_MAX;
    for (uint32_t s = 0u; s < S; ++s) gm = fmaxf(gm, pml[s].x);
    float gl = 0.f, acc = 0.f;
    for (uint32_t s = 0u; s < S; ++s) {
        float2 ml = pml[s];
        if (ml.y > 0.f) {
            float w = expf(ml.x - gm);
            gl = fmaf(ml.y, w, gl);
            acc = fmaf(po[(int64_t)s * 128 + tid], w, acc);
        }
    }
    float v = (gl > 0.f) ? (acc / gl) : 0.f;
    int64_t out_off = ((int64_t)mi * H + h) * 128;
    ((bf16_t*)a.b2)[out_off + tid] = lf_tobf(v);
    nt_warp_quant_q8_16(v, lane, (out_off >> 5) + wid, (int8_t*)a.b3, (float2*)a.b4);
}

// 9. MTP Concat Norm: `[RMSNorm(emb(tok), enorm) | RMSNorm(h_trunk, hnorm)]` -> `[M, 2*E]` BF16 + Q8_1_32!
// `grid = [M, 1, 1], block = [256, 1, 1]`.
// b0=tokens [M] i32, b1=embed_w [V, E] BF16, b2=h_trunk [M, E] F32, b3=enorm [E] F32, b4=hnorm [E] F32,
// b5=out_bf16 [M, 2*E], b6=out_q8 [M, 2*E]. (Write out_ds into separate pass or pack? Wait -> use `FlintElemArgs` or pass `out_ds` via `b5/b6`!)
// Even cleaner: pass `out_f32 [M, 2*E]` in `b5` and follow with `nd_f32_to_bf16_q8` (1 tiny 3us launch, zero extra struct!)!
extern "C" __global__ __launch_bounds__(256, 4) void nh_mtp_concat_norm_f32(const __grid_constant__ AsrOpArgs a) {
    __shared__ float sm_e[8];
    __shared__ float sm_h[8];
    uint32_t m = blockIdx.x;
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t E = a.a0;
    int32_t tok = ((const int32_t*)a.b0)[m];
    const bf16_t* erow = ((const bf16_t*)a.b1) + (int64_t)tok * E;
    const float* hrow = ((const float*)a.b2) + (int64_t)m * E;
    float sse = 0.f, ssh = 0.f;
    for (uint32_t i = tid; i < E; i += 256u) {
        float ve = lf_bf(erow[i]);
        float vh = hrow[i];
        sse = fmaf(ve, ve, sse);
        ssh = fmaf(vh, vh, ssh);
    }
    sse = lf_warp_sum(sse);
    ssh = lf_warp_sum(ssh);
    if (lane == 0u) { sm_e[wid] = sse; sm_h[wid] = ssh; }
    __syncthreads();
    float sce = rsqrtf(((sm_e[0]+sm_e[1]) + (sm_e[2]+sm_e[3]) + (sm_e[4]+sm_e[5]) + (sm_e[6]+sm_e[7])) / (float)E + a.f0);
    float sch = rsqrtf(((sm_h[0]+sm_h[1]) + (sm_h[2]+sm_h[3]) + (sm_h[4]+sm_h[5]) + (sm_h[6]+sm_h[7])) / (float)E + a.f0);
    const float* ew = (const float*)a.b3;
    const float* hw = (const float*)a.b4;
    float* dst = ((float*)a.b5) + (int64_t)m * (2u * E);
    for (uint32_t i = tid; i < E; i += 256u) {
        dst[i]     = lf_bf(erow[i]) * sce * __ldg(ew + i);
        dst[E + i] = hrow[i]        * sch * __ldg(hw + i);
    }
}

// 10. Mean-Subtracted LayerNorm (for `nextn.shared_head_norm.weight`!) -> BF16 + Q8_1_32!
// `grid = [M, 1, 1], block = [256, 1, 1]`.
// b0=h [M, E] F32, b1=w [E] F32, b2=out_bf16, b3=out_q8, b4=out_ds. a0=E (multiple of 32), f0=layer_norm_eps.
extern "C" __global__ __launch_bounds__(256, 4) void nh_layernorm_q8(const __grid_constant__ AsrOpArgs a) {
    __shared__ float sm_s[8];
    __shared__ float sm_sq[8];
    uint32_t m = blockIdx.x;
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t E = a.a0;
    int64_t base = (int64_t)m * E;
    const float* src = ((const float*)a.b0) + base;
    float s = 0.f, sq = 0.f;
    for (uint32_t i = tid; i < E; i += 256u) {
        float v = src[i];
        s += v;
        sq = fmaf(v, v, sq);
    }
    s = lf_warp_sum(s);
    sq = lf_warp_sum(sq);
    if (lane == 0u) { sm_s[wid] = s; sm_sq[wid] = sq; }
    __syncthreads();
    float mean = ((sm_s[0]+sm_s[1]) + (sm_s[2]+sm_s[3]) + (sm_s[4]+sm_s[5]) + (sm_s[6]+sm_s[7])) / (float)E;
    float var  = ((sm_sq[0]+sm_sq[1]) + (sm_sq[2]+sm_sq[3]) + (sm_sq[4]+sm_sq[5]) + (sm_sq[6]+sm_sq[7])) / (float)E - mean * mean;
    float inv  = rsqrtf(fmaxf(var, 0.f) + a.f0);
    const float* w = (const float*)a.b1;
    bf16_t* obf = ((bf16_t*)a.b2) + base;
    int8_t* oq8 = ((int8_t*)a.b3) + base;
    float2* ods = ((float2*)a.b4) + (base >> 4);
    uint32_t n_b32 = E >> 5;
    for (uint32_t b32 = wid; b32 < n_b32; b32 += 8u) {
        uint32_t idx = b32 * 32u + lane;
        float v = (src[idx] - mean) * inv * __ldg(w + idx);
        obf[idx] = lf_tobf(v);
        nt_warp_quant_q8_16(v, lane, (int64_t)b32, oq8, ods);
    }
}

// 11. Simple F32 residual add: `dst[i] += src[i]` (`grid = [ceil(n / 256), 1, 1], block = [256, 1, 1]`).
extern "C" __global__ __launch_bounds__(256, 4) void nh_add_f32_inplace(const __grid_constant__ AsrOpArgs a) {
    uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < a.a0) ((float*)a.b0)[i] += ((const float*)a.b1)[i];
}

// 12. MoE Partial Reduce + Optional F32 Shared Expert -> `dst [T, D]` F32 (overwrites `dst`, no zero/copy needed!).
// `grid = [ceil(D / 256), T, 1], block = [256, 1, 1]`.
// b0=dst [T, D] F32, b1=partials [T*K, D] F32 (already weighted by w2), b2=shexp [T, D] F32 (or 0).
// a0=D, a1=K.
extern "C" __global__ __launch_bounds__(256, 4) void nh_moe_reduce_f32(const __grid_constant__ AsrOpArgs a) {
    uint32_t d = blockIdx.x * 256u + threadIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t D = a.a0, K = a.a1;
    if (d >= D) return;
    const float* part = (const float*)a.b1;
    const float* sh = (const float*)a.b2;
    float sum = sh ? sh[(int64_t)t * D + d] : 0.f;
    for (uint32_t k = 0u; k < K; ++k) {
        sum += part[((int64_t)t * K + k) * D + d];
    }
    if (a.a2 != 0u) ((bf16_t*)a.b0)[(int64_t)t * D + d] = lf_tobf(sum);
    else            ((float*)a.b0)[(int64_t)t * D + d] = sum;
}

// ============================================================================
// 13. Tensor-Core BF16 Chunked SSD Mamba-2 Prefill (`L = 64`, `N = 128`, `P <= 80`)
// ============================================================================
// Replaces the O(T) sequential FP32 SSM scan during long prefill (`T >= 64`) with
// 3 full-rate `HMMA.16816.F32.BF16` kernels (same E8M7 exponent range as FP32 -> zero overflow!):
//   Pass 1 (`nh_ssd_chunk_states_bf16`):  dS[c, h, P, 128] = X_c^T @ B_scaled_c (HMMA)
//   Pass 2 (`nh_ssd_state_pass_f32`):     In-place n_chunks-step recurrence (prev_state -> chunk_states, final -> ssm_state)
//   Pass 3 (`nh_ssd_chunk_output_bf16`):  M = tril(C@B^T * exp(dA) * dt), Y = C_exp @ prev_state + M @ X, fused D*x + silu(z)!

LF_DEV void nh_mma_bf16_m16n8k16(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
#if LF_ARCH >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

LF_DEV uint16_t nh_f32_to_bf16_u16(float v) {
    return __bfloat16_as_ushort(__float2bfloat16(v));
}

// Helper: 64-element inclusive prefix sum for `da[0..64]` using warps 0 & 1 (`tid < 64`).
LF_DEV void nh_ssd_prefix_dt_da(
    uint32_t tid, uint32_t wid, uint32_t lane,
    uint32_t t0, uint32_t lc, uint32_t h, uint32_t d_inner, uint32_t d_xbc, uint32_t d_in,
    const float* inp, float dt_b, float ssm_a,
    float* s_dt, float* s_acum, float* s_w0_end
) {
    if (tid < 64u) {
        float dt = 0.f, da = 0.f;
        if (tid < lc) {
            float dt_in = inp[(int64_t)(t0 + tid) * d_in + d_inner + d_xbc + h] + dt_b;
            dt = (dt_in > 20.f) ? dt_in : log1pf(expf(dt_in));
            da = dt * ssm_a;
        }
        s_dt[tid] = dt;
        float v = da;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float up = __shfl_up_sync(0xFFFFFFFFu, v, off);
            if ((int)lane >= off) v += up;
        }
        if (wid == 0u && lane == 31u) *s_w0_end = v;
        s_acum[tid] = v;
    }
    __syncthreads();
    if (wid == 1u) {
        s_acum[tid] += *s_w0_end;
    }
    __syncthreads();
}

// Pass 1: `grid = [H, n_chunks, 1], block = [128, 1, 1]`.
// b0=in_proj [T, d_in] F32, b1=xbc_conv [T, d_xbc] F32, b2=params_cat [3*H] F32,
// b3=chunk_states [n_chunks, H, P, 128] F32, b4=chunk_da_end [n_chunks, H] F32.
// a0=T, a1=d_inner, a2=H | (P << 16), a3=G, a4=d_xbc | (d_in << 16).
extern "C" __global__ __launch_bounds__(128, 2) void nh_ssd_chunk_states_bf16(const __grid_constant__ AsrOpArgs a) {
#if LF_ARCH >= 800
    constexpr int L = 64;
    constexpr int N = 128;
    constexpr int XT_STR = 72;  // >= 64, 16B aligned + bank-conflict-free
    constexpr int BS_STR = 136; // >= 128, 16B aligned + bank-conflict-free

    __shared__ float s_dt[64];
    __shared__ float s_acum[64];
    __shared__ float s_w0_end;
    __shared__ __align__(128) uint16_t s_xt[80][XT_STR]; // [P, L=64] BF16
    __shared__ __align__(128) uint16_t s_bs[L][BS_STR];  // [L=64, N=128] BF16

    uint32_t h = blockIdx.x;
    uint32_t c = blockIdx.y;
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t T = a.a0, d_inner = a.a1;
    uint32_t H = a.a2 & 0xFFFFu, P = a.a2 >> 16;
    uint32_t G = a.a3;
    uint32_t d_xbc = a.a4 & 0xFFFFu, d_in = a.a4 >> 16;
    if (h >= H) return;
    uint32_t t0 = c * 64u;
    uint32_t lc = min(64u, T - t0);
    uint32_t g_idx = h / (H / G);

    const float* inp = (const float*)a.b0;
    const float* xbc = (const float*)a.b1;
    const float* pcat = (const float*)a.b2;
    float dt_b = __ldg(pcat + h);
    float ssm_a = __ldg(pcat + H + h);

    nh_ssd_prefix_dt_da(tid, wid, lane, t0, lc, h, d_inner, d_xbc, d_in, inp, dt_b, ssm_a, s_dt, s_acum, &s_w0_end);
    float da_end = s_acum[lc - 1u];
    if (tid == 0u) ((float*)a.b4)[(int64_t)c * H + h] = da_end;

    // Stage X^T [P_pad, 64] BF16 and B_scaled [64, 128] BF16 into SMEM
    uint32_t p_pad = (P + 15u) & ~15u;
    for (uint32_t idx = tid; idx < p_pad * 64u; idx += 128u) {
        uint32_t p = idx >> 6;
        uint32_t t = idx & 63u;
        uint16_t v = 0u;
        if (p < P && t < lc) {
            v = nh_f32_to_bf16_u16(xbc[(int64_t)(t0 + t) * d_xbc + h * P + p]);
        }
        s_xt[p][t] = v;
    }
    for (uint32_t idx = tid; idx < 64u * 128u; idx += 128u) {
        uint32_t t = idx >> 7;
        uint32_t n = idx & 127u;
        uint16_t v = 0u;
        if (t < lc) {
            float sc = s_dt[t] * expf(da_end - s_acum[t]);
            float bv = xbc[(int64_t)(t0 + t) * d_xbc + d_inner + (int64_t)g_idx * 128 + n];
            v = nh_f32_to_bf16_u16(bv * sc);
        }
        s_bs[t][n] = v;
    }
    __syncthreads();

    // HMMA: dS[P, 128] = s_xt[P, 64] @ s_bs[64, 128]
    // 4 warps cover 64 rows in pass 0; warp 0 covers rows 64..80 in pass 1 if P > 64.
    int g = (int)(lane >> 2);
    int tl = (int)(lane & 3u);
    float* cs_out = ((float*)a.b3) + ((int64_t)c * H + h) * P * N;

    for (uint32_t p0 = wid * 16u; p0 < P; p0 += 64u) {
        for (int nt = 0; nt < 8; ++nt) {
            float d0[4] = {0.f, 0.f, 0.f, 0.f};
            float d1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                uint32_t af[4], bf[4];
                nt_ldsm4_a_u16(af, &s_xt[0][0], XT_STR, (int)p0, kt * 16);
                nt_ldsm4_bt_u16(bf, &s_bs[0][0], BS_STR, kt * 16, nt * 16);
                nh_mma_bf16_m16n8k16(d0, af, bf[0], bf[1]);
                nh_mma_bf16_m16n8k16(d1, af, bf[2], bf[3]);
            }
            uint32_t r0 = p0 + (uint32_t)g;
            uint32_t r1 = r0 + 8u;
            uint32_t c0 = (uint32_t)(nt * 16 + tl * 2);
            uint32_t c1 = c0 + 8u;
            if (r0 < P) {
                *(float2*)(cs_out + (int64_t)r0 * N + c0) = make_float2(d0[0], d0[1]);
                *(float2*)(cs_out + (int64_t)r0 * N + c1) = make_float2(d1[0], d1[1]);
            }
            if (r1 < P) {
                *(float2*)(cs_out + (int64_t)r1 * N + c0) = make_float2(d0[2], d0[3]);
                *(float2*)(cs_out + (int64_t)r1 * N + c1) = make_float2(d1[2], d1[3]);
            }
        }
    }
#else
    (void)a;
#endif
}

// Pass 2: In-place inter-chunk state scan (`n_chunks` steps, float4 coalesced, ZERO `__syncthreads()`!).
// Overwrites `chunk_states[c]` with `prev_state[c]`, and writes final state to `ssm_state[dst_mode]`.
// `grid = [H, ceil(P / 8), 1], block = [256, 1, 1]`.
// b0=chunk_states [n_chunks, H, P, 128] F32 (in-place -> prev_states), b1=chunk_da_end [n_chunks, H] F32,
// b2=ssm_state [4, n_mamba, d_inner, 128] F32, b3=d_frame [8] u32.
// a0=n_chunks, a1=d_inner, a2=H | (P << 16), a3=m_idx.
extern "C" __global__ __launch_bounds__(256, 4) void nh_ssd_state_pass_f32(const __grid_constant__ AsrOpArgs a) {
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t h = blockIdx.x;
    uint32_t H = a.a2 & 0xFFFFu, P = a.a2 >> 16;
    uint32_t p = blockIdx.y * 8u + wid;
    if (h >= H || p >= P) return;

    uint32_t n_chunks = a.a0, d_inner = a.a1, m_idx = a.a3;
    const uint32_t* fr = (const uint32_t*)a.b3;
    uint32_t src_bank = fr[1];
    uint32_t dst_mode = fr[2];
    uint32_t n_mamba  = fr[5];

    uint32_t hp = h * P + p;
    int64_t bank_stride4 = (int64_t)n_mamba * d_inner * 32;
    int64_t lyr_hp_off4 = ((int64_t)m_idx * d_inner + hp) * 32;
    float4* st4_all = (float4*)a.b2;
    float4 st = st4_all[(int64_t)src_bank * bank_stride4 + lyr_hp_off4 + lane];

    float4* cs4 = (float4*)a.b0;
    const float* da_end = (const float*)a.b1;
    int64_t chunk_stride4 = (int64_t)H * P * 32;
    int64_t hp_off4 = (int64_t)hp * 32 + lane;

    for (uint32_t c = 0u; c < n_chunks; ++c) {
        int64_t idx4 = (int64_t)c * chunk_stride4 + hp_off4;
        float4 ds = cs4[idx4];
        cs4[idx4] = st; // Save `prev_state[c]` in-place for Pass 3!
        float decay = expf(__ldg(da_end + (int64_t)c * H + h));
        st.x = fmaf(decay, st.x, ds.x);
        st.y = fmaf(decay, st.y, ds.y);
        st.z = fmaf(decay, st.z, ds.z);
        st.w = fmaf(decay, st.w, ds.w);
    }
    if (dst_mode < 4u) {
        st4_all[(int64_t)dst_mode * bank_stride4 + lyr_hp_off4 + lane] = st;
    }
}

// Pass 3: Fused Intra-Chunk + Off-Chunk Output + D*x + SiLU(z) Gate (`HMMA.16816.F32.BF16`)!
// Compile-time `N_PT` (`4` for P<=64, `5` for P<=80) keeps all `y_acc` accumulators 100% register-resident (`STACK:0 LOCAL:0`)!
// `grid = [H, n_chunks, 1], block = [128, 1, 1]`.
// b0=in_proj [T, d_in] F32, b1=xbc_conv [T, d_xbc] F32, b2=params_cat [3*H] F32,
// b3=prev_states [n_chunks, H, P, 128] F32, b4=y_gated [T, d_inner] F32.
// a0=T, a1=d_inner, a2=H | (P << 16), a3=G, a4=d_xbc | (d_in << 16).
template <int N_PT>
LF_DEV void nh_ssd_chunk_output_bf16_impl(const AsrOpArgs& a) {
#if LF_ARCH >= 800
    constexpr int L = 64;
    constexpr int N = 128;
    constexpr int N_STR = 136;
    constexpr int M_STR = 72;
    constexpr int P_STR = 88;

    __shared__ float s_dt[64];
    __shared__ float s_acum[64];
    __shared__ float s_w0_end;
    __shared__ __align__(128) union {
        struct {
            uint16_t c[L][N_STR]; // 17,408 B
            uint16_t b[L][N_STR]; // 17,408 B  -> total 34,816 B!
        } cb;
        struct {
            uint16_t c[L][N_STR];   // 17,408 B (same offset as cb.c -> preserved across Step 3a->3b!)
            uint16_t m[L][M_STR];   //  9,216 B
            uint16_t st[16][N_STR]; //  4,352 B -> total 30,976 B!
        } off;
        struct {
            uint16_t x[L][P_STR];   // 11,264 B (reuses c!)
            uint16_t pad[L * N_STR - L * P_STR];
            uint16_t m[L][M_STR];   //  9,216 B (same offset as off.m -> preserved across Step 3b->3c!)
        } intra;
    } sm;

    uint32_t h = blockIdx.x;
    uint32_t c = blockIdx.y;
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t T = a.a0, d_inner = a.a1;
    uint32_t H = a.a2 & 0xFFFFu, P = a.a2 >> 16;
    uint32_t G = a.a3;
    uint32_t d_xbc = a.a4 & 0xFFFFu, d_in = a.a4 >> 16;
    if (h >= H) return;
    uint32_t t0 = c * 64u;
    uint32_t lc = min(64u, T - t0);
    uint32_t g_idx = h / (H / G);

    const float* inp = (const float*)a.b0;
    const float* xbc = (const float*)a.b1;
    const float* pcat = (const float*)a.b2;
    float dt_b = __ldg(pcat + h);
    float ssm_a = __ldg(pcat + H + h);
    float d_skip = __ldg(pcat + 2u * H + h);

    nh_ssd_prefix_dt_da(tid, wid, lane, t0, lc, h, d_inner, d_xbc, d_in, inp, dt_b, ssm_a, s_dt, s_acum, &s_w0_end);

    // Step 3a: Stage C[64, 128] & B[64, 128] BF16 -> compute CB[64, 64] = C @ B^T in registers!
    for (uint32_t idx = tid; idx < 64u * 128u; idx += 128u) {
        uint32_t t = idx >> 7;
        uint32_t n = idx & 127u;
        uint16_t vc = 0u, vb = 0u;
        if (t < lc) {
            int64_t row = (int64_t)(t0 + t) * d_xbc + d_inner;
            vb = nh_f32_to_bf16_u16(xbc[row + (int64_t)g_idx * 128 + n]);
            vc = nh_f32_to_bf16_u16(xbc[row + (int64_t)(G + g_idx) * 128 + n]);
        }
        sm.cb.c[t][n] = vc;
        sm.cb.b[t][n] = vb;
    }
    __syncthreads();

    int g = (int)(lane >> 2);
    int tl = (int)(lane & 3u);
    float cb_acc[8][4];
#pragma unroll
    for (int jt = 0; jt < 8; ++jt) cb_acc[jt][0] = cb_acc[jt][1] = cb_acc[jt][2] = cb_acc[jt][3] = 0.f;

#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        uint32_t cf[4];
        nt_ldsm4_a_u16(cf, &sm.cb.c[0][0], N_STR, (int)(wid * 16u), kt * 16);
#pragma unroll
        for (int jt = 0; jt < 4; ++jt) {
            uint32_t bf[4];
            nt_ldsm4_b_u16(bf, &sm.cb.b[0][0], N_STR, jt * 16, kt * 16);
            nh_mma_bf16_m16n8k16(cb_acc[2 * jt + 0], cf, bf[0], bf[1]);
            nh_mma_bf16_m16n8k16(cb_acc[2 * jt + 1], cf, bf[2], bf[3]);
        }
    }
    __syncthreads(); // Done reading sm.cb.b; now write sm.off.m AND scale sm.off.c in-place!

    uint32_t r0 = wid * 16u + (uint32_t)g;
    uint32_t r1 = r0 + 8u;
    float ac0 = s_acum[r0];
    float ac1 = s_acum[r1];
#pragma unroll
    for (int jt = 0; jt < 8; ++jt) {
        uint32_t c0 = (uint32_t)(jt * 8 + tl * 2);
        uint32_t c1 = c0 + 1u;
        float dt0 = s_dt[c0], dt1 = s_dt[c1];
        float aj0 = s_acum[c0], aj1 = s_acum[c1];
        float m00 = (c0 <= r0 && r0 < lc) ? (cb_acc[jt][0] * expf(ac0 - aj0) * dt0) : 0.f;
        float m01 = (c1 <= r0 && r0 < lc) ? (cb_acc[jt][1] * expf(ac0 - aj1) * dt1) : 0.f;
        float m10 = (c0 <= r1 && r1 < lc) ? (cb_acc[jt][2] * expf(ac1 - aj0) * dt0) : 0.f;
        float m11 = (c1 <= r1 && r1 < lc) ? (cb_acc[jt][3] * expf(ac1 - aj1) * dt1) : 0.f;
        sm.off.m[r0][c0] = nh_f32_to_bf16_u16(m00);
        sm.off.m[r0][c1] = nh_f32_to_bf16_u16(m01);
        sm.off.m[r1][c0] = nh_f32_to_bf16_u16(m10);
        sm.off.m[r1][c1] = nh_f32_to_bf16_u16(m11);
    }

    // Scale C[t, n] in-place by exp(A_cum[t]) for off-chunk Y_off = C_exp @ prev_state^T
    for (uint32_t idx = tid; idx < 64u * 128u; idx += 128u) {
        uint32_t t = idx >> 7;
        uint32_t n = idx & 127u;
        if (t < lc) {
            float cv = __bfloat162float(__ushort_as_bfloat16(sm.off.c[t][n])) * expf(s_acum[t]);
            sm.off.c[t][n] = nh_f32_to_bf16_u16(cv);
        }
    }
    __syncthreads();

    // Step 3b: Off-chunk Y[64, P] = C_exp[64, 128] @ prev_state[P, 128]^T
    float y_acc[2 * N_PT][4];
#pragma unroll
    for (int pt = 0; pt < 2 * N_PT; ++pt) y_acc[pt][0] = y_acc[pt][1] = y_acc[pt][2] = y_acc[pt][3] = 0.f;

    const float* prev_st = ((const float*)a.b3) + ((int64_t)c * H + h) * P * N;
#pragma unroll
    for (int pt = 0; pt < N_PT; ++pt) {
        uint32_t p_base = (uint32_t)(pt * 16);
        for (uint32_t idx = tid; idx < 16u * 128u; idx += 128u) {
            uint32_t lp = idx >> 7;
            uint32_t n = idx & 127u;
            uint32_t gp = p_base + lp;
            sm.off.st[lp][n] = (gp < P) ? nh_f32_to_bf16_u16(prev_st[(int64_t)gp * N + n]) : 0u;
        }
        __syncthreads();
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            uint32_t cf[4], sf[4];
            nt_ldsm4_a_u16(cf, &sm.off.c[0][0], N_STR, (int)(wid * 16u), kt * 16);
            nt_ldsm4_b_u16(sf, &sm.off.st[0][0], N_STR, 0, kt * 16);
            nh_mma_bf16_m16n8k16(y_acc[2 * pt + 0], cf, sf[0], sf[1]);
            nh_mma_bf16_m16n8k16(y_acc[2 * pt + 1], cf, sf[2], sf[3]);
        }
        __syncthreads();
    }

    // Step 3c: Intra-chunk Y[64, P] += M[64, 64] @ X[64, P] (reuses sm.off.c -> sm.intra.x; sm.intra.m preserved!)
    constexpr uint32_t P_PAD = (uint32_t)(N_PT * 16);
    for (uint32_t idx = tid; idx < 64u * P_PAD; idx += 128u) {
        uint32_t t = idx / P_PAD;
        uint32_t p = idx - t * P_PAD;
        uint16_t vx = 0u;
        if (t < lc && p < P) {
            vx = nh_f32_to_bf16_u16(xbc[(int64_t)(t0 + t) * d_xbc + h * P + p]);
        }
        sm.intra.x[t][p] = vx;
    }
    __syncthreads();

#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        uint32_t mf[4];
        nt_ldsm4_a_u16(mf, &sm.intra.m[0][0], M_STR, (int)(wid * 16u), kt * 16);
#pragma unroll
        for (int pt = 0; pt < N_PT; ++pt) {
            uint32_t xf[4];
            nt_ldsm4_bt_u16(xf, &sm.intra.x[0][0], P_STR, kt * 16, pt * 16);
            nh_mma_bf16_m16n8k16(y_acc[2 * pt + 0], mf, xf[0], xf[1]);
            nh_mma_bf16_m16n8k16(y_acc[2 * pt + 1], mf, xf[2], xf[3]);
        }
    }

    // Step 3d: Fused Epilogue: y_gated[t, hp] = silu(z[t, hp]) * (y_acc + D[h] * x[t, hp])
    float* y_out = (float*)a.b4;
    auto write_pair = [&](uint32_t tr, uint32_t p0, float v0, float v1) {
        if (tr >= lc) return;
        uint32_t gt = t0 + tr;
        int64_t xrow = (int64_t)gt * d_xbc + h * P;
        int64_t zrow = (int64_t)gt * d_in + h * P;
        int64_t orow = (int64_t)gt * d_inner + h * P;
        if (p0 < P) {
            float xp = xbc[xrow + p0];
            float zv = inp[zrow + p0];
            y_out[orow + p0] = (zv / (1.f + expf(-zv))) * fmaf(d_skip, xp, v0);
        }
        if (p0 + 1u < P) {
            float xp = xbc[xrow + p0 + 1u];
            float zv = inp[zrow + p0 + 1u];
            y_out[orow + p0 + 1u] = (zv / (1.f + expf(-zv))) * fmaf(d_skip, xp, v1);
        }
    };
#pragma unroll
    for (int pt = 0; pt < N_PT; ++pt) {
        uint32_t c0 = (uint32_t)(pt * 16 + tl * 2);
        uint32_t c1 = c0 + 8u;
        write_pair(r0, c0, y_acc[2 * pt + 0][0], y_acc[2 * pt + 0][1]);
        write_pair(r0, c1, y_acc[2 * pt + 1][0], y_acc[2 * pt + 1][1]);
        write_pair(r1, c0, y_acc[2 * pt + 0][2], y_acc[2 * pt + 0][3]);
        write_pair(r1, c1, y_acc[2 * pt + 1][2], y_acc[2 * pt + 1][3]);
    }
#else
    (void)a;
#endif
}

extern "C" __global__ __launch_bounds__(128, 2) void nh_ssd_chunk_output_p64_bf16(const __grid_constant__ AsrOpArgs a) { nh_ssd_chunk_output_bf16_impl<4>(a); }
extern "C" __global__ __launch_bounds__(128, 2) void nh_ssd_chunk_output_p80_bf16(const __grid_constant__ AsrOpArgs a) { nh_ssd_chunk_output_bf16_impl<5>(a); }
