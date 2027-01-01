// Native zero-cuBLAS dual-arch (sm_86 RTX 3090 + sm_120a Blackwell) CUDA kernels for
// NVIDIA Nemotron 3.5 Decision 8B (`mistral3` bidirectional Ministral-3 decision encoder):
//   - `nd_rope_qk_f16`: YaRN Normal RoPE + Llama-4 per-position query temperature scaling -> [H, N, HD] F16
//   - `nd_seg_fa_hmma_d128`: Multi-segment bidirectional Tensor-Core FlashAttention-2 (BQ=64, BK=32, D=128)
//   - `nd_f32_to_bf16_q8`: Fused F32 -> BF16 + 32-elem-scale Q8_1_16 (IMMA32 + dp4a exact parity!)
//   - `nd_gather_rmsnorm_f32`: Gather readout token hidden states + final RMSNorm -> [Q, E] F32
// All kernels target `STACK:0 LOCAL:0` and `0` compute-sanitizer racecheck hazards.

#include "qsc_common.cuh"
#include <cuda_fp16.h>
#include <float.h>

struct NdOpArgs {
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

LF_DEV uint32_t nd_pack_half2(float a, float b) {
    __half2 h = __halves2half2(__float2half(a), __float2half(b));
    return *(const uint32_t*)&h;
}

LF_DEV void nd_mma_f16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if LF_ARCH >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

LF_DEV void nd_ldsm4_a(uint32_t (&r)[4], const uint16_t* base, int stride, int row_base, int col_base) {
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

LF_DEV void nd_ldsm4_b(uint32_t (&r)[4], const uint16_t* base, int stride, int row_base, int col_base) {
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

LF_DEV void nd_ldsm4_bt(uint32_t (&r)[4], const uint16_t* base, int stride, int k_base, int d_base) {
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
// 1. YaRN Normal RoPE + Llama-4 Query Temperature Scaling -> [H, N, HD] F16
//    Transposes [N, H, HD] (F32 or BF16 when a4 & 1) -> [H, N, HD] F16.
//    `grid = [N, n_head + 2 * n_kv, 1]` (or `[N, 2 * n_kv, 1]` when a4 & 2 K/V-only, or
//    `[N_q, n_head, 1]` for Q-only), `block = [64, 1, 1]`.
//    a0=N, a1=n_head | (n_kv << 16), a2=hd | (half_rot << 16), a3=orig_ctx,
//    a4=flags (bit 0: BF16 inputs, bit 1: K/V-only), a5=inv_freq_byte_off.
// ============================================================================
extern "C" __global__ __launch_bounds__(64, 8) void nd_rope_qk_f16(const __grid_constant__ NdOpArgs a) {
    uint32_t tok = blockIdx.x;
    uint32_t t = threadIdx.x;
    uint32_t N = a.a0;
    uint32_t n_head = a.a1 & 0xFFFFu;
    uint32_t n_kv = a.a1 >> 16;
    uint32_t hd = a.a2 & 0xFFFFu;
    uint32_t half_rot = a.a2 >> 16;
    uint32_t hd2 = hd >> 1;
    if (tok >= N || t >= hd2) return;

    bool in_bf16 = (a.a4 & 1u) != 0u;
    bool kv_only = (a.a4 & 2u) != 0u;
    uint32_t wg = blockIdx.y + (kv_only ? n_head : 0u);

    auto load2 = [&](uint64_t base_ptr, int64_t elem_off, float& x0, float& x1) {
        if (in_bf16) {
            const bf16_t* p = ((const bf16_t*)base_ptr) + elem_off;
            x0 = lf_bf(__ldg(p));
            x1 = lf_bf(__ldg(p + 1));
        } else {
            const float* p = ((const float*)base_ptr) + elem_off;
            x0 = p[0];
            x1 = p[1];
        }
    };

    const uint32_t* pos_ids = (const uint32_t*)a.b6;
    const float* inv_freq = (const float*)((const uint8_t*)a.b6 + a.a5);
    uint32_t pos = pos_ids[tok];

    if (wg < n_head) {
        uint32_t h = wg;
        float x0, x1;
        load2(a.b0, ((int64_t)tok * n_head + h) * hd + t * 2u, x0, x1);
        uint32_t* dst2 = ((uint32_t*)a.b3) + ((int64_t)h * N + tok) * hd2;
        float qs = (a.f0 != 0.f && a.a3 > 0u) ? (1.f + a.f0 * logf(1.f + (float)(pos / a.a3))) : 1.f;
        if (t < half_rot) {
            float ang = (float)pos * __ldg(inv_freq + t);
            float s, c;
            __sincosf(ang, &s, &c);
            float sc = a.f1 * qs;
            c *= sc; s *= sc;
            dst2[t] = nd_pack_half2(x0 * c - x1 * s, x0 * s + x1 * c);
        } else {
            dst2[t] = nd_pack_half2(x0 * qs, x1 * qs);
        }
    } else if (wg < n_head + n_kv) {
        uint32_t kvh = wg - n_head;
        float x0, x1;
        load2(a.b1, ((int64_t)tok * n_kv + kvh) * hd + t * 2u, x0, x1);
        uint32_t* dst2 = ((uint32_t*)a.b4) + ((int64_t)kvh * N + tok) * hd2;
        if (t < half_rot) {
            float ang = (float)pos * __ldg(inv_freq + t);
            float s, c;
            __sincosf(ang, &s, &c);
            c *= a.f1; s *= a.f1;
            dst2[t] = nd_pack_half2(x0 * c - x1 * s, x0 * s + x1 * c);
        } else {
            dst2[t] = nd_pack_half2(x0, x1);
        }
    } else {
        uint32_t kvh = wg - n_head - n_kv;
        float x0, x1;
        load2(a.b2, ((int64_t)tok * n_kv + kvh) * hd + t * 2u, x0, x1);
        uint32_t* dst2 = ((uint32_t*)a.b5) + ((int64_t)kvh * N + tok) * hd2;
        dst2[t] = nd_pack_half2(x0, x1);
    }
}

// ============================================================================
// 2. Bidirectional Multi-Segment Tensor-Core FlashAttention-2 (`D = 128`, `BQ = 64, BK = 32`)
//    Queries `[seg.q_start, seg.q_end)` attend bidirectionally to `[k0_start, k0_end) U [k1_start, k1_end)`.
//    100% deterministic per segment -> exact `BAT = 0.0` batch invariance!
//    `grid = [max_q_tiles, n_head, n_segs], block = [128, 1, 1]`.
//    b0=Q [n_head, N_q, 128] F16, b1=K [n_kv, N_kv, 128] F16, b2=V [n_kv, N_kv, 128] F16,
//    b3=out [N_q, n_head * 128] (F32 when a5==0, BF16 when a5==1), b4=segments [n_segs * 8] u32.
//    a0=N_kv, a1=n_head, a2=n_kv, a3=n_segs, a4=N_q (0 => N_kv), a5=out_bf16 (0|1), f0=scale (1/sqrt(128)).
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 2) void nd_seg_fa_hmma_d128(const __grid_constant__ NdOpArgs a) {
#if LF_ARCH >= 800
    constexpr int BQ = 64;
    constexpr int BK = 32;
    constexpr int D = 128;
    constexpr int D_STR = 136;

    uint32_t q_tile = blockIdx.x;
    uint32_t h = blockIdx.y;
    uint32_t seg_idx = blockIdx.z;
    if (seg_idx >= a.a3 || h >= a.a1) return;

    const uint32_t* segs = (const uint32_t*)a.b4;
    uint32_t seg_off = seg_idx * 8u;
    uint32_t seg_q_start = segs[seg_off + 0u];
    uint32_t seg_q_end   = segs[seg_off + 1u];
    uint32_t q0 = seg_q_start + q_tile * BQ;
    if (q0 >= seg_q_end) return;

    uint32_t N_kv = a.a0, H = a.a1, KV = a.a2;
    uint32_t N_q = (a.a4 > 0u) ? a.a4 : N_kv;
    uint32_t kvh = h / (H / KV);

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

    const uint16_t* q_h = ((const uint16_t*)a.b0) + (int64_t)h * N_q * D;
    const uint16_t* k_h = ((const uint16_t*)a.b1) + (int64_t)kvh * N_kv * D;
    const uint16_t* v_h = ((const uint16_t*)a.b2) + (int64_t)kvh * N_kv * D;
    float* o_out = (float*)a.b3;
    bf16_t* o_out_bf = (bf16_t*)a.b3;
    bool out_bf16 = (a.a5 != 0u);

    int lr0 = tid >> 4;
    int lc8 = (tid & 15) << 3;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int r = s * 8 + lr0;
        uint32_t gr = q0 + (uint32_t)r;
        uint16_t* dst = &sm.q[r][lc8];
        if (gr < seg_q_end) lf_cp_async16(dst, q_h + (int64_t)gr * D + lc8);
        else *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
    }
    lf_cp_async_commit();
    lf_cp_async_wait<0>();
    __syncthreads();

    uint32_t qf[8][4];
#pragma unroll
    for (int di = 0; di < 8; ++di) {
        nd_ldsm4_a(qf[di], &sm.q[0][0], D_STR, wid * 16, di * 16);
    }
    __syncthreads();

    float o[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.f;
    float m_lo = -FLT_MAX, l_lo = 0.f;
    float m_hi = -FLT_MAX, l_hi = 0.f;
    float scale_log2 = a.f0 * 1.4426950408889634f;
    bool first_tile = true;

    for (uint32_t span = 0u; span < 2u; ++span) {
        uint32_t ks_beg = segs[seg_off + 2u + span * 2u];
        uint32_t ks_end = segs[seg_off + 3u + span * 2u];
        if (ks_end <= ks_beg) continue;
        uint32_t span_len = ks_end - ks_beg;
        uint32_t n_tiles = (span_len + BK - 1u) / BK;

        auto stage_kv = [&](int buf, uint32_t k0) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                int r = s * 8 + lr0;
                uint32_t gr = k0 + (uint32_t)r;
                uint16_t* dk = &sm.kv.k[buf][r][lc8];
                uint16_t* dv = &sm.kv.v[buf][r][lc8];
                if (gr < ks_end) {
                    lf_cp_async16(dk, k_h + (int64_t)gr * D + lc8);
                    lf_cp_async16(dv, v_h + (int64_t)gr * D + lc8);
                } else {
                    *(uint4*)dk = make_uint4(0u, 0u, 0u, 0u);
                    *(uint4*)dv = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            lf_cp_async_commit();
        };

        stage_kv(0, ks_beg);
        for (uint32_t kt = 0u; kt < n_tiles; ++kt) {
            int cur = (int)(kt & 1u);
            uint32_t k0 = ks_beg + kt * BK;
            if (kt + 1u < n_tiles) {
                stage_kv(cur ^ 1, ks_beg + (kt + 1u) * BK);
                lf_cp_async_wait<1>();
            } else {
                lf_cp_async_wait<0>();
            }
            __syncthreads();

            float s_reg[4][4] = {{0.f}};
#pragma unroll
            for (int di = 0; di < 8; ++di) {
                uint32_t kf0[4], kf1[4];
                nd_ldsm4_b(kf0, &sm.kv.k[cur][0][0], D_STR, 0,  di * 16);
                nd_ldsm4_b(kf1, &sm.kv.k[cur][0][0], D_STR, 16, di * 16);
                nd_mma_f16_m16n8k16(s_reg[0], qf[di], kf0[0], kf0[1]);
                nd_mma_f16_m16n8k16(s_reg[1], qf[di], kf0[2], kf0[3]);
                nd_mma_f16_m16n8k16(s_reg[2], qf[di], kf1[0], kf1[1]);
                nd_mma_f16_m16n8k16(s_reg[3], qf[di], kf1[2], kf1[3]);
            }

            float mb_lo = -FLT_MAX, mb_hi = -FLT_MAX;
            bool has_tail = (k0 + BK > ks_end);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t c0 = k0 + (uint32_t)(nt * 8 + 2 * t);
                float v0 = (!has_tail || c0 < ks_end)      ? (s_reg[nt][0] * scale_log2) : -1e30f;
                float v1 = (!has_tail || c0 + 1u < ks_end) ? (s_reg[nt][1] * scale_log2) : -1e30f;
                float v2 = (!has_tail || c0 < ks_end)      ? (s_reg[nt][2] * scale_log2) : -1e30f;
                float v3 = (!has_tail || c0 + 1u < ks_end) ? (s_reg[nt][3] * scale_log2) : -1e30f;
                s_reg[nt][0] = v0; s_reg[nt][1] = v1; s_reg[nt][2] = v2; s_reg[nt][3] = v3;
                mb_lo = fmaxf(mb_lo, fmaxf(v0, v1));
                mb_hi = fmaxf(mb_hi, fmaxf(v2, v3));
            }
            mb_lo = fmaxf(mb_lo, __shfl_xor_sync(0xffffffffu, mb_lo, 1));
            mb_lo = fmaxf(mb_lo, __shfl_xor_sync(0xffffffffu, mb_lo, 2));
            mb_hi = fmaxf(mb_hi, __shfl_xor_sync(0xffffffffu, mb_hi, 1));
            mb_hi = fmaxf(mb_hi, __shfl_xor_sync(0xffffffffu, mb_hi, 2));

            bool upd_lo = !first_tile && (mb_lo > m_lo);
            bool upd_hi = !first_tile && (mb_hi > m_hi);
            float m_lo_new = first_tile ? mb_lo : fmaxf(m_lo, mb_lo);
            float m_hi_new = first_tile ? mb_hi : fmaxf(m_hi, mb_hi);
            float a_lo = upd_lo ? exp2f(m_lo - m_lo_new) : (first_tile ? 0.f : 1.f);
            float a_hi = upd_hi ? exp2f(m_hi - m_hi_new) : (first_tile ? 0.f : 1.f);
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
                pf[kp][kh * 2 + 0] = nd_pack_half2(p0, p1);
                pf[kp][kh * 2 + 1] = nd_pack_half2(p2, p3);
            }
            lb_lo += __shfl_xor_sync(0xffffffffu, lb_lo, 1);
            lb_lo += __shfl_xor_sync(0xffffffffu, lb_lo, 2);
            lb_hi += __shfl_xor_sync(0xffffffffu, lb_hi, 1);
            lb_hi += __shfl_xor_sync(0xffffffffu, lb_hi, 2);
            l_lo = fmaf(l_lo, a_lo, lb_lo);
            l_hi = fmaf(l_hi, a_hi, lb_hi);
            if (__any_sync(0xffffffffu, upd_lo)) {
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    o[dt][0] *= a_lo; o[dt][1] *= a_lo;
                }
            }
            if (__any_sync(0xffffffffu, upd_hi)) {
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    o[dt][2] *= a_hi; o[dt][3] *= a_hi;
                }
            }
            first_tile = false;

#pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
#pragma unroll
                for (int dp = 0; dp < 8; ++dp) {
                    uint32_t vf[4];
                    nd_ldsm4_bt(vf, &sm.kv.v[cur][0][0], D_STR, kp * 16, dp * 16);
                    nd_mma_f16_m16n8k16(o[2 * dp + 0], pf[kp], vf[0], vf[1]);
                    nd_mma_f16_m16n8k16(o[2 * dp + 1], pf[kp], vf[2], vf[3]);
                }
            }
            __syncthreads();
        }
    }

    float il_lo = (l_lo > 0.f) ? (1.f / l_lo) : 0.f;
    float il_hi = (l_hi > 0.f) ? (1.f / l_hi) : 0.f;
    uint32_t qt0 = q0 + (uint32_t)(wid * 16 + g);
    uint32_t qt1 = qt0 + 8u;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        uint32_t d0 = (uint32_t)(dt * 8 + 2 * t);
        if (qt0 < seg_q_end) {
            float y0 = o[dt][0] * il_lo, y1 = o[dt][1] * il_lo;
            int64_t oidx = (int64_t)qt0 * (H * D) + h * D + d0;
            if (out_bf16) {
                __nv_bfloat162 b2 = __floats2bfloat162_rn(y0, y1);
                *(uint32_t*)(o_out_bf + oidx) = *(const uint32_t*)&b2;
            } else {
                *(float2*)(o_out + oidx) = make_float2(y0, y1);
            }
        }
        if (qt1 < seg_q_end) {
            float y0 = o[dt][2] * il_hi, y1 = o[dt][3] * il_hi;
            int64_t oidx = (int64_t)qt1 * (H * D) + h * D + d0;
            if (out_bf16) {
                __nv_bfloat162 b2 = __floats2bfloat162_rn(y0, y1);
                *(uint32_t*)(o_out_bf + oidx) = *(const uint32_t*)&b2;
            } else {
                *(float2*)(o_out + oidx) = make_float2(y0, y1);
            }
        }
    }
#else
    (void)a;
#endif
}

// ============================================================================
// 3. Fused F32 -> BF16 + 32-elem-scale Q8_1_16 (`IMMA32` + `dp4a` exact parity!)
//    `grid = [N, 1, 1], block = [256, 1, 1]`.
//    b0=in_f32 [N, dim], b1=out_bf16 [N, dim], b2=out_q8 [N, dim], b3=out_ds [N, dim/16]. a0=dim (multiple of 32).
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4) void nd_f32_to_bf16_q8(const __grid_constant__ NdOpArgs a) {
    uint32_t tok = blockIdx.x;
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t dim = a.a0;
    uint32_t n_blk32 = dim >> 5;
    const float* src = ((const float*)a.b0) + (int64_t)tok * dim;
    bf16_t* obf = ((bf16_t*)a.b1) + (int64_t)tok * dim;
    int8_t* oq8 = ((int8_t*)a.b2) + (int64_t)tok * dim;
    float2* ods = ((float2*)a.b3) + (int64_t)tok * (dim >> 4);

    for (uint32_t b32 = wid; b32 < n_blk32; b32 += 8u) {
        uint32_t idx = b32 * 32u + lane;
        float v = src[idx];
        obf[idx] = lf_tobf(v);
        float amax = lf_warp_max(fabsf(v));
        float d = amax * (1.f / 127.f);
        float inv = (d > 0.f) ? (127.f / amax) : 0.f;
        int q = max(-127, min(127, __float2int_rn(v * inv)));
        oq8[idx] = (int8_t)q;
        int s16 = q;
        s16 += __shfl_xor_sync(0xffffffffu, s16, 1);
        s16 += __shfl_xor_sync(0xffffffffu, s16, 2);
        s16 += __shfl_xor_sync(0xffffffffu, s16, 4);
        s16 += __shfl_xor_sync(0xffffffffu, s16, 8);
        if (lane == 0u)  ods[b32 * 2u]     = make_float2(d, (float)s16 * d);
        if (lane == 16u) ods[b32 * 2u + 1] = make_float2(d, (float)s16 * d);
    }
}

// ============================================================================
// 4. Gather Readout Rows + Final RMSNorm -> [Q, E] F32
//    `grid = [Q, 1, 1], block = [256, 1, 1]`.
//    b0=h [N, E] F32, b1=out_norm [E] F32, b2=readout_pos [Q] u32, b3=out_f32 [Q, E] F32.
//    a0=E, f0=eps.
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4) void nd_gather_rmsnorm_f32(const __grid_constant__ NdOpArgs a) {
    __shared__ float sm[8];
    uint32_t q = blockIdx.x;
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t E = a.a0;
    uint32_t tok = ((const uint32_t*)a.b2)[q];
    const float* src = ((const float*)a.b0) + (int64_t)tok * E;
    const float* w = (const float*)a.b1;
    float* dst = ((float*)a.b3) + (int64_t)q * E;
    float ss = 0.f;
    for (uint32_t i = tid; i < E; i += 256u) {
        float v = src[i];
        ss = fmaf(v, v, ss);
    }
    ss = lf_warp_sum(ss);
    if (lane == 0u) sm[wid] = ss;
    __syncthreads();
    float sc = rsqrtf(((sm[0]+sm[1]) + (sm[2]+sm[3]) + (sm[4]+sm[5]) + (sm[6]+sm[7])) / (float)E + a.f0);
    for (uint32_t i = tid; i < E; i += 256u) {
        dst[i] = src[i] * sc * __ldg(w + i);
    }
}
