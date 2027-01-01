// Native zero-cuBLAS CUDA kernels for Perplexity `pplx-decider-v4` (Qwen3.5 / Qwen3.8 dense hybrid
// GDN + non-causal full-attention decision encoders; DGX Spark `GB10` `sm_121a`):
//   - `pplx_q_norm_mrope_gate_f16`: per-head Q RMSNorm + partial interleaved 3D M-RoPE + gate split
//     -> F16 `Q [n_head, N, D]` + `gate [n_head, N, D]` (mirrors `ND_OP_Q35_Q_NORM_MROPE_F16`)
//   - `pplx_kv_norm_mrope_f16`:     per-head K RMSNorm + M-RoPE, V pass-through
//     -> F16 `K [n_kv, N, D]`, `V [n_kv, N, D]` (mirrors `ND_OP_Q35_KV_NORM_MROPE_F16`)
//   - `pplx_seg_fa_hmma_d256`:      multi-segment bidirectional FlashAttention-2 at `D = 256`
//     (`BQ = 64`, `BK = 32`, 128 threads) with the `out * sigmoid(gate)` epilogue fused
//     (mirrors `nemotron_decision_attn` at `HD = 256` + `ND_OP_Q35_ATTN_GATE_F16`)
// All math mirrors the CPU F32 oracle (`model::pplx_decider`) exactly.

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

LF_DEV uint32_t pplx_pack_half2(float a, float b) {
    __half2 h = __halves2half2(__float2half(a), __float2half(b));
    return *(const uint32_t*)&h;
}

LF_DEV void pplx_mma_f16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if LF_ARCH >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

LF_DEV void pplx_ldsm4_a(uint32_t (&r)[4], const uint16_t* base, int stride, int row_base, int col_base) {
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

LF_DEV void pplx_ldsm4_b(uint32_t (&r)[4], const uint16_t* base, int stride, int row_base, int col_base) {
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

LF_DEV void pplx_ldsm4_bt(uint32_t (&r)[4], const uint16_t* base, int stride, int k_base, int d_base) {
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

// Partial interleaved 3D M-RoPE on `v[0..n_rot)`, in place, using `sm_rope` as the scratch copy of the
// normed input (`t < n_rot` lanes hold `v[t]`); mirrors `apply_partial_imrope_cpu`.
LF_DEV float pplx_imrope(float v, int t, uint32_t n_rot, uint32_t packed_sec, float base,
                         const uint32_t* pos3, const float* sm_rope) {
    uint32_t half_r = n_rot >> 1u;
    uint32_t pair = (t < (int)half_r) ? (uint32_t)t : (uint32_t)(t - (int)half_r);
    uint32_t s1_lim = ((packed_sec >> 8u) & 0xFFu) * 3u;
    uint32_t s2_lim = ((packed_sec >> 16u) & 0xFFu) * 3u;
    uint32_t r = pair % 3u;
    uint32_t p = (r == 1u && pair < s1_lim) ? pos3[1] : ((r == 2u && pair < s2_lim) ? pos3[2] : pos3[0]);
    float freq = powf(base, -2.0f * (float)pair / (float)n_rot);
    float ang = (float)p * freq;
    float c, s;
    __sincosf(ang, &s, &c); // fast intrinsic (repo convention for in-kernel RoPE; accurate cosf/sinf stage a stack frame)
    float x0 = sm_rope[pair];
    float x1 = sm_rope[pair + half_r];
    return (t < (int)half_r) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
}

// ============================================================================
// 1. Per-head Q RMSNorm + partial interleaved 3D M-RoPE + gate split.
//    `grid = [n_head, N, 1], block = [256, 1, 1]` (one (head, token) per block; `hd <= 256`).
//    b0=q_full BF16 [N, n_head * 2 * hd] (per head `[Q_h (hd), G_h (hd)]`), b1=q_norm F32 [hd],
//    b2=mrope_pos u32 [N * 3], b3=q_f16 out [n_head, N, hd], b4=gate_f16 out [n_head, N, hd].
//    a0=n_head, a1=hd, a2=n_rot, a3=packed_sec (s0 | s1 << 8 | s2 << 16), f0=eps, f1=rope_base.
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4) void pplx_q_norm_mrope_gate_f16(const __grid_constant__ NdOpArgs a) {
    __shared__ float sm_red[8];
    __shared__ float sm_rope[256];
    int t = (int)threadIdx.x;
    int wid = t >> 5, lane = t & 31;
    uint32_t h = blockIdx.x, tok = blockIdx.y;
    uint32_t n_head = a.a0, hd = a.a1, n_rot = a.a2;
    int64_t qg_base = ((int64_t)tok * n_head + h) * (int64_t)(2u * hd);
    const bf16_t* qg = (const bf16_t*)a.b0;

    float qv = (t < (int)hd) ? lf_bf(__ldg(qg + qg_base + t)) : 0.f;
    float ss = lf_warp_sum(qv * qv);
    if (lane == 0u) sm_red[wid] = ss;
    __syncthreads();
    float sc = rsqrtf(((sm_red[0] + sm_red[1]) + (sm_red[2] + sm_red[3]) + (sm_red[4] + sm_red[5]) + (sm_red[6] + sm_red[7])) / (float)hd + a.f0);
    if (t < (int)hd) qv *= sc * ((const float*)a.b1)[t];
    if (t < (int)n_rot) sm_rope[t] = qv;
    __syncthreads();
    if (t < (int)n_rot) {
        qv = pplx_imrope(qv, t, n_rot, a.a3, a.f1, (const uint32_t*)a.b2 + (size_t)tok * 3u, sm_rope);
    }
    float qv_hi = __shfl_xor_sync(0xffffffffu, qv, 1);
    float gv = (t < (int)hd) ? lf_bf(__ldg(qg + qg_base + hd + t)) : 0.f;
    float gv_hi = __shfl_xor_sync(0xffffffffu, gv, 1);
    if (t < (int)hd && (t & 1) == 0) {
        int64_t N = (int64_t)gridDim.y;
        int64_t off = ((int64_t)h * N + tok) * (int64_t)(hd >> 1) + (t >> 1);
        ((uint32_t*)a.b3)[off] = pplx_pack_half2(qv, qv_hi);
        ((uint32_t*)a.b4)[off] = pplx_pack_half2(gv, gv_hi);
    }
}

// ============================================================================
// 2. Per-KV-head K RMSNorm + partial interleaved 3D M-RoPE, V pass-through.
//    `grid = [n_kv, N, 1], block = [256, 1, 1]`.
//    b0=k_in BF16 [N, n_kv * hd], b1=v_in BF16 [N, n_kv * hd], b2=k_norm F32 [hd], b3=mrope_pos u32 [N * 3],
//    b4=k_f16 out [n_kv, N, hd], b5=v_f16 out [n_kv, N, hd]. a0=n_kv, a1=hd, a2=n_rot, a3=packed_sec, f0=eps, f1=rope_base.
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4) void pplx_kv_norm_mrope_f16(const __grid_constant__ NdOpArgs a) {
    __shared__ float sm_red[8];
    __shared__ float sm_rope[256];
    int t = (int)threadIdx.x;
    int wid = t >> 5, lane = t & 31;
    uint32_t kh = blockIdx.x, tok = blockIdx.y;
    uint32_t n_kv = a.a0, hd = a.a1, n_rot = a.a2;
    int64_t N = (int64_t)gridDim.y;
    int64_t base = ((int64_t)tok * n_kv + kh) * (int64_t)hd;
    const bf16_t* ki = (const bf16_t*)a.b0;
    const bf16_t* vi = (const bf16_t*)a.b1;

    float kv = (t < (int)hd) ? lf_bf(__ldg(ki + base + t)) : 0.f;
    float ss = lf_warp_sum(kv * kv);
    if (lane == 0u) sm_red[wid] = ss;
    __syncthreads();
    float sc = rsqrtf(((sm_red[0] + sm_red[1]) + (sm_red[2] + sm_red[3]) + (sm_red[4] + sm_red[5]) + (sm_red[6] + sm_red[7])) / (float)hd + a.f0);
    if (t < (int)hd) kv *= sc * ((const float*)a.b2)[t];
    if (t < (int)n_rot) sm_rope[t] = kv;
    __syncthreads();
    if (t < (int)n_rot) {
        kv = pplx_imrope(kv, t, n_rot, a.a3, a.f1, (const uint32_t*)a.b3 + (size_t)tok * 3u, sm_rope);
    }
    float kv_hi = __shfl_xor_sync(0xffffffffu, kv, 1);
    float vv = (t < (int)hd) ? lf_bf(__ldg(vi + base + t)) : 0.f;
    float vv_hi = __shfl_xor_sync(0xffffffffu, vv, 1);
    if (t < (int)hd && (t & 1) == 0) {
        int64_t off = ((int64_t)kh * N + tok) * (int64_t)(hd >> 1) + (t >> 1);
        ((uint32_t*)a.b4)[off] = pplx_pack_half2(kv, kv_hi);
        ((uint32_t*)a.b5)[off] = pplx_pack_half2(vv, vv_hi);
    }
}

// ============================================================================
// 3. Multi-segment bidirectional FlashAttention-2 at D = 256 with fused output gate.
//    Query rows `[seg_q_start, seg_q_end)` attend to keys `[k0_start, k0_end) U [k1_start, k1_end)`.
//    `grid = [max_q_tiles, n_head, n_segs], block = [128, 1, 1]`, dynamic shared memory
//    (Q tile stays resident; K/V double-buffered): `(BQ + 4 * BK) * D_STR * 2` bytes = 99,072 B.
//    b0=Q [n_head, N_q, D] F16, b1=K [n_kv, N_kv, D] F16, b2=V [n_kv, N_kv, D] F16, b3=gate [n_head, N_q, D] F16,
//    b4=segments [n_segs * 8] u32, b5=out [N_q, n_head * D] (F32 when a5==0, BF16 when a5==1).
//    a0=N_kv, a1=n_head, a2=n_kv, a3=n_segs, a4=N_q (0 => N_kv), a5=out_bf16 (0|1), f0=scale (1/sqrt(D)).
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 1) void pplx_seg_fa_hmma_d256(const __grid_constant__ NdOpArgs a) {
#if LF_ARCH >= 800
    constexpr int BQ = 64;
    constexpr int BK = 32;
    constexpr int D = 256;
    constexpr int D_STR = 264;
    constexpr int QH = BQ * D_STR;         // Q tile halves
    constexpr int KVH = BK * D_STR;        // one K or V tile halves

    uint32_t q_tile = blockIdx.x;
    uint32_t h = blockIdx.y;
    uint32_t seg_idx = blockIdx.z;
    if (seg_idx >= a.a3 || h >= a.a1) return;

    const uint32_t* segs = (const uint32_t*)a.b4;
    uint32_t seg_off = seg_idx * 8u;
    uint32_t seg_q_start = segs[seg_off + 0u];
    uint32_t seg_q_end = segs[seg_off + 1u];
    uint32_t q0 = seg_q_start + q_tile * BQ;
    if (q0 >= seg_q_end) return;

    uint32_t N_kv = a.a0, H = a.a1, KV = a.a2;
    uint32_t N_q = (a.a4 > 0u) ? a.a4 : N_kv;
    uint32_t kvh = h / (H / KV);

    extern __shared__ __align__(128) uint16_t sm[];
    // K/V double buffers: `sm + QH + (2 * buf [+ 1]) * KVH` (scalars, not a runtime-indexed local array,
    // which ptxas would place on the stack).
    uint16_t* s_q = sm;
    auto kbuf = [&](int buf) { return sm + QH + (2 * buf) * KVH; };
    auto vbuf = [&](int buf) { return sm + QH + (2 * buf + 1) * KVH; };

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    const uint16_t* q_h = ((const uint16_t*)a.b0) + (int64_t)h * N_q * D;
    const uint16_t* k_h = ((const uint16_t*)a.b1) + (int64_t)kvh * N_kv * D;
    const uint16_t* v_h = ((const uint16_t*)a.b2) + (int64_t)kvh * N_kv * D;
    const uint16_t* g_h = ((const uint16_t*)a.b3) + (int64_t)h * N_q * D;
    float* o_out = (float*)a.b5;
    bf16_t* o_out_bf = (bf16_t*)a.b5;
    bool out_bf16 = (a.a5 != 0u);

    int lr0 = tid >> 4;
    int lc8 = (tid & 15) << 3;
    // Stage the Q tile (64 rows x 256 halves = 32 chunks of 16 B per row).
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        int r = s * 8 + lr0;
        uint32_t gr = q0 + (uint32_t)r;
        for (int dh = 0; dh < 2; ++dh) {
            uint16_t* dst = &s_q[r * D_STR + dh * 128 + lc8];
            if (gr < seg_q_end) lf_cp_async16(dst, q_h + (int64_t)gr * D + dh * 128 + lc8);
            else *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    lf_cp_async_commit();
    lf_cp_async_wait<0>();
    __syncthreads();

    float o[32][4];
#pragma unroll
    for (int dt = 0; dt < 32; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.f;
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
                for (int dh = 0; dh < 2; ++dh) {
                    uint16_t* dk = &kbuf(buf)[r * D_STR + dh * 128 + lc8];
                    uint16_t* dv = &vbuf(buf)[r * D_STR + dh * 128 + lc8];
                    if (gr < ks_end) {
                        lf_cp_async16(dk, k_h + (int64_t)gr * D + dh * 128 + lc8);
                        lf_cp_async16(dv, v_h + (int64_t)gr * D + dh * 128 + lc8);
                    } else {
                        *(uint4*)dk = make_uint4(0u, 0u, 0u, 0u);
                        *(uint4*)dv = make_uint4(0u, 0u, 0u, 0u);
                    }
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
            for (int di = 0; di < 16; ++di) {
                uint32_t qf[4], kf0[4], kf1[4];
                pplx_ldsm4_a(qf, s_q, D_STR, wid * 16, di * 16);
                pplx_ldsm4_b(kf0, kbuf(cur), D_STR, 0, di * 16);
                pplx_ldsm4_b(kf1, kbuf(cur), D_STR, 16, di * 16);
                pplx_mma_f16_m16n8k16(s_reg[0], qf, kf0[0], kf0[1]);
                pplx_mma_f16_m16n8k16(s_reg[1], qf, kf0[2], kf0[3]);
                pplx_mma_f16_m16n8k16(s_reg[2], qf, kf1[0], kf1[1]);
                pplx_mma_f16_m16n8k16(s_reg[3], qf, kf1[2], kf1[3]);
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

            float m_lo_new = fmaxf(m_lo, mb_lo);
            float m_hi_new = fmaxf(m_hi, mb_hi);
            float a_lo = (!first_tile) ? exp2f(m_lo - m_lo_new) : 0.f;
            float a_hi = (!first_tile) ? exp2f(m_hi - m_hi_new) : 0.f;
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
                pf[kp][kh * 2 + 0] = pplx_pack_half2(p0, p1);
                pf[kp][kh * 2 + 1] = pplx_pack_half2(p2, p3);
            }
            lb_lo += __shfl_xor_sync(0xffffffffu, lb_lo, 1);
            lb_lo += __shfl_xor_sync(0xffffffffu, lb_lo, 2);
            lb_hi += __shfl_xor_sync(0xffffffffu, lb_hi, 1);
            lb_hi += __shfl_xor_sync(0xffffffffu, lb_hi, 2);
            l_lo = fmaf(l_lo, a_lo, lb_lo);
            l_hi = fmaf(l_hi, a_hi, lb_hi);
            if (!first_tile) {
#pragma unroll
                for (int dt = 0; dt < 32; ++dt) {
                    o[dt][0] *= a_lo; o[dt][1] *= a_lo;
                    o[dt][2] *= a_hi; o[dt][3] *= a_hi;
                }
            }
            first_tile = false;

#pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
#pragma unroll
                for (int dp = 0; dp < 16; ++dp) {
                    uint32_t vf[4];
                    pplx_ldsm4_bt(vf, vbuf(cur), D_STR, kp * 16, dp * 16);
                    pplx_mma_f16_m16n8k16(o[2 * dp + 0], pf[kp], vf[0], vf[1]);
                    pplx_mma_f16_m16n8k16(o[2 * dp + 1], pf[kp], vf[2], vf[3]);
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
    for (int dt = 0; dt < 32; ++dt) {
        uint32_t d0 = (uint32_t)(dt * 8 + 2 * t);
        if (qt0 < seg_q_end) {
            __half2 gg = *(const __half2*)(g_h + (int64_t)qt0 * D + d0);
            float g0 = 1.f / (1.f + expf(-__low2float(gg)));
            float g1 = 1.f / (1.f + expf(-__high2float(gg)));
            float y0 = o[dt][0] * il_lo * g0;
            float y1 = o[dt][1] * il_lo * g1;
            int64_t oidx = (int64_t)qt0 * (H * D) + h * D + d0;
            if (out_bf16) {
                __nv_bfloat162 b2 = __floats2bfloat162_rn(y0, y1);
                *(uint32_t*)(o_out_bf + oidx) = *(const uint32_t*)&b2;
            } else {
                *(float2*)(o_out + oidx) = make_float2(y0, y1);
            }
        }
        if (qt1 < seg_q_end) {
            __half2 gg = *(const __half2*)(g_h + (int64_t)qt1 * D + d0);
            float g0 = 1.f / (1.f + expf(-__low2float(gg)));
            float g1 = 1.f / (1.f + expf(-__high2float(gg)));
            float y0 = o[dt][2] * il_hi * g0;
            float y1 = o[dt][3] * il_hi * g1;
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
// 4. SwiGLU from BF16 gate+up (fused `[m, 2*dim]` when b1==0, else separate `[m, dim]` b0/b1)
//    -> BF16 (b2) + optional Q8_1_16 (b3, b4 skipped when either is 0).
//    `grid = [min(64, ceil((dim/32)/8)), m, 1], block = [256, 1, 1]`. a0=m, a1=dim (multiple of 32).
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4) void pplx_swiglu_bf16(const __grid_constant__ NdOpArgs a) {
    uint32_t m = blockIdx.y;
    if (m >= a.a0) return;
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t dim = a.a1;
    uint32_t n_blk32 = dim >> 5;
    uint32_t step = gridDim.x * 8u;
    int64_t off = (int64_t)m * dim;
    int64_t ds_row = (int64_t)m * (dim >> 4);
    const bf16_t* gp = (const bf16_t*)a.b0;
    const bf16_t* up = (const bf16_t*)a.b1;
    bf16_t* dst_bf = (bf16_t*)a.b2;
    int8_t* dst_q8 = (int8_t*)a.b3;
    float2* dst_ds = (float2*)a.b4;
    bool fused = (up == nullptr);
    bool write_q8 = (dst_q8 != nullptr && dst_ds != nullptr);

    for (uint32_t b32 = blockIdx.x * 8u + wid; b32 < n_blk32; b32 += step) {
        uint32_t i = b32 * 32u + lane;
        float g = lf_bf(__ldg(fused ? (gp + off * 2 + i) : (gp + off + i)));
        float u = lf_bf(__ldg(fused ? (gp + off * 2 + dim + i) : (up + off + i)));
        float raw = lf_silu(g) * u;
        bf16_t b = lf_tobf(raw);
        if (dst_bf) dst_bf[off + i] = b;
        if (!write_q8) continue;
        float v = lf_bf(b);
        float amax = lf_warp_max(fabsf(v));
        float d = amax * (1.f / 127.f);
        float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
        int q = max(-127, min(127, __float2int_rn(v * inv)));
        dst_q8[off + i] = (int8_t)q;
        int s16 = q;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) s16 += __shfl_xor_sync(0xffffffffu, s16, o);
        if (lane == 0u)  dst_ds[ds_row + b32 * 2u]     = make_float2(d, (float)s16 * d);
        if (lane == 16u) dst_ds[ds_row + b32 * 2u + 1] = make_float2(d, (float)s16 * d);
    }
}

// ============================================================================
// 5. Gather `n_ro` rows of `[n, dim]` (F32 when a1==0, BF16 when a1==1) by index list into F32 dst.
//    `grid = [ceil((dim/4)/256), n_ro, 1], block = [256, 1, 1]`.
//    b0=src [n, dim], b1=indices [n_ro] u32, b2=dst [n_ro, dim] F32. a0=dim (multiple of 4), a1=src_bf16 (0|1).
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4) void pplx_gather_f32_rows(const __grid_constant__ NdOpArgs a) {
    uint32_t r = blockIdx.y;
    uint32_t i4 = blockIdx.x * 256u + threadIdx.x;
    uint32_t dim4 = a.a0 >> 2;
    if (i4 >= dim4) return;
    uint32_t src_row = ((const uint32_t*)a.b1)[r];
    float4* dst = (float4*)(((float*)a.b2) + (int64_t)r * a.a0);
    if (a.a1 != 0u) {
        uint2 u = __ldg(((const uint2*)(((const bf16_t*)a.b0) + (int64_t)src_row * a.a0)) + i4);
        const bf16_t* bp = (const bf16_t*)&u;
        dst[i4] = make_float4(lf_bf(bp[0]), lf_bf(bp[1]), lf_bf(bp[2]), lf_bf(bp[3]));
    } else {
        const float4* src = (const float4*)(((const float*)a.b0) + (int64_t)src_row * a.a0);
        dst[i4] = src[i4];
    }
}

// GPU token embedding lookup from BF16 table -> BF16 (a1==1) or F32 (a1==0) `d_h`.
// `grid = [N, 1, 1], block = [256, 1, 1]`.
// b0=token_ids [N] u32, b1=embed_w [vocab, E] BF16, b2=dst [N, E]. a0=E (multiple of 4), a1=dst_bf16 (0|1).
extern "C" __global__ __launch_bounds__(256, 4) void pplx_embed_lookup(const __grid_constant__ NdOpArgs a) {
    uint32_t tok = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t E = a.a0;
    uint32_t id = ((const uint32_t*)a.b0)[tok];
    const uint2* src = (const uint2*)(((const bf16_t*)a.b1) + (int64_t)id * E);
    uint32_t n4 = E >> 2u;
    if (a.a1 != 0u) {
        uint2* dst = (uint2*)(((bf16_t*)a.b2) + (int64_t)tok * E);
        for (uint32_t i4 = tid; i4 < n4; i4 += 256u) dst[i4] = __ldg(src + i4);
    } else {
        float4* dst = (float4*)(((float*)a.b2) + (int64_t)tok * E);
        for (uint32_t i4 = tid; i4 < n4; i4 += 256u) {
            uint2 u = __ldg(src + i4);
            const bf16_t* bp = (const bf16_t*)&u;
            dst[i4] = make_float4(lf_bf(bp[0]), lf_bf(bp[1]), lf_bf(bp[2]), lf_bf(bp[3]));
        }
    }
}

// Convert uploaded F32 embeddings -> BF16 `d_h` (used on multimodal batches when `bf16_h` is active).
// `grid = [N, 1, 1], block = [256, 1, 1]`. b0=src F32 [N, E], b1=dst BF16 [N, E]. a0=E (multiple of 4).
extern "C" __global__ __launch_bounds__(256, 4) void pplx_f32_to_bf16(const __grid_constant__ NdOpArgs a) {
    uint32_t tok = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t n4 = a.a0 >> 2u;
    const float4* src = (const float4*)(((const float*)a.b0) + (int64_t)tok * a.a0);
    uint2* dst = (uint2*)(((bf16_t*)a.b1) + (int64_t)tok * a.a0);
    for (uint32_t i4 = tid; i4 < n4; i4 += 256u) {
        float4 v = src[i4];
        __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
        __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
        dst[i4] = make_uint2(*(const uint32_t*)&lo, *(const uint32_t*)&hi);
    }
}

// Gather readout rows from BF16 `d_h` + final RMSNorm -> [Q, E] F32 (when `bf16_h` is active and `!prune_last`).
// `grid = [Q, 1, 1], block = [256, 1, 1]`. b0=h BF16 [N, E], b1=out_norm F32 [E], b2=readout_pos [Q] u32, b3=out F32 [Q, E].
extern "C" __global__ __launch_bounds__(256, 4) void pplx_gather_rmsnorm_bf16_f32(const __grid_constant__ NdOpArgs a) {
    __shared__ float sm[8];
    uint32_t q = blockIdx.x;
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t E = a.a0;
    uint32_t tok = ((const uint32_t*)a.b2)[q];
    const bf16_t* src = ((const bf16_t*)a.b0) + (int64_t)tok * E;
    const float* w = (const float*)a.b1;
    float* dst = ((float*)a.b3) + (int64_t)q * E;
    float ss = 0.f;
    for (uint32_t i = tid; i < E; i += 256u) {
        float v = lf_bf(__ldg(src + i));
        ss = fmaf(v, v, ss);
    }
    ss = lf_warp_sum(ss);
    if (lane == 0u) sm[wid] = ss;
    __syncthreads();
    float sc = rsqrtf(((sm[0]+sm[1]) + (sm[2]+sm[3]) + (sm[4]+sm[5]) + (sm[6]+sm[7])) / (float)E + a.f0);
    for (uint32_t i = tid; i < E; i += 256u) {
        dst[i] = lf_bf(__ldg(src + i)) * sc * __ldg(w + i);
    }
}

// ============================================================================
// Blackwell (`sm_120a`/`sm_121a`) warp-level 64-element MXFP8 (`E4M3` + `UE8M0`)
// store matching `qsc_quant_x_mxfp8_sm120` bit-for-bit (`0` SMEM, `0` stack).
// Thread `lane` in 0..31 supplies `v0 = elem[lane]` (`h32=0`) and `v1 = elem[32+lane]` (`h32=1`).
// ============================================================================
#if LF_ARCH >= 1200
LF_DEV uint32_t pplx_f32x4_to_e4m3x4(float v0, float v1, float v2, float v3) {
    uint16_t e01, e23;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e01) : "f"(v1), "f"(v0));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e23) : "f"(v3), "f"(v2));
    return (uint32_t)e01 | ((uint32_t)e23 << 16);
}

LF_DEV void pplx_ceil_ue8m0(float max_abs, uint32_t& ue8_out, float& inv_out) {
    if (max_abs <= 0.f) {
        ue8_out = 127u;
        inv_out = 0.f;
        return;
    }
    uint32_t bits = __float_as_uint(max_abs * (1.f / 448.f));
    int ue8 = min(254, max(1, (int)((bits + 0x007FFFFFu) >> 23)));
    ue8_out = (uint32_t)ue8;
    inv_out = __uint_as_float((uint32_t)(254 - ue8) << 23);
}

LF_DEV void pplx_warp_store_mxfp8_64(
    float v0, float v1, uint32_t m, uint32_t ks, uint32_t n_b64, uint4* x_fp8, uint32_t* x_ue8
) {
    uint32_t lane = threadIdx.x & 31u;
    float bmax0 = lf_warp_max(fabsf(v0));
    float bmax1 = lf_warp_max(fabsf(v1));
    uint32_t ue0, ue1;
    float inv0, inv1;
    pplx_ceil_ue8m0(bmax0, ue0, inv0);
    pplx_ceil_ue8m0(bmax1, ue1, inv1);
    float s0 = v0 * inv0;
    float s1 = v1 * inv1;
    float a1 = __shfl_xor_sync(0xffffffffu, s0, 1);
    float a2 = __shfl_xor_sync(0xffffffffu, s0, 2);
    float a3 = __shfl_xor_sync(0xffffffffu, a1, 2);
    uint32_t w0 = pplx_f32x4_to_e4m3x4(s0, a1, a2, a3);
    float b1 = __shfl_xor_sync(0xffffffffu, s1, 1);
    float b2 = __shfl_xor_sync(0xffffffffu, s1, 2);
    float b3 = __shfl_xor_sync(0xffffffffu, b1, 2);
    uint32_t w1 = pplx_f32x4_to_e4m3x4(s1, b1, b2, b3);
    uint32_t w0_hi = __shfl_xor_sync(0xffffffffu, w0, 16);
    uint32_t w1_hi = __shfl_xor_sync(0xffffffffu, w1, 16);
    uint32_t mb = m >> 3u, mr8 = m & 7u;
    int64_t base = ((int64_t)mb * n_b64 + ks) * 32 + (mr8 << 2);
    if ((lane & 3u) == 0u && lane < 16u) {
        uint32_t t0 = lane >> 2u;
        x_fp8[base + t0] = make_uint4(w0, w0_hi, w1, w1_hi);
    }
    if (lane == 0u) {
        x_ue8[((int64_t)mb * n_b64 + ks) * 8 + mr8] = ue0 | (ue1 << 8);
    }
}

LF_DEV void pplx_warp_zero_mxfp8_64(uint32_t m, uint32_t ks, uint32_t n_b64, uint4* x_fp8, uint32_t* x_ue8) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t mb = m >> 3u, mr8 = m & 7u;
    int64_t base = ((int64_t)mb * n_b64 + ks) * 32 + (mr8 << 2);
    if (lane < 4u) x_fp8[base + lane] = make_uint4(0u, 0u, 0u, 0u);
    if (lane == 0u) x_ue8[((int64_t)mb * n_b64 + ks) * 8 + mr8] = 0x7F7Fu;
}
#endif

// ============================================================================
// 6. Fused `h += bf16(sub)` + RMSNorm -> direct MXFP8 (`x_fp8`, `x_ue8`) (no BF16/Q8 round-trip!).
//    `grid = [m_pad8, 1, 1], block = [256|512, 1, 1]`.
//    b0=h (F32 or BF16 when a2 & 4), b1=sub BF16 [M, E] (null when a2 & 2), b2=norm_w F32 [E],
//    b3=x_fp8 (null when a2 & 8), b4=x_ue8. a0=M, a1=E (multiple of 64),
//    a2=flags (bit 1: skip_add, bit 2: bf16_h, bit 3: skip_out), f0=eps.
// ============================================================================
extern "C" __global__ __launch_bounds__(512, 2) void pplx_res_add_rmsnorm_mxfp8(const __grid_constant__ NdOpArgs a) {
#if LF_ARCH >= 1200
    __shared__ float sm[16];
    uint32_t m = blockIdx.x;
    uint32_t M = a.a0, E = a.a1;
    uint32_t n_b64 = E >> 6u;
    uint32_t tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    uint32_t n_warps = blockDim.x >> 5u;
    bool skip_out = (a.a2 & 8u) != 0u || a.b3 == 0;
    uint4* x_fp8 = (uint4*)a.b3;
    uint32_t* x_ue8 = (uint32_t*)a.b4;

    if (m >= M) {
        if (!skip_out) {
            for (uint32_t ks = wid; ks < n_b64; ks += n_warps) {
                pplx_warp_zero_mxfp8_64(m, ks, n_b64, x_fp8, x_ue8);
            }
        }
        return;
    }

    const bf16_t* sp = (const bf16_t*)a.b1;
    const float* nw = (const float*)a.b2;
    bool skip_add = ((a.a2 & 2u) != 0u) || (sp == nullptr);
    bool bf16_h = (a.a2 & 4u) != 0u;
    uint32_t n4 = E >> 2u;

    float ss = 0.f;
    if (bf16_h) {
        bf16_t* hbp = ((bf16_t*)a.b0) + (int64_t)m * E;
        uint2* h2 = (uint2*)hbp;
        if (skip_add) {
            for (uint32_t i4 = tid; i4 < n4; i4 += blockDim.x) {
                uint2 u = h2[i4];
                const bf16_t* bp = (const bf16_t*)&u;
                float v0 = lf_bf(bp[0]), v1 = lf_bf(bp[1]), v2 = lf_bf(bp[2]), v3 = lf_bf(bp[3]);
                ss = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3, ss))));
            }
        } else {
            const uint2* s4 = (const uint2*)(sp + (int64_t)m * E);
            for (uint32_t i4 = tid; i4 < n4; i4 += blockDim.x) {
                uint2 hu = h2[i4];
                uint2 su = __ldg(s4 + i4);
                const bf16_t* hp_b = (const bf16_t*)&hu;
                const bf16_t* sp_b = (const bf16_t*)&su;
                float v0 = lf_bf(hp_b[0]) + lf_bf(sp_b[0]);
                float v1 = lf_bf(hp_b[1]) + lf_bf(sp_b[1]);
                float v2 = lf_bf(hp_b[2]) + lf_bf(sp_b[2]);
                float v3 = lf_bf(hp_b[3]) + lf_bf(sp_b[3]);
                __nv_bfloat162 lo = __floats2bfloat162_rn(v0, v1);
                __nv_bfloat162 hi = __floats2bfloat162_rn(v2, v3);
                h2[i4] = make_uint2(*(const uint32_t*)&lo, *(const uint32_t*)&hi);
                ss = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3, ss))));
            }
        }
        if (skip_out) return;
        ss = lf_warp_sum(ss);
        if (lane == 0u) sm[wid] = ss;
        __syncthreads();
        if (wid == 0u) {
            float wv = (lane < n_warps) ? sm[lane] : 0.f;
            wv = lf_warp_sum(wv);
            if (lane == 0u) sm[0] = rsqrtf(wv / (float)E + a.f0);
        }
        __syncthreads();
        float sc = sm[0];
        for (uint32_t ks = wid; ks < n_b64; ks += n_warps) {
            uint32_t i0 = ks * 64u + lane;
            uint32_t i1 = i0 + 32u;
            float v0 = lf_bf(hbp[i0]) * sc * __ldg(nw + i0);
            float v1 = lf_bf(hbp[i1]) * sc * __ldg(nw + i1);
            pplx_warp_store_mxfp8_64(v0, v1, m, ks, n_b64, x_fp8, x_ue8);
        }
    } else {
        float* hp = ((float*)a.b0) + (int64_t)m * E;
        float4* h4 = (float4*)hp;
        if (skip_add) {
            for (uint32_t i4 = tid; i4 < n4; i4 += blockDim.x) {
                float4 v = h4[i4];
                ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
            }
        } else {
            const uint2* s4 = (const uint2*)(sp + (int64_t)m * E);
            for (uint32_t i4 = tid; i4 < n4; i4 += blockDim.x) {
                float4 v = h4[i4];
                uint2 u = __ldg(s4 + i4);
                const bf16_t* bp = (const bf16_t*)&u;
                v.x += lf_bf(bp[0]); v.y += lf_bf(bp[1]); v.z += lf_bf(bp[2]); v.w += lf_bf(bp[3]);
                h4[i4] = v;
                ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
            }
        }
        if (skip_out) return;
        ss = lf_warp_sum(ss);
        if (lane == 0u) sm[wid] = ss;
        __syncthreads();
        if (wid == 0u) {
            float wv = (lane < n_warps) ? sm[lane] : 0.f;
            wv = lf_warp_sum(wv);
            if (lane == 0u) sm[0] = rsqrtf(wv / (float)E + a.f0);
        }
        __syncthreads();
        float sc = sm[0];
        for (uint32_t ks = wid; ks < n_b64; ks += n_warps) {
            uint32_t i0 = ks * 64u + lane;
            uint32_t i1 = i0 + 32u;
            float v0 = hp[i0] * sc * __ldg(nw + i0);
            float v1 = hp[i1] * sc * __ldg(nw + i1);
            pplx_warp_store_mxfp8_64(v0, v1, m, ks, n_b64, x_fp8, x_ue8);
        }
    }
#else
    (void)a;
#endif
}

// ============================================================================
// 7. Fused BF16 SwiGLU -> direct MXFP8 (`x_fp8`, `x_ue8`) (no intermediate BF16 round-trip!).
//    `grid = [min(64, ceil((dim/64)/8)), m_pad8, 1], block = [256, 1, 1]`.
//    b0=gate_in BF16 (`[M, 2*dim]` fused when b1==0, else `[M, dim]`), b1=up_in BF16 (or 0),
//    b2=x_fp8, b3=x_ue8. a0=M, a1=dim (multiple of 64).
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4) void pplx_swiglu_bf16_mxfp8(const __grid_constant__ NdOpArgs a) {
#if LF_ARCH >= 1200
    uint32_t m = blockIdx.y;
    uint32_t M = a.a0, dim = a.a1;
    uint32_t n_b64 = dim >> 6u;
    uint32_t tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    uint32_t step = gridDim.x * 8u;
    uint4* x_fp8 = (uint4*)a.b2;
    uint32_t* x_ue8 = (uint32_t*)a.b3;

    if (m >= M) {
        for (uint32_t ks = blockIdx.x * 8u + wid; ks < n_b64; ks += step) {
            pplx_warp_zero_mxfp8_64(m, ks, n_b64, x_fp8, x_ue8);
        }
        return;
    }

    const bf16_t* gp = (const bf16_t*)a.b0;
    const bf16_t* up = (const bf16_t*)a.b1;
    bool fused = (up == nullptr);
    int64_t off = (int64_t)m * dim;

    for (uint32_t ks = blockIdx.x * 8u + wid; ks < n_b64; ks += step) {
        uint32_t i0 = ks * 64u + lane;
        uint32_t i1 = i0 + 32u;
        float g0 = lf_bf(__ldg(fused ? (gp + off * 2 + i0) : (gp + off + i0)));
        float u0 = lf_bf(__ldg(fused ? (gp + off * 2 + dim + i0) : (up + off + i0)));
        float g1 = lf_bf(__ldg(fused ? (gp + off * 2 + i1) : (gp + off + i1)));
        float u1 = lf_bf(__ldg(fused ? (gp + off * 2 + dim + i1) : (up + off + i1)));
        pplx_warp_store_mxfp8_64(lf_silu(g0) * u0, lf_silu(g1) * u1, m, ks, n_b64, x_fp8, x_ue8);
    }
#else
    (void)a;
#endif
}

// ============================================================================
// 8. Fused GDN BF16 `conv1d (kern=4) + SiLU` + Q/K per-head L2-norm (`d_state == 128`).
//    Reads BF16 `d_qkv` (halving `w_qkv` write + conv read traffic!) and normalizes Q/K heads
//    in registers (eliminating the separate `q4_gdn_qk_norm_gb` Q/K DRAM pass!).
//    `grid = [2*nk + nv, ceil(max_seg/16), n_segs], block = [128, 1, 1]` (1 head of 128 ch per CTA).
//    b0=qkv BF16, b1=conv_w F32 [cd*4], b2=conv_state F32, b3=qkv_silu F32 [M, cd], b4=frame u32.
//    a0=M, a1=nk | (nv << 16), a2=gdn_idx | (n_gdn << 16), a3=split_qkvz (0|1), f0=eps.
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 4) void pplx_gdn_conv_silu_qk_norm_bf16(const __grid_constant__ NdOpArgs a) {
    __shared__ float sm[4];
    uint32_t head = blockIdx.x;
    uint32_t m0 = blockIdx.y * 16u;
    uint32_t tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;

    uint32_t nk = a.a1 & 0xFFFFu;
    uint32_t nv = a.a1 >> 16u;
    uint32_t gdn_idx = a.a2 & 0xFFFFu;
    uint32_t n_gdn = a.a2 >> 16u;
    bool split_qkvz = (a.a3 != 0u);

    uint32_t n_heads = 2u * nk + nv;
    if (head >= n_heads) return;
    const uint32_t* frame = (const uint32_t*)a.b4;
    bool seg_mode = (frame[3] & 16u) != 0u;
    uint32_t seg_off = 0u;
    uint32_t seg_len = a.a0;
    if (seg_mode) {
        uint32_t stab = frame[2];
        uint32_t s = blockIdx.z;
        seg_off = frame[stab + 2u * s];
        seg_len = frame[stab + 2u * s + 1u];
    }
    if (m0 >= seg_len) return;

    uint32_t conv_dim = n_heads * 128u;
    uint32_t qkv_stride = split_qkvz ? conv_dim : (conv_dim + nv * 128u);
    uint32_t c = head * 128u + tid;

    const bf16_t* qkv = (const bf16_t*)a.b0;
    const float* cw = ((const float*)a.b1) + (int64_t)c * 4;
    float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
    float* out = (float*)a.b3;

    float h0, h1, h2;
    if (m0 == 0u) {
        uint32_t src_slot = frame[1];
        int64_t sso = ((int64_t)src_slot * n_gdn + gdn_idx) * (int64_t)conv_dim * 3 + (int64_t)c * 3;
        const float* cst = (const float*)a.b2;
        h0 = cst[sso + 0]; h1 = cst[sso + 1]; h2 = cst[sso + 2];
    } else {
        h0 = lf_bf(__ldg(qkv + (int64_t)(seg_off + m0 - 3u) * qkv_stride + c));
        h1 = lf_bf(__ldg(qkv + (int64_t)(seg_off + m0 - 2u) * qkv_stride + c));
        h2 = lf_bf(__ldg(qkv + (int64_t)(seg_off + m0 - 1u) * qkv_stride + c));
    }

    bool do_norm = (head < 2u * nk);
    uint32_t m_end = min(seg_len, m0 + 16u);
    for (uint32_t m = m0; m < m_end; ++m) {
        float x = lf_bf(__ldg(qkv + (int64_t)(seg_off + m) * qkv_stride + c));
        float y = lf_silu(fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3))));
        h0 = h1; h1 = h2; h2 = x;
        if (do_norm) {
            float ss = lf_warp_sum(y * y);
            if (lane == 0u) sm[wid] = ss;
            __syncthreads();
            float inv = rsqrtf((sm[0] + sm[1]) + (sm[2] + sm[3]) + a.f0);
            y *= inv;
            __syncthreads();
        }
        out[(int64_t)(seg_off + m) * conv_dim + c] = y;
    }
}

// Stage 2 for `Isolated` mode: write final 3 BF16 inputs of `[0..M)` into F32 `conv_state` (handles any M >= 1).
// `grid = [ceil(conv_dim/256), 1, 1], block = [256, 1, 1]`.
// b0=qkv BF16, b1=conv_state F32, b2=frame u32. a0=M, a1=conv_dim, a2=qkv_stride, a3=gdn_idx | (n_gdn << 16).
extern "C" __global__ __launch_bounds__(256, 4) void pplx_gdn_conv_state_tail_bf16(const __grid_constant__ NdOpArgs a) {
    uint32_t c = blockIdx.x * 256u + threadIdx.x;
    uint32_t conv_dim = a.a1;
    if (c >= conv_dim) return;
    uint32_t gdn_idx = a.a3 & 0xFFFFu;
    uint32_t n_gdn = a.a3 >> 16u;
    uint32_t src_slot = ((const uint32_t*)a.b2)[1];
    int64_t sso = ((int64_t)src_slot * n_gdn + gdn_idx) * (int64_t)conv_dim * 3 + (int64_t)c * 3;
    const bf16_t* qkv = (const bf16_t*)a.b0;
    float* cst = (float*)a.b1;
    int M = (int)a.a0;
    for (int k = 0; k < 3; ++k) {
        int ti = M - 3 + k;
        cst[sso + k] = (ti >= 0) ? lf_bf(__ldg(qkv + (int64_t)ti * a.a2 + c)) : 0.f;
    }
}

// Lightweight `(g, beta)` prep from `ba` F32 (replaces Q/K+gb `q4_gdn_qk_norm_gb` when Q/K norm is fused).
// `grid = [M, 1, 1], block = [128, 1, 1]`.
// b0=ba F32, b1=ssm_dt F32 [nv], b2=ssm_a F32 [nv], b3=gb F32 [M, 2*nv]. a0=M, a1=nv, a2=split_ba (0|1).
extern "C" __global__ __launch_bounds__(128, 8) void pplx_gdn_gb_only(const __grid_constant__ NdOpArgs a) {
    uint32_t m = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t nv = a.a1;
    if (m >= a.a0 || tid >= nv) return;
    const float* ba = (const float*)a.b0;
    const float* dt = (const float*)a.b1;
    const float* sa = (const float*)a.b2;
    float b_raw, a_raw;
    if (a.a2 != 0u) {
        b_raw = ba[(int64_t)m * nv + tid];
        a_raw = ba[(int64_t)(a.a0 + m) * nv + tid] + dt[tid];
    } else {
        int64_t off = (int64_t)m * (2u * nv);
        b_raw = ba[off + tid];
        a_raw = ba[off + nv + tid] + dt[tid];
    }
    float sp = (a_raw > 20.f) ? a_raw : log1pf(expf(a_raw));
    float* gb = ((float*)a.b3) + (int64_t)m * (2u * nv);
    gb[tid] = sa[tid] * sp;
    gb[nv + tid] = 1.f / (1.f + expf(-b_raw));
}

// ============================================================================
// 9. Fused GDN head RMSNorm + BF16 `SiLU(z)` gate (`d_state == 128`) -> either:
//    - `a4 == 0`: BF16 (`b3`) + optional Q8_1_16 (`b4`, `b5` skipped when 0)
//    - `a4 == 1`: direct MXFP8 (`b3 = x_fp8`, `b4 = x_ue8`), `grid.y = m_pad8`!
//    `grid = [nv, M or m_pad8, 1], block = [64, 1, 1]` (2 warps x 64 elems = 128 dims!).
//    b0=delta_out F32 [M, nv*128], b1=z BF16 (`[M, nv*128]` if split else `[M, conv_dim+nv*128]`),
//    b2=ssm_norm F32 [128]. a0=M, a1=nv, a2=z_stride_elems (nv*128 if split else conv_dim+nv*128),
//    a3=z_col_off (0 if split else conv_dim), a4=out_mxfp8 (0|1), f0=eps.
// ============================================================================
extern "C" __global__ __launch_bounds__(64, 8) void pplx_gdn_norm_gate_bf16(const __grid_constant__ NdOpArgs a) {
    __shared__ float sm[2];
    uint32_t h = blockIdx.x;
    uint32_t m = blockIdx.y;
    uint32_t M = a.a0, nv = a.a1;
    uint32_t tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;
    if (h >= nv) return;

    if (a.a4 != 0u) {
#if LF_ARCH >= 1200
        uint32_t n_b64 = nv * 2u;
        uint32_t ks = h * 2u + wid;
        uint4* x_fp8 = (uint4*)a.b3;
        uint32_t* x_ue8 = (uint32_t*)a.b4;
        if (m >= M) {
            pplx_warp_zero_mxfp8_64(m, ks, n_b64, x_fp8, x_ue8);
            return;
        }
        int64_t d_off = ((int64_t)m * nv + h) * 128;
        const float* dop = ((const float*)a.b0) + d_off;
        uint32_t i0 = wid * 64u + lane;
        uint32_t i1 = i0 + 32u;
        float v0 = dop[i0], v1 = dop[i1];
        float ss = lf_warp_sum(v0 * v0 + v1 * v1);
        if (lane == 0u) sm[wid] = ss;
        __syncthreads();
        float sc = rsqrtf((sm[0] + sm[1]) * (1.f / 128.f) + a.f0);
        const float* nw = (const float*)a.b2;
        const bf16_t* zp = ((const bf16_t*)a.b1) + (int64_t)m * a.a2 + a.a3 + (int64_t)h * 128;
        float y0 = (v0 * sc * __ldg(nw + i0)) * lf_silu(lf_bf(__ldg(zp + i0)));
        float y1 = (v1 * sc * __ldg(nw + i1)) * lf_silu(lf_bf(__ldg(zp + i1)));
        pplx_warp_store_mxfp8_64(y0, y1, m, ks, n_b64, x_fp8, x_ue8);
#endif
        return;
    }

    if (m >= M) return;
    int64_t d_off = ((int64_t)m * nv + h) * 128;
    const float* dop = ((const float*)a.b0) + d_off;
    uint32_t i0 = wid * 64u + lane;
    uint32_t i1 = i0 + 32u;
    float v0 = dop[i0], v1 = dop[i1];
    float ss = lf_warp_sum(v0 * v0 + v1 * v1);
    if (lane == 0u) sm[wid] = ss;
    __syncthreads();
    float sc = rsqrtf((sm[0] + sm[1]) * (1.f / 128.f) + a.f0);
    const float* nw = (const float*)a.b2;
    const bf16_t* zp = ((const bf16_t*)a.b1) + (int64_t)m * a.a2 + a.a3 + (int64_t)h * 128;
    bf16_t* dst_bf = (bf16_t*)a.b3;
    int8_t* dst_q8 = (int8_t*)a.b4;
    float2* dst_ds = (float2*)a.b5;
    bool write_q8 = (dst_q8 != nullptr && dst_ds != nullptr);

    auto emit32 = [&](float raw, uint32_t idx, uint32_t b32_local) {
        bf16_t b = lf_tobf(raw);
        if (dst_bf) dst_bf[d_off + idx] = b;
        if (!write_q8) return;
        float fv = lf_bf(b);
        float amax = lf_warp_max(fabsf(fv));
        float d = amax * (1.f / 127.f);
        float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
        int q = max(-127, min(127, __float2int_rn(fv * inv)));
        dst_q8[d_off + idx] = (int8_t)q;
        int s16 = q;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) s16 += __shfl_xor_sync(0xffffffffu, s16, o);
        int64_t ds_off = ((int64_t)m * nv + h) * 8 + (int64_t)b32_local * 2;
        if (lane == 0u)  dst_ds[ds_off]     = make_float2(d, (float)s16 * d);
        if (lane == 16u) dst_ds[ds_off + 1] = make_float2(d, (float)s16 * d);
    };
    emit32((v0 * sc * __ldg(nw + i0)) * lf_silu(lf_bf(__ldg(zp + i0))), i0, wid * 2u);
    emit32((v1 * sc * __ldg(nw + i1)) * lf_silu(lf_bf(__ldg(zp + i1))), i1, wid * 2u + 1u);
}
