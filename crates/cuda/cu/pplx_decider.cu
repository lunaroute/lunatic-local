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
//    b0=q_full F32 [N, n_head * 2 * hd] (per head `[Q_h (hd), G_h (hd)]`), b1=q_norm F32 [hd],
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

    float qv = (t < (int)hd) ? ((const float*)a.b0)[qg_base + t] : 0.f;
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
    float gv = (t < (int)hd) ? ((const float*)a.b0)[qg_base + hd + t] : 0.f;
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
//    b0=k_in F32 [N, n_kv * hd], b1=v_in F32 [N, n_kv * hd], b2=k_norm F32 [hd], b3=mrope_pos u32 [N * 3],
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

    float kv = (t < (int)hd) ? ((const float*)a.b0)[base + t] : 0.f;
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
    float vv = (t < (int)hd) ? ((const float*)a.b1)[base + t] : 0.f;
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
//    b0=Q [n_head, N, D] F16, b1=K [n_kv, N, D] F16, b2=V [n_kv, N, D] F16, b3=gate [n_head, N, D] F16,
//    b4=segments [n_segs * 8] u32, b5=out [N, n_head * D] F32. a0=N, a1=n_head, a2=n_kv, a3=n_segs, f0=scale (1/sqrt(D)).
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

    uint32_t N = a.a0, H = a.a1, KV = a.a2;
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

    const uint16_t* q_h = ((const uint16_t*)a.b0) + (int64_t)h * N * D;
    const uint16_t* k_h = ((const uint16_t*)a.b1) + (int64_t)kvh * N * D;
    const uint16_t* v_h = ((const uint16_t*)a.b2) + (int64_t)kvh * N * D;
    const uint16_t* g_h = ((const uint16_t*)a.b3) + (int64_t)h * N * D;
    float* o_out = (float*)a.b5;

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
            *(float2*)(o_out + (int64_t)qt0 * (H * D) + h * D + d0) =
                make_float2(o[dt][0] * il_lo * g0, o[dt][1] * il_lo * g1);
        }
        if (qt1 < seg_q_end) {
            __half2 gg = *(const __half2*)(g_h + (int64_t)qt1 * D + d0);
            float g0 = 1.f / (1.f + expf(-__low2float(gg)));
            float g1 = 1.f / (1.f + expf(-__high2float(gg)));
            *(float2*)(o_out + (int64_t)qt1 * (H * D) + h * D + d0) =
                make_float2(o[dt][2] * il_hi * g0, o[dt][3] * il_hi * g1);
        }
    }
#else
    (void)a;
#endif
}
