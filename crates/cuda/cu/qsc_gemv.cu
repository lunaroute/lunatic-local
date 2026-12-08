// Bandwidth-saturated `dp4a` small-M (`M = 1..8`) dense & grouped-MoE GEMV kernels over canonical `.qsc` streams.
#include "qsc_common.cuh"

// Quantize `[rows, cols]` (`cols % 16 == 0`) BF16 activations into `Q8_1_16` (`int8_t [rows, cols]` + `float2 (d, d*sum)` `[rows, cols/16]`).
// Uses 32-element block scales (`2` consecutive 16-elem groups share `amax_32 / 127.0f`) to match `quant::quantize_acts` bit-for-bit!
LF_KERNEL(qsc_quant_x_q8_1_16, QscQuantXArgs) {
    int row = (int)blockIdx.x;
    if (row >= a.rows || a.cols <= 0) return;

    const bf16_t* src = a.x_bf16 + (int64_t)row * a.cols;
    int8_t* dst_q = a.x_q8 + (int64_t)row * a.cols;
    float2* dst_ds = a.x_ds + (int64_t)row * (a.cols / 16);

    int lane = (int)threadIdx.x & 31;
    int wid = (int)threadIdx.x >> 5;
    int nwarps = (int)blockDim.x >> 5;
    int n_blk32 = a.cols / 32;

    for (int b32 = wid; b32 < n_blk32; b32 += nwarps) {
        float v = lf_bf(src[b32 * 32 + lane]);
        float amax = lf_warp_max(fabsf(v));
        float d = amax / 127.f;
        float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
        int q = __float2int_rn(v * inv);
        q = max(-127, min(127, q));
        dst_q[b32 * 32 + lane] = (int8_t)q;

        // Reduce sum over low 16 lanes (`lane 0..15`) and high 16 lanes (`lane 16..31`)
        int s16 = q;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            s16 += __shfl_xor_sync(0xffffffffu, s16, off);
        }
        if (lane == 0) {
            dst_ds[b32 * 2 + 0] = make_float2(d, d * (float)s16);
        } else if (lane == 16) {
            dst_ds[b32 * 2 + 1] = make_float2(d, d * (float)s16);
        }
    }
    // Handle trailing 16-element half-block if `cols % 32 == 16`
    if ((a.cols & 16) != 0 && wid == 0 && lane < 16) {
        int base = n_blk32 * 32;
        float v = lf_bf(src[base + lane]);
        float amax = fabsf(v);
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0x0000ffffu, amax, off));
        }
        float d = amax / 127.f;
        float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
        int q = max(-127, min(127, __float2int_rn(v * inv)));
        dst_q[base + lane] = (int8_t)q;
        int s16 = q;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            s16 += __shfl_xor_sync(0x0000ffffu, s16, off);
        }
        if (lane == 0) {
            dst_ds[n_blk32 * 2] = make_float2(d, d * (float)s16);
        }
    }
}

// Warp-parallel dense `.qsc` GEMV / small-M (`1 <= M <= 8`):
// `grid = [ceil(N / 4), 1, 1], block = [128, 1, 1]` (4 warps/CTA, 1 output row per warp, weights decoded ONCE for all `M` rows!).
LF_KERNEL(qsc_gemv_dp4a, QscLinearArgs) {
    int wid = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int row = (int)blockIdx.x * 4 + wid;
    if (row >= a.n || a.m <= 0 || a.m > 8 || a.k <= 0) return;

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if (a.fmt == QSC_FMT_F32 || a.fmt == QSC_FMT_F16 || a.fmt == QSC_FMT_BF16) {
        int elem_b = (a.fmt == QSC_FMT_F32) ? 4 : 2;
        const uint8_t* rc = a.codes + (int64_t)row * a.k * elem_b;
        const bf16_t* xb = (const bf16_t*)a.x;
        for (int col = lane; col < a.k; col += 32) {
            float wv = qsc_read_scalar_elem(a.fmt, rc, col, tsc);
            for (int m = 0; m < a.m; ++m) {
                float xv = a.x_is_q8
                    ? ((float)((const int8_t*)a.x)[(int64_t)m * a.k + col] * a.x_q8_ds[(int64_t)m * (a.k / 16) + (col >> 4)].x)
                    : lf_bf(xb[(int64_t)m * a.k + col]);
                acc[m] = fmaf(wv, xv, acc[m]);
            }
        }
    } else {
        int be, cpb, ppb;
        qsc_fmt_geom(a.fmt, be, cpb, ppb);
        int n_blocks = a.k / be;
        const uint8_t* rc = a.codes + (int64_t)row * n_blocks * cpb;
        const uint8_t* rp = (ppb > 0) ? (a.params + (int64_t)row * n_blocks * ppb) : nullptr;
        int n_sub16 = a.k / 16;
        const int32_t* xq4 = (const int32_t*)a.x;
        int k4 = a.k / 4;
        int k16 = n_sub16;

        for (int s16 = lane; s16 < n_sub16; s16 += 32) {
            uint32_t q4[4];
            float d_16, m_16;
            qsc_unpack_sub16_s8(a.fmt, rc, rp, s16, tsc, q4, d_16, m_16);
            for (int m = 0; m < a.m; ++m) {
                const int32_t* xm = xq4 + (int64_t)m * k4 + s16 * 4;
                int idot = __dp4a((int)q4[0], xm[0], 0);
                idot = __dp4a((int)q4[1], xm[1], idot);
                idot = __dp4a((int)q4[2], xm[2], idot);
                idot = __dp4a((int)q4[3], xm[3], idot);
                float2 ds = a.x_q8_ds[(int64_t)m * k16 + s16];
                acc[m] += (d_16 * ds.x) * (float)idot - m_16 * ds.y;
            }
        }
    }

    for (int m = 0; m < a.m; ++m) {
        float sum = lf_warp_sum(acc[m]);
        if (lane == 0) {
            qsc_write_out_elem(a.out, (int64_t)m * a.n + row, row, sum, a.mode, a.softcap, a.unpadded_n);
        }
    }
}

// Grouped MoE `w13` (`gate` + `up`) + `SiTU`/`SwiGLU` + inline `Q8_1_16` mid-quantization for small batches (`dp4a`):
// `grid = [total_pairs, ceil(inter / 32), 1], block = [256, 1, 1]` (`8` warps -> computes `32` `(gate, up)` pairs per CTA
// so `32` intermediate activations quantize directly to `Q8_1_16` in shared memory with zero F32 DRAM round-trip!).
LF_KERNEL(qsc_moe_w13_act_dp4a, QscMoeArgs) {
    __shared__ int32_t s_off[513];
    __shared__ float s_mid[32];

    for (int e = (int)threadIdx.x; e <= a.n_experts; e += (int)blockDim.x) {
        s_off[e] = a.expert_offsets[e];
    }
    __syncthreads();

    int sorted_pos = (int)blockIdx.x;
    int total_pairs = s_off[a.n_experts];
    if (sorted_pos >= total_pairs) return;

    // Binary search expert `e` owning `sorted_pos`
    int lo = 0, hi = a.n_experts;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (s_off[mid] <= sorted_pos) lo = mid; else hi = mid;
    }
    int exp_id = lo;
    int pair_idx = a.dst2src[sorted_pos];
    int tok = pair_idx / a.top_k;

    int wid = (int)threadIdx.x >> 5;  // 0..7
    int lane = (int)threadIdx.x & 31;
    int inter_base = (int)blockIdx.y * 32;
    float exp_sc = a.w13_exp_scale ? __ldg(a.w13_exp_scale + exp_id) : 1.f;

    int be, cpb, ppb;
    qsc_fmt_geom(a.w13_fmt, be, cpb, ppb);
    int n_blocks = a.hidden / be;
    int64_t exp_rows = 2LL * a.inter;
    const uint8_t* exp_c = a.w13_codes + (int64_t)exp_id * exp_rows * n_blocks * cpb;
    const uint8_t* exp_p = (ppb > 0) ? (a.w13_params + (int64_t)exp_id * exp_rows * n_blocks * ppb) : nullptr;

    int n_sub16 = a.hidden / 16;
    const int32_t* xm = ((const int32_t*)a.x_q8) + (int64_t)tok * (a.hidden / 4);
    const float2* xds = a.x_ds + (int64_t)tok * n_sub16;

    // 8 warps cover 32 intermediate channels (4 iterations of 8 channels)
    for (int step = 0; step < 4; ++step) {
        int ch = inter_base + step * 8 + wid;
        float g_val = 0.f, u_val = 0.f;
        if (ch < a.inter) {
            const uint8_t* gc = exp_c + (int64_t)ch * n_blocks * cpb;
            const uint8_t* gp = exp_p ? (exp_p + (int64_t)ch * n_blocks * ppb) : nullptr;
            const uint8_t* uc = exp_c + (int64_t)(a.inter + ch) * n_blocks * cpb;
            const uint8_t* up = exp_p ? (exp_p + (int64_t)(a.inter + ch) * n_blocks * ppb) : nullptr;
            for (int s16 = lane; s16 < n_sub16; s16 += 32) {
                uint32_t gq[4], uq[4];
                float gd, gm, ud, um;
                qsc_unpack_sub16_s8(a.w13_fmt, gc, gp, s16, exp_sc, gq, gd, gm);
                qsc_unpack_sub16_s8(a.w13_fmt, uc, up, s16, exp_sc, uq, ud, um);
                int x0 = xm[s16 * 4 + 0], x1 = xm[s16 * 4 + 1], x2 = xm[s16 * 4 + 2], x3 = xm[s16 * 4 + 3];
                float2 ds = xds[s16];
                int gdot = __dp4a((int)gq[0], x0, __dp4a((int)gq[1], x1, __dp4a((int)gq[2], x2, __dp4a((int)gq[3], x3, 0))));
                int udot = __dp4a((int)uq[0], x0, __dp4a((int)uq[1], x1, __dp4a((int)uq[2], x2, __dp4a((int)uq[3], x3, 0))));
                g_val += (gd * ds.x) * (float)gdot - gm * ds.y;
                u_val += (ud * ds.x) * (float)udot - um * ds.y;
            }
            g_val = lf_warp_sum(g_val);
            u_val = lf_warp_sum(u_val);
            if (lane == 0) {
                s_mid[step * 8 + wid] = qsc_moe_act(g_val, u_val, a.act_kind, a.gate_cap, a.up_cap);
            }
        } else if (lane == 0) {
            s_mid[step * 8 + wid] = 0.f;
        }
    }
    __syncthreads();

    // Warp 0 quantizes the 32 channels `s_mid[0..32]` directly into `mid_q8` + `mid_ds`!
    if (wid == 0) {
        int col = inter_base + lane;
        float v = (col < a.inter) ? s_mid[lane] : 0.f;
        float amax = lf_warp_max(fabsf(v));
        float d = amax / 127.f;
        float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
        int q = max(-127, min(127, __float2int_rn(v * inv)));
        if (col < a.inter) {
            a.mid_q8[(int64_t)pair_idx * a.inter + col] = (int8_t)q;
        }
        int s16 = q;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            s16 += __shfl_xor_sync(0xffffffffu, s16, off);
        }
        int blk16 = inter_base / 16;
        if (lane == 0 && blk16 < a.inter / 16) {
            a.mid_ds[(int64_t)pair_idx * (a.inter / 16) + blk16] = make_float2(d, d * (float)s16);
        } else if (lane == 16 && blk16 + 1 < a.inter / 16) {
            a.mid_ds[(int64_t)pair_idx * (a.inter / 16) + blk16 + 1] = make_float2(d, d * (float)s16);
        }
    }
}

// Grouped MoE `w2` (`down_proj`) writing weighted `partials[pair_idx, hidden]` (`dp4a`):
// `grid = [total_pairs, ceil(hidden / 8), 1], block = [256, 1, 1]` (8 warps -> 8 output channels per CTA).
LF_KERNEL(qsc_moe_w2_dp4a, QscMoeArgs) {
    __shared__ int32_t s_off[513];
    for (int e = (int)threadIdx.x; e <= a.n_experts; e += (int)blockDim.x) {
        s_off[e] = a.expert_offsets[e];
    }
    __syncthreads();

    int sorted_pos = (int)blockIdx.x;
    int total_pairs = s_off[a.n_experts];
    if (sorted_pos >= total_pairs) return;

    int lo = 0, hi = a.n_experts;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (s_off[mid] <= sorted_pos) lo = mid; else hi = mid;
    }
    int exp_id = lo;
    int pair_idx = a.dst2src[sorted_pos];
    float rw = a.weights[pair_idx];
    float exp_sc = a.w2_exp_scale ? __ldg(a.w2_exp_scale + exp_id) : 1.f;

    int wid = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int row = (int)blockIdx.y * 8 + wid;
    if (row >= a.hidden) return;

    int be, cpb, ppb;
    qsc_fmt_geom(a.w2_fmt, be, cpb, ppb);
    int n_blocks = a.inter / be;
    const uint8_t* rc = a.w2_codes + ((int64_t)exp_id * a.hidden + row) * n_blocks * cpb;
    const uint8_t* rp = (ppb > 0) ? (a.w2_params + ((int64_t)exp_id * a.hidden + row) * n_blocks * ppb) : nullptr;

    int n_sub16 = a.inter / 16;
    const int32_t* mq4 = ((const int32_t*)a.mid_q8) + (int64_t)pair_idx * (a.inter / 4);
    const float2* mds = a.mid_ds + (int64_t)pair_idx * n_sub16;

    float acc = 0.f;
    for (int s16 = lane; s16 < n_sub16; s16 += 32) {
        uint32_t q4[4];
        float d_16, m_16;
        qsc_unpack_sub16_s8(a.w2_fmt, rc, rp, s16, exp_sc, q4, d_16, m_16);
        int idot = __dp4a((int)q4[0], mq4[s16 * 4 + 0], 0);
        idot = __dp4a((int)q4[1], mq4[s16 * 4 + 1], idot);
        idot = __dp4a((int)q4[2], mq4[s16 * 4 + 2], idot);
        idot = __dp4a((int)q4[3], mq4[s16 * 4 + 3], idot);
        float2 ds = mds[s16];
        acc += (d_16 * ds.x) * (float)idot - m_16 * ds.y;
    }
    float sum = lf_warp_sum(acc);
    if (lane == 0) {
        a.partials[(int64_t)pair_idx * a.hidden + row] = rw * sum;
    }
}
